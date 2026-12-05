"""Requirements from IBM Engineering Requirements Management DOORS Next, over OSLC RM.

DOORS Next (part of IBM Engineering Lifecycle Management, on the Jazz platform) publishes its
requirements as OSLC RM resources. Discovery follows the OSLC chain:

    <server>/rm/rootservices                 (Jazz root services; no auth needed)
      -> oslc_rm:rmServiceProviders          (ServiceProviderCatalog)
      -> oslc:ServiceProvider                (one per project area, by dcterms:title)
      -> oslc:Service (domain oslc_rm)       -> oslc:QueryCapability -> oslc:queryBase
      -> GET queryBase?oslc.select=...       (paged: oslc:ResponseInfo / oslc:nextPage)

Responses are RDF/XML (`Accept: application/rdf+xml`, `OSLC-Core-Version: 2.0`). The parser
below reads the RDF/XML shapes these documents use (typed node elements, rdf:Description,
nested blank nodes, rdf:resource, rdf:parseType="Literal") without an RDF library.

Auth (see docs/doors-next.md): IBM documents OAuth 1.0a for OSLC consumers; for a script the
usual routes are Jazz form login (`j_security_check`) or HTTP Basic where the server allows
it (e.g. behind Jazz Authorization Server). Both are supported here; which one a server
accepts must be checked against that server. A Jazz server that wants a login answers 200
with a login page and the header `X-com-ibm-team-repository-web-auth-msg: authrequired`, so
that header is treated as an auth failure, never as data.

Configuration management: with `configuration` set (a stream, baseline or global
configuration URI), every request carries the OSLC Configuration Management
`Configuration-Context` header, so the query reads that configuration.
"""

from __future__ import annotations

import json
import logging
import os
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal
from urllib.parse import urljoin, urlsplit

import httpx

from supplygraph.http import get_with_retry

log = logging.getLogger(__name__)

RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
RDFS = "http://www.w3.org/2000/01/rdf-schema#"
OSLC = "http://open-services.net/ns/core#"
OSLC_RM = "http://open-services.net/ns/rm#"
JAZZ_RM = "http://open-services.net/xmlns/rm/1.0/"  # rootservices vocabulary
DCTERMS = "http://purl.org/dc/terms/"
LDP = "http://www.w3.org/ns/ldp#"

AUTH_HEADER = "X-com-ibm-team-repository-web-auth-msg"
PAGE_SIZE = 100
MAX_PAGES = 1000
SELECT = ",".join(["dcterms:identifier", "dcterms:title", "dcterms:description",
                   "dcterms:modified", "oslc_rm:trackedBy", "oslc_rm:satisfies",
                   "oslc_rm:satisfiedBy", "oslc_rm:constrainedBy", "oslc_rm:elaboratedBy"])
PREFIX = f"dcterms=<{DCTERMS}>,oslc_rm=<{OSLC_RM}>"
LINK_PROPERTIES = ("satisfies", "satisfiedBy", "constrainedBy", "elaboratedBy")
AuthMode = Literal["basic", "form", "none"]


class DoorsError(RuntimeError):
    """The server answered, but not with what the OSLC chain needs."""


class DoorsAuthError(DoorsError):
    """The server wants a login (or rejected the credentials)."""


# --- RDF/XML -> {subject: Node} ------------------------------------------------------------

@dataclass
class Node:
    uri: str
    types: set[str] = field(default_factory=set)
    props: dict[str, list[str]] = field(default_factory=dict)

    def first(self, prop: str) -> str | None:
        values = self.props.get(prop)
        return values[0] if values else None

    def all(self, prop: str) -> list[str]:
        return self.props.get(prop, [])


def _literal(el: ET.Element) -> str:
    return " ".join("".join(el.itertext()).split())


def parse_rdf(content: bytes, base: str) -> dict[str, Node]:
    """Subject URI (or `_:bN` for blank nodes) -> Node. Refuses DTDs: RDF/XML from an OSLC
    server has no use for them, and entity expansion is the classic XML attack."""
    if b"<!DOCTYPE" in content[:2000] or b"<!ENTITY" in content:
        raise DoorsError("refusing an RDF/XML document with a DTD or entity declarations")
    try:
        root = ET.fromstring(content)
    except ET.ParseError as exc:
        raise DoorsError(f"not RDF/XML: {exc}") from exc
    nodes: dict[str, Node] = {}
    blank = iter(range(1_000_000))

    def node_element(el: ET.Element) -> str:
        about = el.get(f"{{{RDF}}}about")
        uri = urljoin(base, about) if about is not None else f"_:b{next(blank)}"
        node = nodes.setdefault(uri, Node(uri))
        if el.tag != f"{{{RDF}}}Description":
            node.types.add(el.tag.strip("{").replace("}", ""))
        for prop in el:
            name = prop.tag.strip("{").replace("}", "")
            resource = prop.get(f"{{{RDF}}}resource")
            if resource is not None:
                value = urljoin(base, resource)
            elif prop.get(f"{{{RDF}}}parseType") == "Literal":
                value = _literal(prop)
            elif len(prop):
                value = node_element(prop[0])  # nested (often blank) node
            else:
                value = (prop.text or "").strip()
            if name == f"{RDF}type":
                node.types.add(value)
            else:
                node.props.setdefault(name, []).append(value)
        return uri

    elements = list(root) if root.tag == f"{{{RDF}}}RDF" else [root]
    for el in elements:
        node_element(el)
    return nodes


def _typed(nodes: dict[str, Node], rdf_type: str) -> list[Node]:
    return [n for n in nodes.values() if rdf_type in n.types]


# --- client ------------------------------------------------------------------------------

@dataclass(frozen=True)
class DoorsConfig:
    url: str  # e.g. https://elm.example.com:9443/rm
    project: str | None = None
    auth: AuthMode = "basic"
    user: str | None = None
    password: str | None = None
    configuration: str | None = None

    @classmethod
    def from_env(cls, project: str | None = None) -> DoorsConfig:
        url = os.getenv("DOORS_URL")
        if not url:
            raise DoorsError("DOORS_URL is not set (e.g. https://elm.example.com:9443/rm)")
        auth = os.getenv("DOORS_AUTH", "basic")
        if auth not in ("basic", "form", "none"):
            raise DoorsError("DOORS_AUTH must be basic, form or none")
        return cls(url=url.rstrip("/"), project=project or os.getenv("DOORS_PROJECT") or None,
                   auth=auth, user=os.getenv("DOORS_USER") or None,
                   password=os.getenv("DOORS_PASSWORD") or None,
                   configuration=os.getenv("DOORS_CONFIGURATION") or None)


def _is_local(url: str) -> bool:
    return (urlsplit(url).hostname or "") in ("localhost", "127.0.0.1", "::1")


class DoorsClient:
    def __init__(self, config: DoorsConfig, user_agent: str,
                 transport: httpx.BaseTransport | None = None) -> None:
        if config.auth != "none":
            if not (config.user and config.password):
                raise DoorsError("DOORS_USER and DOORS_PASSWORD are required for "
                                 f"DOORS_AUTH={config.auth}")
            if urlsplit(config.url).scheme != "https" and not _is_local(config.url):
                raise DoorsError("refusing to send credentials over plain http; use https")
        self.config = config
        headers = {"Accept": "application/rdf+xml", "OSLC-Core-Version": "2.0",
                   "User-Agent": user_agent}
        if config.configuration:
            headers["Configuration-Context"] = config.configuration
        auth = (httpx.BasicAuth(config.user, config.password)
                if config.auth == "basic" else None)
        self.http = httpx.Client(headers=headers, auth=auth, transport=transport,
                                 timeout=60, follow_redirects=True)
        self._logged_in = config.auth != "form"

    def __enter__(self) -> DoorsClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.http.close()

    def login(self) -> None:
        """Jazz form login: the session cookie then authenticates every request."""
        r = self.http.post(f"{self.config.url}/j_security_check",
                           data={"j_username": self.config.user,
                                 "j_password": self.config.password},
                           headers={"Accept": "*/*"})
        if r.headers.get(AUTH_HEADER) == "authfailed" or r.status_code >= 400:
            raise DoorsAuthError("DOORS Next rejected the login (j_security_check)")
        self._logged_in = True

    def get(self, url: str, params: dict | None = None) -> dict[str, Node]:
        if not self._logged_in:
            self.login()
        r = get_with_retry(self.http, url, params=params)
        if r.status_code in (401, 403) or r.headers.get(AUTH_HEADER) in ("authrequired",
                                                                       "authfailed"):
            raise DoorsAuthError(f"DOORS Next wants a login for {url} (HTTP {r.status_code}); "
                                 "check DOORS_AUTH / DOORS_USER / DOORS_PASSWORD")
        if r.status_code >= 400:
            raise DoorsError(f"GET {url} -> HTTP {r.status_code}")
        kind = r.headers.get("content-type", "")
        if "html" in kind:
            raise DoorsError(f"GET {url} returned HTML, not RDF/XML (a login or error page?)")
        return parse_rdf(r.content, str(r.url))

    # --- the OSLC chain ---

    def catalog_url(self) -> str:
        root = self.get(f"{self.config.url}/rootservices")
        for node in root.values():
            for prop in (f"{JAZZ_RM}rmServiceProviders", f"{OSLC_RM}rmServiceProviders"):
                if value := node.first(prop):
                    return value
        raise DoorsError("rootservices lists no oslc_rm:rmServiceProviders catalog")

    def service_provider(self, catalog: str) -> tuple[str, str]:
        """(service provider URL, project title)."""
        nodes = self.get(catalog)
        providers = []
        for cat in _typed(nodes, f"{OSLC}ServiceProviderCatalog") or list(nodes.values()):
            for sp in cat.all(f"{OSLC}serviceProvider"):
                title = nodes[sp].first(f"{DCTERMS}title") if sp in nodes else None
                providers.append((sp, title or ""))
        if not providers:
            raise DoorsError("the catalog lists no service providers (project areas)")
        project = self.config.project
        if project is None:
            if len(providers) == 1:
                return providers[0]
            raise DoorsError("several projects; set DOORS_PROJECT to one of: "
                             + ", ".join(sorted(t for _, t in providers)))
        chosen = [p for p in providers if p[1].strip() == project.strip()]
        if not chosen:
            raise DoorsError(f"no project titled {project!r}; available: "
                             + ", ".join(sorted(t for _, t in providers)))
        return chosen[0]

    def query_base(self, provider: str) -> str:
        nodes = self.get(provider)
        bases: list[tuple[int, str]] = []
        for service in _typed(nodes, f"{OSLC}Service") or list(nodes.values()):
            if OSLC_RM not in service.all(f"{OSLC}domain"):
                continue
            for qc_id in service.all(f"{OSLC}queryCapability"):
                qc = nodes.get(qc_id)
                if qc is None or not (base := qc.first(f"{OSLC}queryBase")):
                    continue
                # Prefer the capability that returns requirements (vs. collections).
                rank = 0 if f"{OSLC_RM}Requirement" in qc.all(f"{OSLC}resourceType") else 1
                bases.append((rank, base))
        if not bases:
            raise DoorsError("the service provider has no OSLC RM query capability")
        return min(bases)[1]

    def requirements(self, query_base: str, project: str) -> Iterator[dict]:
        params: dict | None = {"oslc.select": SELECT, "oslc.prefix": PREFIX,
                               "oslc.paging": "true", "oslc.pageSize": str(PAGE_SIZE)}
        url: str | None = query_base
        seen: set[str] = set()
        for _ in range(MAX_PAGES):
            if url is None:
                return
            seen.add(url)
            nodes = self.get(url, params)
            for node in _typed(nodes, f"{OSLC_RM}Requirement"):
                yield requirement_record(node, project)
            next_pages = [p for n in nodes.values() for p in n.all(f"{OSLC}nextPage")]
            url = next((p for p in next_pages if p not in seen), None)
            params = None  # the next-page URL already carries the query
        raise DoorsError(f"stopped after {MAX_PAGES} pages; is the server paging in a loop?")


def requirement_record(node: Node, project: str) -> dict:
    return {
        "uri": node.uri,
        "identifier": node.first(f"{DCTERMS}identifier"),
        "title": node.first(f"{DCTERMS}title"),
        "text": node.first(f"{DCTERMS}description"),
        "modified": node.first(f"{DCTERMS}modified"),
        "project": project,
        "tracked_by": sorted(set(node.all(f"{OSLC_RM}trackedBy"))),
        "links": {p: sorted(set(node.all(f"{OSLC_RM}{p}"))) for p in LINK_PROPERTIES
                  if node.all(f"{OSLC_RM}{p}")},
    }


def ingest_requirements(client: DoorsClient, out_dir: Path) -> dict:
    """Walk the OSLC chain and write `requirements.jsonl` + `manifest.json` (replaced, so a
    re-run is idempotent; a failed run leaves the previous snapshot in place)."""
    catalog = client.catalog_url()
    provider, project = client.service_provider(catalog)
    base = client.query_base(provider)
    records = {r["uri"]: r for r in client.requirements(base, project)}
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / "requirements.jsonl.tmp"
    with tmp.open("w", encoding="utf-8") as fh:
        for r in sorted(records.values(), key=lambda r: (r["identifier"] or "", r["uri"])):
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(out_dir / "requirements.jsonl")
    manifest = {"server": client.config.url, "project": project, "service_provider": provider,
                "query_base": base, "configuration": client.config.configuration,
                "requirements": len(records), "fetched_at": datetime.now(UTC).isoformat()}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log.info("DOORS Next: %d requirements from %r", len(records), project)
    return manifest
