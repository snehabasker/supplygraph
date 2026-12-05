"""DOORS Next over OSLC RM (M15): discovery chain, paging, auth, parsing, linking, checks.

The server is a fake (httpx.MockTransport) serving RDF/XML shaped like a Jazz server's:
rootservices -> catalog -> service provider -> query capability -> two pages of results.
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from supplygraph import quality, warehouse
from supplygraph.agent.evaluate import load_fixture
from supplygraph.ingest.doors import (
    DoorsAuthError,
    DoorsClient,
    DoorsConfig,
    DoorsError,
    ingest_requirements,
    parse_rdf,
)
from supplygraph.requirements import find_names

EVAL_DIR = Path(__file__).resolve().parents[1] / "eval" / "agent"
BASE = "https://elm.example.com:9443/rm"
INTEL = "KNX4USFCNGPY45LOCE31"
ASML = "724500Y6DUVHQD6OXN27"

NS = ('xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" '
      'xmlns:oslc="http://open-services.net/ns/core#" '
      'xmlns:oslc_rm="http://open-services.net/ns/rm#" '
      'xmlns:jrm="http://open-services.net/xmlns/rm/1.0/" '
      'xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#" '
      'xmlns:dcterms="http://purl.org/dc/terms/"')

ROOTSERVICES = f"""<?xml version="1.0" encoding="UTF-8"?>
<rdf:Description {NS} rdf:about="{BASE}/rootservices">
  <dcterms:title>Requirements Management</dcterms:title>
  <jrm:rmServiceProviders rdf:resource="{BASE}/oslc_rm/catalog"/>
</rdf:Description>"""

CATALOG = f"""<rdf:RDF {NS}>
  <oslc:ServiceProviderCatalog rdf:about="{BASE}/oslc_rm/catalog">
    <oslc:serviceProvider>
      <oslc:ServiceProvider rdf:about="{BASE}/oslc_rm/_BMS/services.xml">
        <dcterms:title rdf:parseType="Literal">Battery Management System</dcterms:title>
      </oslc:ServiceProvider>
    </oslc:serviceProvider>
    <oslc:serviceProvider>
      <oslc:ServiceProvider rdf:about="{BASE}/oslc_rm/_INV/services.xml">
        <dcterms:title>Inverter</dcterms:title>
      </oslc:ServiceProvider>
    </oslc:serviceProvider>
  </oslc:ServiceProviderCatalog>
</rdf:RDF>"""

SERVICE_PROVIDER = f"""<rdf:RDF {NS}>
  <oslc:ServiceProvider rdf:about="{BASE}/oslc_rm/_BMS/services.xml">
    <oslc:service>
      <oslc:Service>
        <oslc:domain rdf:resource="http://open-services.net/ns/rm#"/>
        <oslc:queryCapability>
          <oslc:QueryCapability>
            <oslc:resourceType rdf:resource="http://open-services.net/ns/rm#RequirementCollection"/>
            <oslc:queryBase rdf:resource="{BASE}/views?oslc.query=collections"/>
          </oslc:QueryCapability>
        </oslc:queryCapability>
        <oslc:queryCapability>
          <oslc:QueryCapability>
            <oslc:resourceType rdf:resource="http://open-services.net/ns/rm#Requirement"/>
            <oslc:queryBase rdf:resource="{BASE}/views?oslc.query=true&amp;projectURL=_BMS"/>
          </oslc:QueryCapability>
        </oslc:queryCapability>
      </oslc:Service>
    </oslc:service>
    <oslc:service>
      <oslc:Service>
        <oslc:domain rdf:resource="http://open-services.net/ns/cm#"/>
        <oslc:queryCapability><oslc:QueryCapability>
          <oslc:queryBase rdf:resource="{BASE}/not-rm"/>
        </oslc:QueryCapability></oslc:queryCapability>
      </oslc:Service>
    </oslc:service>
  </oslc:ServiceProvider>
</rdf:RDF>"""

PAGE_2_URL = f"{BASE}/views?oslc.query=true&projectURL=_BMS&page=2"

PAGE_1 = f"""<rdf:RDF {NS}>
  <rdf:Description rdf:about="{BASE}/views?oslc.query=true&amp;projectURL=_BMS">
    <rdfs:member rdf:resource="{BASE}/resources/R1"/>
    <rdfs:member rdf:resource="{BASE}/resources/R2"/>
  </rdf:Description>
  <oslc:ResponseInfo rdf:about="{BASE}/views?page=1">
    <oslc:nextPage rdf:resource="{PAGE_2_URL.replace("&", "&amp;")}"/>
  </oslc:ResponseInfo>
  <oslc_rm:Requirement rdf:about="{BASE}/resources/R1">
    <dcterms:identifier>1042</dcterms:identifier>
    <dcterms:title>Cell supervision controller sourcing</dcterms:title>
    <dcterms:description rdf:parseType="Literal"><div xmlns="http://www.w3.org/1999/xhtml">
      <p>The cell supervision MCU <b>shall</b> be sourced from Intel Corporation
      or an equivalent AEC-Q100 qualified vendor.</p></div></dcterms:description>
    <dcterms:modified rdf:datatype="http://www.w3.org/2001/XMLSchema#dateTime">2026-11-30T10:00:00Z</dcterms:modified>
    <oslc_rm:trackedBy rdf:resource="https://elm.example.com:9443/ccm/resource/itemName/com.ibm.team.workitem.WorkItem/77"/>
    <oslc_rm:satisfies rdf:resource="{BASE}/resources/SYS-9"/>
  </oslc_rm:Requirement>
  <rdf:Description rdf:about="{BASE}/resources/R2">
    <rdf:type rdf:resource="http://open-services.net/ns/rm#Requirement"/>
    <dcterms:identifier>1043</dcterms:identifier>
    <dcterms:title>Thermal runaway detection latency</dcterms:title>
    <dcterms:description>Detection within 500 ms. No supplier named.</dcterms:description>
  </rdf:Description>
</rdf:RDF>"""

PAGE_2 = f"""<rdf:RDF {NS}>
  <oslc_rm:Requirement rdf:about="{BASE}/resources/R3">
    <dcterms:identifier>1044</dcterms:identifier>
    <dcterms:title>Lithography tooling for the in-house ASIC line: ASML Holding N.V.</dcterms:title>
  </oslc_rm:Requirement>
</rdf:RDF>"""

RDF_XML = {"content-type": "application/rdf+xml"}


class FakeJazz:
    """Routes requests to canned documents and records them."""

    def __init__(self, pages: dict[str, str] | None = None, auth_header: str | None = None):
        self.requests: list[httpx.Request] = []
        self.auth_header = auth_header
        self.pages = pages or {
            f"{BASE}/rootservices": ROOTSERVICES,
            f"{BASE}/oslc_rm/catalog": CATALOG,
            f"{BASE}/oslc_rm/_BMS/services.xml": SERVICE_PROVIDER,
            f"{BASE}/views": PAGE_1,
            PAGE_2_URL: PAGE_2,
        }

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.url.path.endswith("/j_security_check"):
            return httpx.Response(200, headers={"set-cookie": "JSESSIONID=abc; Path=/"})
        if self.auth_header:
            return httpx.Response(200, text="<html>login</html>",
                                  headers={"X-com-ibm-team-repository-web-auth-msg":
                                           self.auth_header, "content-type": "text/html"})
        url = str(request.url)
        if url in self.pages:
            return httpx.Response(200, text=self.pages[url], headers=RDF_XML)
        base = url.split("?")[0]
        if base in self.pages and "page=2" not in url:
            return httpx.Response(200, text=self.pages[base], headers=RDF_XML)
        return httpx.Response(404)


def client_for(fake: FakeJazz, **kw) -> DoorsClient:
    config = DoorsConfig(url=kw.pop("url", BASE), project=kw.pop("project",
                                                                 "Battery Management System"),
                         auth=kw.pop("auth", "basic"), user=kw.pop("user", "svc"),
                         password=kw.pop("password", "pw"), **kw)
    return DoorsClient(config, "supplygraph-test", transport=httpx.MockTransport(fake))


# --- discovery, paging, headers ------------------------------------------------------------

def test_full_chain_reads_all_pages(tmp_path) -> None:
    fake = FakeJazz()
    with client_for(fake, configuration="https://elm.example.com/gc/configuration/5") as c:
        manifest = ingest_requirements(c, tmp_path)
    assert manifest["requirements"] == 3 and manifest["project"] == "Battery Management System"
    # The Requirement query capability wins over the collections one, and the CM service
    # is ignored.
    assert manifest["query_base"].endswith("oslc.query=true&projectURL=_BMS")
    rows = [json.loads(line) for line in
            (tmp_path / "requirements.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["identifier"] for r in rows] == ["1042", "1043", "1044"]
    r1 = rows[0]
    assert "shall be sourced from Intel Corporation" in r1["text"]  # XHTML flattened
    assert "<" not in r1["text"]
    assert r1["modified"] == "2026-11-30T10:00:00Z"
    assert r1["tracked_by"] == [
        "https://elm.example.com:9443/ccm/resource/itemName/com.ibm.team.workitem.WorkItem/77"]
    assert r1["links"] == {"satisfies": [f"{BASE}/resources/SYS-9"]}
    # rdf:Description + rdf:type is a requirement too.
    assert rows[1]["title"] == "Thermal runaway detection latency"
    for req in fake.requests:
        assert req.headers["OSLC-Core-Version"] == "2.0"
        assert req.headers["Accept"] == "application/rdf+xml"
        assert req.headers["Configuration-Context"].endswith("/configuration/5")
        assert req.headers["Authorization"].startswith("Basic ")
    query_requests = [r for r in fake.requests if r.url.path.endswith("/views")]
    assert len(query_requests) == 2
    assert query_requests[0].url.params["oslc.paging"] == "true"
    assert "dcterms:title" in query_requests[0].url.params["oslc.select"]
    assert "oslc.select" not in query_requests[1].url.params  # next page carries its query


def test_rerun_is_idempotent_and_a_failed_run_keeps_the_snapshot(tmp_path) -> None:
    with client_for(FakeJazz()) as c:
        ingest_requirements(c, tmp_path)
    first = (tmp_path / "requirements.jsonl").read_bytes()
    with client_for(FakeJazz()) as c:
        ingest_requirements(c, tmp_path)
    assert (tmp_path / "requirements.jsonl").read_bytes() == first
    with client_for(FakeJazz(auth_header="authrequired")) as c, pytest.raises(DoorsAuthError):
        ingest_requirements(c, tmp_path)
    assert (tmp_path / "requirements.jsonl").read_bytes() == first


def test_project_selection(tmp_path) -> None:
    with client_for(FakeJazz(), project="Nope") as c, \
            pytest.raises(DoorsError, match="available: Battery Management System, Inverter"):
        ingest_requirements(c, tmp_path)
    with client_for(FakeJazz(), project=None) as c, \
            pytest.raises(DoorsError, match="set DOORS_PROJECT"):
        ingest_requirements(c, tmp_path)


def test_next_page_loop_terminates(tmp_path) -> None:
    looping = PAGE_1.replace(PAGE_2_URL.replace("&", "&amp;"),
                             f"{BASE}/views?oslc.query=true&amp;projectURL=_BMS")
    fake = FakeJazz()
    fake.pages[f"{BASE}/views"] = looping
    with client_for(fake) as c:
        assert ingest_requirements(c, tmp_path)["requirements"] == 2


# --- auth and hostile responses -----------------------------------------------------------

def test_form_login_happens_once_before_reads(tmp_path) -> None:
    fake = FakeJazz()
    with client_for(fake, auth="form") as c:
        ingest_requirements(c, tmp_path)
    assert fake.requests[0].url.path == "/rm/j_security_check"
    assert sum(r.url.path.endswith("j_security_check") for r in fake.requests) == 1
    assert b"j_username=svc" in fake.requests[0].content
    assert all("Authorization" not in r.headers for r in fake.requests)
    assert all(r.headers.get("cookie") == "JSESSIONID=abc" for r in fake.requests[1:])


@pytest.mark.parametrize("header", ["authrequired", "authfailed"])
def test_jazz_login_page_is_an_auth_error_not_data(tmp_path, header) -> None:
    with client_for(FakeJazz(auth_header=header)) as c, \
            pytest.raises(DoorsAuthError, match="wants a login"):
        ingest_requirements(c, tmp_path)


def test_html_and_dtd_responses_are_refused(tmp_path) -> None:
    fake = FakeJazz()
    fake.pages[f"{BASE}/rootservices"] = "<!DOCTYPE x [<!ENTITY a 'b'>]><x>&a;</x>"
    with client_for(fake) as c, pytest.raises(DoorsError, match="DTD"):
        ingest_requirements(c, tmp_path)
    with pytest.raises(DoorsError, match="not RDF/XML"):
        parse_rdf(b"<unclosed>", BASE)


def test_credentials_need_https_except_on_localhost() -> None:
    with pytest.raises(DoorsError, match="plain http"):
        client_for(FakeJazz(), url="http://elm.example.com/rm")
    client_for(FakeJazz(), url="http://localhost:9443/rm").http.close()
    with pytest.raises(DoorsError, match="DOORS_USER and DOORS_PASSWORD"):
        client_for(FakeJazz(), password=None)


def test_config_from_env(monkeypatch) -> None:
    monkeypatch.delenv("DOORS_URL", raising=False)
    with pytest.raises(DoorsError, match="DOORS_URL"):
        DoorsConfig.from_env()
    monkeypatch.setenv("DOORS_URL", BASE + "/")
    monkeypatch.setenv("DOORS_AUTH", "kerberos")
    with pytest.raises(DoorsError, match="DOORS_AUTH"):
        DoorsConfig.from_env()
    monkeypatch.setenv("DOORS_AUTH", "form")
    monkeypatch.setenv("DOORS_PROJECT", "Inverter")
    config = DoorsConfig.from_env()
    assert config.url == BASE and config.auth == "form" and config.project == "Inverter"
    assert DoorsConfig.from_env("Other").project == "Other"  # CLI flag wins


# --- linking requirements to companies ------------------------------------------------------

def test_find_names_prefers_the_longest_match_and_skips_ambiguous() -> None:
    names = {"samsung": "S", "samsung sdi": "SDI", "basf": None, "intel": "I"}
    assert find_names("Cells from Samsung SDI Co., Ltd.", names, 2) == {"SDI": "samsung sdi"}
    assert find_names("BASF or Intel Corp", names, 2) == {"I": "intel"}
    assert find_names("intelligent sensors", names, 2) == {}  # whole tokens only
    assert find_names("", names, 2) == {}


@pytest.fixture
def fixture_db():
    con, _ = load_fixture(EVAL_DIR / "fixture")
    yield con
    con.close()


def test_build_links_requirements_to_watchlist_companies(fixture_db, tmp_path) -> None:
    with client_for(FakeJazz()) as c:
        ingest_requirements(c, tmp_path)
    counts = warehouse.build_requirements(fixture_db, tmp_path, None)
    assert counts["requirements"] == 3 and counts["company_requirements"] == 2
    links = fixture_db.execute(
        "SELECT lei, split_part(requirement_uri, '/', -1), matched_name "
        "FROM company_requirements ORDER BY 2").fetchall()
    assert links == [(INTEL, "R1", "intel"), (ASML, "R3", "asml")]
    tracked = fixture_db.execute(
        "SELECT tracked_by FROM requirements WHERE identifier = '1042'").fetchone()[0]
    assert len(tracked) == 1
    results = {r.name: r for r in quality.run_checks(fixture_db)}
    for name in ("requirements_uri_unique", "requirements_have_text",
                 "company_requirements_references_valid"):
        assert results[name].status == "pass", results[name]
    # Rebuilding gives the same tables (CREATE OR REPLACE).
    assert warehouse.build_requirements(fixture_db, tmp_path, None) == counts


def test_reference_check_catches_a_link_to_a_non_watchlist_company(fixture_db, tmp_path) -> None:
    with client_for(FakeJazz()) as c:
        ingest_requirements(c, tmp_path)
    warehouse.build_requirements(fixture_db, tmp_path, None)
    fixture_db.execute("INSERT INTO company_requirements VALUES "
                       "('NOT-ON-WATCHLIST', 'x', 'y')")
    result = {r.name: r for r in quality.run_checks(fixture_db)}[
        "company_requirements_references_valid"]
    assert result.status == "fail" and result.failures == 1


def test_build_all_reads_the_doors_snapshot_only_when_present(raw_data_dir, tmp_path) -> None:
    raw = raw_data_dir / "raw"
    con = warehouse.connect(":memory:")
    doors_dir = tmp_path / "doors"
    counts = warehouse.build_all(con, raw / "gleif", raw / "opensanctions" /
                                 "targets.simple.csv", doors_dir=doors_dir)
    assert "requirements" not in counts
    assert not warehouse.table_exists(con, "requirements")
    with client_for(FakeJazz()) as c:
        ingest_requirements(c, doors_dir)
    counts = warehouse.build_all(con, raw / "gleif", raw / "opensanctions" /
                                 "targets.simple.csv", doors_dir=doors_dir)
    # No sec_dir -> no watchlist -> requirements load, but nothing to link them to.
    assert counts["requirements"] == 3 and counts["company_requirements"] == 0
    con.close()
