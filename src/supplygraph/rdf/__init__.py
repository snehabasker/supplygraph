"""The RDF view of the graph: OWL ontology, SHACL validation and SPARQL (docs/rdf.md).

The warehouse stays the source of truth (ADR 0002); this is a second projection of it next to
Neo4j, built from the same tables with the same filters as `graph.load_graph`:

* `ontology.ttl`  docs/ontology.md in OWL 2, aligned to GLEIF's L1/L2 and OSLC RM vocabularies;
* `build_graph`   warehouse -> triples. Each link is written as a plain triple (for SPARQL
                  property paths) *and* as a link record node carrying its properties, the way
                  GLEIF's L2 ontology reifies accounting consolidation;
* `shapes.ttl`    the ontology's invariants as SHACL, checked with pySHACL;
* `queries/*.rq`  the graph-bench path questions in SPARQL, run on rdflib or on an Oxigraph
                  store; `parity` checks them against the warehouse gold answers.

IRIs are minted from the source keys, so exporting twice gives the same triples (idempotent).
"""

from __future__ import annotations

import json
import logging
import re
import shutil
from dataclasses import dataclass
from datetime import datetime
from importlib.resources import files
from pathlib import Path
from typing import Any
from urllib.parse import quote

import duckdb
from rdflib import RDF, XSD, Graph, Literal, Namespace, URIRef
from rdflib.term import Node

from supplygraph.warehouse import ORG_SCHEMAS, table_exists

log = logging.getLogger(__name__)

SG = Namespace("https://snehabasker.github.io/supplygraph/ontology#")
ID = Namespace("https://snehabasker.github.io/supplygraph/id/")
GLEIF_L2 = Namespace("https://www.gleif.org/ontology/L2/")

# Prefixes for queries and serialisation. Per-type prefixes because a SPARQL prefixed name
# cannot contain "/": `company:549300KB6NK5SBD14S87`, not `sgid:company/549300...`.
PREFIXES = {"sg": str(SG), "sgid": str(ID), "company": str(ID) + "company/",
            "sanction": str(ID) + "sanction/", "news": str(ID) + "news/",
            "gleif-L2": str(GLEIF_L2)}

LEI_RE = re.compile(r"^[A-Z0-9]{18}[0-9]{2}$")
QUERY_FAMILIES = ("supplier_tiers", "disruption_reach", "sanctions_exposure")

_SUPPLY = {"SUPPLIES": (SG.supplies, SG.SupplyAssertion, "supply"),
           "POSSIBLE_SUPPLIER": (SG.possiblySupplies, SG.SupplyLead, "supply-lead")}
_OWNERSHIP = {"DIRECT": (SG.directlyOwnedBy, GLEIF_L2.DirectConsolidation),
              "ULTIMATE": (SG.ultimatelyOwnedBy, GLEIF_L2.UltimateConsolidation)}


def _resource(name: str) -> str:
    return files(__package__).joinpath(name).read_text(encoding="utf-8")


def ontology() -> Graph:
    return Graph().parse(data=_resource("ontology.ttl"), format="turtle")


def shapes() -> Graph:
    return Graph().parse(data=_resource("shapes.ttl"), format="turtle")


def query_text(family: str) -> str:
    if family not in QUERY_FAMILIES:
        raise ValueError(f"unknown query family {family!r}; expected one of {QUERY_FAMILIES}")
    return _resource(f"queries/{family}.rq")


# --- IRIs -------------------------------------------------------------------------------------

def _key(value: str) -> str:
    return quote(str(value), safe="")


def company_iri(lei: str) -> URIRef:
    return ID[f"company/{_key(lei)}"]


def sanction_iri(sanction_id: str) -> URIRef:
    return ID[f"sanction/{_key(sanction_id)}"]


def news_iri(event_id: str) -> URIRef:
    return ID[f"news/{_key(event_id)}"]


def requirement_iri(uri: str) -> URIRef:
    """The OSLC resource URI is already a global identifier: use it as is."""
    return URIRef(uri) if re.match(r"^https?://\S+$", uri or "") else ID[f"requirement/{_key(uri)}"]


def _link_iri(kind: str, a: str, b: str) -> URIRef:
    return ID[f"link/{kind}/{_key(a)}/{_key(b)}"]


# --- warehouse -> triples ---------------------------------------------------------------------

def _lit(value: Any, datatype: URIRef | None = None) -> Literal | None:
    if value is None or (isinstance(value, str) and value == ""):
        return None
    if datatype is not None:
        if isinstance(value, datetime):
            value = value.isoformat()
        return Literal(value, datatype=datatype)
    if isinstance(value, bool):
        return Literal(value)
    if isinstance(value, int):
        return Literal(value, datatype=XSD.integer)
    if isinstance(value, float):
        return Literal(value, datatype=XSD.double)
    if isinstance(value, datetime):
        return Literal(value.isoformat(), datatype=XSD.dateTime)
    # A plain literal is xsd:string in RDF 1.1; rdflib only compares it equal to the plain
    # literals in shapes.ttl (sh:in, sh:hasValue) if it carries no explicit datatype.
    return Literal(str(value))


def _split(value: str | None, sep: str = ";") -> list[str]:
    return [v.strip() for v in (value or "").split(sep) if v.strip()]


def _rows(con: duckdb.DuckDBPyConnection, sql: str, params: list | None = None) -> list[dict]:
    cur = con.execute(sql, params or [])
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, row, strict=True)) for row in cur.fetchall()]


class _Writer:
    def __init__(self) -> None:
        self.g = Graph()
        for prefix, ns in PREFIXES.items():
            self.g.bind(prefix, Namespace(ns))

    def add(self, s: Node, p: URIRef, o: Node | Any, datatype: URIRef | None = None) -> None:
        obj = o if isinstance(o, URIRef) else _lit(o, datatype)
        if obj is not None:
            self.g.add((s, p, obj))

    def link(self, kind: str, cls: URIRef, prop: URIRef, src: URIRef, dst: URIRef,
             a: str, b: str, props: dict[URIRef, Any]) -> None:
        """The plain triple for traversal plus the link record carrying the properties."""
        self.g.add((src, prop, dst))
        rec = _link_iri(kind, a, b)
        self.g.add((rec, RDF.type, cls))
        self.g.add((rec, SG.linkSource, src))
        self.g.add((rec, SG.linkTarget, dst))
        for p, v in props.items():
            if isinstance(v, tuple):
                self.add(rec, p, v[0], v[1])
            else:
                self.add(rec, p, v)


def build_graph(con: duckdb.DuckDBPyConnection) -> tuple[Graph, dict[str, int]]:
    """The warehouse as RDF, with the same rows `graph.load_graph` writes to Neo4j."""
    w = _Writer()
    counts: dict[str, int] = {}

    watch = {lei for (lei,) in con.execute("SELECT lei FROM watchlist").fetchall()} \
        if table_exists(con, "watchlist") else set()
    risk = {r["lei"]: r for r in _rows(con, "SELECT * FROM company_risk")} \
        if table_exists(con, "company_risk") else {}
    companies = _rows(con, "SELECT * FROM companies")
    for c in companies:
        s = company_iri(c["lei"])
        w.g.add((s, RDF.type, SG.Company))
        w.add(s, SG.lei, c["lei"])
        w.add(s, SG.legalName, c["legal_name"])
        for name in _split(c["other_names"]):
            w.add(s, SG.otherName, name)
        w.add(s, SG.registeredAs, c["registered_as"])
        w.add(s, SG.jurisdiction, c["jurisdiction"])
        w.add(s, SG.legalCountry, c["legal_country"])
        w.add(s, SG.hqCountry, c["hq_country"])
        w.add(s, SG.entityStatus, c["entity_status"])
        w.add(s, SG.watchlist, c["lei"] in watch)
        if (r := risk.get(c["lei"])) is not None:
            w.add(s, SG.riskScore, float(r["risk_score"]))
            w.add(s, SG.ownRisk, float(r["own_risk"]))
            w.add(s, SG.inheritedRisk, float(r["inherited_risk"]))
            w.add(s, SG.riskDrivers, r["drivers"], RDF.JSON)
    counts["companies"] = len(companies)

    ownership = _rows(con, "SELECT DISTINCT child_lei, parent_lei, relationship_type "
                           "FROM ownership")
    for o in ownership:
        prop, cls = _OWNERSHIP[o["relationship_type"]]
        child, parent = company_iri(o["child_lei"]), company_iri(o["parent_lei"])
        w.g.add((child, prop, parent))
        w.g.add((child, SG.ownedBy, parent))  # the super-property, materialised for paths
        rec = _link_iri(f"consolidation-{o['relationship_type'].lower()}",
                        o["child_lei"], o["parent_lei"])
        w.g.add((rec, RDF.type, cls))
        w.g.add((rec, GLEIF_L2.hasChild, child))
        w.g.add((rec, GLEIF_L2.hasParent, parent))
    counts["ownership"] = len(ownership)

    placeholders = ", ".join("?" * len(ORG_SCHEMAS))
    sanctioned = _rows(
        con,
        f"SELECT id, schema, name, countries, sanctions, program_ids, dataset, last_seen "
        f"FROM sanctions WHERE schema IN ({placeholders}) "
        f"OR id IN (SELECT sanction_id FROM company_sanction_matches)",
        list(ORG_SCHEMAS))
    for e in sanctioned:
        s = sanction_iri(e["id"])
        w.g.add((s, RDF.type, SG.SanctionedEntity))
        w.add(s, SG.sanctionId, e["id"])
        w.add(s, SG.name, e["name"])
        w.add(s, SG.ftmSchema, e["schema"])
        for country in _split(e["countries"]):
            w.add(s, SG.country, country)
        w.add(s, SG.sanctionsText, e["sanctions"])
        for program in _split(e["program_ids"]):
            w.add(s, SG.programId, program)
        for dataset in _split(e["dataset"]):
            w.add(s, SG.dataset, dataset)
        w.add(s, SG.lastSeen, e["last_seen"])
    counts["sanctioned_entities"] = len(sanctioned)

    matches = _rows(con, "SELECT * FROM company_sanction_matches")
    for m in matches:
        w.link("sanctions-match", SG.SanctionsMatch, SG.sanctionedAs, company_iri(m["lei"]),
               sanction_iri(m["sanction_id"]), m["lei"], m["sanction_id"],
               {SG.matchMethod: m["match_method"], SG.confidence: float(m["confidence"]),
                SG.matchEvidence: (m["evidence"], RDF.JSON)})
    counts["sanction_matches"] = len(matches)

    possible = _rows(con, "SELECT lei, sanction_id, score, company_name, sanction_name, "
                          "country_relation FROM er_candidates WHERE decision = 'review'") \
        if table_exists(con, "er_candidates") else []
    for p in possible:
        w.link("sanctions-candidate", SG.SanctionsCandidate, SG.possibleSanctionsMatch,
               company_iri(p["lei"]), sanction_iri(p["sanction_id"]), p["lei"],
               p["sanction_id"],
               {SG.score: float(p["score"]), SG.matchedName: p["company_name"],
                SG.countryRelation: p["country_relation"]})
    counts["possible_matches"] = len(possible)

    if table_exists(con, "supply_links"):
        for link_type, (prop, cls, kind) in _SUPPLY.items():
            rows = _rows(con, "SELECT * FROM supply_links WHERE link_type = ?", [link_type])
            for r in rows:
                w.link(kind, cls, prop, company_iri(r["supplier_lei"]),
                       company_iri(r["customer_lei"]), r["supplier_lei"], r["customer_lei"],
                       {SG.extractionMethod: r["extraction_method"], SG.evidence: r["evidence"],
                        SG.suppliedGoods: r["supplies"], SG.mentions: r["mentions"],
                        SG.form: r["form"], SG.accession: r["accession"],
                        SG.filingDate: r["filing_date"]})
            counts[link_type.lower()] = len(rows)

    if table_exists(con, "company_news"):
        events = _rows(con, """
            SELECT e.* FROM news_events e SEMI JOIN company_news n ON n.event_id = e.id""")
        for e in events:
            s = news_iri(e["id"])
            w.g.add((s, RDF.type, SG.NewsEvent))
            w.add(s, SG.eventId, e["id"])
            w.add(s, SG.publishedAt, e["published_at"], XSD.dateTime)
            w.add(s, SG.title, e["title"])
            w.add(s, SG.url, e["url"], XSD.anyURI)
            w.add(s, SG.domain, e["domain"])
            for t in e["event_types"] or []:
                w.add(s, SG.eventType, t)
            w.add(s, SG.tone, None if e["tone"] is None else float(e["tone"]))
            for loc in e["locations"] or []:
                w.add(s, SG.location, loc)
            w.add(s, SG.copies, e.get("copies"))
        mentions = _rows(con, "SELECT lei, event_id, matched_name FROM company_news")
        for m in mentions:
            w.link("news-mention", SG.NewsMention, SG.mentionedIn, company_iri(m["lei"]),
                   news_iri(m["event_id"]), m["lei"], m["event_id"],
                   {SG.matchedName: m["matched_name"]})
        counts["news_events"], counts["news_mentions"] = len(events), len(mentions)

    if table_exists(con, "requirements"):
        reqs = _rows(con, "SELECT * FROM requirements")
        for q in reqs:
            s = requirement_iri(q["uri"])
            w.g.add((s, RDF.type, SG.Requirement))
            w.add(s, SG.identifier, q["identifier"])
            w.add(s, SG.title, q["title"])
            w.add(s, SG.text, q["text"])
            w.add(s, SG.modified, q["modified"], XSD.dateTime)
            w.add(s, SG.project, q["project"])
            for t in q["tracked_by"] or []:
                w.g.add((s, SG.trackedBy, URIRef(t)))
        refs = _rows(con, "SELECT lei, requirement_uri, matched_name "
                          "FROM company_requirements") \
            if table_exists(con, "company_requirements") else []
        for r in refs:
            w.link("requirement-reference", SG.RequirementReference, SG.referencedIn,
                   company_iri(r["lei"]), requirement_iri(r["requirement_uri"]), r["lei"],
                   r["requirement_uri"], {SG.matchedName: r["matched_name"]})
        counts["requirements"], counts["requirement_references"] = len(reqs), len(refs)

    counts["triples"] = len(w.g)
    return w.g, counts


# --- SHACL ------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Violation:
    focus: str
    path: str | None
    message: str


def validate(data: Graph) -> list[Violation]:
    """SHACL-validate `data` against shapes.ttl; returns the violations (empty = conforms)."""
    from pyshacl import validate as shacl_validate

    _, report, text = shacl_validate(data, shacl_graph=shapes(), inference="none",
                                     advanced=True, allow_warnings=True)
    if not isinstance(report, Graph):  # a broken shapes file, not a data problem
        raise RuntimeError(f"SHACL validation could not run: {text}")
    sh = Namespace("http://www.w3.org/ns/shacl#")
    out = []
    for result in report.subjects(RDF.type, sh.ValidationResult):
        path = report.value(result, sh.resultPath)
        out.append(Violation(focus=str(report.value(result, sh.focusNode)),
                             path=None if path is None else str(path),
                             message=str(report.value(result, sh.resultMessage) or "")))
    return sorted(out, key=lambda v: (v.message, v.focus))


# --- SPARQL -----------------------------------------------------------------------------------

def run_query(target: Graph | Any, family: str, lei: str) -> list[str]:
    """Answer refs (`lei:…` / `sanction:…`) for a graph-bench question, on an rdflib Graph or
    a pyoxigraph Store."""
    if not LEI_RE.match(lei):
        raise ValueError(f"not an LEI: {lei!r}")
    # The company is bound with a VALUES block built from a validated LEI (Oxigraph's
    # substitutions only bind projected variables; rdflib's initBindings is the same VALUES).
    text = query_text(family).replace(
        "WHERE {", f"WHERE {{ VALUES ?company {{ <{company_iri(lei)}> }}", 1)
    prefix = "sanction" if family == "sanctions_exposure" else "lei"
    if isinstance(target, Graph):
        values = [str(row[0]) for row in target.query(text)]
    else:
        values = [sol[0].value for sol in target.query(text)]
    return sorted({f"{prefix}:{v}" for v in values})


def parity(con: duckdb.DuckDBPyConnection, target: Graph | Any,
           leis: list[str] | None = None) -> dict:
    """SPARQL answers vs the warehouse gold answers of graph_bench (computed in Python from the
    tables, independently of any query language), for every company with a link."""
    from supplygraph import graph_bench

    g = graph_bench.WarehouseGraph(con)
    if leis is None:
        linked = {x for pair in [*g.supply, *g.ownership] for x in pair} | set(g.matches)
        leis = sorted(x for x in linked if LEI_RE.match(x))
    mismatches = []
    for family in QUERY_FAMILIES:
        for lei in leis:
            gold, _ = graph_bench.gold_answer(g, family, lei)
            got = run_query(target, family, lei)
            if got != gold:
                mismatches.append({"family": family, "lei": lei, "gold": gold, "sparql": got})
    return {"questions": len(leis) * len(QUERY_FAMILIES), "mismatches": mismatches}


# --- export -----------------------------------------------------------------------------------

def open_store(path: Path):
    import pyoxigraph as ox

    return ox.Store(str(path))


def export(con: duckdb.DuckDBPyConnection, out_dir: Path, validate_shapes: bool = True,
           check_parity: bool = True) -> dict[str, Any]:
    """Write `<out_dir>/supplygraph.nt` and `ontology.ttl`, SHACL-validate, and (re)load the
    Oxigraph store at `<out_dir>/oxigraph` from scratch, so a re-export never keeps stale
    triples."""
    import pyoxigraph as ox

    out_dir.mkdir(parents=True, exist_ok=True)
    data, counts = build_graph(con)
    nt = out_dir / "supplygraph.nt"
    tmp = nt.with_suffix(".nt.tmp")
    data.serialize(destination=tmp, format="nt", encoding="utf-8")
    tmp.replace(nt)
    (out_dir / "ontology.ttl").write_text(_resource("ontology.ttl"), encoding="utf-8")

    store_dir = out_dir / "oxigraph"
    if store_dir.exists():
        shutil.rmtree(store_dir)
    store = ox.Store(str(store_dir))
    store.bulk_load(path=str(nt), format=ox.RdfFormat.N_TRIPLES)
    store.bulk_load(path=str(out_dir / "ontology.ttl"), format=ox.RdfFormat.TURTLE)
    store.flush()
    report: dict[str, Any] = {"counts": counts, "store_quads": len(store)}

    if validate_shapes:
        violations = validate(data)
        report["shacl_conforms"] = not violations
        report["shacl_violations"] = [v.__dict__ for v in violations]
    if check_parity:
        report["parity"] = parity(con, store)
    (out_dir / "export_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def sparql(store, query: str) -> tuple[list[str], list[list[str | None]]]:
    """An ad-hoc SELECT on the Oxigraph store: (variables, rows of plain values). The
    `PREFIXES` are predeclared. Raises ValueError on a malformed or non-SELECT query."""
    import pyoxigraph as ox

    try:
        solutions = store.query(query, prefixes=PREFIXES)
    except SyntaxError as e:
        raise ValueError(f"SPARQL syntax error: {e.msg if hasattr(e, 'msg') else e}") from e
    if not isinstance(solutions, ox.QuerySolutions):
        raise ValueError("only SELECT queries are supported here")
    variables = [v.value for v in solutions.variables]
    rows = [[None if sol[v] is None else sol[v].value for v in variables] for sol in solutions]
    return variables, rows
