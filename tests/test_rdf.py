"""The RDF view (supplygraph.rdf): ontology, SHACL shapes, SPARQL parity, export."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("rdflib")
pytest.importorskip("pyshacl")
pyoxigraph = pytest.importorskip("pyoxigraph")

from rdflib import OWL, RDF, Graph, Literal, URIRef  # noqa: E402

from supplygraph import rdf  # noqa: E402
from supplygraph.agent.evaluate import load_fixture  # noqa: E402
from supplygraph.rdf import GLEIF_L2, SG  # noqa: E402

FIXTURE = Path(__file__).parent.parent / "eval" / "agent" / "fixture"


REQ = "https://doors.example/rm/resources/TX_42"


@pytest.fixture(scope="module")
def warehouse():
    """The agent-eval fixture plus one LLM `SUPPLIES` link and one DOORS requirement, which
    the fixture lacks, so every exporter path and every ontology term is exercised."""
    from supplygraph.warehouse import REQUIREMENT_COLUMNS

    con, _ = load_fixture(FIXTURE)
    supplier, customer = con.execute(
        "SELECT supplier_lei, customer_lei FROM supply_links LIMIT 1").fetchone()
    con.execute("""INSERT INTO supply_links (supplier_lei, customer_lei, extraction_method,
                       link_type, mentions, supplies, evidence, supplier_name, form,
                       accession, filing_date)
                   VALUES (?, ?, 'LLM', 'SUPPLIES', 1, 'wafers',
                           'We buy wafers from them.', 'X', '10-K', '0000-26-1', '2026-02-01')""",
                [customer, supplier])
    cols = ", ".join(f"{k} {v}" for k, v in REQUIREMENT_COLUMNS.items())
    con.execute(f"CREATE TABLE requirements ({cols})")
    con.execute("INSERT INTO requirements VALUES (?, 'REQ-42', 'Qualified source', "
                "'Wafers shall come from a qualified source.', TIMESTAMPTZ '2026-10-01 "
                "00:00:00+00', 'Avionics', ['https://ewm.example/wi/7'])", [REQ])
    watched = con.execute("SELECT lei FROM watchlist LIMIT 1").fetchone()[0]
    con.execute("CREATE TABLE company_requirements AS SELECT ? AS lei, ? AS requirement_uri, "
                "'Qualified' AS matched_name", [watched, REQ])
    yield con
    con.close()


@pytest.fixture(scope="module")
def exported(warehouse):
    return rdf.build_graph(warehouse)


@pytest.fixture
def data(exported) -> Graph:
    """A private copy each test may break."""
    g = Graph()
    for t in exported[0]:
        g.add(t)
    return g


def _messages(g: Graph) -> set[str]:
    return {v.message for v in rdf.validate(g)}


def _any(g: Graph, cls: URIRef) -> URIRef:
    return next(iter(g.subjects(RDF.type, cls)))


# --- ontology ---------------------------------------------------------------------------------

def test_every_exported_predicate_is_declared_in_the_ontology(exported):
    onto = rdf.ontology()
    declared = set(onto.subjects(RDF.type, OWL.ObjectProperty)) \
        | set(onto.subjects(RDF.type, OWL.DatatypeProperty))
    gleif = {GLEIF_L2.hasChild, GLEIF_L2.hasParent}  # GLEIF's own L2 terms
    used = {p for _, p, _ in exported[0]} - {RDF.type} - gleif
    assert used - declared == set()
    # ...and every declared sg: property is actually written (no dead vocabulary).
    unused = {p for p in declared if str(p).startswith(str(SG))} - used
    assert unused == set()


def test_every_exported_class_is_declared(exported):
    onto = rdf.ontology()
    classes = set(onto.subjects(RDF.type, OWL.Class)) | {GLEIF_L2.DirectConsolidation,
                                                         GLEIF_L2.UltimateConsolidation}
    assert set(exported[0].objects(None, RDF.type)) <= classes


def test_ontology_aligns_to_gleif_and_encodes_certainty_as_disjoint_types():
    onto = rdf.ontology()
    gleif_l1 = "https://www.gleif.org/ontology/L1/"
    assert (SG.Company, URIRef("http://www.w3.org/2000/01/rdf-schema#subClassOf"),
            URIRef(gleif_l1 + "LegalEntity")) in onto
    assert (SG.SupplyAssertion, OWL.disjointWith, SG.SupplyLead) in onto
    assert (SG.SanctionsMatch, OWL.disjointWith, SG.SanctionsCandidate) in onto


# --- export -----------------------------------------------------------------------------------

def test_export_counts_match_the_warehouse(exported, warehouse):
    g, counts = exported
    assert counts["companies"] == warehouse.execute("SELECT count(*) FROM companies").fetchone()[0]
    assert len(set(g.subjects(RDF.type, SG.Company))) == counts["companies"]
    assert len(set(g.subject_objects(SG.possiblySupplies))) == counts["possible_supplier"] == 30
    assert len(set(g.subjects(RDF.type, SG.SupplyLead))) == 30
    assert counts["supplies"] == 1 and counts["requirement_references"] == 1
    assert (URIRef(REQ), RDF.type, SG.Requirement) in g  # the OSLC URI is the IRI
    assert (URIRef(REQ), SG.trackedBy, URIRef("https://ewm.example/wi/7")) in g
    assert counts["triples"] == len(g)


def test_export_is_deterministic(warehouse, exported):
    again, _ = rdf.build_graph(warehouse)
    assert set(again) == set(exported[0])


def test_link_records_carry_the_properties(exported):
    g, _ = exported
    rec = _any(g, SG.SanctionsMatch)
    assert str(g.value(rec, SG.matchMethod)) == "LEI_IDENTIFIER"
    assert g.value(rec, SG.confidence).toPython() == 1.0
    company, record = g.value(rec, SG.linkSource), g.value(rec, SG.linkTarget)
    assert (company, SG.sanctionedAs, record) in g


def test_iris_escape_keys():
    assert rdf.sanction_iri("NK-a/b c").endswith("sanction/NK-a%2Fb%20c")
    assert str(rdf.requirement_iri("https://doors.example/rm/resources/TX_1")) \
        == "https://doors.example/rm/resources/TX_1"
    assert "requirement/" in rdf.requirement_iri("not a uri")


# --- SHACL ------------------------------------------------------------------------------------

def test_the_fixture_conforms(data):
    assert rdf.validate(data) == []


def test_shape_rejects_a_malformed_lei(data):
    c = _any(data, SG.Company)
    data.set((c, SG.lei, Literal("NOT-AN-LEI")))
    assert any("ISO 17442" in m for m in _messages(data))


def test_shape_rejects_a_risk_score_out_of_range_or_unexplained(data):
    c = _any(data, SG.Company)
    data.set((c, SG.riskScore, Literal(1.5)))
    assert "Company.risk_score must lie in [0, 1]" in _messages(data)
    data.set((c, SG.riskScore, Literal(0.4)))
    data.remove((c, SG.riskDrivers, None))
    assert "Every non-zero risk score is explained by drivers" in _messages(data)


def test_shape_rejects_a_rules_link_typed_as_an_assertion(data):
    lead = _any(data, SG.SupplyLead)
    data.remove((lead, RDF.type, SG.SupplyLead))
    data.add((lead, RDF.type, SG.SupplyAssertion))
    msgs = _messages(data)
    assert "SUPPLIES links come from the LLM extractor only" in msgs
    # ...and it has no sg:supplies triple behind it.
    assert any("traversal triple" in m for m in msgs)


def test_shape_rejects_missing_evidence(data):
    lead = _any(data, SG.SupplyLead)
    data.remove((lead, SG.evidence, None))
    assert "Supplier links carry a non-empty evidence sentence" in _messages(data)


def test_shape_rejects_a_self_loop(data):
    lead = _any(data, SG.SupplyLead)
    data.set((lead, SG.linkTarget, data.value(lead, SG.linkSource)))
    assert "No self-loops: a link's two ends differ" in _messages(data)
    own = _any(data, GLEIF_L2.DirectConsolidation)
    data.set((own, GLEIF_L2.hasParent, data.value(own, GLEIF_L2.hasChild)))
    assert "No OWNED_BY self-loops" in _messages(data)


def test_shape_rejects_a_fuzzy_match_with_full_confidence(data):
    rec = _any(data, SG.SanctionsMatch)
    data.set((rec, SG.matchMethod, Literal("FUZZY_NAME")))
    assert any("name-based matches" in m for m in _messages(data))
    data.set((rec, SG.confidence, Literal(0.93)))
    assert not any("name-based matches" in m for m in _messages(data))


def test_shape_rejects_an_orphan_link_record(data):
    rec = _any(data, SG.SanctionsMatch)
    data.remove((data.value(rec, SG.linkSource), SG.sanctionedAs, None))
    assert any("traversal triple" in m for m in _messages(data))


def test_shape_rejects_news_for_a_company_off_the_watchlist(data):
    company = next(iter(data.subjects(SG.mentionedIn, None)))
    data.set((company, SG.watchlist, Literal(False)))
    assert "MENTIONED_IN / REFERENCED_IN only point from watchlist companies" in _messages(data)


def test_shape_rejects_an_unknown_event_type(data):
    event = _any(data, SG.NewsEvent)
    data.add((event, SG.eventType, Literal("ALIEN_INVASION")))
    assert "Every NewsEvent has at least one known event type" in _messages(data)


def test_broken_shapes_raise_instead_of_passing(data, monkeypatch):
    bad = rdf.shapes()
    bad.parse(data="""
        @prefix sh: <http://www.w3.org/ns/shacl#> .
        @prefix sg: <https://snehabasker.github.io/supplygraph/ontology#> .
        <urn:x> a sh:NodeShape ; sh:targetClass sg:Company ;
            sh:sparql [ sh:select "SELECT $this WHERE { VALUES ?x { 1 } }" ] .
    """, format="turtle")
    monkeypatch.setattr(rdf, "shapes", lambda: bad)
    with pytest.raises(RuntimeError, match="could not run"):
        rdf.validate(data)


# --- SPARQL -----------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def store(exported):
    s = pyoxigraph.Store()
    s.load(exported[0].serialize(format="nt").encode(), format=pyoxigraph.RdfFormat.N_TRIPLES)
    return s


def test_sparql_matches_the_warehouse_gold_on_oxigraph(warehouse, store):
    report = rdf.parity(warehouse, store)
    assert report["questions"] > 600
    assert report["mismatches"] == []


def test_sparql_matches_the_gold_on_rdflib_too(warehouse, exported):
    # The same .rq files on a second engine (a sample: rdflib's property paths are slow).
    from supplygraph import graph_bench

    g = graph_bench.WarehouseGraph(warehouse)
    leis = sorted({c for _, c in g.supply})[:4] + sorted(g.matches)
    assert rdf.parity(warehouse, exported[0], leis)["mismatches"] == []


def test_sparql_sees_supply_and_ownership_hops(store):
    # TSMC's committed graph-bench gold (eval/graph_bench/questions.jsonl).
    tsmc = "549300KB6NK5SBD14S87"
    assert rdf.run_query(store, "supplier_tiers", tsmc) == [
        "lei:2549001S5Q158BIJJO13", "lei:724500M9BY5293JDF951"]


def test_run_query_rejects_anything_but_an_lei(store):
    with pytest.raises(ValueError, match="not an LEI"):
        rdf.run_query(store, "supplier_tiers", "x> } DROP ALL { <y")
    with pytest.raises(ValueError, match="unknown query family"):
        rdf.run_query(store, "nope", "549300KB6NK5SBD14S87")


def test_adhoc_sparql_predeclares_prefixes_and_refuses_non_select(store):
    variables, rows = rdf.sparql(store, "SELECT (COUNT(*) AS ?n) WHERE { ?c a sg:Company }")
    assert variables == ["n"] and rows == [["278"]]
    with pytest.raises(ValueError, match="only SELECT"):
        rdf.sparql(store, "ASK { ?s ?p ?o }")
    with pytest.raises(ValueError, match="syntax error"):
        rdf.sparql(store, "SELECT ?x WHERE { sgid:company/X ?p ?x }")
    # Per-type prefixes make entity IRIs writable: company:<LEI>.
    _, rows = rdf.sparql(store, "SELECT ?l WHERE { company:549300KB6NK5SBD14S87 sg:lei ?l }")
    assert rows == [["549300KB6NK5SBD14S87"]]


def test_export_writes_files_and_reloads_the_store_from_scratch(warehouse, tmp_path):
    report = rdf.export(warehouse, tmp_path, validate_shapes=False, check_parity=False)
    assert (tmp_path / "supplygraph.nt").exists() and (tmp_path / "ontology.ttl").exists()
    first = report["store_quads"]
    assert first >= report["counts"]["triples"]
    # Re-export: same size, nothing stale left behind.
    again = rdf.export(warehouse, tmp_path, validate_shapes=False, check_parity=False)
    assert again["store_quads"] == first
    store = rdf.open_store(tmp_path / "oxigraph")
    _, rows = rdf.sparql(store, "SELECT (COUNT(*) AS ?n) WHERE { ?r a sg:SupplyLead }")
    assert rows == [["30"]]
