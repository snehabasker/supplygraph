# RDF view: OWL, SHACL, SPARQL

`supplygraph export-rdf` publishes the warehouse as RDF beside the Neo4j graph. It writes:

| Output (`data/rdf/`) | What |
|---|---|
| `ontology.ttl` | [docs/ontology.md](ontology.md) in OWL 2, aligned to GLEIF L1/L2 and OSLC RM |
| `supplygraph.nt` | The data, as N-Triples |
| `oxigraph/` | An embedded Oxigraph triple store holding both, for SPARQL 1.1 |
| `export_report.json` | Counts, SHACL violations, SPARQL-vs-gold mismatches |

The command exits 1 on any SHACL violation or SPARQL/gold mismatch. Install with
`pip install -e ".[rdf]"` (rdflib, pySHACL, pyoxigraph). Design and trade-offs:
[ADR 0021](adr/0021-rdf-view-of-the-graph.md).

## Model

```turtle
company:549300KB6NK5SBD14S87 a sg:Company ;                     # TSMC
    sg:lei "549300KB6NK5SBD14S87" ; sg:legalName "台灣積體電路製造股份有限公司" ;
    sg:watchlist true ; sg:riskScore 0.0e0 .

# Each link is written twice: a plain triple for paths...
company:2549001S5Q158BIJJO13 sg:possiblySupplies company:549300KB6NK5SBD14S87 .
# ...and a link record with its properties.
<https://snehabasker.github.io/supplygraph/id/link/supply-lead/2549001S5Q158BIJJO13/549300KB6NK5SBD14S87>
    a sg:SupplyLead ;
    sg:linkSource company:2549001S5Q158BIJJO13 ;
    sg:linkTarget company:549300KB6NK5SBD14S87 ;
    sg:extractionMethod "RULES" ; sg:evidence "..." ; sg:accession "..." .

# Ownership records use GLEIF's own L2 terms.
<.../id/link/consolidation-direct/<child>/<parent>> a gleif-L2:DirectConsolidation ;
    gleif-L2:hasChild company:<child> ; gleif-L2:hasParent company:<parent> .
```

| Property graph | RDF triple | Link record class |
|---|---|---|
| `OWNED_BY {DIRECT}` | `sg:directlyOwnedBy` (and `sg:ownedBy`) | `gleif-L2:DirectConsolidation` |
| `OWNED_BY {ULTIMATE}` | `sg:ultimatelyOwnedBy` (and `sg:ownedBy`) | `gleif-L2:UltimateConsolidation` |
| `SUPPLIES` | `sg:supplies` | `sg:SupplyAssertion` |
| `POSSIBLE_SUPPLIER` | `sg:possiblySupplies` | `sg:SupplyLead` (disjoint with `SupplyAssertion`) |
| `SANCTIONED_AS` | `sg:sanctionedAs` | `sg:SanctionsMatch` |
| `POSSIBLE_SANCTIONS_MATCH` | `sg:possibleSanctionsMatch` | `sg:SanctionsCandidate` (disjoint with `SanctionsMatch`) |
| `MENTIONED_IN` | `sg:mentionedIn` | `sg:NewsMention` |
| `REFERENCED_IN` | `sg:referencedIn` | `sg:RequirementReference` |

## SHACL shapes (`src/supplygraph/rdf/shapes.ttl`)

The shapes restate the invariants of `supplygraph check`:
- LEI format, plus exactly one legal name per company;
- risk score in [0, 1], and every non-zero score explained by drivers;
- no self-loops;
- the link type follows the extraction method;
- supplier links carry evidence and an accession;
- confidence by match method;
- known event types only;
- news and requirement links only from watchlist companies;
- every link record has its plain triple.

The LEI check digits (MOD 97-10) cannot be expressed in SHACL; `check` keeps them.

Each shape has a test that breaks the data on purpose and expects the violation
(`tests/test_rdf.py`).

## SPARQL (`src/supplygraph/rdf/queries/`)

The graph-bench path questions in SPARQL 1.1 property paths:

| Query | Path |
|---|---|
| `supplier_tiers.rq` | `?supplier (sg:supplies\|sg:possiblySupplies)/(…)? ?company` |
| `disruption_reach.rq` | `?company (supply\|sg:ownedBy)/(…)?/(…)? ?reached` |
| `sanctions_exposure.rq` | `?company (^supply\|sg:ownedBy\|^sg:ownedBy)?/(…)? ?x . ?x sg:sanctionedAs\|sg:possibleSanctionsMatch ?r` |

`export-rdf` runs all three for every linked company and compares them with the gold answers
that [graph_bench](graph-bench.md) computes in Python from the warehouse tables. Gold therefore
does not depend on any query language, and Cypher and SPARQL are held to the same answers. The
tests also run the same `.rq` files on rdflib, a second engine.

Ad-hoc queries. The prefixes `sg:`, `company:`, `sanction:`, `news:` and `gleif-L2:` are
predeclared; entity IRIs are per-type prefixes because SPARQL prefixed names cannot contain
`/`:

```powershell
supplygraph sparql 'SELECT ?company ?record ?score WHERE {
  ?c sg:legalName ?company ; (sg:ownedBy|^sg:ownedBy)? ?x .
  ?cand a sg:SanctionsCandidate ; sg:linkSource ?x ; sg:linkTarget ?s ; sg:score ?score .
  ?s sg:name ?record } ORDER BY DESC(?score)'
supplygraph sparql 'SELECT ?p WHERE { company:549300KB6NK5SBD14S87 sg:ownedBy ?p }'
supplygraph sparql my-query.rq
```

## Results (live warehouse, 2026-12-09)

| | |
|---|---|
| Companies / ownership links / sanctioned organisations | 278 / 239 / 25,336 |
| Supply leads / sanctions matches / review candidates / news mentions | 30 / 1 / 2 / 14 |
| Triples | 290,543 |
| SHACL | conforms |
| SPARQL vs gold | 831 / 831 questions agree (3 families × 277 linked companies) |
| `export-rdf` wall time | ~100 s: building the rdflib graph ~30 s, N-Triples ~8 s, SHACL ~39 s, Oxigraph load + parity the rest |

On the agent-eval fixture (5.5k triples), SHACL validation takes 0.85 s. All 831 parity questions
take 0.7 s on Oxigraph and 38 s on rdflib.
