# 0021. An RDF view of the graph: OWL ontology, SHACL shapes, SPARQL beside Cypher

**Status:** Accepted (M17).

## Context
The graph lives in Neo4j as a labelled property graph (ADR 0002), with `docs/ontology.md` as
the contract. Many enterprise knowledge graphs are built on the W3C stack instead: RDF data, OWL
ontologies, SHACL validation, SPARQL queries. That stack is needed to reuse published
vocabularies such as GLEIF's L1/L2 ontologies and OSLC RM, which DOORS Next already speaks
(ADR 0019). The question was whether SupplyGraph's model holds up in RDF, and at what cost.

## Decision
- **A second projection of the warehouse, not a migration.** `supplygraph export-rdf` builds
  RDF from the same tables and filters as `load-graph`. The warehouse stays the source of
  truth, and Neo4j stays the serving graph for the agent and UI.
- **The ontology is hand-written OWL 2** (`src/supplygraph/rdf/ontology.ttl`), aligned to
  published vocabularies rather than minting look-alikes:
  - `sg:Company ⊑ gleif-L1:LegalEntity`.
  - `sg:legalName ⊑ gleif-L1:hasLegalName`.
  - `sg:Requirement ⊑ oslc_rm:Requirement`. A requirement's IRI is its OSLC URI.
  - Ownership records *are* `gleif-L2:DirectConsolidation` / `UltimateConsolidation` with
    `gleif-L2:hasChild` / `hasParent`.
  The GLEIF terms were checked against GLEIF's published Turtle. GLEIF's instance-IRI pattern
  could not be verified, so companies get SupplyGraph IRIs and no `owl:sameAs` to GLEIF.
- **Each link is written twice:**
  - a plain triple (`?s sg:supplies ?c`), for SPARQL property paths;
  - a link record node (`sg:SupplyLead` with `sg:linkSource`, `sg:linkTarget`, evidence,
    accession…), for the properties.
  This is how GLEIF itself reifies consolidation. RDF-star would avoid the duplication, but
  RDF 1.2 is not final and tool support (rdflib, pySHACL) is uneven. A SHACL shape keeps the two
  copies in step.
- **Certainty stays in the type (ADR 0003):**
  - `sg:SupplyAssertion` and `sg:SupplyLead` are disjoint classes;
  - `sg:SanctionsMatch` and `sg:SanctionsCandidate` are disjoint classes;
  - the method rule (LLM → assertion, RULES → lead) is a shape.
- **SHACL restates `supplygraph check`** (`rdf/shapes.ttl`). Core constraints are used wherever
  they suffice: `sh:disjoint` for self-loops, `sh:or` for confidence-by-method and explained
  risk. One SHACL-AF SPARQL target covers the orphan-record rule. Per-node SPARQL constraints
  were tried first: pySHACL re-parses them for every focus node, and validation took 89 s on
  5.5k triples instead of 0.85 s.
- **SPARQL is tested against the same gold as Cypher.** The graph-bench path questions are
  `.rq` files:
  - supplier tiers;
  - disruption reach;
  - sanctions exposure.
  `export-rdf` checks them against the gold answers that `graph_bench` computes in Python from
  the warehouse, for every linked company.
- **Oxigraph is the triple store:** embedded, on disk, SPARQL 1.1, and a pip install rather
  than a JVM service. rdflib builds the graph and feeds pySHACL.

## Consequences
- On the live warehouse (2026-12-09): 290,543 triples. SHACL conforms. 831/831 SPARQL answers
  equal the gold. Export, validation and parity take ~100 s (rdflib build ~30 s, SHACL
  ~39 s); ad-hoc queries take ~3 s, including process start.
- What property graphs do better here: link properties are native, while RDF needs a record
  per link and roughly twice the triples for links. Bounded variable-length paths are easier in
  Cypher (`*1..3`); SPARQL has no `{1,3}`, so the queries spell out `p/p?/p?`.
- What RDF does better here: shared vocabularies (GLEIF, OSLC), a standard validation language
  in place of bespoke checks, and federation with other SPARQL endpoints.
- Not covered:
  - The LEI MOD 97-10 checksum is not expressible in SHACL; `check` keeps it.
  - No OWL reasoner runs: the shapes see asserted types only, and the exporter materialises
    `sg:ownedBy` for paths.
  - No Dagster asset yet.
- Changing `docs/ontology.md` now also means updating `ontology.ttl` and `shapes.ttl`. A test
  fails if the exporter writes a predicate the ontology does not declare, or if the ontology
  declares one nothing writes.
