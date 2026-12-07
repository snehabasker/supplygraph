# 0019. Requirements from IBM DOORS Next over OSLC RM, linked by exact name match

**Status:** Accepted (M15). Not yet run against a live DOORS Next server (see Consequences).

## Context
Supplier risk matters to engineering when it reaches a requirement: "the cell-supervision MCU
shall be sourced from Intel" ties a design to a company. Requirements in IBM Engineering
Lifecycle Management live in DOORS Next, and their links to the rest of the lifecycle
(work items in Engineering Workflow Management, tests in Engineering Test Management) are OSLC
links. With requirements in the graph, a sanctions match or disruption on a company can be
traced to the requirements, and work items, that depend on it.

## Decision
- **Read over OSLC RM**, the standard DOORS Next publishes: rootservices -> RM catalog ->
  service provider (project area, by title) -> RM query capability -> paged RDF/XML query.
  OSLC is also how the other ELM tools are reached, so the same client shape extends to
  them. ReqIF and CSV exports were rejected: they are manual UI steps, not a pipeline.
- **No RDF library.** The client parses the RDF/XML shapes these documents use (typed node
  elements, `rdf:Description`, nested blank nodes, `rdf:resource`, `parseType="Literal"`).
  Documents with a DTD or entity declarations are refused.
- **Auth: Jazz form login or Basic, never over plain http** (localhost excepted). IBM documents
  OAuth 1.0a for OSLC consumers; that needs a consumer key registered on the server and is
  left for when a server requires it. A Jazz login page (HTTP 200 plus
  `X-com-ibm-team-repository-web-auth-msg`) is an auth error, never data.
- **Configurations.** `DOORS_CONFIGURATION` is sent as the OSLC Configuration Management
  `Configuration-Context` header, so a stream, baseline or global configuration can be read.
- **Ontology.** `Requirement` (key: OSLC URI) and `Company -REFERENCED_IN-> Requirement`
  (ontology v0.5). `tracked_by` keeps the `oslc_rm:trackedBy` URIs: the way back into ELM.
- **Linking reuses the news matcher**: exact match of normalized watchlist names (legal forms
  stripped) as whole tokens, longest match first, ambiguous names resolved to the group
  parent or skipped. `REFERENCED_IN` is a trace, not a supply assertion.
- **Snapshot semantics.** `ingest-doors` replaces `raw/doors/requirements.jsonl` atomically; a
  failed run leaves the previous snapshot. The graph prunes requirements per project, so
  loading one project never deletes another's.

## Consequences
- **Unverified against a real server.** DOORS Next is licensed software with no public
  instance; the client is tested against a fake Jazz server built from the OSLC RM / Core
  specs and IBM's documentation. Before relying on it, run `ingest-doors` against your
  server and check: which auth it accepts, the project titles, the query base it picks, and
  whether descriptions and custom attributes arrive as expected.
- Precision of `REFERENCED_IN` is unmeasured (no labelled requirements). Exact matching keeps
  false links rare but misses names written differently from GLEIF and filings.
- Requirements are not yet exposed to the agent, UI or A2A skills: that is an agent tool
  change (prompt version, `evaluate-agent`), done separately.
- Not a Dagster asset or Celery task yet; `ingest-doors` then `build` is the path.
