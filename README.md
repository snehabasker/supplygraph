# SupplyGraph

**Supplier risk intelligence on an ontology-backed knowledge graph.**

> *"Which of our suppliers are exposed to sanctions, hidden ownership, or disruption — and what should we do about it?"*

SupplyGraph ingests open corporate-ownership, sanctions, SEC filing and news data, maps it into
a typed ontology (objects, links, actions), loads it into Neo4j, scores explainable risk over
the graph, and answers analysts' questions with a Claude agent whose every change is a
human-approved, audited action.

## Architecture

```
GLEIF API ─────┐                                     ┌─► Neo4j knowledge graph ─► agent tools (Cypher paths) ─┬─► Claude agent ─► audited actions
OpenSanctions ─┤                                     │                         │                              └─► MCP server (any agent)
               │                                     │                         └─► Explorer UI (`serve`)
SEC EDGAR ─► supplier extraction ─┼─► raw JSONL/CSV ─► DuckDB ─► DQ checks ─┤
   (10-K/20-F)  (rules | Claude)  │     (bronze)       (silver)              └─► Graph ML risk scores (M5)
GDELT GKG ─────┘
```

| Layer | Tech | Why |
|---|---|---|
| Ingestion | `httpx`, retry + rate limiting | GLEIF allows 60 req/min, SEC 10 req/s; transient failures are retried, 404s are data |
| Extraction | regex baseline, Claude structured output | Supplier relationships from annual reports; every link quotes a verbatim sentence |
| Warehouse | DuckDB | Zero-ops columnar SQL; full-refresh builds are idempotent |
| Quality | SQL checks, error/warn severity | Pipeline refuses to load the graph on blocking failures |
| Graph | Neo4j 5 | Native traversal for ownership chains; uniqueness constraints |

See [docs/ontology.md](docs/ontology.md) for the object/link model.

## Quickstart (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
copy .env.example .env          # then set NEO4J_PASSWORD and SEC_USER_AGENT

docker compose up -d            # Neo4j at http://localhost:7474

supplygraph ingest-gleif        # ~2-3 min (rate-limited)
supplygraph ingest-sanctions    # ~80 MB download
supplygraph ingest-filings      # latest 10-K / 20-F of 12 filers (~60 MB, once)
supplygraph extract-suppliers   # supplier links + GLEIF lookup of each supplier (~2 min)
supplygraph ingest-news         # last 24 h of GDELT (~160 MB streamed, a few MB kept)
supplygraph build
supplygraph resolve
supplygraph score-risk
supplygraph check
supplygraph load-graph
# or: supplygraph run-all
```

On macOS/Linux use `source .venv/bin/activate` and `cp`.

### Orchestration (Dagster)

```powershell
$env:DAGSTER_HOME = "$PWD\data\dagster_home"   # persists run history
dagster dev                                     # UI at http://localhost:3000
```

```
gleif_raw ───────────────────────────┐
sanctions_raw ───────────────────────┤
sec_filings ─► supplier_extraction ──┼─► warehouse ─[quality_gate]─► entity_resolution ─[match_gate]─► risk_scores ─[risk_gate]─► neo4j_graph
news_raw ────────────────────────────┘
```

- **`quality_gate`** and **`match_gate`** are *blocking* asset checks: if any error-level check
  fails, nothing downstream is materialized, so bad data never reaches the graph.
- Set `use_llm: true` on the `sg` resource to let Claude adjudicate the review band.
- **Jobs:** `full_refresh` (weekly, Mon 05:00 UTC), `sanctions_refresh` (daily 06:00 UTC —
  sanctions change daily, ownership rarely, so only sanctions and its downstream assets rerun)
  and `news_refresh` (every 6 h).
- Set `extraction_method: llm` on the `sg` resource for Claude-extracted `SUPPLIES` links.
  Without `SEC_USER_AGENT`, the SEC assets report "skipped" instead of failing the run.
- Network assets retry twice with exponential backoff.
- Schedules start **stopped**; turn them on in the UI.

### Background jobs (Celery + Redis)

On-demand work goes through a Celery queue, so callers don't wait on it. The two jobs are
re-running entity resolution (for example after an analyst decision) and re-embedding
sanctions names into pgvector. Tasks are thin wrappers over `pipeline.py`. Jobs that write
the warehouse run one at a time, because DuckDB has a single writer. A lock held by another
process is retried with backoff instead of failing the job.
See [ADR 0015](docs/adr/0015-celery-background-jobs.md).

```powershell
pip install -e .[worker]
docker compose up -d --wait redis
supplygraph worker                              # serves the warehouse + vectors queues
supplygraph enqueue index-vectors --wait        # 25,336 orgs / 87,461 names -> pgvector
supplygraph enqueue resolve                     # prints a task id
supplygraph job <task-id>                       # PENDING / STARTED / RETRY / SUCCESS / FAILURE
```

### Try it in Neo4j Browser

```cypher
// Ownership network around the seeds
MATCH p = (:Company)-[:OWNED_BY*1..2]->(:Company) RETURN p LIMIT 200;

// Companies linked to a sanctions record, with their corporate parents
MATCH (c:Company)-[m:SANCTIONED_AS]->(s:SanctionedEntity)
OPTIONAL MATCH (c)-[:OWNED_BY]->(parent:Company)
RETURN c.legal_name, s.name, s.program_ids, m.match_method, parent.legal_name;

// Subsidiaries whose parent is sanctioned (exposure by ownership)
MATCH (child:Company)-[:OWNED_BY]->(parent:Company)-[:SANCTIONED_AS]->(s)
RETURN child.legal_name, child.legal_country, parent.legal_name, s.program_ids;
```

## Entity resolution

Most sanctions records carry no identifier linking them to a company register, so SupplyGraph
matches on names and countries across scripts and legal-form conventions:

```powershell
supplygraph resolve            # fuzzy matching; borderline cases -> review queue
supplygraph resolve --llm      # Claude adjudicates the review band (needs Anthropic credentials)
supplygraph evaluate-er        # precision/recall on the committed gold set
```

| Test split (125 sanctioned, 318 clean companies) | Precision | Recall | False alarms |
|---|---:|---:|---:|
| Production (auto-match) | **0.969** | **0.760** | **0.63 %** |

Labels come from identifiers (LEI or registration number), never from names; thresholds are
tuned on a separate dev split. Ablations, the review-queue analysis, what went wrong in the first
evaluation, and known limitations are in [docs/entity-resolution.md](docs/entity-resolution.md).

```cypher
// Analyst review queue: candidates the matcher would not auto-approve
MATCH (c:Company)-[p:POSSIBLE_SANCTIONS_MATCH]->(s:SanctionedEntity)
RETURN c.legal_name, s.name, p.score, p.country_relation ORDER BY p.score DESC;
```

## Supply chains from filings, disruptions from news

Annual reports name key suppliers in prose. SupplyGraph pulls the latest 10-K / 20-F from SEC
EDGAR, finds the passages that mention supply relationships, extracts suppliers, resolves each
one to its legal entity in GLEIF, and links them into the graph with the verbatim sentence as
evidence.

```powershell
supplygraph extract-suppliers --method rules   # baseline -> POSSIBLE_SUPPLIER (review queue)
supplygraph extract-suppliers --method llm     # Claude -> SUPPLIES (needs Anthropic credentials)
supplygraph evaluate-extraction [--llm]        # precision/recall on the hand-labelled gold set

# a trained extractor: NER + relation-to-filer in one DeBERTa token classifier
supplygraph ingest-training-filings            # 101 other companies' 10-Ks (never the gold filers)
supplygraph label-training-set                 # teacher labels: local qwen2.5:7b, the Claude prompt
supplygraph train-extractor --epochs 10 --lr 3e-5 --entity-weight 5   # needs the `ml` extra + a GPU
supplygraph evaluate-extraction --model-dir data/models/extractor --teacher qwen2.5:7b
```

| Gold set: 82 passages, 12 filers, 27 supplier relationships | Precision | Recall | F1 |
|---|---:|---:|---:|
| Rule baseline | 0.559 | 0.704 | 0.623 |
| Teacher (qwen2.5:7b, Claude's prompt) | 0.465 | 0.741 | 0.571 |
| **Trained extractor** (DeBERTa-v3-small on teacher labels of 101 other filers) | **0.667** | 0.593 | **0.627** |
| Claude extractor | not yet measured (needs credentials) | | |

The trained student has the best precision, beats its own teacher, and ties the rules on F1;
how it was trained, what it gets wrong and why it is not shipped to the graph are in
[docs/extraction.md](docs/extraction.md#trained-extractor-ner--relation-typing-in-one-model).

The baseline can't tell a supplier from a competitor, customer or joint-venture partner, so its
links are leads, not facts. That is exactly the gap the Claude extractor is for. Why, how it's
measured, the entity-linking traps (CATL's German subsidiary, Samsung's Greek one), and the
GDELT relevance analysis are in [docs/extraction.md](docs/extraction.md).

```cypher
// Concentration risk: suppliers that several monitored companies depend on
MATCH (s:Company)-[:SUPPLIES|POSSIBLE_SUPPLIER]->(c:Company)
WITH s, collect(c.legal_name) AS customers WHERE size(customers) > 1
RETURN s.legal_name, s.legal_country, size(customers) AS n, customers ORDER BY n DESC;

// The evidence behind a link, straight from the filing
MATCH (s:Company)-[l:POSSIBLE_SUPPLIER]->(c:Company {legal_name: 'NVIDIA CORPORATION'})
RETURN s.legal_name, l.evidence, l.form, l.accession;

// Disruption signals on companies we monitor
MATCH (c:Company {watchlist: true})-[:MENTIONED_IN]->(n:NewsEvent)
RETURN c.legal_name, n.event_types, n.title, n.url ORDER BY n.published_at DESC;
```

On the live data, TSMC is a supplier to 6 of the 12 filers and Samsung Electronics to 3.

## Explainable risk scores and scenarios

Risk signals (sanctions matches, review-queue candidates, disruption news) propagate over
ownership and supplier links. Sanctions follow legal control; disruptions follow physical
dependency. Every score stores the path that produced it.

```powershell
supplygraph score-risk          # after resolve; scores land on Company nodes
supplygraph scenario TSMC       # what if TSMC is disrupted? who is hit, and through which links
supplygraph evaluate-risk       # weight sensitivity + supplier link-prediction baselines
```

```
Disruption of 台灣積體電路製造股份有限公司 (549300KB6NK5SBD14S87), severity 1.0: 6 companies affected
  +0.250  ADVANCED MICRO DEVICES, INC.
         via 台灣積體電路製造股份有限公司 -> ADVANCED MICRO DEVICES, INC. [POSSIBLE_SUPPLIER]
  ...
```

```cypher
// Highest-risk companies and why
MATCH (c:Company) WHERE c.risk_score > 0
RETURN c.legal_name, c.risk_score, c.inherited_risk, c.risk_drivers ORDER BY c.risk_score DESC;
```

Rosneft Deutschland GmbH scores 0.81 purely through ownership by its sanctioned parent. The ranking
holds up when weights change: every weight scaled ×0.5 or ×1.5 still keeps at least 9 of the top 10.
For supplier recommendation, a popularity baseline beats collaborative filtering on today's 30
links, which is why there is no GNN yet. Details and the decision record are in [docs/risk.md](docs/risk.md).

## Ask the graph; act through audited proposals

A Claude agent answers questions using read-only graph tools. Every fact it states cites a graph
ref (`[lei:…]`, `[sanction:…]`, `[filing:…]`, `[news:…]`) that a tool actually returned, and the
grounding is checked in code. It can *propose* the ontology's four actions, but only a human can
approve one. Needs Claude credentials (`ANTHROPIC_API_KEY` or `ant auth login`).

```powershell
supplygraph ask "Why is Rosneft Deutschland GmbH's risk score so high?"
supplygraph ask "Dismiss the ASML Hong Kong sanctions candidate - it only matched the alias 'Hong Kong'"
supplygraph actions list --status proposed
supplygraph actions approve A-470e5c7cd3 --by <analyst>    # applied at the next build / resolve
supplygraph evaluate-agent        # 22-case eval suite on a frozen fixture (grounding, actions, injection)
```

On the live data, approving that dismissal removes the spurious possible-sanction risk from
the whole ASML group (companies at risk: 24 → 7). Design, safety properties and the eval
suite are in [docs/agent.md](docs/agent.md).

### Multi-hop Cypher tools and an MCP server

With `--graph`, the agent also gets three path tools that run fixed, parameterised Cypher on
Neo4j: `supplier_tree`, `sanctions_exposure` and `disruption_reach`. They use variable-length
and quantified path patterns that apply the risk engine's direction rules. Queries run in
READ transactions with a server-side timeout, and the model never writes Cypher. The same
tools are served to any MCP client (Claude Code, Claude Desktop, agent frameworks):

```powershell
supplygraph ask --graph "Which of NVIDIA's suppliers, two tiers deep, are only leads?"
supplygraph mcp --graph          # stdio MCP server; read-only, no action tools
claude mcp add supplygraph -- supplygraph mcp --graph
```

**TypeScript MCP server** ([mcp-ts/](mcp-ts/)). A second MCP server, in Node + TypeScript, for
clients that reach SupplyGraph over the network rather than as a local Python process. It wraps
the read-only HTTP API (`supplygraph serve`) as 10 MCP tools, so it holds no query logic of its
own. It can only send GET requests, so the write endpoints are out of reach. Tests run a real
MCP client against it, plus a contract test against the live API in CI
([ADR 0017](docs/adr/0017-typescript-mcp-server-over-http-api.md)):

```powershell
cd mcp-ts; npm ci; npm test          # builds, then 43 tests (live ones need SUPPLYGRAPH_API_URL)
claude mcp add supplygraph-ts -e SUPPLYGRAPH_API_URL=http://localhost:8000 -- node mcp-ts/dist/index.js
```

**Benchmark** (63 multi-hop questions on the live graph, gold computed independently from the
warehouse; retrieval stage, no LLM; [docs/graph-bench.md](docs/graph-bench.md)):

| Method | Recall | Precision | False alarms on 16 hard negatives | Context tokens |
|---|---|---|---|---|
| Vector RAG (TF-IDF, k=10) | 0.71 | 0.17 | 16/16 | 418 |
| GraphRAG neighbourhood, r=2 / r=3 | 0.76 / 1.00 | 0.32 / 0.38 | 0 / 3 | 408 / 982 |
| Agent Cypher tools (oracle tool choice) | 1.00 | 1.00 | 0 | 186 |

Vector retrieval finds only 30% of tier-2 suppliers. A fixed-radius neighbourhood either
misses exposure 2 hops away or flags companies that sanctions risk doesn't reach. The tools'
perfect score is partly by construction (same rules as the gold, oracle routing). The
end-to-end LLM score is pending API credit.

### Agent-to-agent (A2A), GitLab Duo, IBM DOORS Next

**A2A agent.** `supplygraph serve` is also an A2A agent (spec 1.0, with 0.3 compatibility, via
the official `a2a-sdk`). Other agents read the Agent Card at `/.well-known/agent-card.json` and
send tasks to `/a2a`. There are three skills: `company_risk_brief` and `disruption_scenario`
(deterministic, no LLM) and `ask` (the Claude agent, which needs the same write permission as
`/api/ask`). Results keep their refs, an ambiguous company name returns `input-required`
with candidate LEIs, and no skill can propose or apply actions
([ADR 0018](docs/adr/0018-a2a-agent-on-the-api.md)):

```bash
curl -s localhost:8000/a2a -H 'A2A-Version: 1.0' -H 'Content-Type: application/json' -d '{
  "jsonrpc": "2.0", "id": 1, "method": "SendMessage", "params": {"message": {
  "messageId": "m1", "role": "ROLE_USER", "parts": [{"text": "Taiwan Semiconductor Manufacturing"}]}}}'
```

**GitLab Duo.** [.gitlab/duo/mcp.json](.gitlab/duo/mcp.json) connects Duo Agentic Chat and flows
(VS Code, JetBrains, Duo CLI) to both MCP servers, with the read-only tools pre-approved by name.
[.gitlab/duo/chat-rules.md](.gitlab/duo/chat-rules.md) gives Duo the project's rules, and
[.gitlab-ci.yml](.gitlab-ci.yml) runs the same gates as GitHub CI on a GitLab mirror
([ADR 0020](docs/adr/0020-gitlab-duo-uses-the-mcp-servers.md)).

**IBM DOORS Next (Engineering Lifecycle Management).** `supplygraph ingest-doors` reads
requirements over OSLC RM (rootservices, catalog, project, query capability, paged RDF/XML;
Jazz form or Basic auth; optional configuration context). `build` links each requirement to the
watchlist companies it names (`Company -REFERENCED_IN-> Requirement`). `tracked_by` keeps the
ELM work items that track each requirement, so a sanctioned or disrupted supplier can be traced
to the requirements and work items that depend on it. This has been tested against a fake Jazz
server only, not a live DOORS Next ([docs/doors-next.md](docs/doors-next.md),
[ADR 0019](docs/adr/0019-doors-next-requirements-over-oslc.md)).

### Knowledge-graph embeddings (GLEIF relationships)

The supplier graph is too small to learn from, so the KG-embedding work uses GLEIF's own
relationship graph: 492k active ownership and fund relationships between 358,807 legal
entities. `supplygraph ingest-gleif-rr; supplygraph evaluate-kge` trains ComplEx (1-N scoring,
reciprocal relations, N3) and ranks every entity for "who owns / manages this entity?":

| Test, 18,528 queries, filtered | MRR | Hits@10 | Mean rank |
|---|---:|---:|---:|
| popularity | 0.019 | 0.042 | 34,866 |
| copy rule (direct parent = ultimate parent) | 0.486 | 0.503 | 6,515 |
| 2-hop rule miner | **0.838** | 0.908 | 5,511 |
| ComplEx | 0.789 | 0.873 | 1,490 |
| ComplEx + rules | 0.836 | **0.917** | **1,266** |

ComplEx alone does not beat three explicit rules on MRR, but it is far better where the rules
have nothing to say (mean rank 1,490 vs 5,511), and the hybrid gets both. Details and the
per-relationship table: [docs/kge.md](docs/kge.md).

### RDF: OWL ontology, SHACL shapes, SPARQL

`supplygraph export-rdf` publishes the same warehouse as RDF beside Neo4j:
- the ontology in OWL 2, aligned to GLEIF's L1/L2 vocabularies and OSLC RM;
- 290k triples, loaded into an embedded Oxigraph store;
- SHACL shapes that restate the `check` invariants;
- the multi-hop benchmark questions as SPARQL property paths.

On the live warehouse the data conforms to every shape, and **SPARQL agrees with the
warehouse gold answers on 831/831 questions**. Those are the same gold answers the Cypher
tools are measured against. `supplygraph sparql '<query>'` runs ad-hoc SELECTs. The doc covers
the trade-offs between property-graph and RDF modelling (link properties become link records,
as GLEIF does for consolidation): [docs/rdf.md](docs/rdf.md),
[ADR 0021](docs/adr/0021-rdf-view-of-the-graph.md).

## Explorer UI

A React + Cytoscape front end over a small read-only API (FastAPI, reusing the agent's graph
tools, so the UI and the agent see the same data through the same queries).

```powershell
cd web; npm install; npm run build; cd ..
supplygraph serve                 # http://127.0.0.1:8000  (API docs at /docs)
```

- **Dashboard:** key figures, a risk-distribution histogram, the highest-risk companies with
  their main driver, and the sanctions review queue.
- **Explorer:** search by name, short name or LEI, then see the ownership and supplier
  neighbourhood (1–3 hops). Node color is the risk score; sanctioned companies and review
  candidates get a status ring; unverified `POSSIBLE_SUPPLIER` links are dashed. The side panel
  shows risk drivers with their paths, sanctions matches, links with evidence sentences and
  filing refs, and news. The **Disruption scenario** view draws who is hit, and how.
- **Actions:** the agent's proposals with their evidence and the question that led to them.
  Approve, or reject with a note; this writes to the same audit log as the CLI.
- **Ask:** the Q&A agent with clickable citations. Needs Claude API credit; everything else
  works without it.

The server binds to localhost and has no authentication: it is a single-analyst tool. For
frontend development, `npm run dev` in `web/` proxies `/api` to a running `supplygraph serve`.

## Deploy and operate

```powershell
docker build -t supplygraph:0.9.0 .
helm install sg deploy/helm/supplygraph -n supplygraph --create-namespace --set api.token.existingSecret=<secret>
helm test sg -n supplygraph
```

- **One image for both workloads.** It runs the server (a Deployment with liveness and
  readiness probes) and the nightly pipeline (a CronJob).
- **Atomic publishing.** The pipeline builds the warehouse in a work directory and publishes it
  by atomic rename, and only if the quality gate passed, so the explorer never serves a broken
  or half-built warehouse.
- **Usable on install.** A fresh install serves the committed demo snapshot until the first run.
- **Monitoring.** `/metrics` exposes data-freshness, volume and traffic metrics, and the
  optional PrometheusRule alerts when risk scores go stale. Logs are JSON.
- **Write protection.** Writes need an API token; without one, a deployed server is read-only.

- **Background jobs in the cluster.** Approving a match decision queues `resolve` on a Celery
  worker; it changes a copy of the warehouse and swaps it in, so the explorer keeps serving.
  Redis (append-only) and, optionally, Neo4j run in the release.
- **Locked down.** Every pod passes Pod Security "restricted"; NetworkPolicies deny
  ingress except the paths the app uses.
- **Terraform + CI.** `deploy/terraform` creates a kind cluster and the release; CI applies it
  and runs `deploy/e2e.sh`, which kills the worker mid-job and restarts Redis.

Verified on a kind cluster: install, `helm test`, token auth, one real pipeline run, and the
M18 end-to-end and failure checks ([ADR 0022](docs/adr/0022-kubernetes-worker-staged-publish-terraform.md)). See
[deploy/README.md](deploy/README.md) for the guide, [docs/adr/](docs/adr/) for the
architecture decision records, and [docs/demo.md](docs/demo.md) for a five-minute walkthrough.

### AWS: Claude on Bedrock, a learned review gate on SageMaker

```powershell
$env:SUPPLYGRAPH_LLM_PROVIDER = "bedrock"; $env:AWS_REGION = "eu-west-3"
supplygraph ask "..."                         # every Claude caller now goes through Bedrock
supplygraph train-review-model                # ER review gate, trained on dev
supplygraph sagemaker-package; terraform -chdir=deploy/aws apply -var aws_profile=...
supplygraph resolve --review-gate sagemaker   # serverless endpoint scores the review band
```

- **One provider switch.** All four Claude callers get their client from `llm.py`. On
  Bedrock, refusal fallback runs client-side (SDK middleware), since Bedrock has no
  server-side `fallbacks`.
- **A model worth serving.** The learned gate halves the test review queue (44 → 22) and keeps
  all 14 true matches. Auto-match stays rule-based, because the model did not beat it there.
- **Same code in both places.** The SageMaker archive holds the stdlib-only scoring module,
  copied verbatim, so the endpoint scores exactly like `resolve --review-gate local`.
- **Serverless, least privilege, fails safe.** No idle cost; the app may invoke only this
  endpoint; if scoring fails, the whole rule band is queued. See [docs/aws.md](docs/aws.md) and
  [ADR 0023](docs/adr/0023-aws-bedrock-provider-sagemaker-review-gate.md).

## Development

```powershell
pytest --cov=supplygraph     # unit + Dagster tests, no network needed
ruff check .                 # lint

cd web; npm test; npm run build  # UI unit tests, typecheck, production build

# Neo4j integration tests (needs `docker compose up -d`; only touches TESTSG*/TEST-* nodes)
$env:SUPPLYGRAPH_INTEGRATION = "1"; pytest
```

### Experiment tracking and prompt versions

```powershell
supplygraph evaluate-er --track          # any evaluate-* command; also --vectors (pgvector)
mlflow ui --backend-store-uri sqlite:///data/mlflow.db
supplygraph prompts                      # prompt versions vs prompts.lock.json
```

`--track` logs each evaluation to MLflow: the commit, model, prompt versions and thresholds as
params, every report number as a metric, threshold sweeps as series, and the full report as an
artifact. Every LLM prompt (agent, judge, ER adjudication, extraction) has a version and a
fingerprint of its text, tool specs and output schema. A test fails if one changes without a
version bump. See [ADR 0013](docs/adr/0013-eval-tracking-prompt-versions-llm-judge.md).

CI (GitHub Actions) runs lint, Dagster definition validation, and all tests against a real
Neo4j service container on every push and PR.

## Roadmap

- [x] **M1 — Ingestion & graph:** GLEIF + OpenSanctions → DuckDB → quality checks → Neo4j
- [x] **M2 — Orchestration:** Dagster assets, blocking quality gate, schedules, CI with Neo4j
- [x] **M3 — Entity resolution:** registration-number links, fuzzy name/country matching, Claude adjudication, review queue, dev/test evaluation
- [x] **M4 — Filings & news:** supplier extraction from SEC 10-K/20-F (rules + Claude), GLEIF entity linking, GDELT disruption events, extraction eval
- [x] **M5 — Graph risk:** explainable risk propagation, disruption scenarios, weight sensitivity, supplier link-prediction benchmark (GNN deferred, see docs/risk.md)
- [x] **M6 — Agent:** GraphRAG Q&A over graph tools with grounded citations, proposal-only audited actions applied by the pipeline, 22-case eval suite (live eval 2026-12-05: 22/22 rule checks, grounding 1.00, 0 unrequested actions; the advisory LLM judge found 1 factual slip the rules missed, see docs/agent.md)
- [x] **M7 — UI:** React + Cytoscape graph explorer, risk dashboard, scenario view, analyst decisions on agent proposals (`supplygraph serve`)
- [x] **M8 — Deploy:** container image, Helm chart (API + pipeline CronJob with atomic publish), API token auth, health/readiness probes, Prometheus metrics and alerts, JSON logs, 12 ADRs, demo walkthrough

- [x] **M10 — Eval ops:** MLflow tracking for every evaluation, versioned and locked prompts, LLM-as-judge for agent answers (advisory, agreement with rules reported), pgvector candidate generation for ER (measured: no gain, root-caused; opt-in)
- [x] **M11 — Background jobs:** a Celery + Redis worker for entity resolution and pgvector embedding, with a single writer for the warehouse, late acks and retries on lock conflicts (verified on real data)
- [x] **M12 — Graph tools for agents:** multi-hop Cypher path tools (read-only, bounded), the tool set served as an MCP server, and a 63-question multi-hop benchmark comparing vector RAG, GraphRAG and Cypher tools (retrieval stage; end-to-end LLM run pending API credit)
- [x] **M13 — TypeScript MCP server:** Node + TypeScript MCP server over the read-only HTTP API (10 tools, GET-only client, input limits mirror the API), tested over in-memory and real stdio transports plus a live contract test against the Python API in CI
- [x] **M14 — A2A agent:** SupplyGraph served as an Agent2Agent agent (spec 1.0 + 0.3 compat) from the API: Agent Card, deterministic risk-brief and scenario skills, the LLM `ask` skill under the API's write policy, input-required on ambiguous names
- [x] **M15 — IBM DOORS Next:** requirements ingested over OSLC RM (discovery chain, paging, Jazz form/Basic auth, configuration context), linked to the companies they name, loaded into Neo4j with ELM work-item traces (tested against a fake Jazz server; live run pending server access)
- [x] **M16 — GitLab Duo:** Duo MCP config for both MCP servers with name-approved read-only tools, project rules for Duo, and a GitLab CI pipeline mirroring GitHub CI (all checked by tests)
- [x] **M17 — RDF view:** OWL 2 ontology aligned to GLEIF L1/L2 and OSLC RM, warehouse exported as RDF into Oxigraph, SHACL shapes for the ontology invariants (each tested with a deliberate violation), the graph-bench path questions in SPARQL matching the warehouse gold 831/831
- [x] **M19 — AWS:** Claude on Amazon Bedrock behind one provider switch (client-side refusal fallback, per-session pinning); a learned ER review gate, dev-trained, that halves the test review queue (44 → 22) and keeps all 14 true matches, served from a SageMaker serverless endpoint deployed by Terraform (tested offline; live account run pending)
- [x] **M20 — Trained models:** a DeBERTa token classifier for supplier NER + relation typing, trained on teacher labels (local qwen2.5:7b, Claude's prompt) of 101 filers disjoint from the gold set — best precision on the gold set (0.667), F1 tied with rules; ComplEx embeddings on GLEIF's 492k-relationship graph against popularity, copy-rule and 2-hop rule baselines (rules + embeddings: MRR 0.836, Hits@10 0.917)
- [x] **M18 — Kubernetes, for real:** the Celery worker, Redis and Neo4j in the Helm chart; approving a match decision queues `resolve`, which works on a copy of the warehouse and swaps it in atomically (the API keeps serving); Pod Security "restricted", default-deny NetworkPolicies; Terraform creates a kind cluster and the release; CI deploys and tests failover (worker pod killed mid-job → requeued, Redis restart → job survives)

## Data & licensing

- **GLEIF** LEI data — CC0.
- **OpenSanctions** — CC BY-NC 4.0: free for non-commercial use; commercial use requires a license.
- **SEC EDGAR** — public filings; follow SEC fair-access rules (≤ 10 req/s, User-Agent with a
  contact email via `SEC_USER_AGENT`).
- **GDELT** — free for unrestricted use with citation of the GDELT Project.

Code: MIT.
