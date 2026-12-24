# Architecture decision records

Short records of the decisions that shape SupplyGraph: the context, what was decided, what
was rejected and why, and what it costs. They follow Michael Nygard's format. A record is never
edited to reverse a decision; a new record supersedes it.

| # | Decision | Status |
|---|---|---|
| [0001](0001-record-architecture-decisions.md) | Record architecture decisions | Accepted |
| [0002](0002-duckdb-warehouse-neo4j-mirror.md) | DuckDB is the source of truth; Neo4j mirrors it | Partly superseded by 0016 |
| [0003](0003-ontology-link-types-encode-certainty.md) | The ontology is the contract; link types encode certainty | Accepted |
| [0004](0004-idempotent-pipeline-one-implementation.md) | Idempotent full-refresh steps, one implementation, blocking quality gates | Accepted |
| [0005](0005-entity-resolution-identifiers-first.md) | Entity resolution: identifiers first, dev-tuned thresholds, LLM only for the review band | Accepted |
| [0006](0006-supplier-extraction-measured-against-gold.md) | Supplier extraction is measured against a hand-labelled gold set | Accepted |
| [0007](0007-explainable-risk-propagation-no-gnn.md) | Explainable rule-based risk propagation; no GNN at this scale | Accepted |
| [0008](0008-agent-tools-grounded-citations.md) | The agent retrieves through typed tools and must cite what it retrieved | Accepted |
| [0009](0009-proposal-only-actions-append-only-log.md) | The agent only proposes actions; decisions go to an append-only log | Accepted |
| [0010](0010-api-write-protection-modes.md) | API write protection: open on localhost, token or read-only elsewhere | Accepted |
| [0011](0011-kubernetes-single-image-cronjob-publish.md) | Kubernetes: one image, CronJob builds and atomically publishes the warehouse | Accepted |
| [0012](0012-observability-freshness-first.md) | Observability: data freshness first, then traffic | Partly superseded by 0024 |
| [0013](0013-eval-tracking-prompt-versions-llm-judge.md) | Eval runs tracked in MLflow; prompts versioned and locked; LLM judge advisory | Accepted |
| [0014](0014-pgvector-candidate-generation-opt-in.md) | pgvector candidate generation: measured, kept opt-in | Accepted |
| [0015](0015-celery-background-jobs.md) | Celery + Redis for on-demand background jobs; Dagster stays the scheduler | Accepted |
| [0016](0016-agent-path-tools-on-neo4j-and-mcp.md) | Multi-hop agent tools query Neo4j with Cypher; the tools are also served over MCP | Accepted |
| [0017](0017-typescript-mcp-server-over-http-api.md) | A TypeScript MCP server wraps the read-only HTTP API | Accepted |
| [0018](0018-a2a-agent-on-the-api.md) | SupplyGraph is also an A2A agent, served by the API | Accepted |
| [0019](0019-doors-next-requirements-over-oslc.md) | Requirements from IBM DOORS Next over OSLC RM, linked by exact name match | Accepted |
| [0020](0020-gitlab-duo-uses-the-mcp-servers.md) | GitLab Duo reaches SupplyGraph through the existing MCP servers | Accepted |
| [0021](0021-rdf-view-of-the-graph.md) | An RDF view of the graph: OWL ontology, SHACL shapes, SPARQL beside Cypher | Accepted |
| [0022](0022-kubernetes-worker-staged-publish-terraform.md) | Kubernetes: the worker in the cluster, staged publish, Terraform, tested failover | Accepted |
| [0023](0023-aws-bedrock-provider-sagemaker-review-gate.md) | AWS: Claude on Bedrock as a provider switch, a learned review gate on SageMaker | Accepted |
| [0024](0024-llm-call-telemetry-at-the-gateway.md) | Claude call telemetry at the gateway: calls, latency, tokens and cost | Accepted |
