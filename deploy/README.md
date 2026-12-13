# Deploying SupplyGraph

One container image runs the explorer server, the Celery worker and the nightly pipeline. A
Helm chart deploys them to Kubernetes, with Redis and (optionally) Neo4j; Terraform creates a
local kind cluster and installs the release. The design is recorded in
[ADR 0011](../docs/adr/0011-kubernetes-single-image-cronjob-publish.md) (deployment),
[0022](../docs/adr/0022-kubernetes-worker-staged-publish-terraform.md) (worker, staged publish,
Terraform, failover),
[0010](../docs/adr/0010-api-write-protection-modes.md) (auth) and
[0012](../docs/adr/0012-observability-freshness-first.md) (observability).

## Container only (no Kubernetes)

```powershell
docker build -t supplygraph:0.9.0 .
docker volume create supplygraph-data
docker run --rm -v supplygraph-data:/data supplygraph:0.9.0 demo-data      # demo snapshot
docker run -d -p 127.0.0.1:8000:8000 -v supplygraph-data:/data --read-only --tmpfs /tmp `
  -e SUPPLYGRAPH_API_TOKEN=change-me supplygraph:0.9.0
# http://127.0.0.1:8000 ; real data instead of the demo:
docker run --rm -v supplygraph-data:/data --env-file .env supplygraph:0.9.0 run-all --skip-graph
```

Without `SUPPLYGRAPH_API_TOKEN`, a container (bound to 0.0.0.0) serves **read-only**: decisions
and Ask are refused. That is deliberate; see ADR 0010.

## Kubernetes with Terraform (local kind cluster)

```bash
docker build -t supplygraph:0.9.0 .
cd deploy/terraform
terraform init
terraform apply -var "image_id=$(docker image inspect -f '{{.Id}}' supplygraph:0.9.0)"
# ~3 min: kind cluster "supplygraph", image loaded, namespace enforcing Pod Security
# "restricted", generated API token + Neo4j password, Helm release (Neo4j bundled).
cd ../..
export KUBECONFIG=$PWD/deploy/terraform/kubeconfig
export API_TOKEN=$(terraform -chdir=deploy/terraform output -raw api_token)
bash deploy/e2e.sh            # end-to-end and failure checks (below); needs a fresh cluster
terraform -chdir=deploy/terraform destroy
```

The module writes its own `deploy/terraform/kubeconfig` and authenticates with the
credentials of the cluster it created, so it never acts on another cluster. Needs Docker,
the `kind` CLI >= 0.33 (for `kind load docker-image`; 0.31 cannot load into the default node
image), Terraform >= 1.6. After a chart or image change,
`terraform apply` upgrades the release (it passes a checksum of the chart and the image id).

On Windows (Git Bash), pass the kubeconfig as a Windows path:
`export KUBECONFIG=$(cygpath -m "$PWD/deploy/terraform/kubeconfig") PYTHON=python`.

### What `deploy/e2e.sh` checks

| Step | Passes when |
|---|---|
| `helm test` | the API is ready with data, metrics and UI; a pod that is not on the list cannot reach Redis |
| Pod security | the namespace enforces `restricted` and every pod was admitted |
| Redis down when an analyst decides | the decision is recorded and answered within 10 s, saying it applies at the next run |
| Decision → job | a decision without the token gets 401; an approved match dismissal returns a queued `resolve` job, which applies every approved dismissal; the API stays ready |
| Worker pod deleted mid-job | the job (held on the publish lock for longer than the pod's grace period) is requeued and finishes on the replacement pod; the API never stops being ready |
| Redis restarted with a job queued | the job runs once Redis and the worker are back |
| Neo4j | `load-graph` from the API pod puts Company nodes in the bundled Neo4j |

CI runs the same Terraform and script on every push (`.github/workflows/ci.yml`, job `deploy`).

## Kubernetes (Helm only)

```powershell
# local cluster, e.g. kind:
kind create cluster --name supplygraph
kind load docker-image supplygraph:0.9.0 --name supplygraph

helm install sg deploy/helm/supplygraph -n supplygraph --create-namespace `
  --set api.token.existingSecret=supplygraph-token     # a Secret with key api-token
helm test sg -n supplygraph
kubectl -n supplygraph port-forward svc/sg-supplygraph 8000:80
```

What gets deployed:

| Object | Purpose |
|---|---|
| Deployment `…-supplygraph` | `supplygraph serve`; probes `/healthz` (liveness) and `/readyz` (readiness). With `demo.enabled`, an init container writes the demo snapshot if nothing has been published yet. Queues `resolve` after an approved match decision. |
| Deployment `…-worker` | Celery worker for the `warehouse` queue: one replica, concurrency 1, same node as the API. Works on a copy of the warehouse and swaps it in (`SUPPLYGRAPH_STAGED_PUBLISH`). On SIGTERM a running job gets 20 s, then goes back on the queue. Liveness: a Celery ping over the broker. |
| StatefulSet `…-redis` | Broker and result backend, append-only file on a 1 Gi volume. `redis.enabled=false` + `redis.externalUrl` for a managed Redis. |
| StatefulSet `…-neo4j` | Optional (`neo4j.bundled.enabled`, password from `neo4j.bundled.auth`); the pipeline's `loadGraph` and the agent's graph tools use it. |
| NetworkPolicies | Default deny ingress; the API's port open; Redis only from the API and worker; Neo4j (Bolt) only from the API, worker and pipeline. |
| CronJob `…-pipeline` | Nightly `run-all --skip-graph` into `/data/work`. Publishes `/data/warehouse.duckdb` by atomic rename **only if the quality gate passed**. |
| PVC `…-data` | Warehouse, raw downloads, agent transcripts and the analyst audit log. Kept on `helm uninstall`. |
| Secret(s) | API token; optional pipeline secrets (`SEC_USER_AGENT`, `NEO4J_PASSWORD`, `ANTHROPIC_API_KEY`) via `secrets.existingSecret`. |
| Optional | Ingress, ServiceMonitor, PrometheusRule (alerts), `helm test` pod. |

Run the pipeline now instead of waiting for 03:00 UTC:

```powershell
kubectl -n supplygraph create job --from=cronjob/sg-supplygraph-pipeline pipeline-manual
kubectl -n supplygraph logs -f job/pipeline-manual
```

### Values you will want to set

| Value | Default | Notes |
|---|---|---|
| `image.repository` / `image.tag` | `supplygraph` / appVersion | push the image to your registry |
| `api.token.existingSecret` | `""` | without a token the server is read-only |
| `secrets.existingSecret` | `""` | `SEC_USER_AGENT` enables filings + supplier extraction (it contains an email: keep it in a Secret) |
| `pipeline.schedule` | `0 3 * * *` (UTC) | |
| `neo4j.bundled.enabled` | off | run Neo4j in the release (~1.5 Gi); or `neo4j.uri` for an existing one |
| `pipeline.loadGraph` | off | also load the graph into Neo4j after a publish |
| `worker.enabled` / `redis.enabled` | on / on | without a broker the worker is not deployed and decisions apply at the next run |
| `networkPolicy.enabled` | on | needs a CNI that enforces NetworkPolicy (kind's kindnet does) |
| `metrics.serviceMonitor.enabled` / `metrics.prometheusRule.enabled` | off | need the Prometheus Operator CRDs |
| `persistence.size` / `storageClass` | 5Gi / default | the OpenSanctions list alone is ~80 MB per run |

### Limits (by design, see ADR 0011)

- **One API replica, one worker, one node.** The volume is ReadWriteOnce, so updates use
  `Recreate`, and the worker and CronJob have pod affinity to the API pod's node. Scaling out
  needs RWX or object storage. No PodDisruptionBudget: with single replicas it would only
  block node drains (ADR 0022).
- **Egress is open.** The pipeline downloads public sources and the API calls the Claude API.
- **Reads are not authenticated.** Use ingress auth or keep the service internal if the data
  must not be public.

## Verified

On a kind cluster (Kubernetes v1.37, 2026-11-09):
- `helm lint`, and `helm install` with an API token;
- `helm test` passed: ready, 278 companies, metrics, UI;
- token auth through the Service: 401 without the token, accepted with it;
- one manual pipeline Job against the live sources (GLEIF, OpenSanctions, GDELT; no SEC user
  agent configured) ran `run-all`, passed the quality gate, and published. After that the
  server served the new warehouse without a restart.

M18, on a fresh kind cluster (Kubernetes v1.37) created by `deploy/terraform` (2026-12-13): `terraform apply` from
nothing, then every `deploy/e2e.sh` step passed: the worker pod deleted mid-job was requeued
and the job finished on the new pod 88 s later with the API ready throughout; a job queued
across a Redis restart ran; 278 Company nodes loaded into the bundled Neo4j. Details in
ADR 0022.
