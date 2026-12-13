# 0022. Kubernetes: the worker in the cluster, staged publish, Terraform, tested failover

**Status:** Accepted (M18). Supersedes the "Neo4j is not part of the chart" consequence of
[0011](0011-kubernetes-single-image-cronjob-publish.md) and does the next step left open in
[0015](0015-celery-background-jobs.md).

## Context
The chart from M8 ran the API and the nightly CronJob. The Celery worker from M11 only ran on a
laptop, so an analyst's match decision took effect at the next nightly run. Neo4j had to be
brought separately. CI only linted and rendered the chart: nothing was installed on a cluster
in CI, and nothing tested what happens when a pod dies.

Running the worker in the cluster has a catch. The API opens the warehouse read-only on every
request. A `resolve` job writing the same file in place holds DuckDB's write lock, and the API
fails until the job ends: on the real data, that is minutes.

## Decision
- **Staged publish for jobs that change a served warehouse** (`publish.py`). The job copies
  the warehouse next to itself, changes the copy, and under a publish lock swaps it in with
  `os.replace`, the same atomic rename the CronJob uses. If the warehouse was replaced while
  the job ran (the nightly run published), the swap is refused (`StalePublish`) and the worker
  retries the job on the new data. The lock is `flock(2)` on `<warehouse>.publish.lock`; the
  CronJob takes the same lock with `flock(1)`. The kernel releases it when the holder dies,
  so a killed pod never leaves the warehouse locked. On with `SUPPLYGRAPH_STAGED_PUBLISH=1`
  (the chart sets it on the worker); the CLI and Dagster keep writing in place.
- **The API queues `resolve` after an approved match decision** (`SUPPLYGRAPH_ENQUEUE_RESOLVE`,
  set when the worker runs). The decision is written to the audit log first. If Redis is
  down, the request still succeeds and says that the decision applies at the next run: the
  log is the source of truth, the job is an optimisation. The API queues through a separate
  fail-fast Celery client (`worker.submit_fast`: one retry, 2 s connect timeout), rebuilt
  after a failure; the worker keeps Celery's patient retries.
- **Chart: worker, Redis and (optional) Neo4j.**
  - Worker: a Deployment pinned to one replica, concurrency 1 and the `warehouse` queue,
    with pod affinity to the API's node (the volume is ReadWriteOnce). Liveness is a Celery
    ping over the broker, because the worker has no port.
  - Redis: a StatefulSet with an append-only file, so a queued job survives a restart. Or an
    external URL (`redis.enabled=false`, `redis.externalUrl`).
  - Neo4j: a StatefulSet behind `neo4j.bundled.enabled`; the password comes from a Secret.
- **Pod deletion requeues the running job.** Kubernetes stops pods with SIGTERM, which Celery
  treats as a warm shutdown: wait for the job, however long, until Kubernetes sends SIGKILL.
  With Redis, a job lost that way comes back only after the visibility timeout (40 minutes).
  The chart sets `REMAP_SIGTERM=SIGQUIT` and the app a 20 s soft shutdown: a running job gets
  20 s to finish, then goes back on the queue for the replacement pod. The grace period (60 s)
  is longer than the soft shutdown.
- **Security.** Every pod passes the Pod Security Standard "restricted": non-root,
  no privilege escalation, all capabilities dropped, seccomp RuntimeDefault, and a read-only
  root filesystem except Neo4j, whose entrypoint writes its config. NetworkPolicies deny
  ingress by default. Only the API and the worker may reach Redis; only the API, the worker
  and the pipeline may reach Neo4j, on Bolt.
- **Terraform** (`deploy/terraform`) creates a kind cluster, loads the image, creates the
  namespace with `restricted` enforced, generates the API token and the Neo4j password, and
  installs the release. Its providers authenticate with the credentials of the cluster it
  created, never `~/.kube/config`, so it cannot act on another cluster.
- **CI deploys.** The `deploy` job runs `terraform apply`, then `deploy/e2e.sh`, then
  `terraform destroy`.

## Verified (kind, 2026-12-13; the same script runs in CI)
| Check | Result |
|---|---|
| `terraform apply` from nothing | cluster, image, namespace, secrets, release: about 3 min; every pod admitted under `restricted` |
| `helm test` | ready, 278 companies, metrics, UI; a pod not on the list cannot reach Redis (timed out) |
| Analyst approves a match dismissal over HTTP | 401 without the token; with it, the API queued `resolve`, the worker applied it (`analyst_dismissed` = approved dismissals in the log), the API stayed ready |
| Worker pod deleted mid-job (job blocked on the publish lock for 90 s, longer than the 60 s grace) | requeued and finished on the new pod 88 s after the delete; the API stayed ready throughout |
| Same, before `REMAP_SIGTERM` (lock held 60 s) | the old pod kept running the job in a warm shutdown and was never requeued; found by this test |
| Analyst decides while Redis is scaled to 0 | decision recorded, answered in 6.3 s (the Service has no endpoints, so connects time out after 2 s); the next decision, after Redis came back, queued normally from the same API process and its job applied both dismissals |
| Same, before the fail-fast client | 20.3 s on Linux against a refused port (the Redis result backend retries 20 times), now 1.5 s; and Celery's client then asks to be restarted, so it is rebuilt after a failure |
| Redis deleted with a job queued and no worker | the job ran after Redis and the worker came back |
| `load-graph` from the API pod into the bundled Neo4j | 278 Company nodes |

## Alternatives considered
- **RWX storage or object storage for the warehouse, several API replicas.** Removes the
  one-node constraint, but needs a storage class that kind and most laptops don't have, or
  S3 plus a sync step. Still the path to scaling out (0011).
- **A PodDisruptionBudget.** With one replica of each component and a ReadWriteOnce volume,
  `minAvailable: 1` would block every node drain; `maxUnavailable: 1` protects nothing. Left
  out until there are replicas to protect.
- **Autoscaling workers (HPA or KEDA on queue length).** The `warehouse` queue must stay at
  one writer. The `vectors` queue could scale, but it needs pgvector, which the chart does not
  run yet.
- **A managed cluster (AKS, GKE).** The same chart and the same Terraform structure apply
  (swap the `kind_cluster` resource for the managed one). Not done: it needs a paid account.
- **Bitnami charts for Redis and Neo4j.** Their images moved behind a subscription in 2025.
  Two small StatefulSets are easier to keep within the `restricted` profile.

## Consequences
- One node, one API replica and one worker, as before. Failover means a restart, not a
  standby.
- A staged publish copies the warehouse (160 MB on the real data) for each job. That is
  cheap next to `resolve` itself.
- Egress is not restricted: the pipeline downloads public sources and the API calls the
  Claude API. An FQDN allow-list needs a CNI such as Cilium.
- `load-graph` now opens the warehouse read-only, so the API keeps serving during a graph load.
