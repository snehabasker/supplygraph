#!/usr/bin/env bash
# End-to-end and failure checks against a release deployed by deploy/terraform (a fresh
# kind cluster). Needs bash, kubectl, helm, curl and python3 on PATH.
#
#   cd deploy/terraform && terraform apply && cd ../..
#   KUBECONFIG=deploy/terraform/kubeconfig API_TOKEN=$(terraform -chdir=deploy/terraform output -raw api_token) deploy/e2e.sh
#
# Every kubectl/helm call names the context explicitly (CLAUDE.md: never another cluster).
set -euo pipefail
export MSYS_NO_PATHCONV=1  # Git Bash on Windows: keep /data/... paths as they are
PY=${PYTHON:-python3}

CTX=${CTX:-kind-supplygraph}
NS=${NS:-supplygraph}
REL=${REL:-sg}
PORT=${PORT:-18080}
: "${API_TOKEN:?set API_TOKEN (terraform output -raw api_token)}"

FULL="$REL-supplygraph"
API="deploy/$FULL"
WORKER_SELECTOR="app.kubernetes.io/instance=$REL,app.kubernetes.io/component=worker"
LOCK=/data/warehouse.duckdb.publish.lock

k() { kubectl --context "$CTX" -n "$NS" "$@"; }
step() { printf '\n== %s\n' "$*"; }
fail() { echo "FAIL: $*" >&2; exit 1; }
json() { "$PY" -c "import json,sys; d=json.load(sys.stdin); print($1)"; }
# Job state as the API pod sees it (it has the broker URL, and NetworkPolicy lets it reach Redis).
job_state() { k exec -c api "$API" -- supplygraph job "$1" 2>/dev/null | json 'd["state"]'; }
job_json() { k exec -c api "$API" -- supplygraph job "$1"; }
wait_state() {  # wait_state <id> <state> <seconds>
  local id=$1 want=$2 deadline=$((SECONDS + $3)) s
  while (( SECONDS < deadline )); do
    s=$(job_state "$id" || true)
    [[ $s == "$want" ]] && return 0
    [[ $s == FAILURE ]] && { job_json "$id"; fail "job $id failed"; }
    sleep 2
  done
  fail "job $id not $want after $3 s (last state: ${s:-?})"
}
ready() { curl -fsS "http://127.0.0.1:$PORT/readyz" >/dev/null; }
worker_pod() {  # a running worker pod that is not being deleted
  k get pods -l "$WORKER_SELECTOR" -o json | json '" ".join(p["metadata"]["name"] for p in d["items"]
    if p["status"].get("phase") == "Running" and "deletionTimestamp" not in p["metadata"])'
}

step "helm test (readiness, data, metrics, UI; NetworkPolicy blocks an unlisted pod)"
helm --kube-context "$CTX" -n "$NS" test "$REL" --logs | grep -E '^(ok|FAIL)'

step "pod security: namespace enforces the restricted profile"
level=$(kubectl --context "$CTX" get ns "$NS" -o jsonpath='{.metadata.labels.pod-security\.kubernetes\.io/enforce}')
[[ $level == restricted ]] || fail "namespace enforce level is '$level'"
echo "ok: enforce=$level; all $(k get pods --no-headers | wc -l | tr -d ' ') pods admitted"

k port-forward "svc/$FULL" "$PORT:80" >/dev/null 2>&1 &
PF=$!
trap 'kill $PF 2>/dev/null || true' EXIT
for _ in $(seq 30); do ready 2>/dev/null && break; sleep 1; done
ready || fail "API not reachable through port-forward"

# Propose as the agent would (it only proposes), on an entity-resolution candidate nobody has
# decided yet. The demo data has two; the audit log is append-only, so this needs a fresh cluster.
propose() {
  k exec -c api "$API" -- python -c '
import duckdb
from supplygraph.agent.actions import DISMISS_MATCH, ActionStore
from supplygraph.config import load_settings
s = load_settings()
con = duckdb.connect(str(s.warehouse_path), read_only=True)
store = ActionStore(s.actions_log)
for lei, sid in con.execute("SELECT lei, sanction_id FROM er_candidates ORDER BY lei").fetchall():
    a, _ = store.propose(con, action=DISMISS_MATCH, lei=lei, sanction_id=sid,
                         reason="e2e: alias-only match", evidence=[f"lei:{lei}"],
                         proposed_by="agent:e2e")
    if a.status == "proposed":
        print(a.action_id)
        break'
}
approve() {  # approve <action id>: prints the response body, then the time taken
  curl -fsS -w '\n%{time_total}' -X POST "http://127.0.0.1:$PORT/api/actions/$1/decision" \
    -H "Authorization: Bearer $API_TOKEN" -H 'Content-Type: application/json' \
    -d '{"approve": true, "by": "e2e", "note": "end-to-end test"}'
}

step "failure: Redis down when an analyst decides -> decision kept, answered fast"
k scale statefulset "$FULL-redis" --replicas=0 >/dev/null
k wait --for=delete pod/"$FULL-redis-0" --timeout=120s >/dev/null 2>&1 || true
action_id=$(propose)
[[ -n $action_id ]] || fail "every candidate already has a decision: use a fresh cluster"
out=$(approve "$action_id")
resp=$(echo "$out" | head -n1); took=$(echo "$out" | tail -n1)
[[ $(echo "$resp" | json 'd["status"]') == approved ]] || fail "decision not recorded: $resp"
[[ $(echo "$resp" | json 'd["job"]["queued"]') == None ]] || fail "expected no job: $resp"
"$PY" -c "import sys; sys.exit(float('$took') >= 10)" || fail "decision took ${took}s with Redis down"
echo "ok: decision $action_id recorded in ${took}s; response says it applies at the next run"
k scale statefulset "$FULL-redis" --replicas=1 >/dev/null
k wait --for=condition=Ready pod/"$FULL-redis-0" --timeout=120s >/dev/null 2>&1 ||
  { sleep 5; k wait --for=condition=Ready pod/"$FULL-redis-0" --timeout=120s >/dev/null; }

step "analyst approves a match dismissal -> API queues resolve -> worker applies it"
code=$(curl -sS -w '\n%{http_code}' -X POST "http://127.0.0.1:$PORT/api/actions/A-x/decision" \
  -H 'Content-Type: application/json' -d '{"approve": true, "by": "e2e"}' | tail -n1)
[[ $code == 401 ]] || fail "decision without the token returned $code, expected 401"
action_id=$(propose)
[[ -n $action_id ]] || fail "every candidate already has a decision: use a fresh cluster"
# The same API process as the Redis-down step: queueing must work again without a restart.
resp=$(approve "$action_id" | head -n1)
job=$(echo "$resp" | json 'd["job"]["id"]')
echo "decision $action_id approved; queued resolve $job"
wait_state "$job" SUCCESS 180
dismissed=$(job_json "$job" | json 'd["result"]["analyst_dismissed"]')
approved=$(curl -fsS "http://127.0.0.1:$PORT/api/actions?status=approved" |
  json 'sum(a["action"] == "dismiss_match" for a in d["actions"])')
[[ $dismissed == "$approved" ]] || fail "resolve applied $dismissed dismissals; the log has $approved"
ready || fail "API not ready after the staged publish"
echo "ok: resolve applied both approved dismissals (analyst_dismissed=$dismissed), including the"
echo "    one decided while Redis was down; API stayed ready"

step "failure: worker pod deleted mid-job -> job requeued, finishes on the new pod"
old=$(worker_pod)
# Hold the publish lock from the API pod (same node, same volume) for longer than the pod's
# 60 s grace period: the job copies the warehouse, resolves, then waits for the lock. The old
# pod cannot finish it, so it only succeeds if the soft shutdown put it back on the queue.
k exec -c api "$API" -- flock "$LOCK" sleep 90 &
HOLD=$!
sleep 3
job=$(k exec -c api "$API" -- supplygraph enqueue resolve)
wait_state "$job" STARTED 60
echo "job $job running on $old; deleting the pod"
t0=$SECONDS
k delete pod "$old" --wait=false >/dev/null
not_ready=0
deadline=$((SECONDS + 300))
while (( SECONDS < deadline )); do
  ready || not_ready=$((not_ready + 1))
  [[ $(job_state "$job" || true) == SUCCESS ]] && break
  sleep 2
done
[[ $(job_state "$job") == SUCCESS ]] || fail "job $job did not finish after the pod was deleted"
elapsed=$((SECONDS - t0))
wait $HOLD || true
new=$(worker_pod)
[[ -n $new && $new != "$old" ]] || fail "no replacement worker pod"
k logs "$new" | grep -q "$job" || fail "job $job never reached the replacement pod $new"
(( not_ready == 0 )) || fail "API was not ready $not_ready time(s) during the failover"
echo "ok: requeued by soft shutdown and finished on $new ${elapsed}s after the delete"
echo "    (without it, Redis would redeliver after the 40 min visibility timeout); API stayed ready"

step "failure: Redis restarted with a job queued -> the job survives (append-only file)"
k scale deploy "$FULL-worker" --replicas=0 >/dev/null
k wait --for=delete pod -l "$WORKER_SELECTOR" --timeout=120s >/dev/null
job=$(k exec -c api "$API" -- supplygraph enqueue resolve)
sleep 2  # appendfsync everysec
k delete pod "$FULL-redis-0" >/dev/null
k wait --for=condition=Ready pod/"$FULL-redis-0" --timeout=120s >/dev/null
k scale deploy "$FULL-worker" --replicas=1 >/dev/null
wait_state "$job" SUCCESS 240
echo "ok: job $job queued before the Redis restart ran after it"

if k get statefulset "$FULL-neo4j" >/dev/null 2>&1; then
  step "Neo4j: load the graph in-cluster, count what arrived"
  k exec -c api "$API" -- supplygraph load-graph | tail -3
  nodes=$(k exec "statefulset/$FULL-neo4j" -- sh -c \
    'cypher-shell -u neo4j -p "${NEO4J_AUTH#neo4j/}" --format plain "MATCH (c:Company) RETURN count(c)"' | tail -1)
  (( nodes > 0 )) || fail "no Company nodes in Neo4j"
  echo "ok: $nodes Company nodes in the bundled Neo4j"
fi

printf '\nall end-to-end checks passed\n'
