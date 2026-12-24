"""Helm chart invariants (deploy/helm/supplygraph), checked on `helm template` output.

The live behaviour (scheduling, NetworkPolicy enforcement, failover) is tested on a kind
cluster by deploy/e2e.sh; these tests pin the properties that make it safe, on every change.
Skipped when helm is not installed.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from supplygraph import publish, worker

CHART = Path(__file__).resolve().parents[1] / "deploy" / "helm" / "supplygraph"
HELM = shutil.which("helm")
pytestmark = pytest.mark.skipif(HELM is None, reason="helm not installed")

BUNDLED = ["--set", "neo4j.bundled.enabled=true", "--set", "neo4j.bundled.auth.password=pw",
           "--set", "api.token.value=t"]


def render(*args: str) -> list[dict]:
    out = subprocess.run([HELM, "template", "sg", str(CHART), *args], check=True,
                         capture_output=True, text=True).stdout
    return [d for d in yaml.safe_load_all(out) if d]


def by_kind(docs: list[dict], kind: str) -> dict[str, dict]:
    return {d["metadata"]["name"]: d for d in docs if d["kind"] == kind}


def pod_specs(docs: list[dict]) -> dict[str, dict]:
    specs = {}
    for d in docs:
        if d["kind"] in ("Deployment", "StatefulSet"):
            specs[d["metadata"]["name"]] = d["spec"]["template"]["spec"]
        elif d["kind"] == "CronJob":
            specs[d["metadata"]["name"]] = d["spec"]["jobTemplate"]["spec"]["template"]["spec"]
        elif d["kind"] == "Pod":
            specs[d["metadata"]["name"]] = d["spec"]
    return specs


def env(container: dict) -> dict[str, object]:
    return {e["name"]: e.get("value", e.get("valueFrom")) for e in container.get("env", [])}


def test_every_pod_passes_the_restricted_pod_security_standard() -> None:
    """The Terraform namespace enforces "restricted": a pod that fails it is not admitted."""
    specs = pod_specs(render(*BUNDLED))
    assert {"sg-supplygraph", "sg-supplygraph-worker", "sg-supplygraph-redis",
            "sg-supplygraph-neo4j", "sg-supplygraph-pipeline"} <= specs.keys()
    for name, spec in specs.items():
        pod = spec["securityContext"]
        assert pod["runAsNonRoot"] is True, name
        assert pod["seccompProfile"]["type"] == "RuntimeDefault", name
        for c in spec["containers"] + spec.get("initContainers", []):
            sc = c["securityContext"]
            assert sc["allowPrivilegeEscalation"] is False, (name, c["name"])
            assert sc["capabilities"]["drop"] == ["ALL"], (name, c["name"])


def test_long_running_containers_have_probes_and_resources() -> None:
    for name, spec in pod_specs(render(*BUNDLED)).items():
        if "test" in name or name.endswith("pipeline"):
            continue  # helm test pods and the CronJob run to completion
        for c in spec["containers"]:
            assert "livenessProbe" in c, (name, c["name"])
            assert c["resources"]["requests"] and c["resources"]["limits"]["memory"], name


def test_worker_is_the_single_warehouse_writer() -> None:
    docs = render()
    w = by_kind(docs, "Deployment")["sg-supplygraph-worker"]
    spec = w["spec"]["template"]["spec"]
    c = spec["containers"][0]
    assert w["spec"]["replicas"] == 1 and w["spec"]["strategy"]["type"] == "Recreate"
    assert c["args"][c["args"].index("--concurrency") + 1] == "1"
    assert c["args"][c["args"].index("--queues") + 1] == "warehouse"
    # Same node as the API: the data volume is ReadWriteOnce.
    assert spec["affinity"]["podAffinity"]["requiredDuringSchedulingIgnoredDuringExecution"]
    e = env(c)
    assert e["SUPPLYGRAPH_STAGED_PUBLISH"] == "1"  # never lock the served warehouse
    assert e["CELERY_BROKER_URL"] == "redis://sg-supplygraph-redis:6379/0"


def test_pod_deletion_requeues_the_running_job() -> None:
    """SIGTERM must start Celery's soft shutdown (not a warm shutdown that waits forever), and
    Kubernetes must not SIGKILL before the soft shutdown has requeued the job."""
    spec = by_kind(render(), "Deployment")["sg-supplygraph-worker"]["spec"]["template"]["spec"]
    assert env(spec["containers"][0])["REMAP_SIGTERM"] == "SIGQUIT"
    assert spec["terminationGracePeriodSeconds"] > worker.SOFT_SHUTDOWN_SECONDS + 10


def test_api_queues_resolve_only_when_a_worker_runs() -> None:
    api = by_kind(render(), "Deployment")["sg-supplygraph"]["spec"]["template"]["spec"]
    assert env(api["containers"][0])["SUPPLYGRAPH_ENQUEUE_RESOLVE"] == "1"

    docs = render("--set", "worker.enabled=false")
    api = by_kind(docs, "Deployment")["sg-supplygraph"]["spec"]["template"]["spec"]
    assert "SUPPLYGRAPH_ENQUEUE_RESOLVE" not in env(api["containers"][0])
    assert "sg-supplygraph-worker" not in by_kind(docs, "Deployment")
    assert "sg-supplygraph-redis" not in by_kind(docs, "StatefulSet")


def test_external_redis_replaces_the_bundled_one() -> None:
    docs = render("--set", "redis.enabled=false",
                  "--set", "redis.externalUrl=rediss://cache.example:6380/0")
    assert "sg-supplygraph-redis" not in by_kind(docs, "StatefulSet")
    w = by_kind(docs, "Deployment")["sg-supplygraph-worker"]["spec"]["template"]["spec"]
    assert env(w["containers"][0])["CELERY_BROKER_URL"] == "rediss://cache.example:6380/0"


def test_network_policies_allow_only_the_paths_the_app_uses() -> None:
    pols = by_kind(render(*BUNDLED), "NetworkPolicy")
    deny = pols["sg-supplygraph-default-deny"]["spec"]
    assert deny["policyTypes"] == ["Ingress"] and "ingress" not in deny

    def allowed(name: str) -> set[str]:
        rule = pols[name]["spec"]["ingress"][0]
        exprs = rule["from"][0]["podSelector"]["matchExpressions"]
        return set(next(e["values"] for e in exprs if e["key"] == "app.kubernetes.io/component"))

    assert allowed("sg-supplygraph-redis") == {"api", "worker"}
    assert allowed("sg-supplygraph-neo4j") == {"api", "worker", "pipeline"}
    assert pols["sg-supplygraph-neo4j"]["spec"]["ingress"][0]["ports"] == [{"port": "bolt"}]


def test_cronjob_publishes_under_the_workers_publish_lock() -> None:
    """The CronJob's flock(1) and the worker's staged publish must take the same lock, or a
    worker job could overwrite a newer nightly warehouse."""
    script = by_kind(render(), "ConfigMap")["sg-supplygraph-pipeline"]["data"]["run.sh"]
    lock = publish.lock_path(Path("/data/warehouse.duckdb")).as_posix()
    flock_line = next(line for line in script.splitlines() if "flock" in line)
    assert lock in flock_line
    assert "mv -f /data/warehouse.duckdb.next /data/warehouse.duckdb" in script


def test_bundled_neo4j_needs_a_password() -> None:
    with pytest.raises(subprocess.CalledProcessError) as exc:
        render("--set", "neo4j.bundled.enabled=true")
    assert "neo4j.bundled.auth.password" in exc.value.stderr


def test_bundled_neo4j_is_wired_into_the_app() -> None:
    docs = render(*BUNDLED)
    api = by_kind(docs, "Deployment")["sg-supplygraph"]["spec"]["template"]["spec"]
    e = env(api["containers"][0])
    assert e["NEO4J_URI"] == "bolt://sg-supplygraph-neo4j:7687"
    assert e["NEO4J_PASSWORD"] == {"secretKeyRef": {"name": "sg-supplygraph-neo4j",
                                                    "key": "password"}}


def test_every_alert_queries_a_metric_the_api_exposes() -> None:
    """A renamed metric must not leave an alert that silently never fires."""
    import re

    from prometheus_client import CollectorRegistry, generate_latest

    from supplygraph import llm
    from supplygraph.api.metrics import LLMCollector

    [rule] = by_kind(render("--set", "metrics.prometheusRule.enabled=true"),
                     "PrometheusRule").values()
    alerts = {r["alert"]: r["expr"] for g in rule["spec"]["groups"] for r in g["rules"]}
    assert "SupplyGraphClaudeCallsFailing" in alerts

    ledger = llm.Ledger()
    ledger.record("agent", "claude-opus-5-5", "ok", 1.0, {"input": 1})
    registry = CollectorRegistry()
    registry.register(LLMCollector(ledger))
    exposed = set(re.findall(r"^(supplygraph_\w+?)(?:\{| )", generate_latest(registry).decode(),
                             re.M))
    exposed |= {"supplygraph_http_requests_total", "supplygraph_data_age_seconds",
                "supplygraph_warehouse_up", "supplygraph_actions"}  # DataCollector / Metrics
    for name, expr in alerts.items():
        for metric in re.findall(r"supplygraph_\w+", expr):
            assert metric in exposed, (name, metric)
