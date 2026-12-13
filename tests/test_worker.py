"""Celery background jobs (supplygraph/worker.py).

Unit tests run tasks in-process with `Task.apply()`: no broker and no network. The
integration test (SUPPLYGRAPH_INTEGRATION=1 and a Redis at CELERY_BROKER_URL, e.g.
`docker compose up -d --wait redis`) sends a job through a real Redis to an in-process worker.
"""

from __future__ import annotations

import os
from pathlib import Path

import duckdb
import pytest
from typer.testing import CliRunner

pytest.importorskip("celery")

from supplygraph import cli, pipeline, worker
from supplygraph.config import Settings
from supplygraph.er.vectors import ExactIndex


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list:
    """Replace the pipeline functions the tasks wrap; record each call."""
    log: list = []

    def fake_resolve(settings, use_llm=False):
        log.append(("resolve", use_llm))
        return {"matches": 3, "review": 1}

    def fake_index(settings):
        log.append(("index",))
        return {"sanction_records": 2, "indexed_names": 3, "rebuilt": 1}

    monkeypatch.setattr(pipeline, "resolve_entities", fake_resolve)
    monkeypatch.setattr(pipeline, "index_er_vectors", fake_index)
    return log


def test_tasks_are_thin_wrappers_over_the_pipeline(calls: list) -> None:
    assert worker.resolve_entities.apply(kwargs={"use_llm": True}).get() == {"matches": 3,
                                                                             "review": 1}
    assert worker.index_er_vectors.apply().get()["rebuilt"] == 1
    assert calls == [("resolve", True), ("index",)]


def test_each_job_is_routed_to_its_queue() -> None:
    router = worker.app.amqp.router
    for task, queue in [(worker.TASK_RESOLVE, "warehouse"), (worker.TASK_INDEX_VECTORS, "vectors")]:
        assert router.route({}, task)["queue"].name == queue


def test_reliability_settings() -> None:
    conf = worker.app.conf
    assert conf.task_acks_late and conf.task_reject_on_worker_lost  # redeliver, never drop
    assert conf.worker_prefetch_multiplier == 1
    assert conf.accept_content == ["json"]  # no pickle from the broker


def test_warehouse_lock_conflict_is_retried_then_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts = []

    def flaky(settings, use_llm=False):
        attempts.append(1)
        if len(attempts) < 3:
            raise duckdb.IOException('Could not set lock on file "warehouse.duckdb"')
        return {"matches": 5}

    monkeypatch.setattr(pipeline, "resolve_entities", flaky)
    result = worker.resolve_entities.apply()
    assert result.successful() and result.get() == {"matches": 5}
    assert len(attempts) == 3


def test_non_transient_errors_fail_fast_without_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts = []

    def broken(settings):
        attempts.append(1)
        raise ValueError("indexing needs PGVECTOR_DSN")

    monkeypatch.setattr(pipeline, "index_er_vectors", broken)
    result = worker.index_er_vectors.apply()
    assert result.failed() and isinstance(result.result, ValueError)
    assert len(attempts) == 1


def test_warehouse_queue_refuses_concurrency_above_one() -> None:
    with pytest.raises(ValueError, match="concurrency 1"):
        worker.worker_argv(["warehouse", "vectors"], concurrency=2)
    argv = worker.worker_argv(["vectors"], concurrency=4, pool="threads")
    assert argv[argv.index("-Q") + 1] == "vectors" and argv[argv.index("-c") + 1] == "4"
    with pytest.raises(ValueError, match="unknown queue"):
        worker.worker_argv(["default"], concurrency=1)


def test_default_pool_is_solo_on_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(worker.sys, "platform", "win32")
    argv = worker.worker_argv(["warehouse"], 1)
    assert argv[argv.index("-P") + 1] == "solo"


def test_unknown_job_is_rejected_before_reaching_the_broker() -> None:
    with pytest.raises(ValueError, match="unknown job"):
        worker.submit("delete-everything")


def test_cli_worker_rejects_bad_concurrency_without_starting() -> None:
    result = CliRunner().invoke(cli.app, ["worker", "--queues", "warehouse", "--concurrency", "3"])
    assert result.exit_code == 2 and "concurrency 1" in result.output


# --------------------------------------------------------------- the embedding pipeline step

class FakePgVectorIndex(ExactIndex):
    """ExactIndex with PgVectorIndex's context-manager and `rebuilt` interface."""

    builds = 0

    def __init__(self, dsn: str) -> None:
        super().__init__()
        self.rebuilt = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return None

    def build(self, rows):
        super().build(rows)
        FakePgVectorIndex.builds += 1
        self.rebuilt = True


def _settings(tmp_path: Path, dsn: str | None) -> Settings:
    return Settings(data_dir=tmp_path, neo4j_uri="bolt://x", neo4j_user="n", neo4j_password="p",
                    opensanctions_url="http://x", pgvector_dsn=dsn)


def test_index_er_vectors_embeds_org_sanctions_names(tmp_path: Path,
                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    import supplygraph.er.vectors as vectors

    monkeypatch.setattr(vectors, "PgVectorIndex", FakePgVectorIndex)
    con = duckdb.connect(str(tmp_path / "warehouse.duckdb"))
    con.execute("CREATE TABLE sanctions (id VARCHAR, schema VARCHAR, name VARCHAR, "
                "aliases VARCHAR, countries VARCHAR)")
    con.execute("INSERT INTO sanctions VALUES "
                "('s1', 'Company', 'Gazprom Neft PJSC', 'Gazpromneft', 'ru'), "
                "('s2', 'Organization', 'Rosatom', NULL, 'ru'), "
                "('s3', 'Person', 'Ivan Petrov', NULL, 'ru')")  # people are not ER targets
    con.close()

    out = pipeline.index_er_vectors(_settings(tmp_path, "postgresql://fake"))
    assert out == {"sanction_records": 2, "indexed_names": 3, "rebuilt": 1}


def test_index_er_vectors_requires_a_dsn(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="PGVECTOR_DSN"):
        pipeline.index_er_vectors(_settings(tmp_path, None))


# --------------------------------------------------------------- real Redis round trip

@pytest.mark.skipif(os.getenv("SUPPLYGRAPH_INTEGRATION") != "1",
                    reason="set SUPPLYGRAPH_INTEGRATION=1 with Redis at CELERY_BROKER_URL")
def test_job_round_trip_through_redis(calls: list) -> None:
    from celery.contrib.testing.worker import start_worker

    with start_worker(worker.app, pool="solo", queues=["warehouse", "vectors"],
                      perform_ping_check=False, shutdown_timeout=10):
        res = worker.submit("resolve", use_llm=False)
        assert res.get(timeout=30) == {"matches": 3, "review": 1}
        assert worker.status(res.id)["state"] == "SUCCESS"
    assert calls == [("resolve", False)]


def test_a_newer_publish_or_busy_lock_is_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    """Staged publish (docs/adr/0022): the warehouse was swapped in while the job ran, or the
    publish lock was held too long. Both are transient: the job re-runs on the new data."""
    from supplygraph.publish import PublishBusy, StalePublish

    errors = [StalePublish("replaced"), PublishBusy("held")]

    def flaky(settings, use_llm=False):
        if errors:
            raise errors.pop(0)
        return {"matches": 1}

    monkeypatch.setattr(pipeline, "resolve_entities", flaky)
    result = worker.resolve_entities.apply()
    assert result.successful() and result.get() == {"matches": 1} and errors == []


def test_shutdown_requeues_before_kubernetes_kills_the_pod() -> None:
    """A deleted pod's job must go back on the queue at once (soft shutdown), not after the
    visibility timeout, and the visibility timeout must outlast the longest job."""
    conf = worker.app.conf
    assert conf.worker_soft_shutdown_timeout == worker.SOFT_SHUTDOWN_SECONDS
    assert conf.broker_transport_options["visibility_timeout"] > conf.task_time_limit


def test_the_api_client_gives_up_quickly_but_workers_keep_retrying() -> None:
    """Regression: with Redis down, queueing from the API took 67 s, because the Redis result
    backend retries 20 times by default. The analyst's request must not hang on it."""
    fast = worker.make_app(fail_fast=True).conf
    assert fast.result_backend_transport_options["retry_policy"]["max_retries"] <= 1
    assert fast.task_publish_retry_policy["max_retries"] <= 1
    assert fast.redis_socket_connect_timeout <= 2
    # Same routing and serialisation as the worker's app.
    assert fast.task_routes == worker.app.conf.task_routes
    assert fast.accept_content == ["json"]
    # The worker itself keeps Celery's patient defaults: a blip must not fail a stored result.
    assert "retry_policy" not in worker.app.conf.result_backend_transport_options


def test_fast_submit_rejects_unknown_jobs_before_connecting() -> None:
    with pytest.raises(ValueError, match="unknown job"):
        worker.submit_fast("nope")


def test_fast_client_is_rebuilt_after_redis_was_down(monkeypatch: pytest.MonkeyPatch) -> None:
    """Celery's result consumer asks for an app restart once it gives up on Redis; without a
    fresh client, the API would never queue a job again until its pod restarted."""
    class Down:
        def send_task(self, *a, **kw):
            raise RuntimeError("Retry limit exceeded ... must be restarted")

    class Up:
        def send_task(self, name, kwargs):
            class R:
                id = "job-7"
            return R()

    clients = iter([Down(), Up()])
    worker._fast_client.cache_clear()
    monkeypatch.setattr(worker, "make_app", lambda *a, **kw: next(clients))
    with pytest.raises(RuntimeError):
        worker.submit_fast("resolve")
    assert worker.submit_fast("resolve") == "job-7"  # Redis is back: a new client works
    worker._fast_client.cache_clear()
