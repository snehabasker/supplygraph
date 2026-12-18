"""Staged publish (publish.py) and the jobs that use it: the in-cluster `resolve` worker and
`load-graph` must never lock the warehouse the API is serving (docs/adr/0022)."""

from __future__ import annotations

import os
import time
from dataclasses import replace
from pathlib import Path

import duckdb
import pytest

from supplygraph import pipeline, publish, warehouse
from supplygraph.config import Settings, load_settings

EVAL_DIR = Path(__file__).resolve().parents[1] / "eval" / "agent"


def make_warehouse(path: Path, value: int = 1) -> Path:
    with duckdb.connect(str(path)) as con:
        con.execute("CREATE OR REPLACE TABLE t AS SELECT ? AS v", [value])
    return path


def read_v(path: Path) -> int:
    with duckdb.connect(str(path), read_only=True) as con:
        return con.execute("SELECT v FROM t").fetchone()[0]


def leftovers(target: Path) -> list[Path]:
    return list(target.parent.glob(target.name + publish.STAGING_INFIX + "*"))


def test_changes_to_the_copy_are_published_atomically(tmp_path: Path) -> None:
    target = make_warehouse(tmp_path / "warehouse.duckdb")
    with publish.staged(target) as stage:
        assert stage != target and stage.parent == target.parent  # same filesystem: atomic
        with duckdb.connect(str(stage)) as con:
            con.execute("UPDATE t SET v = 2")
        assert read_v(target) == 1  # readers see the old warehouse until the swap
    assert read_v(target) == 2
    assert leftovers(target) == []


def test_a_failing_job_leaves_the_warehouse_untouched(tmp_path: Path) -> None:
    target = make_warehouse(tmp_path / "warehouse.duckdb")
    before = publish.fingerprint(target)
    with pytest.raises(ValueError, match="boom"), publish.staged(target) as stage:
        with duckdb.connect(str(stage)) as con:
            con.execute("UPDATE t SET v = 2")
        raise ValueError("boom")
    assert read_v(target) == 1 and publish.fingerprint(target) == before
    assert leftovers(target) == []


def test_a_newer_publish_in_between_is_never_overwritten(tmp_path: Path) -> None:
    """The nightly pipeline swaps in a new warehouse while a worker job runs on the old one:
    the job must not publish its (older-based) copy over it."""
    target = make_warehouse(tmp_path / "warehouse.duckdb")
    with pytest.raises(publish.StalePublish), publish.staged(target) as stage:
        with duckdb.connect(str(stage)) as con:
            con.execute("UPDATE t SET v = 2")
        newer = make_warehouse(tmp_path / "next.duckdb", value=3)
        time.sleep(0.01)
        os.replace(newer, target)  # what the CronJob's `mv` does
    assert read_v(target) == 3
    assert leftovers(target) == []


def test_publish_lock_times_out_instead_of_waiting_forever(tmp_path: Path) -> None:
    target = make_warehouse(tmp_path / "warehouse.duckdb")
    with (
        publish.publish_lock(target),  # e.g. the CronJob's flock(1) mid-publish
        pytest.raises(publish.PublishBusy),
        publish.staged(target, lock_timeout=0.3) as stage,
        duckdb.connect(str(stage)) as con,
    ):
        con.execute("UPDATE t SET v = 2")
    assert read_v(target) == 1
    with publish.publish_lock(target, timeout=0.3):  # released again
        pass


def test_staging_files_of_killed_jobs_are_swept(tmp_path: Path) -> None:
    target = make_warehouse(tmp_path / "warehouse.duckdb")
    old = target.with_name(target.name + publish.STAGING_INFIX + "123-1")
    fresh = target.with_name(target.name + publish.STAGING_INFIX + "456-2")
    for p in (old, fresh):
        p.write_bytes(b"x")
    hours_ago = time.time() - publish.STALE_STAGING_SECONDS - 60
    os.utime(old, (hours_ago, hours_ago))
    assert publish.sweep_stale_staging(target) == [old]
    assert fresh.exists()  # may belong to a job that is still running


def test_nothing_to_stage_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError), publish.staged(tmp_path / "missing.duckdb"):
        pass


@pytest.fixture
def demo_settings(tmp_path: Path) -> Settings:
    settings = Settings(data_dir=tmp_path / "data", neo4j_uri="", neo4j_user="",
                        neo4j_password="", opensanctions_url="")
    pipeline.demo_data(settings, EVAL_DIR)
    return settings


def test_staged_resolve_matches_in_place_resolve(demo_settings: Settings) -> None:
    in_place = pipeline.resolve_entities(demo_settings)
    before = publish.fingerprint(demo_settings.warehouse_path)
    staged = pipeline.resolve_entities(replace(demo_settings, staged_publish=True))
    assert staged == in_place
    assert publish.fingerprint(demo_settings.warehouse_path) != before  # swapped in
    assert leftovers(demo_settings.warehouse_path) == []


def test_staged_resolve_keeps_the_warehouse_readable(demo_settings: Settings,
                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    """While the job runs, a reader can open the served warehouse: the job holds DuckDB's
    write lock on its copy, not on the served file."""
    from supplygraph.er import resolve as resolve_module

    real = resolve_module.resolve
    seen: list[int] = []

    def resolve_and_read(con, adjudicator=None, **kw):
        with duckdb.connect(str(demo_settings.warehouse_path), read_only=True) as reader:
            seen.append(reader.execute("SELECT count(*) FROM companies").fetchone()[0])
        return real(con, adjudicator, **kw)

    monkeypatch.setattr(resolve_module, "resolve", resolve_and_read)
    pipeline.resolve_entities(replace(demo_settings, staged_publish=True))
    assert seen == [278]


def test_load_graph_reads_the_warehouse_read_only(demo_settings: Settings,
                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression: load-graph held a read-write connection (DuckDB's exclusive lock) for the
    whole load, so the API could not read the warehouse it serves until it finished."""
    import neo4j

    class FakeDriver:
        def verify_connectivity(self) -> None: ...
        def close(self) -> None: ...

    monkeypatch.setattr(neo4j.GraphDatabase, "driver", lambda *a, **kw: FakeDriver())

    def fake_load(con, driver, batch_size):
        with pytest.raises(duckdb.Error, match="read-only"):
            con.execute("CREATE TABLE probe (i INTEGER)")
        return {"companies": con.execute("SELECT count(*) FROM companies").fetchone()[0]}

    monkeypatch.setattr(pipeline.graph, "load_graph", fake_load)
    assert pipeline.load_graph(demo_settings) == {"companies": 278}


@pytest.mark.parametrize(("value", "expected"), [
    ("", False), ("0", False), ("false", False), ("Off", False),
    ("1", True), ("true", True), ("YES", True), (" on ", True),
])
def test_boolean_flags(monkeypatch: pytest.MonkeyPatch, value: str, expected: bool) -> None:
    monkeypatch.setenv("SUPPLYGRAPH_STAGED_PUBLISH", value)
    monkeypatch.setenv("SUPPLYGRAPH_ENQUEUE_RESOLVE", value)
    s = load_settings()
    assert s.staged_publish is expected and s.enqueue_resolve is expected


def test_a_misspelt_flag_is_an_error_not_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SUPPLYGRAPH_STAGED_PUBLISH", "ture")
    with pytest.raises(ValueError, match="SUPPLYGRAPH_STAGED_PUBLISH"):
        load_settings()


def test_warehouse_module_is_unchanged_for_local_runs(demo_settings: Settings) -> None:
    """Default (no flag): resolve still works in place, as the CLI and Dagster expect."""
    before = publish.fingerprint(demo_settings.warehouse_path)
    pipeline.resolve_entities(demo_settings)
    assert leftovers(demo_settings.warehouse_path) == []
    assert publish.fingerprint(demo_settings.warehouse_path)[0] == before[0]  # same file
    with warehouse.connect(demo_settings.warehouse_path) as con:
        assert con.execute("SELECT count(*) FROM er_candidates").fetchone()[0] == 2
