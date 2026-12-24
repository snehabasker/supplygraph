"""Prometheus metrics for the API: request traffic plus data freshness and volume.

The data gauges are computed at scrape time from the warehouse, so they report what the
server is actually serving. Staleness is the main operational signal: the pipeline CronJob
can fail silently, but `supplygraph_data_age_seconds{source="risk_scores"}` keeps growing.

`LLMCollector` exposes the Claude calls this process made (calls by outcome, latency, tokens,
estimated cost per caller and model), read from `supplygraph.llm.LEDGER` (docs/adr/0024).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterator
from datetime import UTC, datetime

import duckdb
from prometheus_client import CollectorRegistry, Counter, Histogram
from prometheus_client.core import (
    CounterMetricFamily,
    GaugeMetricFamily,
    HistogramMetricFamily,
    InfoMetricFamily,
)
from prometheus_client.registry import Collector

from supplygraph import __version__, llm
from supplygraph.agent.actions import ActionStore
from supplygraph.warehouse import table_exists

log = logging.getLogger(__name__)

# (source label, query returning the newest timestamp of that source)
FRESHNESS = {
    "risk_scores": ("risk_config", "SELECT max(scored_at) FROM risk_config"),
    "sanctions": ("sanctions", "SELECT max(TRY_CAST(last_seen AS TIMESTAMP)) FROM sanctions"),
    "news": ("news_events", "SELECT max(published_at) FROM news_events"),
}
COUNTS = {
    "companies": "SELECT count(*) FROM companies",
    "companies_at_risk": "SELECT count(*) FROM company_risk WHERE risk_score > 0",
    "sanctioned_companies": "SELECT count(DISTINCT lei) FROM company_sanction_matches",
    "review_queue": "SELECT count(*) FROM er_candidates WHERE decision = 'review'",
    "supply_links": "SELECT count(*) FROM supply_links",
    "watchlist": "SELECT count(*) FROM watchlist",
}


def _age_seconds(value: object, now: datetime) -> float | None:
    if not isinstance(value, datetime):
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return max(0.0, (now - value).total_seconds())


class DataCollector(Collector):
    def __init__(self, connect: Callable[[], duckdb.DuckDBPyConnection],
                 store: ActionStore) -> None:
        self.connect = connect
        self.store = store

    def collect(self) -> Iterator:
        up = GaugeMetricFamily("supplygraph_warehouse_up",
                               "1 if the warehouse could be read at scrape time")
        try:
            con = self.connect()
        except Exception as exc:  # a missing or locked warehouse must not break /metrics
            log.warning("metrics: warehouse unavailable: %s", exc)
            up.add_metric([], 0)
            yield up
            return
        try:
            up.add_metric([], 1)
            yield up
            rows = GaugeMetricFamily("supplygraph_rows", "Rows / entities in the warehouse",
                                     labels=["kind"])
            for kind, sql in COUNTS.items():
                table = sql.split(" FROM ")[1].split()[0]
                if table_exists(con, table):
                    rows.add_metric([kind], float(con.execute(sql).fetchone()[0]))
            yield rows
            age = GaugeMetricFamily("supplygraph_data_age_seconds",
                                    "Seconds since the newest record of each source",
                                    labels=["source"])
            now = datetime.now(UTC)
            for source, (table, sql) in FRESHNESS.items():
                if table_exists(con, table):
                    seconds = _age_seconds(con.execute(sql).fetchone()[0], now)
                    if seconds is not None:
                        age.add_metric([source], seconds)
            yield age
        finally:
            con.close()
        actions = GaugeMetricFamily("supplygraph_actions", "Analyst actions by status",
                                    labels=["status"])
        counts: dict[str, int] = {"proposed": 0, "approved": 0, "rejected": 0}
        for a in self.store.actions():
            counts[a.status] = counts.get(a.status, 0) + 1
        for status, n in counts.items():
            actions.add_metric([status], float(n))
        yield actions
        info = InfoMetricFamily("supplygraph_build", "SupplyGraph version")
        info.add_metric([], {"version": __version__})
        yield info


class LLMCollector(Collector):
    """Claude calls from `llm.LEDGER`. Labels are caller (a fixed name per call site), model
    and outcome / token kind: bounded sets, never ids."""

    def __init__(self, ledger: llm.Ledger | None = None) -> None:
        self.ledger = ledger or llm.LEDGER

    def collect(self) -> Iterator:
        tallies = self.ledger.snapshot()
        calls = CounterMetricFamily("supplygraph_llm_calls", "Claude calls by outcome",
                                    labels=["caller", "model", "outcome"])
        tokens = CounterMetricFamily("supplygraph_llm_tokens", "Tokens billed, by kind",
                                     labels=["caller", "model", "kind"])
        cost = CounterMetricFamily("supplygraph_llm_cost_usd",
                                   "Estimated cost at first-party list price",
                                   labels=["caller", "model"])
        unpriced = CounterMetricFamily("supplygraph_llm_unpriced_calls",
                                       "Answered calls whose model has no price",
                                       labels=["caller", "model"])
        latency = HistogramMetricFamily("supplygraph_llm_latency_seconds",
                                        "Wall time of one Claude call",
                                        labels=["caller", "model"])
        for (caller, model), t in sorted(tallies.items()):
            for outcome, n in t.calls.items():
                calls.add_metric([caller, model, outcome], n)
            for kind, n in t.tokens.items():
                tokens.add_metric([caller, model, kind], n)
            cost.add_metric([caller, model], t.cost_usd)
            unpriced.add_metric([caller, model], t.unpriced_calls)
            buckets = [(str(b), n) for b, n in zip(llm.LATENCY_BUCKETS, t.buckets, strict=True)]
            latency.add_metric([caller, model], [*buckets, ("+Inf", t.count)], t.seconds_sum)
        yield from (calls, tokens, cost, unpriced, latency)


class Metrics:
    def __init__(self, connect: Callable[[], duckdb.DuckDBPyConnection],
                 store: ActionStore) -> None:
        self.registry = CollectorRegistry()
        self.requests = Counter("supplygraph_http_requests_total", "HTTP requests",
                                ["method", "route", "status"], registry=self.registry)
        self.latency = Histogram("supplygraph_http_request_duration_seconds",
                                 "HTTP request latency", ["method", "route"],
                                 buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 30),
                                 registry=self.registry)
        self.registry.register(DataCollector(connect, store))
        self.registry.register(LLMCollector())

    def observe(self, method: str, route: str, status: int, started: float) -> None:
        # Route templates ("/api/companies/{lei}"), never raw paths: bounded label cardinality.
        self.requests.labels(method, route, str(status)).inc()
        self.latency.labels(method, route).observe(time.perf_counter() - started)
