"""Claude call telemetry at the gateway (supplygraph/llm.py, docs/adr/0024): outcome,
latency, tokens and estimated cost per caller and model, and their Prometheus exposition."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from prometheus_client import CollectorRegistry, generate_latest

from supplygraph import llm
from supplygraph.api.metrics import LLMCollector


def response(model: str = "claude-opus-5-5", stop: str = "end_turn", **usage) -> SimpleNamespace:
    tokens = {"input_tokens": 0, "output_tokens": 0, **usage}
    return SimpleNamespace(model=model, stop_reason=stop, usage=SimpleNamespace(**tokens))


@pytest.fixture
def ledger(monkeypatch) -> llm.Ledger:
    """A fresh process ledger, so tests don't see each other's calls."""
    fresh = llm.Ledger()
    monkeypatch.setattr(llm, "LEDGER", fresh)
    return fresh


def test_cost_uses_list_price_per_token_kind() -> None:
    tokens = {"input": 1_000_000, "output": 100_000, "cache_read": 2_000_000,
              "cache_write": 400_000}
    # Opus 5.5: $4 in, $20 out, $0.20 cache read, $5 cache write per million tokens.
    assert llm.cost_usd("claude-opus-5-5", tokens) == pytest.approx(4 + 2 + 0.4 + 2)
    assert llm.cost_usd("claude-haiku-5-5", {"output": 1_000_000}) == pytest.approx(0.5)


def test_bedrock_ids_are_priced_and_labelled_as_the_bare_model() -> None:
    for model_id in ("anthropic.claude-opus-5-5", "eu.anthropic.claude-opus-5-5",
                     "global.anthropic.claude-opus-5-5",
                     "arn:aws:bedrock:eu-west-1::foundation-model/anthropic.claude-opus-5-5"):
        assert llm.bare_model(model_id) == "claude-opus-5-5"
    assert llm.cost_usd("anthropic.claude-opus-5-5", {"input": 1_000_000}) == pytest.approx(4)


def test_a_model_without_a_price_has_no_cost_rather_than_a_guess() -> None:
    assert llm.cost_usd("some-future-model", {"input": 1_000}) is None


def test_observe_records_outcome_tokens_cost_and_latency(ledger) -> None:
    with llm.observe("agent", "claude-opus-5-5") as obs:
        obs.done(response(input_tokens=1000, output_tokens=500, cache_read_input_tokens=2000))
    with llm.observe("agent", "claude-opus-5-5") as obs:
        obs.done(response(stop="max_tokens", output_tokens=100))

    t = ledger.snapshot()[("agent", "claude-opus-5-5")]
    assert t.calls == {"ok": 1, "refusal": 0, "max_tokens": 1, "error": 0}
    assert t.tokens == {"input": 1000, "output": 600, "cache_read": 2000, "cache_write": 0}
    assert t.cost_usd == pytest.approx((1000 * 4 + 600 * 20 + 2000 * 0.2) / 1e6)
    assert len(t.samples) == 2 and t.seconds_sum >= 0


def test_a_call_that_raises_counts_as_an_error_and_still_raises(ledger) -> None:
    with pytest.raises(ConnectionError), llm.observe("judge", "claude-opus-5-5"):
        raise ConnectionError("network down")

    t = ledger.snapshot()[("judge", "claude-opus-5-5")]
    assert t.calls["error"] == 1 and t.count == 1
    assert t.tokens == dict.fromkeys(llm.TOKEN_KINDS, 0) and t.cost_usd == 0
    assert t.unpriced_calls == 0  # an error is free, not "unknown cost"


def test_a_fallback_is_billed_and_labelled_as_the_model_that_served_it(ledger) -> None:
    # Asked for Opus 5.5; the server-side fallback answered on Opus 4.8 ($5 in).
    with llm.observe("er_adjudicate", "claude-opus-5-5") as obs:
        obs.done(response(model="claude-opus-4-8", input_tokens=1_000_000))

    assert list(ledger.snapshot()) == [("er_adjudicate", "claude-opus-4-8")]
    assert obs.cost_usd == pytest.approx(5.0)


def test_capture_gives_one_run_its_own_totals_and_the_process_ledger_keeps_all(ledger) -> None:
    with llm.observe("extract", "claude-opus-5-5") as obs:
        obs.done(response(output_tokens=1000))
    with llm.capture() as run:
        with llm.observe("agent", "claude-opus-5-5") as obs:
            obs.done(response(output_tokens=1000))
        with llm.observe("agent", "unpriced-model") as obs:
            obs.done(response(model="unpriced-model", output_tokens=10))
    with llm.observe("extract", "claude-opus-5-5") as obs:  # after the run: not in it
        obs.done(response(output_tokens=1000))

    s = run.summary()
    assert s["calls"] == 2 and s["errors"] == 0
    assert s["cost_usd"] == pytest.approx(0.02) and s["cost_is_lower_bound"] is True
    assert set(s["by_caller_model"]) == {"agent/claude-opus-5-5", "agent/unpriced-model"}
    assert ledger.summary()["calls"] == 4


def test_an_empty_run_has_no_latency_percentiles() -> None:
    s = llm.Ledger().summary()
    assert s["calls"] == 0 and s["latency_p50_s"] is None and s["latency_p95_s"] is None
    assert llm.percentile([], 0.95) is None
    assert llm.percentile([3.0, 1.0, 2.0], 0.5) == 2.0
    assert llm.percentile([float(i) for i in range(1, 21)], 0.95) == 19.0


def test_an_unknown_outcome_is_rejected_to_keep_label_cardinality_bounded() -> None:
    with pytest.raises(ValueError, match="outcome"):
        llm.Ledger().record("agent", "claude-opus-5-5", "timeout", 1.0, {})


def test_prometheus_exposition_has_counters_and_a_latency_histogram() -> None:
    ledger = llm.Ledger()
    ledger.record("agent", "claude-opus-5-5", "ok", 1.5, {"input": 1000, "output": 100})
    ledger.record("agent", "claude-opus-5-5", "error", 0.2, {})
    registry = CollectorRegistry()
    registry.register(LLMCollector(ledger))
    text = generate_latest(registry).decode()

    assert ('supplygraph_llm_calls_total{caller="agent",model="claude-opus-5-5",outcome="ok"} 1.0'
            in text)
    assert 'outcome="error"} 1.0' in text
    assert ('supplygraph_llm_tokens_total{caller="agent",kind="output",model="claude-opus-5-5"}'
            ' 100.0') in text
    # $4 x 1000 + $20 x 100 per million; the error costs nothing.
    assert 'supplygraph_llm_cost_usd_total{caller="agent",model="claude-opus-5-5"} 0.006' in text
    bucket = ('supplygraph_llm_latency_seconds_bucket{{caller="agent",le="{}",'
              'model="claude-opus-5-5"}}')
    assert bucket.format("0.5") + " 1.0" in text  # the 0.2 s error
    assert bucket.format("1.0") + " 1.0" in text
    assert bucket.format("2.0") + " 2.0" in text  # cumulative: the 1.5 s call joins
    assert bucket.format("+Inf") + " 2.0" in text
    assert 'supplygraph_llm_latency_seconds_count{caller="agent",model="claude-opus-5-5"} 2.0' \
        in text


def test_the_api_metrics_endpoint_includes_llm_calls(monkeypatch) -> None:
    from supplygraph.api.metrics import Metrics

    fresh = llm.Ledger()
    monkeypatch.setattr(llm, "LEDGER", fresh)
    fresh.record("agent", "claude-opus-5-5", "refusal", 0.4, {"input": 10})
    metrics = Metrics(connect=lambda: (_ for _ in ()).throw(OSError("no warehouse")),
                      store=SimpleNamespace(actions=lambda: []))
    text = generate_latest(metrics.registry).decode()
    assert 'outcome="refusal"} 1.0' in text
