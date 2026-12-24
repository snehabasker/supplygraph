# 0024. Claude call telemetry at the gateway: calls, latency, tokens and cost

**Status:** Accepted (M21). Partly supersedes [0012](0012-observability-freshness-first.md):
0012 deferred tracing of the agent's Claude calls until latency or cost mattered. Its probes,
data gauges and alerts stand.

## Context
Four callers use Claude: the agent, its judge, ER adjudication and supplier extraction. The
eval reports already measured quality (pass rate, grounding, unrequested actions) and summed
tokens, but they did not measure the other two things needed to choose a model or an effort
level: what an answer costs and how long it takes. In the running API, `/metrics` showed HTTP
latency, but a slow or refused Claude call could not be told apart from a slow database query.

Since [0023](0023-aws-bedrock-provider-sagemaker-review-gate.md), every caller builds its
client in `supplygraph/llm.py`. That one place is where every call can be measured.

## Decision
- **One context manager at each call site.** `with llm.observe(caller, model) as obs:` wraps the
  request, and `obs.done(response)` reads `stop_reason`, `model` and `usage`. Callers are
  `agent`, `judge`, `er_adjudicate` and `extract`. Each call records:
  - its outcome, `ok | refusal | max_tokens | error`;
  - its wall time;
  - its tokens, as `input | output | cache_read | cache_write`;
  - an estimated cost.

  A call that raises counts as an `error`, with no tokens and no cost. The exception still
  reaches the caller's existing handling.
- **Cost at first-party list price, keyed by the model that answered.** `response.model` is used
  rather than the requested model, because a refusal fallback is billed at the fallback model's
  rate. The price table lives in `llm.PRICES_USD_PER_MTOK`.
  - A model missing from the table gets **no** cost, not a guess. Its calls count as
    `unpriced`, and the run's total is flagged `cost_is_lower_bound`.
  - On Bedrock the figure is the first-party equivalent, not the AWS invoice.
- **A stdlib-only ledger; Prometheus only at the edge.** `llm.LEDGER` keeps the process totals
  in plain Python, because `prometheus-client` comes with the `ui` extra and the CLI and worker
  run without it. The API registers an `LLMCollector`, which exposes:
  - `supplygraph_llm_calls_total{caller,model,outcome}`;
  - `supplygraph_llm_tokens_total{caller,model,kind}`;
  - `supplygraph_llm_cost_usd_total{caller,model}`;
  - `supplygraph_llm_unpriced_calls_total{caller,model}`;
  - `supplygraph_llm_latency_seconds{caller,model}`, a histogram.

  Every label comes from a fixed set (models come from configuration). No session id, LEI or
  question ever becomes a label.
- **Eval runs get their own totals.** `llm.capture()` collects only the calls made inside an
  `evaluate-agent` run, judge included.
  - The summary adds `cost_usd_per_case`, `cost_usd_total`, `model_seconds_p50` and
    `model_seconds_p95`, and an `llm` block per caller and model.
  - Each case records `cost_usd` and `model_seconds`.
  - `--track` logs all of it to MLflow with the quality metrics, so a model or effort change is
    compared on quality, cost and latency together.

## Alternatives considered
- **OpenTelemetry spans per call.** The SDK can emit them, but they need a collector and a
  backend that this project doesn't run. Counters and a histogram answer the operational
  questions: how many calls, how slow, what share were refused, what it costs. Per-request
  traces are still possible later, and the call sites would not change.
- **Instrumenting the client (an SDK middleware or HTTP hook).** On Bedrock this would also see
  the attempt the fallback middleware hides. But it gets raw HTTP instead of parsed responses,
  and it does not know which caller made the request. The call-site context manager does.
- **Reading the Usage and Cost API.** It gives exact invoices, but only per organization and
  hours late, so it can't be used per eval run or per caller.

## Consequences
- Choosing a model or effort level is now a measured three-way trade. `evaluate-agent` prints
  cost per question and the p50/p95 model wait next to the pass rate.
- Cost is an estimate, and the price table must be updated when prices change. A new model shows
  up as `unpriced` rather than silently costing nothing.
- On Bedrock, a refused first attempt that the client-side middleware retried is invisible to
  the ledger: the call is recorded once, under the fallback model. On the API, the server-side
  fallback's usage already covers both.
- A response that the SDK fails to parse into the output schema raises inside the call. It is
  recorded as an `error`, so its tokens are not counted.
- The Prometheus counters cover the API process only, which is where the agent serves
  `/api/ask` and A2A. Pipeline and worker runs report through their own outputs (eval reports,
  logs), not `/metrics`.
