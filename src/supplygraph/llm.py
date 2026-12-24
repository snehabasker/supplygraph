"""Which service Claude is reached through: the Anthropic API or Amazon Bedrock.

`SUPPLYGRAPH_LLM_PROVIDER` picks it (`anthropic`, the default, or `bedrock`). Every Claude
caller (ER adjudication, supplier extraction, the agent and its judge) builds its client and
its request options here, so the provider is one switch, not four (docs/adr/0023).

Differences the callers must not see:

* **Model ids** - Bedrock names Claude `anthropic.<model>`. Callers keep the bare name
  (`claude-opus-5-5`) everywhere it is *recorded* (cache keys, actors, run metadata), so
  switching provider neither invalidates cached verdicts nor splits eval history; only the
  request carries the Bedrock id.
* **Refusal fallback** - the API re-runs a declined request on a fallback model server-side
  (`fallbacks`). Bedrock has no server-side fallback, so its client carries the SDK's
  client-side `BetaRefusalFallbackMiddleware` instead, and the request sends no `fallbacks`.
* **Credentials** - the API: ANTHROPIC_API_KEY or an `ant auth login` profile. Bedrock: the
  standard AWS chain (env keys, AWS_PROFILE, SSO, an instance/IRSA role) and AWS_REGION.

Every call is also *observed* here (`observe`): calls by outcome, latency, tokens and an
estimated cost per caller and model, in a process-wide `LEDGER` (docs/adr/0024). The ledger
is stdlib only, so callers without the `ui` extra can record; the API exposes it on
`/metrics`, and `capture()` gives one eval run its own totals.
"""

from __future__ import annotations

import contextlib
import math
import os
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

ANTHROPIC = "anthropic"
BEDROCK = "bedrock"
PROVIDERS = (ANTHROPIC, BEDROCK)

FALLBACK_BETA = "server-side-fallback-2026-07-01"
BEDROCK_PREFIX = "anthropic."
# Ids that already name a Bedrock model (plain, cross-region inference profiles, ARNs).
_BEDROCK_IDS = ("anthropic.", "global.anthropic.", "us.anthropic.", "eu.anthropic.",
                "apac.anthropic.", "arn:")
DEFAULT_BEDROCK_FALLBACK = "claude-opus-4-8"


def provider() -> str:
    value = (os.getenv("SUPPLYGRAPH_LLM_PROVIDER") or ANTHROPIC).strip().lower()
    if value not in PROVIDERS:
        raise ValueError(f"SUPPLYGRAPH_LLM_PROVIDER={value!r}: expected one of {PROVIDERS}")
    return value


def model_id(model: str, provider_name: str | None = None) -> str:
    """The id to send for `model` (a bare Claude model name) on this provider."""
    if (provider_name or provider()) == BEDROCK and not model.startswith(_BEDROCK_IDS):
        return BEDROCK_PREFIX + model
    return model


def fallback_params(provider_name: str | None = None) -> dict[str, Any]:
    """Request options for refusal fallback. Empty on Bedrock: its client has the middleware."""
    if (provider_name or provider()) == ANTHROPIC:
        return {"betas": [FALLBACK_BETA], "fallbacks": "default"}
    return {}


def fallback_scope(provider_name: str | None = None) -> contextlib.AbstractContextManager:
    """One conversation's fallback pinning. On Bedrock, once the fallback model has answered,
    later turns of the same conversation stay on it (the middleware's `BetaFallbackState`);
    the API pins server-side, so there it is a no-op."""
    if (provider_name or provider()) == BEDROCK:
        import anthropic

        return anthropic.BetaFallbackState()
    return contextlib.nullcontext()


def aws_region() -> str | None:
    return os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION") or None


def make_client(provider_name: str | None = None, *, http_client: Any | None = None) -> Any:
    """A Claude client for the configured provider. `http_client` (an `httpx2.Client`) is
    for tests: the real client, signing and fallback middleware included, over a fake transport."""
    import anthropic

    name = provider_name or provider()
    if name == ANTHROPIC:
        # ANTHROPIC_API_KEY, ANTHROPIC_AUTH_TOKEN or an `ant auth login` profile.
        return anthropic.Anthropic() if http_client is None else anthropic.Anthropic(
            http_client=http_client)
    region = aws_region()
    if not region:
        raise ValueError("SUPPLYGRAPH_LLM_PROVIDER=bedrock needs AWS_REGION (e.g. eu-west-1)")
    fallback = model_id(os.getenv("SUPPLYGRAPH_BEDROCK_FALLBACK_MODEL")
                        or DEFAULT_BEDROCK_FALLBACK, BEDROCK)
    return anthropic.AnthropicBedrockMantle(
        aws_region=region,
        aws_profile=os.getenv("AWS_PROFILE") or None,
        middleware=[anthropic.BetaRefusalFallbackMiddleware([{"model": fallback}])],
        **({"http_client": http_client} if http_client is not None else {}),
    )


def missing_credentials(exc: BaseException) -> bool:
    """True for the SDK's no-credentials errors: a TypeError from the Anthropic client, a
    RuntimeError from the Bedrock client's AWS credential resolution."""
    text = str(exc)
    return ((isinstance(exc, TypeError) and "authentication" in text)
            or (isinstance(exc, RuntimeError) and "AWS credentials" in text))


def credentials_hint(provider_name: str | None = None) -> str:
    """What to set when a Claude call fails for lack of credentials."""
    if (provider_name or provider()) == BEDROCK:
        return ("No AWS credentials for Bedrock: set AWS_PROFILE (or AWS_ACCESS_KEY_ID / "
                "AWS_SECRET_ACCESS_KEY) and AWS_REGION, and enable Claude model access in the "
                "Bedrock console.")
    return ("No Claude credentials: set ANTHROPIC_API_KEY in .env (API usage needs prepaid API "
            "credit; a claude.ai subscription does not cover it).")


# --- telemetry: what every Claude call costs and how long it takes ---------------------------

# First-party API list prices, USD per million tokens: input (uncached), output, cache read,
# cache write (5-minute TTL, 1.25x input). Bedrock bills at partner rates, so on Bedrock the
# cost is the first-party equivalent, not the invoice. Fallback turns are billed at the model
# that served them, which is why the cost is keyed by `response.model`.
PRICES_USD_PER_MTOK: dict[str, tuple[float, float, float, float]] = {
    "claude-fable-5-2": (8.00, 40.00, 0.20, 10.00),
    "claude-opus-5-5": (4.00, 20.00, 0.20, 5.00),
    "claude-opus-5": (5.00, 25.00, 0.50, 6.25),
    "claude-opus-4-8": (5.00, 25.00, 0.50, 6.25),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10, 2.50),
    "claude-haiku-5-5": (0.10, 0.50, 0.01, 0.125),
}
TOKEN_KINDS = ("input", "output", "cache_read", "cache_write")
_USAGE_FIELDS = {"input": "input_tokens", "output": "output_tokens",
                 "cache_read": "cache_read_input_tokens",
                 "cache_write": "cache_creation_input_tokens"}
# Outcomes are a fixed set so the metric's label cardinality stays bounded.
OUTCOMES = ("ok", "refusal", "max_tokens", "error")
LATENCY_BUCKETS = (0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 60.0, 120.0, 300.0)
MAX_SAMPLES = 10_000  # latency samples kept per (caller, model) for percentiles


def bare_model(model: str | None) -> str:
    """`anthropic.claude-opus-5-5`, `eu.anthropic.…` or an ARN -> `claude-opus-5-5`."""
    name = (model or "unknown").rsplit("/", 1)[-1]
    for prefix in sorted(_BEDROCK_IDS, key=len, reverse=True):
        if prefix != "arn:" and name.startswith(prefix):
            return name[len(prefix):]
    return name


def cost_usd(model: str, tokens: dict[str, int]) -> float | None:
    """Estimated cost at list price; None for a model without a price (never a guess)."""
    price = PRICES_USD_PER_MTOK.get(bare_model(model))
    if price is None:
        return None
    return sum(tokens.get(k, 0) * p for k, p in zip(TOKEN_KINDS, price, strict=True)) / 1e6


@dataclass
class Tally:
    calls: dict[str, int] = field(default_factory=lambda: dict.fromkeys(OUTCOMES, 0))
    tokens: dict[str, int] = field(default_factory=lambda: dict.fromkeys(TOKEN_KINDS, 0))
    cost_usd: float = 0.0
    unpriced_calls: int = 0  # answered calls whose model has no price: cost is a lower bound
    seconds_sum: float = 0.0
    buckets: list[int] = field(default_factory=lambda: [0] * len(LATENCY_BUCKETS))
    samples: list[float] = field(default_factory=list)

    @property
    def count(self) -> int:
        return sum(self.calls.values())

    def add(self, outcome: str, seconds: float, tokens: dict[str, int],
            cost: float | None) -> None:
        self.calls[outcome] += 1
        for k, v in tokens.items():
            self.tokens[k] += v
        if cost is not None:
            self.cost_usd += cost
        elif outcome != "error":
            self.unpriced_calls += 1
        self.seconds_sum += seconds
        for i, bound in enumerate(LATENCY_BUCKETS):
            if seconds <= bound:
                self.buckets[i] += 1
        if len(self.samples) < MAX_SAMPLES:
            self.samples.append(seconds)


def percentile(values: list[float], q: float) -> float | None:
    """Nearest-rank percentile (q in 0..1); None for no values."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))]


class Ledger:
    """Thread-safe totals per (caller, model)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tallies: dict[tuple[str, str], Tally] = {}

    def record(self, caller: str, model: str, outcome: str, seconds: float,
               tokens: dict[str, int]) -> None:
        if outcome not in OUTCOMES:
            raise ValueError(f"outcome {outcome!r}: expected one of {OUTCOMES}")
        model = bare_model(model)
        cost = cost_usd(model, tokens) if outcome != "error" else 0.0
        with self._lock:
            self._tallies.setdefault((caller, model), Tally()).add(outcome, seconds, tokens,
                                                                   cost)

    def snapshot(self) -> dict[tuple[str, str], Tally]:
        with self._lock:
            return {k: Tally(dict(t.calls), dict(t.tokens), t.cost_usd, t.unpriced_calls,
                             t.seconds_sum, list(t.buckets), list(t.samples))
                    for k, t in self._tallies.items()}

    def summary(self) -> dict[str, Any]:
        """JSON-ready totals: overall plus per caller/model (for eval reports and MLflow)."""
        tallies = self.snapshot()
        everything = [s for t in tallies.values() for s in t.samples]
        unpriced = sum(t.unpriced_calls for t in tallies.values())
        return {
            "calls": sum(t.count for t in tallies.values()),
            "errors": sum(t.calls["error"] for t in tallies.values()),
            "cost_usd": round(sum(t.cost_usd for t in tallies.values()), 6),
            "cost_is_lower_bound": unpriced > 0,
            "latency_p50_s": _round(percentile(everything, 0.50)),
            "latency_p95_s": _round(percentile(everything, 0.95)),
            "by_caller_model": {
                f"{caller}/{model}": {
                    "calls": dict(t.calls), "tokens": dict(t.tokens),
                    "cost_usd": round(t.cost_usd, 6), "unpriced_calls": t.unpriced_calls,
                    "latency_p50_s": _round(percentile(t.samples, 0.50)),
                    "latency_p95_s": _round(percentile(t.samples, 0.95)),
                } for (caller, model), t in sorted(tallies.items())},
        }


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, 3)


LEDGER = Ledger()
_captures: list[Ledger] = []
_captures_lock = threading.Lock()


@contextlib.contextmanager
def capture() -> Iterator[Ledger]:
    """Totals of just the calls made inside this block (one eval run), on top of `LEDGER`."""
    ledger = Ledger()
    with _captures_lock:
        _captures.append(ledger)
    try:
        yield ledger
    finally:
        with _captures_lock:
            _captures.remove(ledger)


@dataclass
class Observation:
    """One call in flight. `done(response)` records what came back; a call that raises, or
    never reaches `done`, counts as an error with no tokens."""
    model: str
    outcome: str = "error"
    tokens: dict[str, int] = field(default_factory=dict)
    seconds: float = 0.0

    def done(self, response: Any) -> Any:
        self.model = getattr(response, "model", None) or self.model
        stop = getattr(response, "stop_reason", None)
        self.outcome = stop if stop in ("refusal", "max_tokens") else "ok"
        usage = getattr(response, "usage", None)
        for kind, attr in _USAGE_FIELDS.items():
            value = getattr(usage, attr, None) if usage is not None else None
            if isinstance(value, int):
                self.tokens[kind] = value
        return response

    @property
    def cost_usd(self) -> float | None:
        return 0.0 if self.outcome == "error" else cost_usd(self.model, self.tokens)


@contextlib.contextmanager
def observe(caller: str, model: str) -> Iterator[Observation]:
    """Time one Claude call and record it under `caller` (a fixed name such as `agent`).

        with llm.observe("agent", self.model) as obs:
            response = obs.done(client.beta.messages.create(...))
    """
    obs = Observation(model=model)
    started = time.perf_counter()
    try:
        yield obs
    finally:
        obs.seconds = time.perf_counter() - started
        with _captures_lock:
            ledgers = [LEDGER, *_captures]
        for ledger in ledgers:
            ledger.record(caller, obs.model, obs.outcome, obs.seconds, obs.tokens)
