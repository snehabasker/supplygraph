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
"""

from __future__ import annotations

import contextlib
import os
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
