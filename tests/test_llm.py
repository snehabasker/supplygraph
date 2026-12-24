"""Provider switch (supplygraph/llm.py): Anthropic API vs Amazon Bedrock.

The Bedrock tests drive the SDK's real `AnthropicBedrockMantle` client - SigV4 signing and
the refusal-fallback middleware included - over an `httpx2.MockTransport`; nothing leaves
the machine.
"""

from __future__ import annotations

import json

import anthropic
import httpx2
import pytest
from typer.testing import CliRunner

from supplygraph import cli, llm
from supplygraph.er.adjudicate import ClaudeAdjudicator, MatchVerdict
from supplygraph.er.matcher import Candidate, Party
from supplygraph.extract.suppliers import ClaudeExtractor, FilerContext, PassageRelations
from supplygraph.extract.text import Passage

FALLBACK_ID = "anthropic.claude-opus-4-8"


@pytest.fixture
def bedrock_env(monkeypatch):
    monkeypatch.setenv("SUPPLYGRAPH_LLM_PROVIDER", "bedrock")
    monkeypatch.setenv("AWS_REGION", "eu-west-1")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIATESTTESTTESTTEST")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test-secret")
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    monkeypatch.delenv("AWS_SESSION_TOKEN", raising=False)
    monkeypatch.delenv("SUPPLYGRAPH_BEDROCK_FALLBACK_MODEL", raising=False)


def message(model: str, content: list[dict], stop: str = "end_turn") -> dict:
    return {"id": "msg_1", "type": "message", "role": "assistant", "model": model,
            "content": content, "stop_reason": stop, "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 5}}


class FakeBedrock:
    """Records each request; `respond(body)` returns the JSON message to send back."""

    def __init__(self, respond) -> None:
        self.respond = respond
        self.requests: list[dict] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        self.requests.append({"url": str(request.url), "headers": dict(request.headers),
                              "body": body})
        return httpx2.Response(200, json=self.respond(body))

    def client(self):
        return llm.make_client(llm.BEDROCK,
                               http_client=httpx2.Client(transport=httpx2.MockTransport(self)))

    @property
    def models(self) -> list[str]:
        return [r["body"]["model"] for r in self.requests]


# --- the switch itself ---------------------------------------------------------------------

def test_default_provider_is_the_anthropic_api(monkeypatch) -> None:
    monkeypatch.delenv("SUPPLYGRAPH_LLM_PROVIDER", raising=False)
    assert llm.provider() == llm.ANTHROPIC
    assert llm.model_id("claude-opus-5-5") == "claude-opus-5-5"
    assert llm.fallback_params() == {"betas": [llm.FALLBACK_BETA], "fallbacks": "default"}


def test_unknown_provider_fails_loudly(monkeypatch) -> None:
    monkeypatch.setenv("SUPPLYGRAPH_LLM_PROVIDER", "sagemaker")
    with pytest.raises(ValueError, match="SUPPLYGRAPH_LLM_PROVIDER"):
        llm.provider()


@pytest.mark.parametrize(("model", "expected"), [
    ("claude-opus-5-5", "anthropic.claude-opus-5-5"),
    ("anthropic.claude-opus-5-5", "anthropic.claude-opus-5-5"),  # never double-prefixed
    ("global.anthropic.claude-fable-5-2", "global.anthropic.claude-fable-5-2"),
    ("arn:aws:bedrock:eu-west-1:123:inference-profile/x", "arn:aws:bedrock:eu-west-1:123:"
                                                         "inference-profile/x"),
])
def test_bedrock_model_ids(model, expected) -> None:
    assert llm.model_id(model, llm.BEDROCK) == expected


def test_bedrock_sends_no_server_side_fallback() -> None:
    assert llm.fallback_params(llm.BEDROCK) == {}


def test_bedrock_without_a_region_is_a_clear_error(bedrock_env, monkeypatch) -> None:
    monkeypatch.delenv("AWS_REGION")
    monkeypatch.delenv("AWS_DEFAULT_REGION", raising=False)
    with pytest.raises(ValueError, match="AWS_REGION"):
        llm.make_client()


@pytest.mark.parametrize(("exc", "missing"), [
    (TypeError('"Could not resolve authentication method."'), True),
    (RuntimeError("Could not resolve AWS credentials from session"), True),
    (TypeError("unexpected keyword"), False),
    (RuntimeError("something else"), False),
])
def test_missing_credentials_recognises_both_sdks(exc, missing) -> None:
    assert llm.missing_credentials(exc) is missing


# --- over a fake Bedrock endpoint ----------------------------------------------------------

def test_bedrock_requests_are_signed_and_use_bedrock_ids(bedrock_env) -> None:
    verdict = {"same_entity": True, "confidence": 0.9, "reasoning": "Same name."}
    fake = FakeBedrock(lambda body: message(body["model"],
                                            [{"type": "text", "text": json.dumps(verdict)}]))
    party_l = Party("L1", ("Kama Trading House LLC",), frozenset({"RU"}))
    party_s = Party("S1", ("Kama Trading House",), frozenset({"RU"}))
    cand = Candidate("L1", "S1", 0.97, 0.97, "match", "Kama Trading House LLC",
                     "Kama Trading House", 3)
    adjudicator = ClaudeAdjudicator(client=fake.client())
    decision = adjudicator.adjudicate(party_l, party_s, cand)

    assert decision is not None and decision.is_match and decision.confidence == 0.9
    [req] = fake.requests
    assert req["url"].startswith("https://bedrock-mantle.eu-west-1.api.aws/")
    assert req["headers"]["authorization"].startswith("AWS4-HMAC-SHA256")
    assert req["body"]["model"] == "anthropic.claude-opus-5-5"
    assert "fallbacks" not in req["body"]  # Bedrock has none; the middleware does it
    assert req["body"]["output_config"]["effort"] == "medium"
    # Recorded under the bare model name, so API- and Bedrock-made verdicts share a cache.
    assert adjudicator.model == "claude-opus-5-5"


def test_bedrock_refusal_falls_back_on_the_client(bedrock_env) -> None:
    def respond(body):
        if body["model"] == "anthropic.claude-opus-5-5":
            return message(body["model"], [], stop="refusal")
        return message(body["model"], [{"type": "text", "text": json.dumps(
            {"relations": []})}])

    fake = FakeBedrock(respond)
    extractor = ClaudeExtractor(client=fake.client())
    parsed = extractor.classify(Passage("P1", "320193", "TSMC supplies us.", 0, 0),
                                FilerContext("320193", "Apple Inc."))
    assert isinstance(parsed, PassageRelations) and parsed.relations == []
    assert fake.models == ["anthropic.claude-opus-5-5", FALLBACK_ID]


def test_fallback_model_is_configurable(bedrock_env, monkeypatch) -> None:
    monkeypatch.setenv("SUPPLYGRAPH_BEDROCK_FALLBACK_MODEL", "claude-sonnet-5-5")
    fake = FakeBedrock(lambda body: message(body["model"], [], stop="refusal")
                       if body["model"].endswith("opus-5-5")
                       else message(body["model"], [{"type": "text", "text": "ok"}]))
    fake.client().beta.messages.create(model="anthropic.claude-opus-5-5", max_tokens=16,
                                       messages=[{"role": "user", "content": "x"}])
    assert fake.models[-1] == "anthropic.claude-sonnet-5-5"


def test_cli_names_aws_credentials_when_bedrock_has_none(bedrock_env, monkeypatch,
                                                         raw_data_dir) -> None:
    from supplygraph import pipeline
    from supplygraph.config import load_settings

    monkeypatch.setenv("SUPPLYGRAPH_DATA_DIR", str(raw_data_dir))
    pipeline.build(load_settings())

    def no_creds(*_a, **_k):
        raise RuntimeError("Could not resolve AWS credentials from session")

    class Unsigned:
        class beta:
            class messages:
                create = staticmethod(no_creds)

    monkeypatch.setattr(llm, "make_client", lambda *_a, **_k: Unsigned())
    out = CliRunner().invoke(cli.app, ["ask", "anything"])
    assert out.exit_code == 2 and "AWS_REGION" in out.output and "Traceback" not in out.output


def test_anthropic_provider_still_builds_the_api_client(monkeypatch) -> None:
    monkeypatch.delenv("SUPPLYGRAPH_LLM_PROVIDER", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    assert type(llm.make_client()) is anthropic.Anthropic


def test_judge_and_extractor_accept_parse_on_bedrock(bedrock_env) -> None:
    """`messages.parse` (structured output) goes through the Bedrock client unchanged."""
    fake = FakeBedrock(lambda body: message(body["model"], [{"type": "text", "text": json.dumps(
        {"same_entity": False, "confidence": 0.2, "reasoning": "Different country."})}]))
    client = fake.client()
    response = client.beta.messages.parse(
        model=llm.model_id("claude-opus-5-5"), max_tokens=64, output_format=MatchVerdict,
        messages=[{"role": "user", "content": "x"}])
    assert response.parsed_output.same_entity is False
    assert fake.requests[0]["body"]["output_config"]["format"]["type"] == "json_schema"


def test_bedrock_calls_are_recorded_under_the_bare_name_of_the_model_that_answered(
        bedrock_env, monkeypatch) -> None:
    ledger = llm.Ledger()
    monkeypatch.setattr(llm, "LEDGER", ledger)

    def respond(body):  # Opus 5.5 declines; the client-side fallback (Opus 4.8) answers
        if body["model"] == "anthropic.claude-opus-5-5":
            return message(body["model"], [], stop="refusal")
        return message(body["model"], [{"type": "text", "text": json.dumps(
            {"relations": []})}])

    ClaudeExtractor(client=FakeBedrock(respond).client()).classify(
        Passage("P1", "320193", "TSMC supplies us.", 0, 0), FilerContext("320193", "Apple Inc."))
    ok = FakeBedrock(lambda body: message(body["model"], [{"type": "text", "text": json.dumps(
        {"same_entity": True, "confidence": 0.9, "reasoning": "same"})}]))
    ClaudeAdjudicator(client=ok.client()).adjudicate(
        Party("L1", ("Kama Trading House LLC",), frozenset({"RU"})),
        Party("S1", ("Kama Trading House",), frozenset({"RU"})),
        Candidate("L1", "S1", 0.97, 0.97, "match", "Kama Trading House LLC",
                  "Kama Trading House", 3))

    tallies = ledger.snapshot()
    assert set(tallies) == {("extract", "claude-opus-4-8"), ("er_adjudicate", "claude-opus-5-5")}
    assert tallies[("extract", "claude-opus-4-8")].calls["ok"] == 1
    assert tallies[("er_adjudicate", "claude-opus-5-5")].tokens["input"] == 10
