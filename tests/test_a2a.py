"""A2A agent (M14): Agent Card, skills over JSON-RPC, the write policy for `ask`, 0.3 compat."""

from __future__ import annotations

import itertools
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from supplygraph.a2a_server import (
    MAX_INPUT,
    SkillInputError,
    parse_request,
    write_denial,
)
from supplygraph.agent.evaluate import load_fixture
from supplygraph.api.app import create_app


class FakeClient:
    """Scripted stand-in for anthropic.Anthropic (as in test_agent)."""

    def __init__(self, script: list) -> None:
        self.script = list(script)
        self.requests: list[dict] = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append({**kwargs, "messages": list(kwargs["messages"])})
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def text(t: str) -> SimpleNamespace:
    return SimpleNamespace(type="text", text=t)


def tool_use(name: str, args: dict, tid: str = "t1") -> SimpleNamespace:
    return SimpleNamespace(type="tool_use", name=name, input=args, id=tid)


def reply(*blocks) -> SimpleNamespace:
    stop = "tool_use" if any(b.type == "tool_use" for b in blocks) else "end_turn"
    return SimpleNamespace(content=list(blocks), stop_reason=stop, model="fake-model",
                           usage=SimpleNamespace(input_tokens=100, output_tokens=20,
                                                 cache_read_input_tokens=0))


EVAL_DIR = Path(__file__).resolve().parents[1] / "eval" / "agent"
TSMC = "549300KB6NK5SBD14S87"
NVIDIA = "549300S4KLFTLO7GSQ80"
ROSNEFT = "253400JT3MQWNDKMJE44"
V1 = {"A2A-Version": "1.0"}
_ids = itertools.count()


@pytest.fixture(scope="module")
def graph():
    con, now = load_fixture(EVAL_DIR / "fixture")
    yield con, now
    con.close()


def make_client(graph, tmp_path, **kw) -> TestClient:
    con, now = graph
    app = create_app(con.cursor, tmp_path / "events.jsonl", now=now,
                     public_url="https://sg.example.org", **kw)
    return TestClient(app)


@pytest.fixture
def client(graph, tmp_path) -> TestClient:
    return make_client(graph, tmp_path)


def send(client: TestClient, *parts: dict, skill: str | None = None, task_id: str | None = None,
         headers: dict | None = None) -> dict:
    message = {"messageId": f"m{next(_ids)}", "role": "ROLE_USER", "parts": list(parts)}
    if skill:
        message["metadata"] = {"skill": skill}
    if task_id:
        message["taskId"] = task_id
    r = client.post("/a2a", headers={**V1, **(headers or {})},
                    json={"jsonrpc": "2.0", "id": 1, "method": "SendMessage",
                          "params": {"message": message}})
    assert r.status_code == 200, r.text
    return r.json()


def task_of(response: dict) -> dict:
    assert "error" not in response, response
    return response["result"]["task"]


def status_text(task: dict) -> str:
    return " ".join(p.get("text", "") for p in task["status"]["message"]["parts"])


# --- Agent Card ------------------------------------------------------------------------------

def test_agent_card_lists_skills_and_interfaces(client) -> None:
    card = client.get("/.well-known/agent-card.json").json()
    assert card["name"] == "SupplyGraph"
    assert {s["id"] for s in card["skills"]} == {"company_risk_brief", "disruption_scenario",
                                                 "ask"}
    assert [(i["url"], i["protocolVersion"]) for i in card["supportedInterfaces"]] == [
        ("https://sg.example.org/a2a", "1.0"), ("https://sg.example.org/a2a", "0.3")]
    # Writes open on localhost: no auth advertised.
    assert "securitySchemes" not in card


def test_agent_card_advertises_bearer_only_for_ask_in_token_mode(graph, tmp_path) -> None:
    card = make_client(graph, tmp_path, writes="token", token="s3cret").get(
        "/.well-known/agent-card.json").json()
    assert card["securitySchemes"]["bearer"]["httpAuthSecurityScheme"]["scheme"] == "Bearer"
    secured = {s["id"] for s in card["skills"] if s.get("securityRequirements")}
    assert secured == {"ask"}
    assert "s3cret" not in str(card)


def test_a2a_routes_win_over_the_spa_fallback(graph, tmp_path) -> None:
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<html>app</html>", encoding="utf-8")
    c = make_client(graph, tmp_path, static_dir=dist)
    assert c.get("/.well-known/agent-card.json").json()["name"] == "SupplyGraph"


def test_a2a_can_be_turned_off(graph, tmp_path) -> None:
    c = make_client(graph, tmp_path, a2a=False)
    assert c.get("/.well-known/agent-card.json").status_code == 404


# --- deterministic skills ----------------------------------------------------------------------

def test_risk_brief_from_a_company_name(client) -> None:
    task = task_of(send(client, {"text": "Taiwan Semiconductor Manufacturing"}))
    assert task["status"]["state"] == "TASK_STATE_COMPLETED"
    [artifact] = task["artifacts"]
    assert artifact["name"] == "company_risk_brief"
    brief = artifact["parts"][0]["text"]
    assert f"[lei:{TSMC}]" in brief and "Risk score" in brief
    assert f"lei:{TSMC}" in artifact["metadata"]["refs"]
    assert artifact["parts"][1]["data"]["company"]["ref"] == f"lei:{TSMC}"


def test_risk_brief_cites_sanctions_suppliers_and_news(client) -> None:
    task = task_of(send(client, {"data": {"lei": ROSNEFT}}))
    brief = task["artifacts"][0]["parts"][0]["text"]
    assert "LEI_IDENTIFIER" in brief and "[sanction:NK-nq68oAyhLJDTxPnYfQq8Vg]" in brief
    nvidia = task_of(send(client, {"text": NVIDIA}))["artifacts"][0]
    text_ = nvidia["parts"][0]["text"]
    assert "Suppliers (7" in text_ and "unverified leads" in text_
    assert any(r.startswith("news:") for r in nvidia["metadata"]["refs"])
    assert any(r.startswith("filing:") for r in nvidia["metadata"]["refs"])


def test_scenario_skill_with_severity(client) -> None:
    task = task_of(send(client, {"data": {"skill": "disruption_scenario", "lei": TSMC,
                                          "severity": 0.5}}))
    assert task["status"]["state"] == "TASK_STATE_COMPLETED"
    result = task["artifacts"][0]["parts"][1]["data"]
    assert result["severity"] == 0.5 and result["companies_affected"] > 0
    assert "INTEL CORPORATION" in task["artifacts"][0]["parts"][0]["text"]


@pytest.mark.parametrize("severity", [1.5, -0.1, "high", True])
def test_scenario_rejects_bad_severity(client, severity) -> None:
    task = task_of(send(client, {"data": {"lei": TSMC, "severity": severity}},
                        skill="disruption_scenario"))
    assert task["status"]["state"] == "TASK_STATE_FAILED"
    assert "severity must be a number in [0, 1]" in status_text(task)


@pytest.mark.parametrize("query", [
    "Nvidea",  # best match scores 83 (< MIN_MATCH)
    "semiconductor holdings group",  # TSMC and ASE tie at 99: picking one would be a guess
])
def test_ambiguous_name_asks_for_input_then_resumes(client, query) -> None:
    task = task_of(send(client, {"text": query}))
    assert task["status"]["state"] == "TASK_STATE_INPUT_REQUIRED"
    candidates = task["status"]["message"]["parts"][1]["data"]["candidates"]
    assert candidates and all(c["ref"].startswith("lei:") for c in candidates)
    # The caller answers on the same task with one of the LEIs.
    lei = candidates[0]["ref"].removeprefix("lei:")
    done = task_of(send(client, {"text": lei}, task_id=task["id"]))
    assert done["id"] == task["id"] and done["status"]["state"] == "TASK_STATE_COMPLETED"


def test_bad_input_fails_with_a_reason_and_the_server_stays_up(client) -> None:
    bad_lei = task_of(send(client, {"data": {"lei": "NOT-A-LEI"}}))
    assert bad_lei["status"]["state"] == "TASK_STATE_FAILED"
    assert "not a valid LEI" in status_text(bad_lei)
    unknown = task_of(send(client, {"text": "TSMC"}, skill="delete_everything"))
    assert unknown["status"]["state"] == "TASK_STATE_REJECTED"
    assert "unknown skill" in status_text(unknown)
    nothing = task_of(send(client, {"data": {}}))
    assert nothing["status"]["state"] == "TASK_STATE_FAILED"
    assert client.get("/.well-known/agent-card.json").status_code == 200


def test_get_task_and_unknown_task(client) -> None:
    task = task_of(send(client, {"text": TSMC}))
    got = client.post("/a2a", headers=V1, json={"jsonrpc": "2.0", "id": 2, "method": "GetTask",
                                                "params": {"id": task["id"]}}).json()
    assert got["result"]["status"]["state"] == "TASK_STATE_COMPLETED"
    missing = client.post("/a2a", headers=V1, json={"jsonrpc": "2.0", "id": 3,
                                                    "method": "GetTask",
                                                    "params": {"id": "no-such-task"}}).json()
    assert missing["error"]["code"] == -32001


def test_v0_3_clients_are_served(client) -> None:
    r = client.post("/a2a", json={"jsonrpc": "2.0", "id": 1, "method": "message/send",
                                  "params": {"message": {
                                      "kind": "message", "messageId": "old-1", "role": "user",
                                      "parts": [{"kind": "text", "text": TSMC}]}}}).json()
    assert r["result"]["status"]["state"] == "completed"
    assert f"lei:{TSMC}" in r["result"]["artifacts"][0]["parts"][0]["text"]


# --- ask: the LLM skill follows the API's write policy -------------------------------------

def test_ask_is_rejected_on_a_read_only_server(graph, tmp_path) -> None:
    c = make_client(graph, tmp_path, writes="off")
    task = task_of(send(c, {"text": "Who supplies NVIDIA?"}, skill="ask"))
    assert task["status"]["state"] == "TASK_STATE_REJECTED"
    assert "read-only" in status_text(task)
    # Read-only skills still work there.
    assert task_of(send(c, {"text": TSMC}))["status"]["state"] == "TASK_STATE_COMPLETED"


def test_ask_needs_the_token_in_token_mode(graph, tmp_path) -> None:
    fake = FakeClient([reply(text(f"TSMC is a Taiwanese foundry [lei:{TSMC}]."))])
    c = make_client(graph, tmp_path, writes="token", token="s3cret", agent_client=fake)
    for headers in ({}, {"Authorization": "Bearer wrong"}):
        task = task_of(send(c, {"text": "What is TSMC?"}, skill="ask", headers=headers))
        assert task["status"]["state"] == "TASK_STATE_REJECTED"
        assert "token" in status_text(task)
    assert fake.requests == []  # no credit spent on a rejected call


def test_ask_answers_with_citations_and_cannot_propose(graph, tmp_path) -> None:
    fake = FakeClient([
        reply(tool_use("get_company", {"lei": TSMC})),
        reply(text(f"TSMC [lei:{TSMC}] has no sanctions matches.")),
    ])
    c = make_client(graph, tmp_path, writes="token", token="s3cret", agent_client=fake)
    task = task_of(send(c, {"text": "Is TSMC sanctioned?"}, skill="ask",
                        headers={"Authorization": "Bearer s3cret"}))
    assert task["status"]["state"] == "TASK_STATE_COMPLETED", task
    artifact = task["artifacts"][0]
    assert artifact["parts"][0]["text"].startswith("TSMC")
    assert artifact["parts"][1]["data"]["citations"] == [f"lei:{TSMC}"]
    offered = {t["name"] for t in fake.requests[0]["tools"]}
    assert offered and not any(n.startswith("propose") for n in offered)
    assert not (tmp_path / "events.jsonl").exists()  # nothing reached the audit log


def test_ask_failure_is_a_failed_task(graph, tmp_path) -> None:
    fake = FakeClient([RuntimeError("upstream exploded")])
    c = make_client(graph, tmp_path, agent_client=fake)
    task = task_of(send(c, {"text": "Is TSMC sanctioned?"}, skill="ask"))
    assert task["status"]["state"] == "TASK_STATE_FAILED"
    assert "ask failed" in status_text(task)


# --- pure functions ------------------------------------------------------------------------

def test_parse_request_routing_and_limits() -> None:
    assert parse_request("TSMC", [], {}) == ("company_risk_brief", {"text": "TSMC"})
    assert parse_request("", [{"skill": "disruption_scenario", "lei": TSMC}], {}) == (
        "disruption_scenario", {"lei": TSMC})
    # Metadata wins over a data part's skill.
    assert parse_request("q", [{"skill": "ask"}], {"skill": "company_risk_brief"})[0] == \
        "company_risk_brief"
    with pytest.raises(SkillInputError, match="limited"):
        parse_request("x" * (MAX_INPUT + 1), [], {})
    with pytest.raises(SkillInputError, match="unknown skill"):
        parse_request("x", [], {"skill": 3})


def test_write_denial_matches_the_api_policy() -> None:
    assert write_denial("open", None, None) is None
    assert "read-only" in write_denial("off", None, "Bearer anything")
    assert write_denial("token", "t", "Bearer t") is None
    assert write_denial("token", "t", "bearer t") is None
    assert "token" in write_denial("token", "t", "Bearer t2")
    assert "token" in write_denial("token", "t", "Basic t")
    assert "token" in write_denial("token", "t", None)
