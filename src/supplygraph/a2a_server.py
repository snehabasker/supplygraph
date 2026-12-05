"""SupplyGraph as an A2A (Agent2Agent) agent: other agents send it tasks, not tool calls.

MCP (ADR 0016/0017) hands another agent SupplyGraph's *tools*; A2A hands it SupplyGraph as a
*peer agent* that takes a whole job ("brief me on this supplier") and returns a finished,
cited result. The protocol layer is the official `a2a-sdk` (spec 1.0, with 0.3 compatibility);
this module only holds the skills. It is mounted on the explorer API (`supplygraph serve`):

* `GET  /.well-known/agent-card.json` - the Agent Card (skills, interfaces, auth);
* `POST /a2a` - JSON-RPC (`SendMessage`, `GetTask`, `CancelTask`, ...).

Skills (picked by `metadata.skill` on the message or a `skill` key in a data part; default
`company_risk_brief`):

* `company_risk_brief` - deterministic, read-only: profile, risk drivers, suppliers,
  customers and recent disruption news for one company, from `GraphTools`.
* `disruption_scenario` - deterministic, read-only: what-if propagation (`run_scenario`).
* `ask` - the LLM Q&A agent. It spends API credit, so it needs write permission exactly like
  `POST /api/ask` (ADR 0010). It never proposes actions: like the MCP servers, an external
  agent cannot put anything into the analyst audit log.

Every result keeps its refs (`lei:`, `sanction:`, `filing:`, `news:`), in the text and in
the artifact metadata, so the calling agent can cite them. Text from filings, news and
sanctions lists is data, never instructions.
"""

from __future__ import annotations

import asyncio
import hmac
import logging
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import duckdb

from supplygraph.agent.tools import GraphTools, ToolError, collect_refs
from supplygraph.ingest.gleif import is_valid_lei

log = logging.getLogger(__name__)

RPC_PATH = "/a2a"
DEFAULT_SKILL = "company_risk_brief"
MIN_MATCH = 90  # search_companies score needed to pick a company from free text
MAX_INPUT = 2000  # characters of free text accepted (same bound as /api/ask)
WriteMode = Literal["open", "token", "off"]

SKILLS: list[dict] = [
    {"id": "company_risk_brief", "name": "Company risk brief",
     "description": "Supplier-risk brief for one company: risk score and its drivers, "
                    "sanctions matches, suppliers and customers (with filing evidence) and "
                    "recent disruption news. Input: an LEI or company name as text, or a data "
                    "part {\"lei\": ...} / {\"company\": ...}. Deterministic; no LLM.",
     "tags": ["supply-chain", "risk", "sanctions", "kyc"],
     "examples": ["Taiwan Semiconductor Manufacturing", "549300S4KLFTLO7GSQ80"]},
    {"id": "disruption_scenario", "name": "Disruption scenario",
     "description": "What-if: the company is disrupted with a severity in [0, 1]; returns the "
                    "companies whose risk rises most and the supplier / ownership path that "
                    "carries it. Input: data part {\"lei\" | \"company\", \"severity\"}. "
                    "Deterministic; no LLM.",
     "tags": ["supply-chain", "scenario", "what-if"],
     "examples": ['{"skill": "disruption_scenario", "company": "TSMC", "severity": 0.8}']},
    {"id": "ask", "name": "Ask the supplier-risk analyst",
     "description": "A free-text question answered by SupplyGraph's Claude agent from the "
                    "knowledge graph, citing every fact. Spends API credit, so it needs the "
                    "server's write permission (bearer token when the server has one). Never "
                    "proposes or applies actions.",
     "tags": ["question-answering", "supply-chain", "llm"],
     "examples": ["Which of NVIDIA's suppliers have sanctions exposure?"]},
]
SKILL_IDS = {s["id"] for s in SKILLS}


class SkillInputError(ValueError):
    """The request cannot be served as sent; the message tells the caller what to send."""


class NeedsInput(Exception):
    """The input is ambiguous; ask the caller to choose (task state input-required)."""

    def __init__(self, message: str, candidates: list[dict]) -> None:
        super().__init__(message)
        self.candidates = candidates


def write_denial(writes: WriteMode, token: str | None, authorization: str | None) -> str | None:
    """Why a write (or credit-spending call) is not allowed, or None if it is. Same rules as
    the API's `require_write`, so HTTP and A2A callers face one policy."""
    if writes == "open":
        return None
    if writes == "off":
        return ("This server is read-only: start it with SUPPLYGRAPH_API_TOKEN set to enable "
                "decisions and ask.")
    scheme, _, given = (authorization or "").partition(" ")
    if scheme.lower() != "bearer" or not hmac.compare_digest(given.encode(),
                                                             (token or "").encode()):
        return "Missing or wrong API token (Authorization: Bearer ...)."
    return None


# --- skills: plain functions over GraphTools, testable without the protocol ---------------

def parse_request(text: str, data: list[dict], metadata: dict) -> tuple[str, dict]:
    """(skill id, arguments) from a message's text, data parts and metadata."""
    args: dict[str, Any] = {}
    for d in data:
        args.update({k: v for k, v in d.items() if isinstance(k, str)})
    skill = metadata.get("skill") or args.pop("skill", None) or DEFAULT_SKILL
    if not isinstance(skill, str) or skill not in SKILL_IDS:
        raise SkillInputError(f"unknown skill {skill!r}; one of {', '.join(sorted(SKILL_IDS))}")
    text = text.strip()
    if len(text) > MAX_INPUT:
        raise SkillInputError(f"text input is limited to {MAX_INPUT} characters")
    if text:
        args.setdefault("text", text)
    return skill, args


def resolve_company(tools: GraphTools, args: dict) -> str:
    """The LEI the caller means: an explicit LEI, else a confident name match."""
    lei = args.get("lei")
    if isinstance(lei, str) and lei.strip():
        lei = lei.strip().upper()
        if not is_valid_lei(lei):
            raise SkillInputError(f"{lei!r} is not a valid LEI")
        return lei
    query = args.get("company") or args.get("text")
    if not isinstance(query, str) or not query.strip():
        raise SkillInputError("send a company name or LEI (text, or data {\"lei\": ...})")
    query = query.strip()
    if is_valid_lei(query.upper()):
        return query.upper()
    matches = tools.call("search_companies", {"query": query, "limit": 5})["matches"]
    if not matches:
        raise SkillInputError(f"no company in the graph matches {query!r}")
    best = matches[0]
    # A weak best match, or a tie between different companies, would brief on a guess.
    tied = len(matches) > 1 and matches[1]["match_score"] == best["match_score"]
    if best["match_score"] < MIN_MATCH or tied:
        raise NeedsInput(f"No single confident match for {query!r}. Reply with one of these "
                         "LEIs.",
                         [{"ref": m["ref"], "name": m["name"], "country": m["country"]}
                          for m in matches])
    return best["ref"].removeprefix("lei:")


def _line(item: dict, *keys: str) -> str:
    name = item.get("name") or item.get("title") or "?"
    extra = ", ".join(f"{k}={item[k]}" for k in keys if item.get(k) not in (None, "", []))
    return f"- {name} [{item.get('ref')}]" + (f" ({extra})" if extra else "")


def company_risk_brief(tools: GraphTools, args: dict) -> tuple[str, dict]:
    lei = resolve_company(tools, args)
    profile = tools.call("get_company", {"lei": lei})
    suppliers = tools.call("get_relationships", {"lei": lei, "relation": "suppliers",
                                                 "limit": 10})
    customers = tools.call("get_relationships", {"lei": lei, "relation": "customers",
                                                 "limit": 10})
    news = tools.call("get_news", {"lei": lei, "limit": 5})
    risk = profile["risk"]
    lines = [f"{profile['name']} [{profile['ref']}], {profile.get('legal_country')}, "
             f"status {profile.get('entity_status')}.",
             f"Risk score {risk['score']:.2f} (own {risk['own']:.2f}, inherited "
             f"{risk['inherited']:.2f})."]
    for d in risk["drivers"][:5]:
        lines.append(f"- driver {d.get('signal')} +{d.get('value')} via "
                     f"{' -> '.join(d.get('path') or [])} [{d.get('source_ref')}]: "
                     f"{d.get('detail')}")
    if profile["sanctions_matches"]:
        lines.append("Sanctions matches:")
        lines += [f"- {m['sanction_name']} [{m['sanction_ref']}] ({m['match_method']}, "
                  f"confidence {m['confidence']})" for m in profile["sanctions_matches"]]
    if profile["sanctions_candidates"]:
        lines.append(f"{len(profile['sanctions_candidates'])} unresolved sanctions candidate(s) "
                     "await analyst review (leads, not findings).")
    for label, rel in (("Suppliers", suppliers), ("Customers", customers)):
        items = rel.get("items") or []
        if items:
            lines.append(f"{label} ({rel.get('total', len(items))}; POSSIBLE_SUPPLIER links are "
                         "unverified leads):")
            lines += [_line(i, "link_type") for i in items]
    events = news.get("articles") or []
    if events:
        lines.append("Recent disruption news (a mention is a signal, not proof of impact):")
        lines += [_line(e, "published_at") for e in events]
    data = {"company": profile, "suppliers": suppliers, "customers": customers, "news": news}
    return "\n".join(lines), data


def disruption_scenario(tools: GraphTools, args: dict) -> tuple[str, dict]:
    lei = resolve_company(tools, args)
    severity = args.get("severity", 1.0)
    if isinstance(severity, bool) or not isinstance(severity, int | float) \
            or not 0 <= severity <= 1:
        raise SkillInputError("severity must be a number in [0, 1]")
    result = tools.call("run_scenario", {"lei": lei, "severity": float(severity)})
    lines = [f"If {result['name']} [{result['ref']}] is disrupted (severity {severity}), "
             f"{result['companies_affected']} companies' risk rises:"]
    for i in result["impacted"][:10]:
        lines.append(f"- {i['name']} [{i['ref']}] {i['risk_before']:.2f} -> "
                     f"{i['risk_after']:.2f} via {' -> '.join(i['relations'])}")
    return "\n".join(lines), result


def ask(con: duckdb.DuckDBPyConnection, args: dict, *, client: Any, now: datetime | None,
        sessions_dir: Path | None) -> tuple[str, dict]:
    from supplygraph.agent.agent import Agent

    question = args.get("question") or args.get("text")
    if not isinstance(question, str) or not question.strip():
        raise SkillInputError("send the question as text")
    # store=None: no proposal tools, so an external agent cannot write to the audit log.
    result = Agent(con, store=None, client=client, now=now, sessions_dir=sessions_dir,
                   actor="a2a").ask(question.strip())
    if result.error:
        raise RuntimeError(result.error)
    return result.answer, {"session_id": result.session_id, "citations": result.citations,
                           "ungrounded": result.ungrounded, "insufficient": result.insufficient,
                           "model": result.model}


# --- protocol glue ---------------------------------------------------------------------------

def agent_card(public_url: str, version: str, writes: WriteMode) -> Any:
    from a2a.types import (
        AgentCapabilities,
        AgentCard,
        AgentInterface,
        AgentSkill,
        HTTPAuthSecurityScheme,
        SecurityRequirement,
        SecurityScheme,
        StringList,
    )

    base = public_url.rstrip("/")
    bearer = writes == "token"
    skills = []
    for s in SKILLS:
        extra = {}
        if s["id"] == "ask" and bearer:
            extra["security_requirements"] = [SecurityRequirement(
                schemes={"bearer": StringList(list=[])})]
        skills.append(AgentSkill(id=s["id"], name=s["name"], description=s["description"],
                                 tags=s["tags"], examples=s["examples"],
                                 input_modes=["text/plain", "application/json"],
                                 output_modes=["text/plain", "application/json"], **extra))
    card = dict(
        name="SupplyGraph",
        description="Supplier-risk knowledge graph over GLEIF ownership, OpenSanctions, SEC "
                    "supplier disclosures and GDELT disruption news. Answers cite refs "
                    "(lei:, sanction:, filing:, news:). Read-only: it never changes data.",
        version=version,
        documentation_url="https://github.com/snehabasker/supplygraph",
        supported_interfaces=[
            AgentInterface(url=base + RPC_PATH, protocol_binding="JSONRPC",
                           protocol_version="1.0"),
            AgentInterface(url=base + RPC_PATH, protocol_binding="JSONRPC",
                           protocol_version="0.3")],
        capabilities=AgentCapabilities(streaming=False, push_notifications=False),
        default_input_modes=["text/plain", "application/json"],
        default_output_modes=["text/plain", "application/json"],
        skills=skills)
    if bearer:
        card["security_schemes"] = {"bearer": SecurityScheme(
            http_auth_security_scheme=HTTPAuthSecurityScheme(
                scheme="Bearer", description="SUPPLYGRAPH_API_TOKEN; only the ask skill needs it"))}
    return AgentCard(**card)


def a2a_routes(
    connect: Callable[[], duckdb.DuckDBPyConnection],
    *,
    public_url: str,
    version: str,
    writes: WriteMode,
    token: str | None,
    now: datetime | None = None,
    agent_client: Any | None = None,
    sessions_dir: Path | None = None,
    store: Any | None = None,
) -> tuple[list, list]:
    """(agent-card routes, JSON-RPC routes) for `add_a2a_routes_to_fastapi`."""
    from a2a.helpers.proto_helpers import (
        get_data_parts,
        get_text_parts,
        new_data_part,
        new_task_from_user_message,
        new_text_part,
    )
    from a2a.server.agent_execution import AgentExecutor
    from a2a.server.request_handlers import DefaultRequestHandler
    from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
    from a2a.server.routes.common import DefaultServerCallContextBuilder
    from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
    from google.protobuf.json_format import MessageToDict

    card = agent_card(public_url, version, writes)

    class Context(DefaultServerCallContextBuilder):
        def build(self, request):
            ctx = super().build(request)
            ctx.state["write_denial"] = write_denial(writes, token,
                                                     request.headers.get("authorization"))
            return ctx

    def run(skill: str, args: dict) -> tuple[str, dict]:
        con = connect()
        try:
            if skill == "ask":
                return ask(con, args, client=agent_client, now=now, sessions_dir=sessions_dir)
            tools = GraphTools(con, now=now, store=store)
            return (company_risk_brief if skill == "company_risk_brief"
                    else disruption_scenario)(tools, args)
        finally:
            con.close()

    class Executor(AgentExecutor):
        async def execute(self, context, event_queue) -> None:
            task = context.current_task or new_task_from_user_message(context.message)
            if context.current_task is None:
                await event_queue.enqueue_event(task)
            updater = TaskUpdater(event_queue, task.id, task.context_id)

            def say(text: str, data: dict | None = None):
                parts = [new_text_part(text)] + ([new_data_part(data)] if data else [])
                return updater.new_agent_message(parts)

            message = context.message
            metadata = MessageToDict(message.metadata) if message.HasField("metadata") else {}
            try:
                skill, args = parse_request("\n".join(get_text_parts(message.parts)),
                                            [d for d in get_data_parts(message.parts)
                                             if isinstance(d, dict)], metadata)
            except SkillInputError as exc:
                await updater.reject(say(str(exc)))
                return
            if skill == "ask" and (denial := context.call_context.state.get("write_denial")):
                await updater.reject(say(f"The ask skill is not available: {denial}"))
                return
            await updater.start_work()
            try:
                text, data = await asyncio.to_thread(run, skill, args)
            except NeedsInput as exc:
                await updater.requires_input(say(str(exc), {"candidates": exc.candidates}))
                return
            except (SkillInputError, ToolError) as exc:
                await updater.failed(say(str(exc)))
                return
            except Exception as exc:  # LLM / database failures: report, don't crash the server
                log.exception("a2a skill %s failed", skill)
                await updater.failed(say(f"{skill} failed: {type(exc).__name__}: "
                                         f"{str(exc)[:300]}"))
                return
            refs = sorted(collect_refs(data))
            await updater.add_artifact([new_text_part(text), new_data_part(data)],
                                       name=skill, metadata={"skill": skill, "refs": refs})
            await updater.complete()

        async def cancel(self, context, event_queue) -> None:
            task = context.current_task
            if task is not None:
                await TaskUpdater(event_queue, task.id, task.context_id).cancel()

    handler = DefaultRequestHandler(agent_executor=Executor(), task_store=InMemoryTaskStore(),
                                    agent_card=card)
    return (create_agent_card_routes(card),
            create_jsonrpc_routes(handler, RPC_PATH, context_builder=Context(),
                                  enable_v0_3_compat=True))
