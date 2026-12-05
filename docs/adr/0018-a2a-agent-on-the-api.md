# 0018. SupplyGraph is also an A2A agent, served by the API

**Status:** Accepted (M14). Adds to [0016](0016-agent-path-tools-on-neo4j-and-mcp.md) and
[0017](0017-typescript-mcp-server-over-http-api.md); follows [0010](0010-api-write-protection-modes.md).

## Context
MCP gives another agent SupplyGraph's *tools*: the caller plans the calls, joins the results
and writes the answer. Multi-agent systems (a procurement agent, a compliance agent) increasingly
delegate whole jobs to peer agents instead, over the Agent2Agent protocol (A2A, Linux
Foundation; spec 1.0). For those callers, "give me a risk brief on this supplier" should be
one task with one cited result.

## Decision
- **A2A on the existing API process** (`supplygraph serve`): the Agent Card at
  `/.well-known/agent-card.json`, JSON-RPC at `/a2a`. No second server, deployment or port.
  `--public-url` / `SUPPLYGRAPH_PUBLIC_URL` sets the URL the card advertises.
- **The official `a2a-sdk`** (1.4, spec 1.0) does the protocol: task store, states, errors,
  version negotiation. `a2a_server.py` holds only the skills. 0.3 clients are served on the
  same endpoint (SDK compatibility mode) because much of the ecosystem still speaks 0.3.
- **Three skills.** `company_risk_brief` and `disruption_scenario` are deterministic
  compositions of `GraphTools` calls: no LLM, no credit, the same answers as the UI and both
  MCP servers. `ask` runs the Claude agent.
- **One write policy.** `ask` spends API credit, so it is allowed exactly when
  `POST /api/ask` is: `write_denial()` is shared by `require_write` and the A2A executor.
  The JSON-RPC endpoint itself stays open for the read-only skills; a denied `ask` is a
  `rejected` task with the reason. In token mode the card declares a bearer scheme on the
  `ask` skill only.
- **No proposals.** `ask` runs the agent without an action store, like the MCP servers: an
  external agent cannot put anything into the analyst audit log (ADR 0009).
- **Ambiguity is a question, not a guess.** A company name with a weak best match, or a tie
  between different companies, ends in `input-required` with the candidate LEIs; the caller
  answers on the same task. (Found while testing: "semiconductor holdings group" ties TSMC
  and ASE at 99.)
- **Refs survive.** Every artifact carries the brief as text (refs inline), the tool output as
  a data part and `metadata.refs`, so the calling agent can cite.

## Consequences
- Tasks live in the SDK's in-memory store: lost on restart, per replica, unbounded. Fine for
  one API replica and request/response use; streaming, push notifications and a shared task
  store (the SDK has a database store) are follow-ups if callers need long-running tasks.
- `a2a-sdk[http-server]` joins the `ui` extra, so the image grows by the SDK and protobuf.
- Skill descriptions are hand-written in `a2a_server.SKILLS`, outside the prompt lock
  (ADR 0013), as the TypeScript MCP tool descriptions are.
