# 0017. A TypeScript MCP server wraps the read-only HTTP API

**Status:** Accepted (M13). Adds to [0016](0016-agent-path-tools-on-neo4j-and-mcp.md); the
Python stdio server stays.

## Context
`supplygraph mcp` (ADR 0016) runs as a local Python process with direct access to the warehouse
file. That suits a developer's machine. It does not suit an MCP client that should reach a
deployed SupplyGraph (the Helm release), or a host that has Node but not the Python package, its
dependencies and a copy of the warehouse.

The Explorer API already serves the same `GraphTools` answers over HTTP, read-only unless a
write mode is enabled ([0010](0010-api-write-protection-modes.md)).

## Decision
- **A second MCP server in Node + TypeScript** (`mcp-ts/`, official `@modelcontextprotocol/sdk`,
  stdio). It maps each tool onto one API route and holds no query logic, so the API, the UI and
  both MCP servers answer from the same code.
- **GET-only by construction.** The HTTP client has no way to send another method, so the
  write endpoints (`/api/actions/{id}/decision`, `/api/ask`) are out of reach even when the API
  runs with writes open. Every tool carries `readOnlyHint`. Path segments are URL-encoded, so an
  argument cannot change the route.
- **Limits checked before the request.** The input schemas (Zod) repeat the API's own bounds, so
  the client sees them in `tools/list` and a bad argument fails before any request is sent. The
  API still validates.
- **Failures are tool results.** HTTP errors (FastAPI `detail`), timeouts and an unreachable API
  come back as `isError` results the agent can read; the server stays up.
- **Drift is tested, not assumed.** Unit tests use a fake `fetch`. A contract test runs the tools
  against a real `supplygraph serve` on the demo data in CI, so a renamed route or a changed
  response shape fails the build.

## Consequences
- Tool names and descriptions are kept by hand in `mcp-ts/src/tools.ts`. They follow
  `agent/tools.py`, but the prompt lock (ADR 0013) does not cover them.
- The tool set follows the HTTP API, not `GraphTools.specs`: it adds the neighbourhood graph and
  the actions list, and lacks `find_connection` and the Cypher path tools, which have no route yet.
  Exposing those is an API change first.
- The server sends no credentials. The tools are read-only, and the API's token guards only
  writes. If reads ever need auth, the client gains a header from the environment.
