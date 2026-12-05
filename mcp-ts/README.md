# supplygraph-mcp (TypeScript)

An MCP server for SupplyGraph, written in Node + TypeScript. It exposes the read-only SupplyGraph
HTTP API (`supplygraph serve`) as MCP tools, so any MCP client (Claude Code, Claude Desktop, agent
frameworks) can query the supplier-risk graph over the network. Design notes are in
[ADR 0017](../docs/adr/0017-typescript-mcp-server-over-http-api.md).

## Run

```bash
npm ci
npm run build
SUPPLYGRAPH_API_URL=http://localhost:8000 node dist/index.js     # stdio
claude mcp add supplygraph-ts -e SUPPLYGRAPH_API_URL=http://localhost:8000 -- node dist/index.js
```

| Variable | Default | |
|---|---|---|
| `SUPPLYGRAPH_API_URL` | `http://localhost:8000` | Base URL of the API (a path prefix is kept) |
| `SUPPLYGRAPH_API_TIMEOUT_MS` | `15000` | Per-request timeout |

## Tools

| Tool | API route |
|---|---|
| `search_companies` | `GET /api/search` |
| `get_company` | `GET /api/companies/{lei}` |
| `get_relationships` | `GET /api/companies/{lei}/relationships/{relation}` |
| `get_news` | `GET /api/companies/{lei}/news` |
| `get_neighborhood` | `GET /api/companies/{lei}/graph` |
| `run_scenario` | `GET /api/companies/{lei}/scenario` |
| `get_sanction` | `GET /api/sanctions/{id}` |
| `top_risks` | `GET /api/risks` |
| `review_queue` | `GET /api/review-queue` |
| `list_actions` | `GET /api/actions` |

All tools are read-only. The client can only send GET requests, so analyst decisions and
`/api/ask` are out of reach.

## Layout

- `src/api.ts`: the GET-only HTTP client (URL encoding, timeouts, FastAPI error details)
- `src/tools.ts`: tool definitions (Zod input schemas, route mapping)
- `src/server.ts`: the `McpServer`, read-only annotations, error handling
- `src/index.ts`: the stdio entry point (logs go to stderr; stdout carries the protocol)

## Test

```bash
npm test            # builds, then runs the unit, protocol and stdio tests
SUPPLYGRAPH_API_URL=http://localhost:8000 npm test   # adds the live contract tests
```

- `api.test.ts`: the client against a fake `fetch`
- `server.test.ts`: a real MCP client over an in-memory transport
- `stdio.test.ts`: the built binary over real stdio
- `live.test.ts`: every tool against a running API (CI runs it on the demo data)
