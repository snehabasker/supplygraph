# 0020. GitLab Duo reaches SupplyGraph through the existing MCP servers

**Status:** Accepted (M16).

## Context
Teams on GitLab use GitLab Duo (Agentic Chat, custom agents, flows) in the IDE, the Duo CLI
and the GitLab UI. Duo can call external MCP servers configured per workspace in
`.gitlab/duo/mcp.json`, and reads project rules from `.gitlab/duo/chat-rules.md`. GitLab's
documentation describes no A2A support, so MCP is the integration point.

## Decision
- **Commit `.gitlab/duo/mcp.json`** with both MCP servers: `supplygraph mcp` (Python, local
  warehouse) and `mcp-ts` (TypeScript, over the HTTP API at `SUPPLYGRAPH_API_URL`).
- **Pre-approve tools by name, never `approvedTools: true`.** All tools are read-only, so
  Duo may call them without a prompt, but a tool added later must be reviewed and listed
  first. A test fails if an approved name no longer exists, if a server's tools and its list
  differ, or if a writing tool appears.
- **`.gitlab/duo/chat-rules.md`** carries the rules from CLAUDE.md that an assistant must not
  break (cite refs, leads are not findings, read/propose only, ontology first, no secrets).
  CLAUDE.md stays the full agreement. Custom agents and flows are created in the GitLab UI
  (AI Catalog), not from the repository, so none are committed.
- **`.gitlab-ci.yml` mirrors GitHub CI** (Python with Neo4j and Redis services, web, mcp-ts,
  Helm), so a GitLab mirror runs the same gates. A test checks the jobs and key commands
  match.

## Consequences
- Duo needs a supported IDE extension or the Duo CLI, a Premium/Ultimate tier for rules (MCP
  also works on Free on GitLab.com with credits), and the top-level group setting "Allow
  external MCP tools".
- `supplygraph` must be on the PATH Duo starts it with (the activated venv), and the
  TypeScript server must be built (`cd mcp-ts; npm run build`).
- The GitLab pipeline does not build or smoke-test the Docker image: that needs a privileged
  Docker-in-Docker runner. GitHub CI still does.
