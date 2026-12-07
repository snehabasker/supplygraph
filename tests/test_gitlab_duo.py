"""GitLab Duo integration (M16): the committed Duo config must match the code it points at.

`.gitlab/duo/mcp.json` pre-approves MCP tools for Duo Agentic Chat and flows; an approved name
that no longer exists (or a new tool that slipped in unreviewed) must fail here, not in a
developer's IDE. `.gitlab-ci.yml` must keep running what GitHub CI runs.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import yaml

from supplygraph.agent.evaluate import load_fixture
from supplygraph.agent.tools import GraphTools

ROOT = Path(__file__).resolve().parents[1]
DUO = ROOT / ".gitlab" / "duo"


@pytest.fixture(scope="module")
def mcp_config() -> dict:
    return json.loads((DUO / "mcp.json").read_text(encoding="utf-8"))


def python_tool_names() -> set[str]:
    con, now = load_fixture(ROOT / "eval" / "agent" / "fixture")
    try:
        # What `supplygraph mcp` serves (no --graph: Duo starts it without Neo4j).
        return {s["name"] for s in GraphTools(con, now=now).specs}
    finally:
        con.close()


def ts_tool_names() -> set[str]:
    source = (ROOT / "mcp-ts" / "src" / "tools.ts").read_text(encoding="utf-8")
    return set(re.findall(r'^\s+name: "([a-z_]+)",$', source, flags=re.M))


def test_servers_use_documented_keys(mcp_config) -> None:
    servers = mcp_config["mcpServers"]
    assert set(servers) == {"supplygraph", "supplygraph-api"}
    for name, server in servers.items():
        assert server["type"] == "stdio", name
        assert set(server) <= {"type", "command", "args", "env", "cwd", "approvedTools"}, name
        # An explicit list, never `true`: a tool added later must be reviewed before Duo may
        # call it unprompted.
        assert isinstance(server["approvedTools"], list), name


def test_approved_tools_exist_and_cover_each_server(mcp_config) -> None:
    servers = mcp_config["mcpServers"]
    assert servers["supplygraph"]["args"] == ["mcp"]
    assert set(servers["supplygraph"]["approvedTools"]) == python_tool_names()
    assert set(servers["supplygraph-api"]["approvedTools"]) == ts_tool_names()
    assert servers["supplygraph-api"]["args"] == ["mcp-ts/dist/index.js"]


def test_no_approved_tool_can_write(mcp_config) -> None:
    approved = {t for s in mcp_config["mcpServers"].values() for t in s["approvedTools"]}
    assert not {t for t in approved if re.match(r"(propose|apply|decide|approve|delete)", t)}


def test_duo_files_hold_no_secrets() -> None:
    for path in DUO.iterdir():
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"[\w.+-]+@[\w-]+\.[\w.]+", text), path  # e.g. SEC_USER_AGENT
        for marker in ("sk-ant-", "Bearer ", "PASSWORD=", "TOKEN="):
            assert marker not in text, (path, marker)
    env = json.loads((DUO / "mcp.json").read_text(encoding="utf-8"))
    for server in env["mcpServers"].values():
        assert set(server.get("env", {})) <= {"SUPPLYGRAPH_API_URL"}


def test_chat_rules_point_at_real_things() -> None:
    rules = (DUO / "chat-rules.md").read_text(encoding="utf-8")
    for path in re.findall(r"`((?:src|docs|data|eval)/[^`*]+)`", rules):
        assert (ROOT / path).exists() or path.startswith("data/"), path
    assert "PROMPT_VERSION" in rules and "require_write" in rules


def test_gitlab_ci_mirrors_github_ci() -> None:
    gitlab = yaml.safe_load((ROOT / ".gitlab-ci.yml").read_text(encoding="utf-8"))
    github = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text(
        encoding="utf-8"))
    gl_scripts = {job: " ".join(spec["script"]) for job, spec in gitlab.items()
                  if isinstance(spec, dict) and "script" in spec}
    assert set(gl_scripts) == {"python", "web", "mcp-ts", "helm"}
    gh_runs = " ".join(step.get("run", "") for job in github["jobs"].values()
                       for step in job["steps"])
    for command in ("ruff check .", "dagster definitions validate", "pytest --cov",
                    "npm test", "npm run build", "npm run typecheck", "supplygraph demo-data",
                    "helm lint deploy/helm/supplygraph"):
        assert command in gh_runs, command
        assert any(command in s for s in gl_scripts.values()), command
    services = {s["alias"] for s in gitlab["python"]["services"]}
    assert services == set(github["jobs"]["test"]["services"])
    assert gitlab["python"]["variables"]["SUPPLYGRAPH_INTEGRATION"] == "1"
