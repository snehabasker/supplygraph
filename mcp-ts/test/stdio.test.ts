/**
 * The built binary over real stdio, launched the way Claude Code / Claude Desktop launch it.
 * Guards the things in-memory tests cannot see: the shebang entry point, ESM import paths in
 * the compiled output, and that nothing but protocol is written to stdout.
 * `npm test` builds first (pretest), so dist/ is always current.
 */
import { fileURLToPath } from "node:url";

import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StdioClientTransport } from "@modelcontextprotocol/sdk/client/stdio.js";
import { describe, expect, it } from "vitest";

import { TOOLS } from "../src/tools.js";

const entry = fileURLToPath(new URL("../dist/index.js", import.meta.url));

function spawnServer(env: Record<string, string>) {
  return new StdioClientTransport({
    command: process.execPath,
    args: [entry],
    env: { ...(process.env as Record<string, string>), ...env },
    stderr: "pipe",
  });
}

describe("stdio binary", () => {
  it("speaks MCP over stdio and reports an unreachable API as a tool error", async () => {
    // Port 9 (discard) on localhost: connection refused, fast.
    const transport = spawnServer({ SUPPLYGRAPH_API_URL: "http://127.0.0.1:9" });
    const client = new Client({ name: "stdio-test", version: "0" });
    await client.connect(transport);
    try {
      expect((await client.listTools()).tools).toHaveLength(TOOLS.length);
      const r = await client.callTool({ name: "top_risks", arguments: {} });
      expect(r.isError).toBe(true);
      expect(JSON.stringify(r.content)).toMatch(/unreachable at http:\/\/127\.0\.0\.1:9/);
    } finally {
      await client.close();
    }
  }, 20_000);

  it("exits non-zero with a clear message on a bad URL", async () => {
    const { spawnSync } = await import("node:child_process");
    const run = spawnSync(process.execPath, [entry], {
      env: { ...process.env, SUPPLYGRAPH_API_URL: "ftp://nope" },
      encoding: "utf8",
      timeout: 10_000,
    });
    expect(run.status).toBe(1);
    expect(run.stderr).toMatch(/must be http\(s\)/);
    expect(run.stdout).toBe("");
  });
});
