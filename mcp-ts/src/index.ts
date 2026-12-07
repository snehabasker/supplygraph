#!/usr/bin/env node
/**
 * Entry point: serve the SupplyGraph MCP tools over stdio.
 *
 *   SUPPLYGRAPH_API_URL=http://localhost:8000 node dist/index.js
 *
 * stdout carries the MCP protocol, so all logging goes to stderr.
 */
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";

import { SupplyGraphApi } from "./api.js";
import { configFromEnv } from "./config.js";
import { createServer } from "./server.js";

async function main(): Promise<void> {
  const api = new SupplyGraphApi(configFromEnv(process.env));
  const server = createServer(api);
  await server.connect(new StdioServerTransport());
  console.error(`supplygraph-ts MCP server on stdio, API ${api.baseUrl}`);
}

main().catch((err: unknown) => {
  console.error(err instanceof Error ? err.message : err);
  process.exit(1);
});
