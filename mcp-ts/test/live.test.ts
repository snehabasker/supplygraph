/**
 * Contract test against a real `supplygraph serve` (skipped unless SUPPLYGRAPH_API_URL is set).
 * It catches drift between these tool routes and the Python API, which the fake-fetch tests
 * cannot. CI runs it against the demo data; locally:
 *
 *   supplygraph demo-data; supplygraph serve
 *   $env:SUPPLYGRAPH_API_URL="http://localhost:8000"; npm test
 */
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { InMemoryTransport } from "@modelcontextprotocol/sdk/inMemory.js";
import { afterAll, beforeAll, describe, expect, it } from "vitest";

import { SupplyGraphApi } from "../src/api.js";
import { createServer } from "../src/server.js";

const baseUrl = process.env.SUPPLYGRAPH_API_URL;

describe.skipIf(!baseUrl)("live SupplyGraph API", () => {
  let client: Client;
  let lei: string;

  async function call(name: string, args: Record<string, unknown> = {}) {
    const result = await client.callTool({ name, arguments: args });
    return result as { isError?: boolean; structuredContent?: Record<string, unknown>; content: unknown };
  }

  beforeAll(async () => {
    const [c, s] = InMemoryTransport.createLinkedPair();
    await createServer(new SupplyGraphApi({ baseUrl: baseUrl! })).connect(s);
    client = new Client({ name: "live-test", version: "0" });
    await client.connect(c);
    const top = await call("top_risks", { limit: 1 });
    expect(top.isError, JSON.stringify(top.content)).toBeFalsy();
    const rows = (top.structuredContent as { companies?: { ref: string }[] }).companies;
    expect(rows?.length).toBeGreaterThan(0);
    expect(rows![0]!.ref).toMatch(/^lei:/);
    lei = rows![0]!.ref.slice("lei:".length);
  });

  afterAll(async () => client?.close());

  it("every LEI tool answers for a real company", async () => {
    for (const [name, args] of [
      ["get_company", { lei }],
      ["get_relationships", { lei, relation: "suppliers" }],
      ["get_relationships", { lei, relation: "parents" }],
      ["get_news", { lei }],
      ["get_neighborhood", { lei, depth: 2 }],
      ["run_scenario", { lei, severity: 0.5 }],
    ] as const) {
      const r = await call(name, args);
      expect(r.isError, `${name}: ${JSON.stringify(r.content)}`).toBeFalsy();
    }
  });

  it("company profile carries its citation ref", async () => {
    const r = await call("get_company", { lei });
    expect(JSON.stringify(r.structuredContent)).toContain(`lei:${lei}`);
  });

  it("search finds the company by its LEI", async () => {
    const r = await call("search_companies", { query: lei, limit: 3 });
    expect(r.isError).toBeFalsy();
    expect(JSON.stringify(r.structuredContent)).toContain(lei);
  });

  it("the list tools answer", async () => {
    for (const name of ["review_queue", "list_actions", "top_risks"]) {
      expect((await call(name)).isError, name).toBeFalsy();
    }
  });

  it("an unknown LEI is a tool error from the API, not a crash", async () => {
    const r = await call("get_company", { lei: "TESTSG0000000000NONE" });
    expect(r.isError).toBe(true);
    expect(JSON.stringify(r.content)).toMatch(/TESTSG0000000000NONE/);
  });
});
