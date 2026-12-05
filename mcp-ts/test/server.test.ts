/**
 * Protocol-level tests: a real MCP client talks to the server over an in-memory transport,
 * and the SupplyGraph API is a fake fetch.
 */
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { InMemoryTransport } from "@modelcontextprotocol/sdk/inMemory.js";
import { afterEach, describe, expect, it } from "vitest";

import { SupplyGraphApi, type FetchLike } from "../src/api.js";
import { INSTRUCTIONS, SERVER_NAME, createServer } from "../src/server.js";
import { TOOLS } from "../src/tools.js";

const LEI = "549300ZFEEJ2IP5VME73";

let client: Client | undefined;

afterEach(async () => {
  await client?.close();
  client = undefined;
});

async function connect(fetchImpl: FetchLike): Promise<{ client: Client; urls: string[] }> {
  const urls: string[] = [];
  const api = new SupplyGraphApi({
    baseUrl: "http://sg.test",
    fetch: async (url, init) => {
      urls.push(url);
      return fetchImpl(url, init);
    },
  });
  const [clientSide, serverSide] = InMemoryTransport.createLinkedPair();
  await createServer(api).connect(serverSide);
  client = new Client({ name: "test", version: "0" });
  await client.connect(clientSide);
  return { client, urls };
}

const ok = (body: unknown) => async () => new Response(JSON.stringify(body), { status: 200 });

describe("MCP server", () => {
  it("identifies itself and gives the agent its grounding instructions", async () => {
    const { client } = await connect(ok({}));
    expect(client.getServerVersion()?.name).toBe(SERVER_NAME);
    expect(client.getInstructions()).toBe(INSTRUCTIONS);
  });

  it("lists every tool, all marked read-only and non-destructive", async () => {
    const { client } = await connect(ok({}));
    const { tools } = await client.listTools();
    expect(tools.map((t) => t.name).sort()).toEqual(TOOLS.map((t) => t.name).sort());
    for (const t of tools) {
      expect(t.annotations).toMatchObject({ readOnlyHint: true, destructiveHint: false });
      expect(t.inputSchema.type).toBe("object");
    }
  });

  it("exposes no tool that can write (decide, ask, propose)", async () => {
    const { client } = await connect(ok({}));
    const names = (await client.listTools()).tools.map((t) => t.name).join(" ");
    expect(names).not.toMatch(/decide|decision|approve|reject|propose|ask/);
  });

  it("publishes the API's limits in the input schema", async () => {
    const { client } = await connect(ok({}));
    const search = (await client.listTools()).tools.find((t) => t.name === "search_companies");
    expect(search?.inputSchema.required).toEqual(["query"]);
    expect(search?.inputSchema.properties?.limit).toMatchObject({ minimum: 1, maximum: 20 });
  });

  it("calls the matching API route and returns text plus structured content", async () => {
    const body = { matches: [{ lei: LEI, name: "TSMC", ref: `lei:${LEI}` }] };
    const { client, urls } = await connect(ok(body));
    const result = await client.callTool({
      name: "search_companies",
      arguments: { query: "TSMC", limit: 3 },
    });
    expect(urls).toEqual(["http://sg.test/api/search?q=TSMC&limit=3"]);
    expect(result.isError).toBeFalsy();
    expect(result.structuredContent).toEqual(body);
    expect(result.content).toEqual([{ type: "text", text: JSON.stringify(body) }]);
  });

  it.each([
    ["get_company", { lei: LEI }, `/api/companies/${LEI}`],
    ["get_relationships", { lei: LEI, relation: "suppliers" }, `/api/companies/${LEI}/relationships/suppliers`],
    ["get_news", { lei: LEI, limit: 5 }, `/api/companies/${LEI}/news?limit=5`],
    ["get_neighborhood", { lei: LEI, depth: 2 }, `/api/companies/${LEI}/graph?depth=2`],
    ["run_scenario", { lei: LEI, severity: 0.5 }, `/api/companies/${LEI}/scenario?severity=0.5`],
    ["get_sanction", { sanction_id: "NK-abc" }, "/api/sanctions/NK-abc"],
    ["top_risks", { scope: "inherited" }, "/api/risks?scope=inherited"],
    ["review_queue", {}, "/api/review-queue"],
    ["list_actions", { status: "proposed" }, "/api/actions?status=proposed"],
  ])("%s -> %s", async (name, args, path) => {
    const { client, urls } = await connect(ok({ ok: true }));
    const result = await client.callTool({ name, arguments: args });
    expect(result.isError).toBeFalsy();
    expect(urls).toEqual([`http://sg.test${path}`]);
  });

  it("only ever sends GET", async () => {
    const methods: string[] = [];
    const { client } = await connect(async (_url, init) => {
      methods.push(init?.method ?? "?");
      return new Response("{}", { status: 200 });
    });
    for (const t of TOOLS) {
      const args: Record<string, unknown> =
        t.name === "search_companies" ? { query: "x" }
        : t.name === "get_sanction" ? { sanction_id: "x" }
        : t.name === "get_relationships" ? { lei: LEI, relation: "parents" }
        : "lei" in t.input ? { lei: LEI }
        : {};
      await client.callTool({ name: t.name, arguments: args });
    }
    expect(methods).toHaveLength(TOOLS.length);
    expect(new Set(methods)).toEqual(new Set(["GET"]));
  });

  it("rejects out-of-range arguments without calling the API", async () => {
    const { client, urls } = await connect(ok({}));
    const result = await client.callTool({
      name: "search_companies",
      arguments: { query: "TSMC", limit: 500 },
    });
    expect(result.isError).toBe(true);
    expect(urls).toEqual([]);
  });

  it("rejects an unknown relation", async () => {
    const { client, urls } = await connect(ok({}));
    const result = await client.callTool({
      name: "get_relationships",
      arguments: { lei: LEI, relation: "competitors" },
    });
    expect(result.isError).toBe(true);
    expect(urls).toEqual([]);
  });

  it("turns an API 404 into a readable tool error, not a protocol failure", async () => {
    const { client } = await connect(
      async () => new Response(JSON.stringify({ detail: "no company with LEI NOPE" }), { status: 404 }),
    );
    const result = await client.callTool({ name: "get_company", arguments: { lei: "NOPE" } });
    expect(result.isError).toBe(true);
    expect(result.content).toEqual([{ type: "text", text: "Error: no company with LEI NOPE" }]);
  });

  it("stays up when the API is down", async () => {
    const { client } = await connect(async () => {
      throw new TypeError("fetch failed");
    });
    const down = await client.callTool({ name: "top_risks", arguments: {} });
    expect(down.isError).toBe(true);
    expect(JSON.stringify(down.content)).toMatch(/unreachable/);
    // the same session still answers
    expect((await client.listTools()).tools.length).toBe(TOOLS.length);
  });

  it("wraps a non-object payload so structured content is always an object", async () => {
    const { client } = await connect(ok([1, 2]));
    const result = await client.callTool({ name: "review_queue", arguments: {} });
    expect(result.structuredContent).toEqual({ result: [1, 2] });
  });
});
