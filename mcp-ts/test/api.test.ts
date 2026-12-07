import { describe, expect, it } from "vitest";

import { ApiError, SupplyGraphApi, type FetchLike } from "../src/api.js";
import { configFromEnv } from "../src/config.js";

function fakeFetch(handler: (url: string, init?: RequestInit) => Response): {
  fetch: FetchLike;
  calls: { url: string; init?: RequestInit }[];
} {
  const calls: { url: string; init?: RequestInit }[] = [];
  return {
    calls,
    fetch: async (url, init) => {
      calls.push({ url, init });
      return handler(url, init);
    },
  };
}

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });

describe("SupplyGraphApi", () => {
  it("builds the URL, drops undefined query values and parses JSON", async () => {
    const f = fakeFetch(() => json({ matches: [] }));
    const api = new SupplyGraphApi({ baseUrl: "http://sg.test:8000/", fetch: f.fetch });
    await expect(api.get(["api", "search"], { q: "TSMC", limit: undefined })).resolves.toEqual({
      matches: [],
    });
    expect(f.calls[0]?.url).toBe("http://sg.test:8000/api/search?q=TSMC");
    expect(f.calls[0]?.init?.method).toBe("GET");
  });

  it("keeps a base path prefix (API behind a reverse proxy)", () => {
    const api = new SupplyGraphApi({ baseUrl: "https://host/supplygraph/" });
    expect(api.url(["api", "risks"], { limit: 5 })).toBe("https://host/supplygraph/api/risks?limit=5");
  });

  it("encodes each path segment, so an id cannot change the route", () => {
    const api = new SupplyGraphApi({ baseUrl: "http://sg.test" });
    expect(api.url(["api", "sanctions", "../actions/x/decision"])).toBe(
      "http://sg.test/api/sanctions/..%2Factions%2Fx%2Fdecision",
    );
    expect(api.url(["api", "companies", "A B?c#d"])).toBe("http://sg.test/api/companies/A%20B%3Fc%23d");
  });

  it("surfaces a FastAPI string detail with the status", async () => {
    const f = fakeFetch(() => json({ detail: "no company with LEI X" }, 404));
    const api = new SupplyGraphApi({ baseUrl: "http://sg.test", fetch: f.fetch });
    const err = await api.get(["api", "companies", "X"]).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect(err).toMatchObject({ message: "no company with LEI X", status: 404 });
  });

  it("flattens FastAPI validation errors", async () => {
    const f = fakeFetch(() =>
      json({ detail: [{ loc: ["query", "limit"], msg: "Input should be <= 20" }] }, 422),
    );
    const api = new SupplyGraphApi({ baseUrl: "http://sg.test", fetch: f.fetch });
    await expect(api.get(["api", "search"])).rejects.toMatchObject({
      message: "query.limit: Input should be <= 20",
      status: 422,
    });
  });

  it("falls back to the status for a non-JSON error body", async () => {
    const f = fakeFetch(() => new Response("<html>Bad gateway</html>", { status: 502 }));
    const api = new SupplyGraphApi({ baseUrl: "http://sg.test", fetch: f.fetch });
    await expect(api.get(["api", "risks"])).rejects.toMatchObject({ message: "HTTP 502", status: 502 });
  });

  it("rejects a 200 with a non-JSON body", async () => {
    const f = fakeFetch(() => new Response("<html>login</html>", { status: 200 }));
    const api = new SupplyGraphApi({ baseUrl: "http://sg.test", fetch: f.fetch });
    await expect(api.get(["api", "risks"])).rejects.toThrow(/non-JSON/);
  });

  it("reports a connection failure as unreachable, naming the URL", async () => {
    const api = new SupplyGraphApi({
      baseUrl: "http://sg.test",
      fetch: async () => {
        throw new TypeError("fetch failed");
      },
    });
    await expect(api.get(["api", "risks"])).rejects.toMatchObject({
      message: "SupplyGraph API unreachable at http://sg.test: fetch failed",
      status: null,
    });
  });

  it("times out a hung request", async () => {
    const api = new SupplyGraphApi({
      baseUrl: "http://sg.test",
      timeoutMs: 20,
      fetch: (_url, init) =>
        new Promise((_resolve, reject) => {
          init?.signal?.addEventListener("abort", () => reject(init.signal?.reason));
        }),
    });
    await expect(api.get(["api", "risks"])).rejects.toThrow(/timed out after 20 ms/);
  });

  it("refuses a base URL that is not http(s)", () => {
    expect(() => new SupplyGraphApi({ baseUrl: "file:///etc" })).toThrow(/must be http/);
    expect(() => new SupplyGraphApi({ baseUrl: "localhost:8000" })).toThrow(/must be http/);
    expect(() => new SupplyGraphApi({ baseUrl: "not a url" })).toThrow(/not a valid URL/);
  });
});

describe("configFromEnv", () => {
  it("defaults to the local API", () => {
    expect(configFromEnv({})).toEqual({ baseUrl: "http://localhost:8000", timeoutMs: 15_000 });
  });

  it("reads the URL and timeout", () => {
    expect(
      configFromEnv({ SUPPLYGRAPH_API_URL: "https://sg.example", SUPPLYGRAPH_API_TIMEOUT_MS: "500" }),
    ).toEqual({ baseUrl: "https://sg.example", timeoutMs: 500 });
  });

  it.each(["0", "-5", "1.5", "soon"])("rejects timeout %j", (value) => {
    expect(() => configFromEnv({ SUPPLYGRAPH_API_TIMEOUT_MS: value })).toThrow(/positive integer/);
  });
});
