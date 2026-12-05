/**
 * A small, read-only client for the SupplyGraph HTTP API (`supplygraph serve`).
 *
 * It can only send GET requests: the write endpoints (analyst decisions, /api/ask) are out of
 * reach by construction, so an MCP client can never change the audit log through this server.
 */

export type FetchLike = (input: string, init?: RequestInit) => Promise<Response>;

export interface ApiOptions {
  /** Base URL of the SupplyGraph API, e.g. http://localhost:8000 */
  baseUrl: string;
  /** Per-request timeout in milliseconds. */
  timeoutMs?: number;
  /** Injected for tests; defaults to the global fetch. */
  fetch?: FetchLike;
}

/** An HTTP or transport failure, with a message fit to show an agent. */
export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number | null,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

export type Query = Record<string, string | number | undefined>;

export class SupplyGraphApi {
  readonly baseUrl: string;
  private readonly timeoutMs: number;
  private readonly fetchImpl: FetchLike;

  constructor(options: ApiOptions) {
    this.baseUrl = parseBaseUrl(options.baseUrl);
    this.timeoutMs = options.timeoutMs ?? 15_000;
    this.fetchImpl = options.fetch ?? ((input, init) => fetch(input, init));
  }

  /**
   * GET `segments` (each one URL-encoded, so an id like `../actions` cannot change the route)
   * and return the parsed JSON body.
   */
  async get(segments: readonly string[], query: Query = {}): Promise<unknown> {
    const url = this.url(segments, query);
    let response: Response;
    try {
      response = await this.fetchImpl(url, {
        method: "GET",
        headers: { accept: "application/json" },
        signal: AbortSignal.timeout(this.timeoutMs),
      });
    } catch (err) {
      const reason =
        err instanceof Error && (err.name === "TimeoutError" || err.name === "AbortError")
          ? `timed out after ${this.timeoutMs} ms`
          : String(err instanceof Error ? err.message : err);
      throw new ApiError(`SupplyGraph API unreachable at ${this.baseUrl}: ${reason}`, null);
    }

    const text = await response.text();
    if (!response.ok) {
      throw new ApiError(errorDetail(text) ?? `HTTP ${response.status}`, response.status);
    }
    try {
      return JSON.parse(text) as unknown;
    } catch {
      throw new ApiError(`SupplyGraph API returned non-JSON (HTTP ${response.status})`, response.status);
    }
  }

  url(segments: readonly string[], query: Query = {}): string {
    const path = segments.map((s) => encodeURIComponent(s)).join("/");
    const url = new URL(`${this.baseUrl}/${path}`);
    for (const [key, value] of Object.entries(query)) {
      if (value !== undefined) url.searchParams.set(key, String(value));
    }
    return url.toString();
  }
}

function parseBaseUrl(raw: string): string {
  let url: URL;
  try {
    url = new URL(raw);
  } catch {
    throw new Error(`SUPPLYGRAPH_API_URL is not a valid URL: ${JSON.stringify(raw)}`);
  }
  if (url.protocol !== "http:" && url.protocol !== "https:") {
    throw new Error(`SUPPLYGRAPH_API_URL must be http(s), got ${url.protocol}`);
  }
  return url.toString().replace(/\/+$/, "");
}

/** FastAPI errors look like {"detail": "..."} or, for validation, {"detail": [{msg, loc}, ...]}. */
function errorDetail(body: string): string | null {
  try {
    const parsed = JSON.parse(body) as { detail?: unknown };
    const detail = parsed.detail;
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail)) {
      return detail
        .map((d: { msg?: unknown; loc?: unknown }) =>
          [Array.isArray(d.loc) ? d.loc.join(".") : null, d.msg].filter(Boolean).join(": "),
        )
        .join("; ");
    }
  } catch {
    // fall through: not JSON
  }
  return null;
}
