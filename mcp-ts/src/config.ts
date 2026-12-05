/** Server configuration from the environment. */
export interface Config {
  baseUrl: string;
  timeoutMs: number;
}

export function configFromEnv(env: Record<string, string | undefined>): Config {
  const timeout = env.SUPPLYGRAPH_API_TIMEOUT_MS;
  const timeoutMs = timeout === undefined || timeout === "" ? 15_000 : Number(timeout);
  if (!Number.isInteger(timeoutMs) || timeoutMs <= 0) {
    throw new Error(
      `SUPPLYGRAPH_API_TIMEOUT_MS must be a positive integer, got ${JSON.stringify(timeout)}`,
    );
  }
  return { baseUrl: env.SUPPLYGRAPH_API_URL || "http://localhost:8000", timeoutMs };
}
