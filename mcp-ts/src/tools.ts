/**
 * The MCP tools, each one a thin mapping onto a read-only SupplyGraph API route.
 *
 * No query logic lives here: the API answers every call with the same `GraphTools` the
 * in-house agent and the Explorer UI use, so the three cannot drift apart. Input limits mirror
 * the API's own validation, so a bad argument is rejected before any request is sent.
 */
import { z } from "zod";

import type { Query } from "./api.js";

const lei = z.string().trim().min(1).describe("20-character LEI, from search_companies.");

export const RELATIONS = ["parents", "subsidiaries", "suppliers", "customers"] as const;
export const ACTION_STATUSES = ["proposed", "approved", "rejected"] as const;

export interface ToolDef<S extends z.ZodRawShape = z.ZodRawShape> {
  name: string;
  title: string;
  description: string;
  input: S;
  /** The API path segments and query for validated arguments. */
  route: (args: z.infer<z.ZodObject<S>>) => { segments: string[]; query?: Query };
}

function tool<S extends z.ZodRawShape>(def: ToolDef<S>): ToolDef<S> {
  return def;
}

export const TOOLS = [
  tool({
    name: "search_companies",
    title: "Search companies",
    description:
      "Find companies by name, short name (e.g. 'TSMC') or LEI. Start here: every other tool " +
      "takes an LEI. Returns the best matches with their LEI and risk score.",
    input: {
      query: z.string().trim().min(1),
      limit: z.number().int().min(1).max(20).optional(),
    },
    route: ({ query, limit }) => ({ segments: ["api", "search"], query: { q: query, limit } }),
  }),
  tool({
    name: "get_company",
    title: "Company profile",
    description:
      "Profile of one company: names, country, status, watchlist membership, risk score with " +
      "its drivers (signal, source and link path), sanctions matches, sanctions review-queue " +
      "candidates, and analyst actions on it.",
    input: { lei },
    route: ({ lei }) => ({ segments: ["api", "companies", lei] }),
  }),
  tool({
    name: "get_relationships",
    title: "Company relationships",
    description:
      "A company's neighbours: 'parents' / 'subsidiaries' (GLEIF accounting consolidation) or " +
      "'suppliers' / 'customers' (from SEC annual reports, with the evidence sentence, filing " +
      "accession and link type).",
    input: {
      lei,
      relation: z.enum(RELATIONS),
      limit: z.number().int().min(1).max(100).optional(),
    },
    route: ({ lei, relation, limit }) => ({
      segments: ["api", "companies", lei, "relationships", relation],
      query: { limit },
    }),
  }),
  tool({
    name: "get_news",
    title: "Company news",
    description:
      "Disruption-tagged news articles (GDELT) that name the company, newest first. A mention " +
      "is a signal, not proof the company was affected.",
    input: { lei, limit: z.number().int().min(1).max(50).optional() },
    route: ({ lei, limit }) => ({ segments: ["api", "companies", lei, "news"], query: { limit } }),
  }),
  tool({
    name: "get_neighborhood",
    title: "Company neighbourhood graph",
    description:
      "The company plus every company within `depth` ownership / supplier links (either " +
      "direction), as nodes and edges, capped at max_nodes.",
    input: {
      lei,
      depth: z.number().int().min(1).max(3).optional(),
      max_nodes: z.number().int().min(2).max(150).optional(),
    },
    route: ({ lei, depth, max_nodes }) => ({
      segments: ["api", "companies", lei, "graph"],
      query: { depth, max_nodes },
    }),
  }),
  tool({
    name: "run_scenario",
    title: "Disruption what-if",
    description:
      "What-if: the company is disrupted with the given severity (0-1). Returns the impacted " +
      "companies and the links along each impact path. Disruption follows supplier links and " +
      "subsidiary -> parent links only.",
    input: { lei, severity: z.number().min(0).max(1).optional() },
    route: ({ lei, severity }) => ({
      segments: ["api", "companies", lei, "scenario"],
      query: { severity },
    }),
  }),
  tool({
    name: "get_sanction",
    title: "Sanctions record",
    description:
      "One sanctions-list record (OpenSanctions): name, aliases, countries, programs, source lists.",
    input: { sanction_id: z.string().trim().min(1) },
    route: ({ sanction_id }) => ({ segments: ["api", "sanctions", sanction_id] }),
  }),
  tool({
    name: "top_risks",
    title: "Top risks",
    description:
      "Companies ranked by risk score. scope='own' ranks by risk from the company's own " +
      "signals, 'inherited' by risk arriving over links.",
    input: {
      limit: z.number().int().min(1).max(50).optional(),
      scope: z.enum(["total", "own", "inherited"]).optional(),
    },
    route: ({ limit, scope }) => ({ segments: ["api", "risks"], query: { limit, scope } }),
  }),
  tool({
    name: "review_queue",
    title: "Sanctions review queue",
    description:
      "Unresolved company <-> sanctions-record candidates awaiting analyst review (possible " +
      "matches, not findings).",
    input: {},
    route: () => ({ segments: ["api", "review-queue"] }),
  }),
  tool({
    name: "list_actions",
    title: "Analyst actions",
    description:
      "Actions the SupplyGraph agent has proposed and analysts' decisions on them, newest " +
      "first. Read-only: this server cannot propose, approve or reject anything.",
    input: { status: z.enum(ACTION_STATUSES).optional() },
    route: ({ status }) => ({ segments: ["api", "actions"], query: { status } }),
  }),
] as const;
