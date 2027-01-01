export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

export async function api<T = any>(path: string, opts: RequestInit & { json?: unknown } = {}): Promise<T> {
  const { json, ...rest } = opts;
  const init: RequestInit = { credentials: "include", ...rest };
  if (json !== undefined) {
    init.body = JSON.stringify(json);
    init.headers = { "Content-Type": "application/json", ...(rest.headers || {}) };
  }
  const r = await fetch(path, init);
  let data: any = null;
  try {
    data = await r.json();
  } catch {
    /* empty body */
  }
  if (!r.ok) {
    const detail = data?.detail;
    const msg = typeof detail === "string" ? detail : Array.isArray(detail) ? detail.map((d: any) => d.msg).join("; ") : `Request failed (${r.status})`;
    if (r.status === 401 && !path.startsWith("/api/auth/login") && location.pathname.startsWith("/app")) {
      location.href = "/login?next=" + encodeURIComponent(location.pathname);
    }
    throw new ApiError(r.status, msg);
  }
  return data as T;
}

export type Schema = Record<string, string>;

export interface Project {
  rows_processed?: number; rows_kept?: number;
  id: string;
  name: string;
  description: string;
  source: any;
  schema: Schema;
  rows: number;
  constitution: string;
  dql: string;
  hf_repo: string | null;
  hf_private?: boolean;
  dataset_rows?: number | null;
  hf_token_set: boolean;
  status: "importing" | "ready" | "failed";
  error?: string;
  created: number;
  updated: number;
  last_job?: { id: string; status: string; rows_done: number; kept: number; created: number } | null;
}

export interface Concept {
  node_id: string;
  title: string;
  type: string;
  kind: string;
  model: string | null;
  model_decisions: number;
  gemini_decisions: number;
  audits: number;
  audit_agree: number;
  status: string;
  agreement: number | null;
  labels_seen: number;
}

export interface Job {
  id: string;
  project_id: string;
  status: string;
  mode: string;
  dql: string;
  program: any;
  stats: {
    rows_in: number; kept: number; dropped: number; model_decisions: number; gemini_decisions: number;
    model_share: number; audits: number; audit_agree: number; gemini_requests: number; tokens_in: number;
    tokens_out: number; cost: number; akp_checks: number; akp_skipped?: number; concepts: Concept[];
  } | null;
  timeline: { rows: number; price: number; kept: number; speed?: number }[] | null;
  rows_per_second?: number;   // the speed of the last few batches
  queue?: { position: number; wait_seconds: number };   // waiting for the runs ahead of it
  eta_seconds?: number | null;   // time left at the recent speed
  calibrating?: boolean;         // the first, slower stretch of a run
  error: string | null;
  rows_total: number;
  rows_done: number;
  kept: number;
  hf_url: string | null;
  shards?: number;
  created: number;
  started: number | null;
  finished: number | null;
  running: boolean;
}

export interface DecisionModel {
  key: string;
  title: string;
  template: string;
  type: string;
  kind: string;
  labels: string[];
  slot_types: string[];
  status: "learning" | "trusted" | "benched";
  labels_seen: number;
  agreement: number | null;
  evidence: number;
  decisions: number;
  gemini: number;
  audits: number;
  model_share: number;
  projects: number;
  created: number;
  updated: number;
}
