import { API_BASE } from "./utils";
import type {
  BenchmarkReportData,
  ComponentInfo,
  DocumentIngestResponse,
  DocumentListResponse,
  HealthResponse,
  Plan,
  PlanPreview,
  PolicyEvalResponse,
  Receipt,
  ReplayProofResponse,
  Run,
  RunEvent,
  RunRequest,
  RunResponse,
  RunSummary,
  UploadedFilePayload,
} from "@/types";

async function extractApiError(res: Response, fallback: string): Promise<string> {
  const text = await res.text().catch(() => "");
  if (!text) return fallback;
  try {
    const parsed = JSON.parse(text) as { detail?: string | { message?: string; hint?: string } };
    if (typeof parsed.detail === "string" && parsed.detail.trim()) {
      return parsed.detail;
    }
    if (parsed.detail && typeof parsed.detail === "object") {
      const msg = parsed.detail.message || "";
      const hint = parsed.detail.hint || "";
      if (msg || hint) return [msg, hint].filter(Boolean).join(" — ");
    }
  } catch {
    // Plain-text body fallback
  }
  return text;
}

async function fetchWithWakeRetry(
  url: string,
  init?: RequestInit,
  attempts = 3
): Promise<Response> {
  let lastErr: unknown;
  for (let i = 0; i < attempts; i++) {
    try {
      const res = await fetch(url, init);
      if (res.status !== 502 && res.status !== 503 && res.status !== 504) {
        return res;
      }
      if (i === attempts - 1) return res;
    } catch (err) {
      lastErr = err;
      if (i === attempts - 1) throw err;
    }
    await new Promise((r) => setTimeout(r, (i + 1) * 3500));
  }
  throw lastErr instanceof Error ? lastErr : new Error("Request failed");
}

export async function createRun(request: RunRequest): Promise<RunResponse> {
  const res = await fetch(`${API_BASE}/api/runs`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(request),
  });
  if (!res.ok) {
    throw new Error(await extractApiError(res, `Failed to create run: ${res.status}`));
  }
  return res.json();
}

export async function previewPlan(request: RunRequest): Promise<PlanPreview> {
  const res = await fetch(`${API_BASE}/api/plan/preview`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(request),
  });
  if (!res.ok) {
    throw new Error(await extractApiError(res, `Failed to preview route: ${res.status}`));
  }
  return res.json();
}

export async function listRuns(limit = 8): Promise<RunSummary[]> {
  const res = await fetchWithWakeRetry(`${API_BASE}/api/runs?limit=${limit}`, { cache: "no-store" });
  if (!res.ok) return [];
  const data = await res.json();
  return data.runs ?? [];
}

export async function getRun(runId: string): Promise<Run> {
  const res = await fetch(`${API_BASE}/api/runs/${runId}`, { cache: "no-store" });
  if (!res.ok) throw new Error(`Failed to fetch run: ${res.status}`);
  return res.json();
}

export async function replayRun(runId: string): Promise<ReplayProofResponse> {
  const res = await fetch(`${API_BASE}/api/runs/${runId}/replay`, {
    method: "POST",
  });
  if (!res.ok) {
    throw new Error(await extractApiError(res, `Failed to replay run: ${res.status}`));
  }
  return res.json();
}

export async function cancelRun(runId: string): Promise<{ run_id: string; status: string }> {
  const res = await fetch(`${API_BASE}/api/runs/${runId}/cancel`, {
    method: "POST",
  });
  if (!res.ok) {
    throw new Error(await extractApiError(res, `Failed to cancel run: ${res.status}`));
  }
  return res.json();
}

export async function getLatestEvals(mode: "all" | "live" | "mock" = "all"): Promise<BenchmarkReportData> {
  const res = await fetchWithWakeRetry(`${API_BASE}/api/evals/latest?mode=${encodeURIComponent(mode)}`, {
    cache: "no-store",
  });
  if (!res.ok) return { available: false };
  return res.json();
}

export async function getTrace(runId: string): Promise<{
  run_id: string;
  status: string;
  events: RunEvent[];
  receipt: Receipt | null;
  plan: Plan | null;
}> {
  const res = await fetch(`${API_BASE}/api/runs/${runId}/trace`, { cache: "no-store" });
  if (!res.ok) throw new Error(`Failed to fetch trace: ${res.status}`);
  return res.json();
}

export async function runEvals(options?: {
  mode?: "auto" | "mock" | "live";
  smoke?: boolean;
  maxCases?: number;
  maxCostUsd?: number;
}): Promise<BenchmarkReportData> {
  const params = new URLSearchParams();
  if (options?.mode) params.set("mode", options.mode);
  if (options?.smoke) params.set("smoke", "true");
  if (options?.maxCases != null) params.set("max_cases", String(options.maxCases));
  if (options?.maxCostUsd != null) params.set("max_cost_usd", String(options.maxCostUsd));
  const qs = params.toString();
  const res = await fetch(`${API_BASE}/api/evals/run${qs ? `?${qs}` : ""}`, {
    method: "POST",
  });
  if (!res.ok) {
    throw new Error(await extractApiError(res, `Benchmark failed: ${res.status}`));
  }
  return res.json();
}

export async function getComponents(): Promise<ComponentInfo[]> {
  const res = await fetchWithWakeRetry(`${API_BASE}/api/components`, { cache: "no-store" });
  if (!res.ok) return [];
  const data = (await res.json()) as { components?: ComponentInfo[] };
  return data.components ?? [];
}

export async function getLatestPolicyEval(): Promise<PolicyEvalResponse> {
  const res = await fetchWithWakeRetry(`${API_BASE}/api/optimizer/latest`, { cache: "no-store" });
  if (!res.ok) return { available: false };
  return res.json();
}

export async function evaluatePolicy(promote = false): Promise<PolicyEvalResponse> {
  const res = await fetch(`${API_BASE}/api/optimizer/evaluate?promote=${promote}`, {
    method: "POST",
  });
  if (!res.ok) {
    throw new Error(await extractApiError(res, `Policy evaluation failed: ${res.status}`));
  }
  return res.json();
}

export async function rollbackPolicy(): Promise<PolicyEvalResponse> {
  const res = await fetch(`${API_BASE}/api/optimizer/rollback`, {
    method: "POST",
  });
  if (!res.ok) {
    throw new Error(await extractApiError(res, `Policy rollback failed: ${res.status}`));
  }
  return res.json();
}

export function subscribeToEvents(
  runId: string,
  onEvent: (event: RunEvent) => void,
  onClose?: () => void,
  onOpen?: () => void
): () => void {
  const es = new EventSource(`${API_BASE}/api/runs/${runId}/events`);

  es.onopen = () => {
    onOpen?.();
  };

  es.onmessage = (evt) => {
    try {
      const data = JSON.parse(evt.data) as RunEvent;
      onEvent(data);
    } catch {
      // ignore malformed events
    }
  };

  es.onerror = () => {
    es.close();
    onClose?.();
  };

  return () => es.close();
}

export async function healthCheck(): Promise<HealthResponse> {
  const res = await fetchWithWakeRetry(`${API_BASE}/health`, { cache: "no-store" });
  if (!res.ok) throw new Error(`Health check failed: ${res.status}`);
  return res.json();
}

export async function listDocuments(): Promise<DocumentListResponse> {
  const res = await fetchWithWakeRetry(`${API_BASE}/api/documents`, { cache: "no-store" });
  if (!res.ok) {
    throw new Error(await extractApiError(res, `Vector document store unavailable (${res.status})`));
  }
  return res.json();
}

export async function ingestDocuments(
  files: UploadedFilePayload[],
  collection: "docs" | "logs" = "docs"
): Promise<DocumentIngestResponse> {
  const res = await fetch(`${API_BASE}/api/documents/ingest`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ files, collection, deduplicate_by_hash: true }),
  });
  if (!res.ok) {
    throw new Error(await extractApiError(res, `Document ingestion failed (${res.status})`));
  }
  return res.json();
}

export async function deleteDocument(documentId: string): Promise<{ deleted: boolean }> {
  const res = await fetch(`${API_BASE}/api/documents/${encodeURIComponent(documentId)}`, {
    method: "DELETE",
  });
  if (!res.ok) {
    throw new Error(await extractApiError(res, `Failed to delete document (${res.status})`));
  }
  return res.json();
}
