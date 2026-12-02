import { API_BASE } from "./utils";
import type {
  RunRequest,
  RunResponse,
  Run,
  RunEvent,
  Receipt,
  Plan,
  PlanPreview,
  RunSummary,
  ReplayProofResponse,
} from "@/types";

export async function createRun(request: RunRequest): Promise<RunResponse> {
  const res = await fetch(`${API_BASE}/api/runs`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(request),
  });
  if (!res.ok) {
    const text = await res.text().catch(() => "");
    throw new Error(text || `Failed to create run: ${res.status}`);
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
    const text = await res.text().catch(() => "");
    throw new Error(text || `Failed to preview route: ${res.status}`);
  }
  return res.json();
}

export async function listRuns(limit = 8): Promise<RunSummary[]> {
  const res = await fetch(`${API_BASE}/api/runs?limit=${limit}`, { cache: "no-store" });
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
    const text = await res.text().catch(() => "");
    throw new Error(text || `Failed to replay run: ${res.status}`);
  }
  return res.json();
}

export async function cancelRun(runId: string): Promise<{ run_id: string; status: string }> {
  const res = await fetch(`${API_BASE}/api/runs/${runId}/cancel`, {
    method: "POST",
  });
  if (!res.ok) {
    const text = await res.text().catch(() => "");
    throw new Error(text || `Failed to cancel run: ${res.status}`);
  }
  return res.json();
}

export async function getLatestEvals(): Promise<any> {
  const res = await fetch(`${API_BASE}/api/evals/latest`, { cache: "no-store" });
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

export async function runEvals(): Promise<any> {
  const res = await fetch(`${API_BASE}/api/evals/run`, {
    method: "POST",
  });
  if (!res.ok) throw new Error(`Benchmark failed: ${res.status}`);
  return res.json();
}

export async function getComponents(): Promise<any[]> {
  const res = await fetch(`${API_BASE}/api/components`, { cache: "no-store" });
  if (!res.ok) return [];
  const data = await res.json();
  return data.components ?? [];
}

export async function getLatestPolicyEval(): Promise<any> {
  const res = await fetch(`${API_BASE}/api/optimizer/latest`, { cache: "no-store" });
  if (!res.ok) return { available: false };
  return res.json();
}

export async function evaluatePolicy(promote = false): Promise<any> {
  const res = await fetch(`${API_BASE}/api/optimizer/evaluate?promote=${promote}`, {
    method: "POST",
  });
  if (!res.ok) {
    const text = await res.text().catch(() => "");
    throw new Error(text || `Policy evaluation failed: ${res.status}`);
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

export async function healthCheck(): Promise<any> {
  const res = await fetch(`${API_BASE}/health`, { cache: "no-store" });
  if (!res.ok) throw new Error(`Health check failed: ${res.status}`);
  return res.json();
}
