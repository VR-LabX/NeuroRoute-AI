import { API_BASE } from "./utils";
import type { RunRequest, RunResponse, Run, RunEvent, Receipt, Plan } from "@/types";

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

export async function getRun(runId: string): Promise<Run> {
  const res = await fetch(`${API_BASE}/api/runs/${runId}`);
  if (!res.ok) throw new Error(`Failed to fetch run: ${res.status}`);
  return res.json();
}

export async function getTrace(runId: string): Promise<{
  run_id: string;
  status: string;
  events: RunEvent[];
  receipt: Receipt | null;
  plan: Plan | null;
}> {
  const res = await fetch(`${API_BASE}/api/runs/${runId}/trace`);
  if (!res.ok) throw new Error(`Failed to fetch trace: ${res.status}`);
  return res.json();
}

export function subscribeToEvents(
  runId: string,
  onEvent: (event: RunEvent) => void,
  onClose?: () => void
): () => void {
  const es = new EventSource(`${API_BASE}/api/runs/${runId}/events`);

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
