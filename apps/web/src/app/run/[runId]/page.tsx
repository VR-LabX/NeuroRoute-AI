"use client";

import { useEffect, useState, useCallback } from "react";
import { useRouter, useParams } from "next/navigation";
import { useEventSource } from "@/lib/useEventSource";
import { getRun } from "@/lib/api";
import ExecutionGraph from "@/components/ExecutionGraph";
import ReceiptCard from "@/components/ReceiptCard";
import TracePanel from "@/components/TracePanel";
import SSEStatus from "@/components/SSEStatus";
import { formatMs, formatCost, componentLabel, modeLabel, cn } from "@/lib/utils";
import { RefreshCw } from "lucide-react";
import type { Run, RunEvent } from "@/types";

interface GraphNode {
  id: string;
  component: string;
  component_type: string;
  status: string;
  duration_ms: number | null;
  provider: string | null;
  cost_usd: number | null;
  depends_on: string[];
}

export default function RunPage() {
  const router = useRouter();
  const params = useParams();
  const runId = params?.runId as string;

  const [run, setRun] = useState<Run | null>(null);
  const [events, setEvents] = useState<RunEvent[]>([]);
  const [connected, setConnected] = useState(false);
  const [pollInterval, setPollInterval] = useState<NodeJS.Timer | null>(null);

  const pollRun = useCallback(async () => {
    if (!runId) return;
    try {
      const data = await getRun(runId);
      setRun(data);
    } catch {
      // ignore poll errors
    }
  }, [runId]);

  useEffect(() => {
    pollRun();
    const interval = setInterval(pollRun, 2000);
    setPollInterval(interval);
    return () => clearInterval(interval);
  }, [pollRun]);

  useEventSource(
    runId,
    useCallback((event: RunEvent) => {
      setEvents((prev) => [...prev, event]);
      if (event.event_type === "run.completed" || event.event_type === "run.abstained") {
        pollRun();
      }
      if (event.event_type === "run.created") {
        setConnected(true);
      }
    }, [pollRun]),
    useCallback(() => {
      setConnected(false);
    }, [])
  );

  if (!run) {
    return (
      <div className="min-h-screen bg-slate-50 flex items-center justify-center">
        <div className="text-center">
          <div className="w-10 h-10 rounded-full bg-indigo-100 flex items-center justify-center mx-auto mb-4">
            <RefreshCw className="w-5 h-5 text-indigo-600 animate-spin" />
          </div>
          <h2 className="text-lg font-bold text-slate-900">Loading run…</h2>
          <p className="text-slate-500">Please wait while we prepare your results.</p>
        </div>
      </div>
    );
  }

  // Build graph nodes from plan nodes + execution results
  const planNodes = run.plan?.nodes ?? [];
  const resultsMap = run.results ?? {};
  const graphNodes: GraphNode[] = planNodes.map((n) => {
    const result = resultsMap[n.node_id];
    return {
      id: n.node_id,
      component: n.component,
      component_type: n.component_type,
      status: result?.status ?? "pending",
      duration_ms: result?.duration_ms ?? null,
      provider: result?.provider ?? null,
      cost_usd: result?.cost_usd ?? null,
      depends_on: n.depends_on,
    };
  });

  const edges = planNodes.flatMap((n) =>
    n.depends_on.map((dep) => ({ source: dep, target: n.node_id }))
  );

  const receipt = run.receipt;

  return (
    <div className="min-h-screen bg-slate-50">
      {/* Header */}
      <header className="border-b border-slate-200 bg-white">
        <div className="max-w-5xl mx-auto px-4 py-3 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <button
              onClick={() => router.push("/")}
              className="text-sm text-slate-600 hover:text-indigo-600 flex items-center gap-1"
            >
              <span className="w-4 h-4" aria-label="back" /> Back to home
            </button>
          </div>
          <div className="flex items-center gap-3">
            <SSEStatus connected={connected} />
            <button
              onClick={pollRun}
              className="p-2 text-slate-600 hover:text-indigo-600 hover:bg-slate-100 rounded-lg transition-colors"
              title="Refresh"
            >
              <RefreshCw className="w-4 h-4" />
            </button>
          </div>
        </div>
      </header>

      <div className="max-w-5xl mx-auto px-4 py-6">
        {/* Run info bar */}
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4 mb-6">
          <div className="rounded-lg border border-slate-200 bg-white p-4 shadow-sm">
            <p className="text-[10px] font-semibold text-slate-500 uppercase tracking-wider">Run ID</p>
            <p className="text-sm font-mono text-slate-700 truncate">{run.run_id}</p>
          </div>
          <div className="rounded-lg border border-slate-200 bg-white p-4 shadow-sm">
            <p className="text-[10px] font-semibold text-slate-500 uppercase tracking-wider">Mode</p>
            <p className="text-sm font-medium text-slate-700 capitalize">
              {modeLabel(run.mode)}
            </p>
          </div>
          <div className="rounded-lg border border-slate-200 bg-white p-4 shadow-sm">
            <p className="text-[10px] font-semibold text-slate-500 uppercase tracking-wider">Status</p>
            <p className="text-sm font-medium">
              {run.status === "completed" ? (
                <span className="text-green-700">✓ Completed</span>
              ) : run.status === "failed" ? (
                <span className="text-red-700">✗ Failed</span>
              ) : (
                <span className="text-slate-600 animate-pulse">{run.status}</span>
              )}
            </p>
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          {/* Left: Live graph */}
          <div className="lg:col-span-2">
            <ExecutionGraph nodes={graphNodes} edges={edges} />
          </div>

          {/* Right: Receipt + Trace */}
          <div className="lg:col-span-1 flex flex-col gap-6">
            {receipt ? (
              <>
                <ReceiptCard receipt={receipt} />
                <TracePanel events={events} />
              </>
            ) : (
              <TracePanel events={events} />
            )}
          </div>
        </div>

        {/* Answer section */}
        {receipt && receipt.answer && (
          <div className="mt-8 rounded-xl border border-slate-200 bg-white shadow-sm p-6">
            <div className="flex items-center justify-between mb-4">
              <h3 className="text-sm font-semibold text-slate-800 flex items-center gap-2">
                <span className="w-4 h-4 text-indigo-600" aria-label="brain" /> Answer
              </h3>
              <span
                className={cn(
                  "px-2 py-1 rounded text-[10px] font-medium",
                  receipt.validation_status === "passed"
                    ? "bg-green-100 text-green-800 border-green-200"
                    : receipt.validation_status === "failed"
                    ? "bg-red-100 text-red-800 border-red-200"
                    : "bg-slate-100 text-slate-600 border-slate-200"
                )}
              >
                {receipt.validation_status}
              </span>
            </div>
            <div className="whitespace-pre-wrap break-words text-slate-700 leading-relaxed">
              {typeof receipt.answer === "string" ? (
                receipt.answer
              ) : (
                JSON.stringify(receipt.answer, null, 2)
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
