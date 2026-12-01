"use client";

import { useEffect, useState, useCallback } from "react";
import { useRouter, useParams } from "next/navigation";
import { useEventSource } from "@/lib/useEventSource";
import { getRun } from "@/lib/api";
import ExecutionGraph from "@/components/ExecutionGraph";
import MetricsDashboard from "@/components/MetricsDashboard";
import ReceiptCard from "@/components/ReceiptCard";
import TracePanel from "@/components/TracePanel";
import SSEStatus from "@/components/SSEStatus";
import { formatMs, formatCost, cn } from "@/lib/utils";
import { RefreshCw } from "lucide-react";
import type { Run, RunEvent, RunMode } from "@/types";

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

const MODE_LABELS: Record<RunMode, string> = {
  fast: "Fast",
  balanced: "Balanced",
  high_assurance: "High Assurance",
};

export default function RunView({
  runId,
  initialRun,
}: {
  runId: string;
  initialRun: Run;
}) {
  const router = useRouter();
  const [run, setRun] = useState<Run>(initialRun);
  const [events, setEvents] = useState<RunEvent[]>([]);
  const [connected, setConnected] = useState(false);
  const [pollInterval, setPollInterval] = useState<NodeJS.Timer | null>(null);
  const [showTrace, setShowTrace] = useState(true);

  const pollRun = useCallback(async () => {
    try {
      const data = await getRun(runId);
      setRun(data);
    } catch {
      // ignore poll errors
    }
  }, [runId]);

  useEffect(() => {
    pollRun();
    const interval = setInterval(pollRun, 1500);
    setPollInterval(interval);
    return () => clearInterval(interval);
  }, [pollRun]);

  useEventSource(
    runId,
    useCallback((event: RunEvent) => {
      setEvents((prev) => [...prev, event]);
      if (
        event.event_type === "run.completed" ||
        event.event_type === "run.abstained"
      ) {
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
  const analysis = run.plan?.dependencies?.analysis as any;

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <header className="border-b border-slate-800 bg-slate-950/80 backdrop-blur sticky top-0 z-50">
        <div className="max-w-7xl mx-auto px-4 py-3 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <button
              onClick={() => router.push("/")}
              className="text-sm text-slate-400 hover:text-white transition-colors flex items-center gap-1"
            >
              <span className="w-4 h-4" /> Back
            </button>
          </div>
          <div className="flex items-center gap-3">
            <SSEStatus connected={connected} />
            <button
              onClick={pollRun}
              className="p-2 text-slate-400 hover:text-white hover:bg-slate-800 rounded-lg transition-colors"
              title="Refresh"
            >
              <RefreshCw className="w-4 h-4" />
            </button>
          </div>
        </div>
      </header>

      <div className="max-w-7xl mx-auto px-4 py-6">
        <div className="grid grid-cols-1 md:grid-cols-4 gap-4 mb-6">
          <div className="rounded-xl border border-slate-800 bg-slate-900 p-4 shadow-lg">
            <div className="text-[10px] font-bold text-slate-400 uppercase tracking-wider mb-1">Run ID</div>
            <div className="text-sm font-mono text-slate-200 truncate">{run.run_id}</div>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-900 p-4 shadow-lg">
            <div className="text-[10px] font-bold text-slate-400 uppercase tracking-wider mb-1">Mode</div>
            <div className="text-sm font-bold text-slate-200 capitalize">{MODE_LABELS[run.mode]}</div>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-900 p-4 shadow-lg">
            <div className="text-[10px] font-bold text-slate-400 uppercase tracking-wider mb-1">Status</div>
            <div
              className={cn(
                "text-sm font-bold capitalize",
                run.status === "completed" ? "text-emerald-400" : run.status === "failed" ? "text-rose-400" : "text-slate-400 animate-pulse"
              )}
            >
              {run.status === "completed" ? "Completed" : run.status === "failed" ? "Failed" : run.status}
            </div>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-900 p-4 shadow-lg">
            <div className="text-[10px] font-bold text-slate-400 uppercase tracking-wider mb-1">Total Cost</div>
            <div className="text-sm font-bold text-slate-200">{formatCost(receipt?.cost_usd)}</div>
            <div className="text-[10px] text-slate-500">{receipt?.cost_basis === "estimated" ? "(estimate)" : receipt?.cost_basis}</div>
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          <div className="lg:col-span-2">
            <div className="rounded-2xl border border-slate-800 bg-slate-900 shadow-2xl overflow-hidden flex flex-col">
              <div className="px-4 py-3 border-b border-slate-800 bg-slate-800/50 flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <div className="w-2 h-2 rounded-full bg-indigo-400" />
                  <h3 className="font-semibold text-slate-100">Live Execution Graph</h3>
                </div>
                <span className="text-xs font-medium text-indigo-400 bg-indigo-500/10 px-2 py-0.5 rounded">
                  {graphNodes.length} nodes
                </span>
              </div>
              <ExecutionGraph nodes={graphNodes} edges={edges} />
            </div>
          </div>

          <div className="lg:col-span-1 flex flex-col gap-6">
            {receipt ? (
              <>
                <ReceiptCard receipt={receipt} analysis={analysis} />
                <MetricsDashboard run={run} receipt={receipt} analysis={analysis} />
              </>
            ) : (
              <div className="flex-1">
                <MetricsDashboard run={run} receipt={null} analysis={analysis} />
              </div>
            )}
            <TracePanel events={events} showTrace={showTrace} onToggle={() => setShowTrace(!showTrace)} />
          </div>
        </div>

        {receipt && receipt.answer && (
          <div className="mt-8 rounded-2xl border border-slate-800 bg-slate-900 shadow-2xl p-6">
            <div className="flex items-center justify-between mb-4">
              <h3 className="text-sm font-semibold text-slate-300 flex items-center gap-2 uppercase tracking-wider">
                <span className="w-4 h-4 text-indigo-400">🧠</span> Answer
              </h3>
              <span
                className={cn(
                  "px-2 py-1 rounded text-[10px] font-medium",
                  receipt.validation_status === "passed"
                    ? "bg-emerald-500/20 text-emerald-400 border-emerald-500/30"
                    : receipt.validation_status === "failed"
                    ? "bg-rose-500/20 text-rose-400 border-rose-500/30"
                    : "bg-slate-500/20 text-slate-600 border-slate-500/30"
                )}
              >
                {receipt.validation_status}
              </span>
            </div>
            <div className="prose prose-sm max-w-none text-slate-300 leading-relaxed">
              {typeof receipt.answer === "string" ? (
                <p className="whitespace-pre-wrap">{receipt.answer}</p>
              ) : (
                <pre className="whitespace-pre-wrap text-xs text-slate-400 bg-slate-800 p-4 rounded-lg overflow-x-auto">
                  {JSON.stringify(receipt.answer, null, 2)}
                </pre>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
