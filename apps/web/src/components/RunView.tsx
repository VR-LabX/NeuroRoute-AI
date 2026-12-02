"use client";

import { useEffect, useState, useCallback } from "react";
import { useRouter } from "next/navigation";
import { useEventSource } from "@/lib/useEventSource";
import { getRun, replayRun, cancelRun } from "@/lib/api";
import ExecutionGraph, { type GraphNode } from "@/components/ExecutionGraph";
import MetricsDashboard from "@/components/MetricsDashboard";
import ReceiptCard from "@/components/ReceiptCard";
import TracePanel from "@/components/TracePanel";
import SSEStatus from "@/components/SSEStatus";
import MarkdownRenderer from "@/components/MarkdownRenderer";
import {
  formatCost,
  formatMs,
  cn,
  componentLabel,
  riskColor,
  taskTypeLabel,
} from "@/lib/utils";
import {
  RefreshCw,
  ArrowLeft,
  Brain,
  ExternalLink,
  Info,
  X,
  TrendingUp,
  CheckCircle,
  XCircle,
  Play,
  GitCompare,
  Terminal,
  SkipBack,
  SkipForward,
  Square,
} from "lucide-react";
import type { Run, RunEvent, RunMode, ReplayProofResponse } from "@/types";

const MODE_LABELS: Record<RunMode, string> = {
  fast: "Fast",
  balanced: "Balanced",
  high_assurance: "High Assurance",
};

type ActiveTab = "overview" | "replay" | "developer";

function redactInput(input: Record<string, any>): Record<string, any> {
  const copy: Record<string, any> = {};
  for (const [k, v] of Object.entries(input || {})) {
    if (k === "uploaded_docs" && Array.isArray(v)) {
      copy[k] = `[${v.length} uploaded document(s)]`;
    } else if (k === "passages" && Array.isArray(v)) {
      copy[k] = `[${v.length} retrieved passage(s)]`;
    } else if (k === "files" && Array.isArray(v)) {
      copy[k] = v.map((f) => ({ filename: f.filename, mime_type: f.mime_type, size: f.size }));
    } else {
      copy[k] = v;
    }
  }
  return copy;
}

export default function RunView({
  runId,
  initialRun,
}: {
  runId: string;
  initialRun: Run | null;
}) {
  const router = useRouter();
  const [run, setRun] = useState<Run | null>(initialRun);
  const [events, setEvents] = useState<RunEvent[]>([]);
  const [sseNodeStates, setSseNodeStates] = useState<Record<string, string>>({});
  const [connected, setConnected] = useState(false);
  const [sseNonce, setSseNonce] = useState(0);
  const [activeTab, setActiveTab] = useState<ActiveTab>("overview");
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);
  const [loadError, setLoadError] = useState("");
  const [cancelling, setCancelling] = useState(false);
  const [replayData, setReplayData] = useState<ReplayProofResponse | null>(null);
  const [replayLoading, setReplayLoading] = useState(false);
  const [replayError, setReplayError] = useState("");
  const [scrubberIndex, setScrubberIndex] = useState<number>(-1);

  const pollRun = useCallback(async () => {
    try {
      const data = await getRun(runId);
      setRun(data);
      setLoadError("");
    } catch (err) {
      setLoadError(err instanceof Error ? err.message : "Failed to load run");
    }
  }, [runId]);

  const isTerminal =
    run?.status === "completed" ||
    run?.status === "failed" ||
    run?.status === "abstained" ||
    run?.status === "cancelled";

  useEffect(() => {
    pollRun();
  }, [pollRun]);

  useEffect(() => {
    if (isTerminal) return;
    const interval = setInterval(pollRun, 1000);
    return () => clearInterval(interval);
  }, [pollRun, isTerminal]);

  useEventSource(
    `${runId}${sseNonce > 0 ? `?r=${sseNonce}` : ""}`.split("?")[0],
    useCallback(
      (event: RunEvent) => {
        setEvents((prev) =>
          prev.some((e) => e.event_id === event.event_id) ? prev : [...prev, event]
        );
        if (event.node_id) {
          if (event.event_type === "node.started") {
            setSseNodeStates((s) => ({ ...s, [event.node_id!]: "running" }));
          } else if (event.event_type === "node.completed") {
            setSseNodeStates((s) => ({ ...s, [event.node_id!]: "completed" }));
          } else if (event.event_type === "node.failed") {
            setSseNodeStates((s) => ({ ...s, [event.node_id!]: event.status || "failed" }));
          }
        }
        if (
          event.event_type === "run.completed" ||
          event.event_type === "run.abstained" ||
          event.event_type === "run.cancelled" ||
          event.event_type === "escalation.triggered"
        ) {
          pollRun();
        }
      },
      [pollRun]
    ),
    useCallback(() => setConnected(false), []),
    useCallback(() => setConnected(true), [])
  );

  const handleCancel = useCallback(async () => {
    setCancelling(true);
    try {
      await cancelRun(runId);
      await pollRun();
    } catch (err) {
      setLoadError(err instanceof Error ? err.message : "Cancel failed");
    } finally {
      setCancelling(false);
    }
  }, [runId, pollRun]);

  const handleRunReplayProof = useCallback(async () => {
    setReplayLoading(true);
    setReplayError("");
    try {
      const res = await replayRun(runId);
      setReplayData(res);
      setScrubberIndex(res.recorded_run.events.length - 1);
    } catch (err) {
      setReplayError(err instanceof Error ? err.message : "Replay failed");
    } finally {
      setReplayLoading(false);
    }
  }, [runId]);

  if (!run) {
    return (
      <div className="min-h-screen bg-grid-pattern text-slate-100 flex items-center justify-center p-6">
        <div className="rounded-2xl border border-slate-800 bg-slate-900 p-8 max-w-md w-full text-center">
          <p className="text-sm text-slate-300 mb-4">
            {loadError ? loadError : "Loading execution state…"}
          </p>
          <button
            onClick={() => router.push("/")}
            className="px-4 py-2 rounded-lg bg-slate-800 text-xs text-slate-200 hover:bg-slate-700"
          >
            ← Back to Workspace
          </button>
        </div>
      </div>
    );
  }

  const planNodes = run.plan?.nodes ?? [];
  const resultsMap = run.results ?? {};
  const receipt = run.receipt;
  const deps = run.plan?.dependencies ?? {};
  const analysis = deps.analysis as any;
  const nodeReasons: Record<string, string> = deps.node_reasons ?? {};
  const nextStepReasons: Record<string, string> = deps.next_step_reasons ?? {};
  const verificationList = receipt?.evidence?.[0]?.verification ?? [];
  const escalationRounds = receipt?.evidence?.[0]?.escalation_rounds ?? 0;
  const escalationReason = receipt?.evidence?.[0]?.escalation_reason;

  // Build full real-event-backed lifecycle graph:
  // Request Analyzer -> Routing Planner -> Plan Nodes -> Verification Gate -> Termination
  const analyzerId = "__analyzer__";
  const plannerId = "__planner__";
  const verifierGateId = "__verification_gate__";
  const termId = "__termination__";

  const hasPlan = Boolean(run.plan);
  const validationEvents = events.filter((e) => e.event_type === "validation.completed");
  const lastValidationEv = validationEvents[validationEvents.length - 1];
  const gateStatus =
    receipt != null
      ? receipt.validation_status === "passed"
        ? "completed"
        : receipt.validation_status === "cancelled"
        ? "cancelled"
        : "failed"
      : lastValidationEv
      ? lastValidationEv.status === "completed"
        ? "completed"
        : "failed"
      : "pending";

  const termStatus =
    run.status === "completed"
      ? "completed"
      : run.status === "cancelled"
      ? "cancelled"
      : run.status === "failed"
      ? "failed"
      : run.status === "abstained"
      ? "skipped"
      : "pending";

  const executionGraphNodes: GraphNode[] = planNodes.map((n) => {
    const result = resultsMap[n.node_id];
    const liveStatus = result?.status ?? sseNodeStates[n.node_id] ?? "pending";
    return {
      id: n.node_id,
      component: n.component,
      component_type: n.component_type,
      status: liveStatus,
      duration_ms: result?.duration_ms ?? null,
      provider: result?.provider ?? null,
      cost_usd: result?.cost_usd ?? null,
      depends_on: n.depends_on.length > 0 ? n.depends_on : [plannerId],
    };
  });

  const terminalPlanNodeIds = executionGraphNodes
    .filter((n) => !planNodes.some((other) => other.depends_on.includes(n.id)))
    .map((n) => n.id);

  const lifecycleNodes: GraphNode[] = [
    {
      id: analyzerId,
      component: "request-analyzer",
      component_type: analysis ? `${analysis.task_type} · ${analysis.risk} risk` : "triage",
      status: hasPlan ? "completed" : "running",
      duration_ms: 1,
      provider: "deterministic",
      cost_usd: 0,
      depends_on: [],
    },
    {
      id: plannerId,
      component: "routing-planner",
      component_type: `${run.mode} policy`,
      status: hasPlan ? "completed" : "pending",
      duration_ms: 1,
      provider: "deterministic",
      cost_usd: 0,
      depends_on: [analyzerId],
    },
    ...executionGraphNodes,
    {
      id: verifierGateId,
      component: "verification-gate",
      component_type: receipt?.verification_outcome?.replace(/_/g, " ") || "evidence gate",
      status: gateStatus,
      duration_ms: null,
      provider: "verifier",
      cost_usd: null,
      depends_on: terminalPlanNodeIds.length > 0 ? terminalPlanNodeIds : [plannerId],
    },
    {
      id: termId,
      component: "termination-node",
      component_type: receipt?.stop_reason?.replace(/_/g, " ") || run.status,
      status: termStatus,
      duration_ms: receipt?.elapsed_ms ?? null,
      provider: "controller",
      cost_usd: receipt?.cost_usd ?? null,
      depends_on: [verifierGateId],
    },
  ];

  const edges = lifecycleNodes.flatMap((n) =>
    n.depends_on.map((dep) => ({ source: dep, target: n.id }))
  );

  const selectedPlanNode = planNodes.find((n) => n.node_id === selectedNodeId);
  const selectedNodeResult = selectedNodeId ? resultsMap[selectedNodeId] : undefined;
  const selectedNodeVerification = verificationList.find((v) => v.node_id === selectedNodeId);

  const timelineEvents = replayData?.recorded_run.events ?? events;
  const activeScrubberIdx =
    scrubberIndex >= 0 && scrubberIndex < timelineEvents.length
      ? scrubberIndex
      : timelineEvents.length - 1;
  const scrubbedEvent = timelineEvents[activeScrubberIdx];

  return (
    <div className="min-h-screen bg-grid-pattern text-slate-100">
      <header className="border-b border-white/10 bg-[#060913]/80 backdrop-blur-xl sticky top-0 z-50">
        <div className="max-w-7xl mx-auto px-5 py-3.5 flex items-center justify-between gap-4">
          <div className="flex items-center gap-4">
            <button
              onClick={() => router.push("/")}
              className="text-sm text-slate-400 hover:text-white transition-colors flex items-center gap-1.5"
            >
              <ArrowLeft className="w-4 h-4" /> Workspace
            </button>
            <span className="text-slate-700">|</span>
            <a href="/benchmark" className="text-xs text-slate-400 hover:text-white">
              Benchmark Proof
            </a>
          </div>

          <div className="hidden md:flex items-center gap-1 bg-slate-900 border border-slate-800 rounded-xl p-1">
            <button
              type="button"
              onClick={() => setActiveTab("overview")}
              className={cn(
                "px-3 py-1.5 rounded-lg text-xs font-medium transition-colors flex items-center gap-1.5",
                activeTab === "overview"
                  ? "bg-indigo-600 text-white"
                  : "text-slate-400 hover:text-white"
              )}
            >
              <Brain className="w-3.5 h-3.5" /> Result &amp; Live Graph
            </button>
            <button
              type="button"
              onClick={() => {
                setActiveTab("replay");
                if (!replayData && isTerminal && !replayLoading) {
                  handleRunReplayProof();
                }
              }}
              className={cn(
                "px-3 py-1.5 rounded-lg text-xs font-medium transition-colors flex items-center gap-1.5",
                activeTab === "replay"
                  ? "bg-indigo-600 text-white"
                  : "text-slate-400 hover:text-white"
              )}
            >
              <GitCompare className="w-3.5 h-3.5" /> Route Replay &amp; Proof
            </button>
            <button
              type="button"
              onClick={() => setActiveTab("developer")}
              className={cn(
                "px-3 py-1.5 rounded-lg text-xs font-medium transition-colors flex items-center gap-1.5",
                activeTab === "developer"
                  ? "bg-indigo-600 text-white"
                  : "text-slate-400 hover:text-white"
              )}
            >
              <Terminal className="w-3.5 h-3.5" /> Developer Trace
            </button>
          </div>

          <div className="flex items-center gap-2.5">
            {!isTerminal && (
              <button
                type="button"
                onClick={handleCancel}
                disabled={cancelling}
                className="px-3 py-1.5 rounded-lg bg-rose-500/15 border border-rose-500/35 text-xs font-semibold text-rose-300 hover:bg-rose-500/25 flex items-center gap-1.5"
              >
                <Square className="w-3 h-3" />
                {cancelling ? "Cancelling…" : "Cancel"}
              </button>
            )}
            <SSEStatus connected={connected} />
            {!connected && !isTerminal && (
              <button
                type="button"
                onClick={() => setSseNonce((n) => n + 1)}
                className="text-[11px] text-indigo-300 hover:text-white underline"
              >
                Reconnect
              </button>
            )}
            <button
              onClick={pollRun}
              className="p-2 text-slate-400 hover:text-white hover:bg-slate-800 rounded-lg transition-colors"
              title="Refresh run state"
            >
              <RefreshCw className="w-4 h-4" />
            </button>
          </div>
        </div>
      </header>

      <div className="max-w-7xl mx-auto px-4 py-6 space-y-6">
        {/* Top KPI Strip */}
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
          <div className="rounded-xl border border-slate-800 bg-slate-900 p-4">
            <div className="text-[10px] font-bold text-slate-400 uppercase tracking-wider mb-1">
              Run ID
            </div>
            <div className="text-sm font-mono text-slate-200 truncate">{run.run_id}</div>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-900 p-4">
            <div className="text-[10px] font-bold text-slate-400 uppercase tracking-wider mb-1">
              Preference
            </div>
            <div className="text-sm font-bold text-slate-200">
              {MODE_LABELS[run.mode] ?? run.mode}
            </div>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-900 p-4">
            <div className="text-[10px] font-bold text-slate-400 uppercase tracking-wider mb-1">
              Status
            </div>
            <div
              className={cn(
                "text-sm font-bold capitalize",
                run.status === "completed"
                  ? "text-emerald-400"
                  : run.status === "abstained"
                  ? "text-amber-400"
                  : run.status === "cancelled"
                  ? "text-slate-300"
                  : run.status === "failed"
                  ? "text-rose-400"
                  : "text-blue-400 animate-pulse"
              )}
            >
              {run.status}
            </div>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-900 p-4">
            <div className="text-[10px] font-bold text-slate-400 uppercase tracking-wider mb-1">
              Total Cost
            </div>
            <div className="text-sm font-bold text-slate-200">
              {formatCost(receipt?.cost_usd)}
            </div>
            <div className="text-[10px] text-slate-500">
              {receipt?.cost_basis ? `(${receipt.cost_basis})` : "estimating…"}
            </div>
          </div>
        </div>

        {/* Routing Assessment Banner */}
        {analysis && (
          <div className="rounded-2xl border border-indigo-500/20 bg-indigo-950/20 p-4 space-y-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-xs font-semibold text-indigo-300 uppercase tracking-wider">
                  Routing Assessment
                </span>
                <span className="px-2 py-0.5 rounded bg-slate-800 border border-slate-700 text-[11px] text-slate-200">
                  {taskTypeLabel(analysis.task_type)}
                </span>
                <span className="px-2 py-0.5 rounded bg-slate-800 border border-slate-700 text-[11px] text-slate-300 capitalize">
                  Complexity: {analysis.complexity}
                </span>
                <span className="px-2 py-0.5 rounded bg-slate-800 border border-slate-700 text-[11px] text-slate-300 capitalize">
                  Evidence Required: {analysis.evidence_required ?? "moderate"}
                </span>
                <span
                  className={cn(
                    "px-2 py-0.5 rounded border text-[11px] capitalize",
                    riskColor(analysis.risk)
                  )}
                >
                  Risk: {analysis.risk}
                </span>
              </div>
              {isTerminal && activeTab !== "replay" && (
                <button
                  type="button"
                  onClick={() => {
                    setActiveTab("replay");
                    if (!replayData && !replayLoading) handleRunReplayProof();
                  }}
                  className="px-3 py-1 rounded-lg bg-indigo-600/20 border border-indigo-500/40 text-xs font-medium text-indigo-300 hover:bg-indigo-600/30 flex items-center gap-1.5"
                >
                  <GitCompare className="w-3.5 h-3.5" /> Compare vs. Fixed Baseline
                </button>
              )}
            </div>
            <p className="text-xs text-slate-300">{analysis.rationale}</p>
          </div>
        )}

        {/* Escalation / Recovery Banner */}
        {escalationRounds > 0 && (
          <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 p-4 flex items-start gap-3">
            <TrendingUp className="w-5 h-5 text-amber-400 shrink-0 mt-0.5" />
            <div>
              <div className="text-xs font-bold text-amber-300 uppercase tracking-wider">
                Bounded Recovery Triggered ({escalationRounds} round{escalationRounds > 1 ? "s" : ""})
              </div>
              <p className="text-xs text-amber-200/90 mt-0.5">
                {escalationReason || "Initial route failed validation; escalated within budget."}
              </p>
            </div>
          </div>
        )}

        {/* Mobile Tab Selector */}
        <div className="flex md:hidden items-center gap-1 bg-slate-900 border border-slate-800 rounded-xl p-1">
          {(["overview", "replay", "developer"] as ActiveTab[]).map((t) => (
            <button
              key={t}
              type="button"
              onClick={() => setActiveTab(t)}
              className={cn(
                "flex-1 py-1.5 rounded-lg text-xs font-medium capitalize",
                activeTab === t ? "bg-indigo-600 text-white" : "text-slate-400"
              )}
            >
              {t === "overview" ? "Result" : t === "replay" ? "Replay & Proof" : "Trace"}
            </button>
          ))}
        </div>

        {/* TAB 1: RESULT & LIVE GRAPH */}
        {activeTab === "overview" && (
          <>
            {receipt && (
              <div className="rounded-2xl border border-slate-800 bg-slate-900 shadow-2xl p-6 space-y-5">
                {receipt.verification_outcome === "demo" && (
                  <div className="rounded-xl border border-purple-500/30 bg-purple-500/10 px-3.5 py-2.5 text-xs text-purple-200 flex items-center justify-between gap-2">
                    <span>
                      <strong>DEMO / MOCK MODE:</strong> Simulated local adapter output — no external LLM inference or independent verification was performed.
                    </span>
                  </div>
                )}
                <div className="flex items-center justify-between">
                  <h3 className="text-sm font-semibold text-slate-200 flex items-center gap-2 uppercase tracking-wider">
                    <Brain className="w-4 h-4 text-indigo-400" />
                    {run.status === "abstained"
                      ? "Qualified Abstention / Result"
                      : run.status === "cancelled"
                      ? "Cancelled Execution"
                      : receipt.verification_outcome === "demo"
                      ? "Demo / Mock Output"
                      : receipt.verification_outcome === "verified"
                      ? "Verified Answer"
                      : receipt.verification_outcome === "partially_verified"
                      ? "Partially Verified Answer"
                      : receipt.verification_outcome === "failed"
                      ? "Execution / Verification Failed"
                      : "Generated Answer (Unverified)"}
                  </h3>
                  <span
                    className={cn(
                      "px-2.5 py-1 rounded text-[11px] font-semibold uppercase border",
                      receipt.verification_outcome === "verified"
                        ? "bg-emerald-500/20 text-emerald-400 border-emerald-500/30"
                        : receipt.verification_outcome === "partially_verified"
                        ? "bg-blue-500/20 text-blue-300 border-blue-500/30"
                        : receipt.verification_outcome === "demo"
                        ? "bg-purple-500/20 text-purple-300 border-purple-500/30"
                        : receipt.verification_outcome === "failed"
                        ? "bg-rose-500/20 text-rose-400 border-rose-500/30"
                        : "bg-amber-500/20 text-amber-300 border-amber-500/30"
                    )}
                  >
                    {(receipt.verification_outcome || receipt.validation_status).replace(/_/g, " ")}
                  </span>
                </div>

                {receipt.answer ? (
                  <MarkdownRenderer content={receipt.answer} />
                ) : (
                  <p className="text-sm text-slate-400">
                    No answer generated (run abstained, cancelled, or failed).
                  </p>
                )}

                {receipt.citations && receipt.citations.length > 0 && (
                  <div className="pt-4 border-t border-slate-800">
                    <h4 className="text-xs font-bold text-slate-400 uppercase tracking-wider mb-2.5">
                      Supporting Evidence &amp; Citations ({receipt.citations.length})
                    </h4>
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
                      {receipt.citations.map((cit, i) => (
                        <div
                          key={`${cit.source_id}-${i}`}
                          className="rounded-xl border border-slate-800 bg-slate-950/60 p-3 flex items-start justify-between gap-2"
                        >
                          <div className="min-w-0">
                            <div className="text-xs font-semibold text-slate-200 truncate">
                              {cit.title}
                            </div>
                            <div className="text-[10px] font-mono text-slate-500 mt-0.5">
                              ID: {cit.source_id}
                              {cit.timestamp ? ` • ${cit.timestamp}` : ""}
                            </div>
                          </div>
                          {cit.url && cit.url.startsWith("http") && (
                            <a
                              href={cit.url}
                              target="_blank"
                              rel="noreferrer"
                              className="text-indigo-400 hover:text-indigo-300 shrink-0"
                              title={cit.url}
                            >
                              <ExternalLink className="w-3.5 h-3.5" />
                            </a>
                          )}
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {receipt.limitations && receipt.limitations.length > 0 && (
                  <div className="pt-3 border-t border-slate-800 flex items-start gap-2.5 text-xs text-slate-400">
                    <Info className="w-4 h-4 text-slate-400 shrink-0 mt-0.5" />
                    <ul className="space-y-1">
                      {receipt.limitations.map((lim, idx) => (
                        <li key={idx}>{lim}</li>
                      ))}
                    </ul>
                  </div>
                )}
              </div>
            )}

            <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
              <div className="lg:col-span-2 space-y-4">
                <div className="rounded-2xl border border-slate-800 bg-slate-900 shadow-2xl overflow-hidden flex flex-col">
                  <div className="px-4 py-3 border-b border-slate-800 bg-slate-800/50 flex items-center justify-between">
                    <div className="flex items-center gap-2">
                      <div className="w-2 h-2 rounded-full bg-indigo-400" />
                      <h3 className="font-semibold text-slate-100 text-sm">
                        Live Execution Graph
                      </h3>
                      <span className="text-[11px] text-slate-400">
                        (click any node to inspect)
                      </span>
                    </div>
                    <span className="text-xs font-medium text-indigo-400 bg-indigo-500/10 px-2 py-0.5 rounded">
                      {lifecycleNodes.length} stages
                    </span>
                  </div>
                  <ExecutionGraph
                    nodes={lifecycleNodes}
                    edges={edges}
                    selectedNodeId={selectedNodeId}
                    onSelectNode={(nid) =>
                      setSelectedNodeId((prev) => (prev === nid ? null : nid))
                    }
                  />
                </div>

                {/* Lifecycle Inspector for Analyzer / Planner / Gate / Termination */}
                {selectedNodeId && selectedNodeId.startsWith("__") && (
                  <div className="rounded-2xl border border-indigo-500/30 bg-slate-900 p-5 shadow-xl space-y-3">
                    <div className="flex items-center justify-between">
                      <h4 className="text-sm font-bold text-white">
                        {componentLabel(
                          lifecycleNodes.find((n) => n.id === selectedNodeId)?.component || ""
                        )}
                      </h4>
                      <button
                        onClick={() => setSelectedNodeId(null)}
                        className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800"
                      >
                        <X className="w-4 h-4" />
                      </button>
                    </div>
                    <pre className="text-[11px] text-slate-300 bg-slate-950 border border-slate-800 rounded-xl p-3 overflow-x-auto max-h-56">
                      {JSON.stringify(
                        selectedNodeId === analyzerId
                          ? analysis
                          : selectedNodeId === plannerId
                          ? { route: run.plan?.route, max_nodes: run.plan?.max_nodes, timeout_ms: run.plan?.timeout_ms }
                          : selectedNodeId === verifierGateId
                          ? { verification: verificationList, confidence: deps.confidence }
                          : { stop_reason: receipt?.stop_reason, status: run.status, budget: receipt?.budget_consumption },
                        null,
                        2
                      )}
                    </pre>
                  </div>
                )}

                {/* 7-Question Interactive Node Inspector */}
                {selectedPlanNode && (
                  <div className="rounded-2xl border border-indigo-500/30 bg-slate-900 p-5 shadow-xl space-y-4">
                    <div className="flex items-center justify-between">
                      <div>
                        <div className="text-[10px] font-bold text-indigo-400 uppercase tracking-wider">
                          Explainable Node Inspector
                        </div>
                        <h4 className="text-base font-bold text-white flex items-center gap-2">
                          {componentLabel(selectedPlanNode.component)}
                          <span className="text-xs font-mono text-slate-400">
                            ({selectedPlanNode.node_id.slice(0, 12)})
                          </span>
                        </h4>
                      </div>
                      <button
                        onClick={() => setSelectedNodeId(null)}
                        className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800"
                      >
                        <X className="w-4 h-4" />
                      </button>
                    </div>

                    <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs">
                      <div className="rounded-xl bg-slate-950/70 border border-slate-800 p-3">
                        <div className="text-[10px] font-bold text-indigo-400 uppercase mb-1">
                          Why was this component selected?
                        </div>
                        <p className="text-slate-300">
                          {nodeReasons[selectedPlanNode.node_id] ||
                            `Selected for ${selectedPlanNode.component_type} step in the ${run.mode} execution policy.`}
                        </p>
                      </div>
                      <div className="rounded-xl bg-slate-950/70 border border-slate-800 p-3">
                        <div className="text-[10px] font-bold text-emerald-400 uppercase mb-1">
                          What caused the next step?
                        </div>
                        <p className="text-slate-300">
                          {nextStepReasons[selectedPlanNode.node_id] ||
                            "Completed step passed telemetry to downstream gate."}
                        </p>
                      </div>
                    </div>

                    <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
                      <div className="rounded-lg bg-slate-950/60 border border-slate-800 p-2.5">
                        <div className="text-slate-500 text-[10px] uppercase">Status</div>
                        <div className="font-semibold text-slate-200 capitalize mt-0.5">
                          {selectedNodeResult?.status ?? sseNodeStates[selectedPlanNode.node_id] ?? "pending"}
                        </div>
                      </div>
                      <div className="rounded-lg bg-slate-950/60 border border-slate-800 p-2.5">
                        <div className="text-slate-500 text-[10px] uppercase">Provider</div>
                        <div className="font-semibold text-slate-200 mt-0.5">
                          {selectedNodeResult?.provider ?? "—"}
                        </div>
                      </div>
                      <div className="rounded-lg bg-slate-950/60 border border-slate-800 p-2.5">
                        <div className="text-slate-500 text-[10px] uppercase">Duration</div>
                        <div className="font-mono text-slate-200 mt-0.5">
                          {selectedNodeResult?.duration_ms != null
                            ? `${selectedNodeResult.duration_ms} ms`
                            : "—"}
                        </div>
                      </div>
                      <div className="rounded-lg bg-slate-950/60 border border-slate-800 p-2.5">
                        <div className="text-slate-500 text-[10px] uppercase">Cost</div>
                        <div className="font-mono text-slate-200 mt-0.5">
                          {formatCost(selectedNodeResult?.cost_usd)}
                        </div>
                      </div>
                    </div>

                    {selectedNodeVerification && (
                      <div className="rounded-xl bg-slate-950/60 border border-slate-800 p-3 flex flex-wrap items-center justify-between gap-2 text-xs">
                        <div className="flex items-center gap-2">
                          {selectedNodeVerification.passed ? (
                            <CheckCircle className="w-4 h-4 text-emerald-400" />
                          ) : (
                            <XCircle className="w-4 h-4 text-rose-400" />
                          )}
                          <span className="text-slate-200">
                            Checks: {selectedNodeVerification.checks.join(", ")}
                          </span>
                        </div>
                        {selectedNodeVerification.decision && (
                          <span className="px-2 py-0.5 rounded bg-slate-800 text-[10px] font-mono uppercase text-slate-300">
                            Decision: {selectedNodeVerification.decision}
                          </span>
                        )}
                      </div>
                    )}

                    <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                      <div>
                        <div className="text-[10px] font-bold text-slate-400 uppercase mb-1">
                          Input Received (Sanitized)
                        </div>
                        <pre className="text-[11px] text-slate-300 bg-slate-950 border border-slate-800 rounded-xl p-3 overflow-x-auto max-h-48">
                          {JSON.stringify(redactInput(selectedPlanNode.input), null, 2)}
                        </pre>
                      </div>
                      <div>
                        <div className="text-[10px] font-bold text-slate-400 uppercase mb-1">
                          Output Returned / Usage
                        </div>
                        <pre className="text-[11px] text-slate-300 bg-slate-950 border border-slate-800 rounded-xl p-3 overflow-x-auto max-h-48">
                          {JSON.stringify(
                            selectedNodeResult?.error
                              ? { error: selectedNodeResult.error }
                              : {
                                  output: selectedNodeResult?.output,
                                  usage: selectedNodeResult?.usage,
                                },
                            null,
                            2
                          )}
                        </pre>
                      </div>
                    </div>
                  </div>
                )}
              </div>

              <div className="lg:col-span-1 flex flex-col gap-5">
                {receipt && <ReceiptCard receipt={receipt} analysis={analysis} />}
                <MetricsDashboard run={run} receipt={receipt} analysis={analysis} />
              </div>
            </div>
          </>
        )}

        {/* TAB 2: ROUTE REPLAY & PROOF */}
        {activeTab === "replay" && (
          <div className="space-y-6">
            <div className="rounded-2xl border border-slate-800 bg-slate-900 p-6 space-y-4">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                <div>
                  <h3 className="text-lg font-bold text-white flex items-center gap-2">
                    <GitCompare className="w-5 h-5 text-indigo-400" />
                    Route Replay &amp; Counterfactual Proof
                  </h3>
                  <p className="text-xs text-slate-400 mt-0.5">
                    Compare the recorded NeuroRoute execution against experimental counterfactual reruns on this exact input.
                  </p>
                </div>
                <button
                  type="button"
                  onClick={handleRunReplayProof}
                  disabled={replayLoading || !isTerminal}
                  className="px-4 py-2 rounded-xl bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 text-xs font-semibold text-white flex items-center gap-1.5"
                >
                  <Play className="w-3.5 h-3.5" />
                  {replayLoading ? "Running Counterfactuals…" : "Re-run Counterfactual Proof"}
                </button>
              </div>

              {replayError && <p className="text-xs text-rose-400">{replayError}</p>}

              {timelineEvents.length > 0 && (
                <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-4 space-y-3">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-semibold text-slate-300">
                      Recorded Execution Timeline Replay ({activeScrubberIdx + 1} / {timelineEvents.length})
                    </span>
                    <div className="flex items-center gap-2">
                      <button
                        type="button"
                        onClick={() => setScrubberIndex(Math.max(0, activeScrubberIdx - 1))}
                        className="p-1 rounded bg-slate-800 hover:bg-slate-700 text-slate-300"
                      >
                        <SkipBack className="w-3.5 h-3.5" />
                      </button>
                      <button
                        type="button"
                        onClick={() =>
                          setScrubberIndex(
                            Math.min(timelineEvents.length - 1, activeScrubberIdx + 1)
                          )
                        }
                        className="p-1 rounded bg-slate-800 hover:bg-slate-700 text-slate-300"
                      >
                        <SkipForward className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={Math.max(0, timelineEvents.length - 1)}
                    value={activeScrubberIdx}
                    onChange={(e) => setScrubberIndex(parseInt(e.target.value, 10))}
                    className="w-full accent-indigo-500"
                  />
                  {scrubbedEvent && (
                    <div className="text-xs bg-slate-900 border border-slate-800 rounded-lg p-3 flex flex-col gap-1">
                      <div className="flex items-center justify-between">
                        <span className="font-mono font-semibold text-indigo-300">
                          {scrubbedEvent.event_type} ({scrubbedEvent.status})
                        </span>
                        <span className="text-[10px] font-mono text-slate-500">
                          {new Date(scrubbedEvent.timestamp).toLocaleTimeString()}
                        </span>
                      </div>
                      {scrubbedEvent.payload && (
                        <pre className="text-[10px] text-slate-400 overflow-x-auto">
                          {JSON.stringify(scrubbedEvent.payload, null, 2)}
                        </pre>
                      )}
                    </div>
                  )}
                </div>
              )}

              {replayData && (
                <>
                  <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                    <div className="rounded-xl border border-indigo-500/40 bg-indigo-950/20 p-4 space-y-2.5">
                      <div className="flex items-center justify-between">
                        <span className="text-xs font-bold text-indigo-300 uppercase">
                          NeuroRoute Adaptive
                        </span>
                        <span className="text-[10px] px-2 py-0.5 rounded bg-indigo-500/20 text-indigo-300">
                          recorded_execution
                        </span>
                      </div>
                      <div className="text-xs font-mono text-slate-200">
                        {replayData.recorded_run.route.map(componentLabel).join(" → ")}
                      </div>
                      <div className="grid grid-cols-2 gap-2 text-xs">
                        <div>
                          <div className="text-[10px] text-slate-500">Cost</div>
                          <div className="font-bold text-emerald-400">
                            {formatCost(replayData.recorded_run.cost_usd)}
                          </div>
                        </div>
                        <div>
                          <div className="text-[10px] text-slate-500">Latency</div>
                          <div className="font-bold text-white">
                            {formatMs(replayData.recorded_run.elapsed_ms)}
                          </div>
                        </div>
                      </div>
                      <div className="text-[11px] text-slate-400">
                        Validation: <strong className="text-slate-200">{replayData.recorded_run.validation_status}</strong> • Citations: {replayData.recorded_run.citations_count}
                      </div>
                    </div>

                    <div className="rounded-xl border border-slate-700 bg-slate-950/60 p-4 space-y-2.5">
                      <div className="flex items-center justify-between">
                        <span className="text-xs font-bold text-slate-300 uppercase">
                          Fixed Baseline
                        </span>
                        <span className="text-[10px] px-2 py-0.5 rounded bg-slate-800 text-slate-400">
                          experimental_rerun
                        </span>
                      </div>
                      <div className="text-xs font-mono text-slate-400">
                        {replayData.counterfactuals.fixed_baseline.route.map(componentLabel).join(" → ")}
                      </div>
                      <div className="grid grid-cols-2 gap-2 text-xs">
                        <div>
                          <div className="text-[10px] text-slate-500">Cost</div>
                          <div className="font-bold text-slate-200">
                            {formatCost(replayData.counterfactuals.fixed_baseline.cost_usd)}
                          </div>
                        </div>
                        <div>
                          <div className="text-[10px] text-slate-500">Latency</div>
                          <div className="font-bold text-slate-200">
                            {formatMs(replayData.counterfactuals.fixed_baseline.elapsed_ms)}
                          </div>
                        </div>
                      </div>
                      <div className="text-[11px] text-slate-400 line-clamp-2">
                        {replayData.counterfactuals.fixed_baseline.output}
                      </div>
                    </div>

                    <div className="rounded-xl border border-slate-700 bg-slate-950/60 p-4 space-y-2.5">
                      <div className="flex items-center justify-between">
                        <span className="text-xs font-bold text-slate-300 uppercase">
                          Fast-Only (Unverified)
                        </span>
                        <span className="text-[10px] px-2 py-0.5 rounded bg-slate-800 text-slate-400">
                          experimental_rerun
                        </span>
                      </div>
                      <div className="text-xs font-mono text-slate-400">
                        {(replayData.counterfactuals.fast_only.route ?? ["mock-model"]).map(componentLabel).join(" → ")}
                      </div>
                      <div className="grid grid-cols-2 gap-2 text-xs">
                        <div>
                          <div className="text-[10px] text-slate-500">Cost</div>
                          <div className="font-bold text-slate-200">
                            {formatCost(replayData.counterfactuals.fast_only.cost_usd)}
                          </div>
                        </div>
                        <div>
                          <div className="text-[10px] text-slate-500">Latency</div>
                          <div className="font-bold text-slate-200">
                            {formatMs(replayData.counterfactuals.fast_only.elapsed_ms)}
                          </div>
                        </div>
                      </div>
                      <div className="text-[11px] text-slate-400 line-clamp-2">
                        {replayData.counterfactuals.fast_only.output || "—"}
                      </div>
                    </div>
                  </div>

                  <div className="grid grid-cols-1 md:grid-cols-2 gap-3 pt-2">
                    {replayData.proof_questions.map((pq, i) => (
                      <div
                        key={i}
                        className="rounded-xl border border-slate-800 bg-slate-950/60 p-4 space-y-1"
                      >
                        <div className="text-xs font-semibold text-indigo-300">{pq.question}</div>
                        <p className="text-xs text-slate-300">{pq.answer}</p>
                      </div>
                    ))}
                  </div>
                </>
              )}
            </div>
          </div>
        )}

        {/* TAB 3: DEVELOPER TRACE */}
        {activeTab === "developer" && (
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <TracePanel events={events} showTrace={true} onToggle={() => {}} />
            <div className="rounded-2xl border border-slate-800 bg-slate-900 p-5 space-y-3">
              <h3 className="text-xs font-bold text-slate-400 uppercase tracking-wider">
                Sanitized JSON Execution Receipt
              </h3>
              <pre className="text-[11px] text-slate-300 bg-slate-950 border border-slate-800 rounded-xl p-4 overflow-x-auto max-h-[420px]">
                {JSON.stringify(receipt ?? { status: run.status, plan: run.plan }, null, 2)}
              </pre>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
