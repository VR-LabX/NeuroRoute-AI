"use client";

import { useEffect, useState, useCallback, useMemo } from "react";
import { useRouter } from "next/navigation";
import { useEventSource } from "@/lib/useEventSource";
import { deriveExecutionState, mergeEvents } from "@/lib/executionState";
import { buildExecutionGraphLayout, buildNodeInspection } from "@/lib/graphLayout";
import { createRun, getRun, replayRun, cancelRun } from "@/lib/api";
import ExecutionGraph from "@/components/ExecutionGraph";
import ReceiptCard from "@/components/ReceiptCard";
import TracePanel from "@/components/TracePanel";
import SSEStatus from "@/components/SSEStatus";
import Navbar from "@/components/Navbar";
import ResultPanel from "@/components/ResultPanel";
import {
  formatCost,
  formatMs,
  cn,
  componentLabel,
  riskColor,
  taskTypeLabel,
} from "@/lib/utils";
import {
  buildRouteExplanation,
  formatVerificationSummary,
  formatPerformanceSummary,
} from "@/lib/presentation";
import {
  RefreshCw,
  Brain,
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
  Activity,
  Clock,
  ArrowRight,
  ChevronDown,
  ChevronRight,
  Send,
  Zap,
  User,
} from "lucide-react";
import type { AnalysisSummary, ReplayProofResponse, Run, RunEvent, RunMode } from "@/types";

const MODE_LABELS: Record<RunMode, string> = {
  fast: "Fast",
  balanced: "Balanced",
  high_assurance: "High Assurance",
};

type ActiveTab = "overview" | "replay" | "developer";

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
  const [connected, setConnected] = useState(false);
  const [sseNonce, setSseNonce] = useState(0);
  const [activeTab, setActiveTab] = useState<ActiveTab>("overview");
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);
  const [showRawNodePayload, setShowRawNodePayload] = useState(false);
  const [loadError, setLoadError] = useState("");
  const [cancelling, setCancelling] = useState(false);
  const [nowMs, setNowMs] = useState<number>(() => Date.now());
  const [replayData, setReplayData] = useState<ReplayProofResponse | null>(null);
  const [replayLoading, setReplayLoading] = useState(false);
  const [replayError, setReplayError] = useState("");
  const [scrubberIndex, setScrubberIndex] = useState<number>(-1);
  const [followUpQuery, setFollowUpQuery] = useState("");
  const [followUpMode, setFollowUpMode] = useState<RunMode>(initialRun?.mode ?? "balanced");
  const [includePriorContext, setIncludePriorContext] = useState(true);
  const [followUpSubmitting, setFollowUpSubmitting] = useState(false);
  const [followUpError, setFollowUpError] = useState("");

  const pollRun = useCallback(async () => {
    try {
      const data = await getRun(runId);
      setRun(data);
      setLoadError("");
    } catch (err) {
      setLoadError(err instanceof Error ? err.message : "Failed to load run");
    }
  }, [runId]);

  const derived = useMemo(
    () => deriveExecutionState(run, events, { nowMs }),
    [run, events, nowMs]
  );

  const isTerminal =
    derived.isTerminal ||
    run?.status === "completed" ||
    run?.status === "failed" ||
    run?.status === "abstained" ||
    run?.status === "cancelled";

  useEffect(() => {
    let cancelled = false;
    getRun(runId)
      .then((data) => {
        if (!cancelled) {
          setRun(data);
          setLoadError("");
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setLoadError(err instanceof Error ? err.message : "Failed to load run");
        }
      });
    return () => {
      cancelled = true;
    };
  }, [runId]);

  useEffect(() => {
    if (isTerminal) return;
    const pollId = setInterval(pollRun, 1000);
    const clockId = setInterval(() => setNowMs(Date.now()), 150);
    return () => {
      clearInterval(pollId);
      clearInterval(clockId);
    };
  }, [pollRun, isTerminal]);

  useEventSource(
    runId,
    useCallback(
      (event: RunEvent) => {
        setEvents((prev) => mergeEvents(prev, [event]));
        if (
          event.event_type === "plan.created" ||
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
    useCallback(() => setConnected(true), []),
    sseNonce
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

  const layout = useMemo(
    () => (run ? buildExecutionGraphLayout(run, derived) : null),
    [run, derived]
  );

  const selectedInspection = useMemo(() => {
    if (!run || !layout || !selectedNodeId) return null;
    return buildNodeInspection(selectedNodeId, run, derived, layout, events);
  }, [run, layout, selectedNodeId, derived, events]);

  if (!run || !layout) {
    return (
      <div className="min-h-screen bg-grid-pattern text-zinc-950 overflow-x-hidden">
        <Navbar activeRoute="run" wide />
        <div className="max-w-3xl mx-auto px-4 sm:px-5 py-16">
          <div className="rounded-2xl border border-zinc-200 bg-white p-8 text-center shadow-sm space-y-4">
            {loadError ? (
              <>
                <div className="w-10 h-10 rounded-full bg-rose-50 border border-rose-200 text-rose-700 flex items-center justify-center mx-auto">
                  <XCircle className="w-5 h-5" />
                </div>
                <div className="space-y-1">
                  <h1 className="text-sm font-bold text-zinc-950">Unable to load run</h1>
                  <p className="text-xs text-zinc-600">{loadError}</p>
                </div>
                <div className="flex items-center justify-center gap-2 pt-1">
                  <button
                    type="button"
                    onClick={pollRun}
                    className="px-4 py-2 rounded-lg border border-zinc-200 bg-white text-xs font-medium text-zinc-800 hover:bg-zinc-100 inline-flex items-center gap-1.5"
                  >
                    <RefreshCw className="w-3.5 h-3.5" /> Retry
                  </button>
                  <button
                    type="button"
                    onClick={() => router.push("/")}
                    className="px-4 py-2 rounded-lg bg-zinc-950 text-xs font-medium text-white hover:bg-zinc-800"
                  >
                    ← Back to Workspace
                  </button>
                </div>
              </>
            ) : (
              <>
                <div className="w-10 h-10 rounded-full bg-zinc-100 border border-zinc-200 text-zinc-700 flex items-center justify-center mx-auto">
                  <Activity className="w-5 h-5 animate-pulse motion-reduce:animate-none" />
                </div>
                <div className="space-y-1">
                  <h1 className="text-sm font-bold text-zinc-950">Loading execution workspace…</h1>
                  <p className="text-xs text-zinc-600">
                    Fetching routing analysis, dependency graph, and run telemetry for{" "}
                    <span className="font-mono">{runId}</span>.
                  </p>
                </div>
              </>
            )}
          </div>
        </div>
      </div>
    );
  }

  const receipt = run.receipt;
  const deps = run.plan?.dependencies;
  const analysis: AnalysisSummary | undefined = deps?.analysis;
  const queryText =
    typeof deps?.query === "string" && deps.query.trim()
      ? deps.query.trim()
      : null;
  const escalationRounds =
    receipt?.evidence?.[0]?.escalation_rounds ?? derived.escalations.length;
  const escalationReason =
    receipt?.evidence?.[0]?.escalation_reason ?? derived.escalations[0]?.reason;
  const verifSummary = receipt ? formatVerificationSummary(receipt, run.status) : null;
  const perfSummary = receipt ? formatPerformanceSummary(receipt) : null;
  const liveDecisionExplanation =
    receipt || derived.isTerminal || derived.escalations.length > 0
      ? buildRouteExplanation(run.plan, receipt, events)
      : derived.rationale;

  const handleFollowUpSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = followUpQuery.trim();
    if (!trimmed || followUpSubmitting) return;
    setFollowUpError("");
    setFollowUpSubmitting(true);
    try {
      const priorAnswer = run?.receipt?.answer?.trim();
      const priorPrompt = typeof run?.plan?.dependencies?.query === "string"
        ? run.plan.dependencies.query.trim()
        : "";
      const composedQuery =
        includePriorContext && priorAnswer
          ? `Prior prompt: ${priorPrompt.slice(0, 400)}\nPrior answer summary: ${priorAnswer.slice(0, 800)}\n\nFollow-up question: ${trimmed}`.slice(0, 4000)
          : trimmed;
      const res = await createRun({
        query: composedQuery,
        mode: followUpMode,
      });
      setFollowUpQuery("");
      router.push(`/run/${res.run_id}`);
    } catch (err) {
      setFollowUpError(err instanceof Error ? err.message : "Failed to start follow-up run");
    } finally {
      setFollowUpSubmitting(false);
    }
  };

  const timelineEvents = replayData?.recorded_run.events ?? events;
  const activeScrubberIdx =
    scrubberIndex >= 0 && scrubberIndex < timelineEvents.length
      ? scrubberIndex
      : timelineEvents.length - 1;
  const scrubbedEvent = timelineEvents[activeScrubberIdx];

  return (
    <div className="min-h-screen bg-grid-pattern text-zinc-950 overflow-x-hidden">
      <Navbar
        activeRoute="run"
        wide
        centerExtra={
          <div className="hidden md:flex items-center gap-1 bg-zinc-100/90 border border-zinc-200/80 rounded-full p-1">
            <button
              type="button"
              onClick={() => setActiveTab("overview")}
              className={cn(
                "px-3 py-1 rounded-full text-xs font-medium transition-all flex items-center gap-1.5",
                activeTab === "overview"
                  ? "bg-white text-zinc-950 shadow-xs font-semibold"
                  : "text-zinc-600 hover:text-zinc-950"
              )}
            >
              <Brain className="w-3.5 h-3.5" /> Graph &amp; Result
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
                "px-3 py-1 rounded-full text-xs font-medium transition-all flex items-center gap-1.5",
                activeTab === "replay"
                  ? "bg-white text-zinc-950 shadow-xs font-semibold"
                  : "text-zinc-600 hover:text-zinc-950"
              )}
            >
              <GitCompare className="w-3.5 h-3.5" /> Replay &amp; Proof
            </button>
            <button
              type="button"
              onClick={() => setActiveTab("developer")}
              className={cn(
                "px-3 py-1 rounded-full text-xs font-medium transition-all flex items-center gap-1.5",
                activeTab === "developer"
                  ? "bg-white text-zinc-950 shadow-xs font-semibold"
                  : "text-zinc-600 hover:text-zinc-950"
              )}
            >
              <Terminal className="w-3.5 h-3.5" /> Trace
            </button>
          </div>
        }
        rightSlot={
          <>
            {!isTerminal && (
              <button
                type="button"
                onClick={handleCancel}
                disabled={cancelling}
                className="px-3 py-1 rounded-full bg-rose-50 border border-rose-200 text-xs font-semibold text-rose-700 hover:bg-rose-100 flex items-center gap-1.5"
              >
                <Square className="w-3 h-3" />
                {cancelling ? "Cancelling…" : "Cancel"}
              </button>
            )}
            <SSEStatus connected={connected && !isTerminal} />
            {!connected && !isTerminal && (
              <button
                type="button"
                onClick={() => setSseNonce((n) => n + 1)}
                className="text-[11px] text-zinc-700 hover:text-zinc-950 underline"
              >
                Reconnect
              </button>
            )}
            <button
              onClick={pollRun}
              className="w-8 h-8 rounded-full border border-zinc-200 bg-white text-zinc-600 hover:text-zinc-950 hover:bg-zinc-100 flex items-center justify-center transition-colors"
              title="Refresh run state"
            >
              <RefreshCw className="w-3.5 h-3.5" />
            </button>
          </>
        }
      />

      <div className="max-w-7xl mx-auto px-4 sm:px-5 py-5 space-y-4">
        {/* Mobile Tab Selector (placed cleanly above Routing Assessment so Graph directly follows Assessment) */}
        <div className="flex md:hidden items-center gap-1 bg-white border border-zinc-200 rounded-xl p-1">
          {(["overview", "replay", "developer"] as ActiveTab[]).map((t) => (
            <button
              key={t}
              type="button"
              onClick={() => {
                setActiveTab(t);
                if (t === "replay" && !replayData && isTerminal && !replayLoading) {
                  handleRunReplayProof();
                }
              }}
              className={cn(
                "flex-1 py-1.5 rounded-lg text-xs font-medium capitalize",
                activeTab === t ? "bg-zinc-950 text-white" : "text-zinc-600"
              )}
            >
              {t === "overview"
                ? "Graph & Result"
                : t === "replay"
                ? "Replay & Proof"
                : "Trace"}
            </button>
          ))}
        </div>

        {/* 1. USER PROMPT & COMPACT ROUTING ASSESSMENT */}
        <section
          aria-label="Routing assessment"
          className="nr-card-surface bg-white rounded-2xl border border-zinc-200 p-4 sm:px-5 space-y-3"
        >
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div className="min-w-0 flex-1 space-y-2">
              <div className="flex flex-wrap items-center gap-2">
                <span className="inline-flex items-center gap-1.5 text-[10px] font-bold uppercase tracking-wider text-zinc-700 bg-zinc-100 border border-zinc-200 px-2 py-0.5 rounded-full">
                  <User className="w-3 h-3 text-zinc-600" />
                  Prompt
                </span>
                <span className="text-[11px] font-mono text-zinc-500 bg-zinc-50 border border-zinc-200/90 px-2 py-0.5 rounded-md max-w-full truncate">
                  {run.run_id}
                </span>
                <span
                  className={cn(
                    "px-2 py-0.5 rounded-md text-[11px] font-semibold capitalize border",
                    derived.runStatus === "completed"
                      ? "bg-emerald-50 text-emerald-700 border-emerald-200"
                      : derived.runStatus === "abstained"
                      ? "bg-amber-50 text-amber-800 border-amber-200"
                      : derived.runStatus === "cancelled"
                      ? "bg-zinc-100 text-zinc-700 border-zinc-300"
                      : derived.runStatus === "failed"
                      ? "bg-rose-50 text-rose-700 border-rose-200"
                      : "bg-zinc-950 text-white border-zinc-950"
                  )}
                >
                  {derived.runStatus}
                </span>
                <span className="text-[11px] font-medium text-zinc-700 bg-zinc-50 border border-zinc-200 px-2 py-0.5 rounded-md">
                  {MODE_LABELS[run.mode] ?? run.mode}
                </span>
                <span className="text-[11px] font-mono nr-tabular text-zinc-600 inline-flex items-center gap-1">
                  <Clock className="w-3 h-3 text-zinc-500" />
                  {formatMs(derived.elapsedMs)}
                </span>
                {receipt && (
                  <span className="text-[11px] font-mono nr-tabular text-emerald-700">
                    ·{" "}
                    {receipt.cost_usd != null
                      ? `${formatCost(receipt.cost_usd)} (${receipt.cost_basis})`
                      : "Cost unavailable"}
                  </span>
                )}
              </div>
              {queryText && (
                <p
                  className="text-sm sm:text-[15px] font-medium text-zinc-950 break-words leading-relaxed bg-zinc-50 border border-zinc-200 rounded-xl px-3.5 py-2.5"
                  title={queryText}
                >
                  {queryText}
                </p>
              )}
            </div>

            {isTerminal && activeTab !== "replay" && (
              <button
                type="button"
                onClick={() => {
                  setActiveTab("replay");
                  if (!replayData && !replayLoading) handleRunReplayProof();
                }}
                className="px-3 py-1.5 rounded-xl bg-zinc-950 border border-zinc-950 text-xs font-medium text-white hover:bg-zinc-800 flex items-center gap-1.5 shrink-0"
              >
                <GitCompare className="w-3.5 h-3.5" /> Compare Baseline
              </button>
            )}
          </div>

          {(analysis || derived.taskType || liveDecisionExplanation) && (
            <div className="pt-2.5 border-t border-zinc-100 flex flex-col lg:flex-row lg:items-center justify-between gap-2.5">
              <div className="flex flex-wrap items-center gap-1.5">
                <span className="text-[10px] font-bold text-zinc-600 uppercase tracking-wider mr-1">
                  Routing Assessment
                </span>
                <span className="px-2 py-0.5 rounded bg-zinc-100 border border-zinc-200 text-[11px] font-medium text-zinc-800">
                  {taskTypeLabel(analysis?.task_type ?? derived.taskType ?? "general")}
                </span>
                <span className="px-2 py-0.5 rounded bg-zinc-100 border border-zinc-200 text-[11px] text-zinc-700 capitalize">
                  Complexity: {analysis?.complexity ?? derived.complexity ?? "—"}
                </span>
                <span className="px-2 py-0.5 rounded bg-zinc-100 border border-zinc-200 text-[11px] text-zinc-700 capitalize">
                  Evidence: {analysis?.evidence_required ?? "moderate"}
                </span>
                <span
                  className={cn(
                    "px-2 py-0.5 rounded border text-[11px] capitalize font-medium",
                    riskColor(analysis?.risk ?? derived.risk ?? "low")
                  )}
                >
                  Risk: {analysis?.risk ?? derived.risk ?? "low"}
                </span>
              </div>
              {liveDecisionExplanation && (
                <p className="text-xs text-zinc-700 lg:text-right break-words">
                  {liveDecisionExplanation}
                </p>
              )}
            </div>
          )}
        </section>

        {/* TAB 1: GRAPH-FIRST EXECUTION WORKSPACE */}
        {activeTab === "overview" && (
          <>
            {/* 2. VISUAL CENTERPIECE: LIVE EXECUTION GRAPH (immediately after Routing Assessment) */}
            <section
              aria-labelledby="execution-graph-heading"
              className="rounded-2xl border border-zinc-200 bg-white shadow-sm overflow-hidden flex flex-col"
            >
              <div className="px-4 sm:px-5 py-3 border-b border-zinc-200 bg-zinc-50 flex flex-wrap items-center justify-between gap-3">
                <div className="flex items-center gap-2.5 min-w-0">
                  <Activity
                    className={cn(
                      "w-4 h-4 shrink-0",
                      !isTerminal
                        ? "text-zinc-900 animate-pulse motion-reduce:animate-none"
                        : "text-zinc-700"
                    )}
                  />
                  <div className="min-w-0">
                    <div className="flex flex-wrap items-center gap-2">
                      <h2
                        id="execution-graph-heading"
                        className="font-semibold text-zinc-950 text-sm"
                      >
                        Execution Graph
                      </h2>
                      <span className="text-[11px] text-zinc-600">
                        (click any node to inspect)
                      </span>
                    </div>
                    <p
                      data-testid="current-step-label"
                      className="text-xs text-zinc-700 break-words mt-0.5"
                    >
                      {derived.currentStepLabel}
                    </p>
                  </div>
                </div>

                <div className="flex flex-wrap items-center gap-2 text-[11px]">
                  <span className="font-mono font-medium text-zinc-900 bg-white border border-zinc-200 px-2.5 py-1 rounded-lg">
                    {layout.executionNodeCount} execution node
                    {layout.executionNodeCount === 1 ? "" : "s"}
                  </span>
                  <span className="font-mono text-zinc-600 bg-zinc-100 border border-zinc-200 px-2 py-1 rounded-lg">
                    {layout.lifecycleNodeCount} lifecycle stages
                  </span>
                  {derived.totalRetries > 0 && (
                    <span className="font-mono font-semibold text-amber-800 bg-amber-50 border border-amber-200 px-2 py-1 rounded-lg">
                      {derived.totalRetries} retr{derived.totalRetries === 1 ? "y" : "ies"}
                    </span>
                  )}
                </div>
              </div>

              <ExecutionGraph
                layout={layout}
                selectedNodeId={selectedNodeId}
                onSelectNode={(nid) => {
                  setSelectedNodeId((prev) => (prev === nid ? null : nid));
                  setShowRawNodePayload(false);
                }}
              />

              {/* Unified Explainable Node Inspector (both real execution nodes & lifecycle markers) */}
              {selectedInspection && (
                <div className="border-t border-zinc-200 bg-zinc-50 p-4 sm:p-5 space-y-4">
                  <div className="flex flex-wrap items-start justify-between gap-3">
                    <div className="space-y-1 min-w-0">
                      <div className="flex flex-wrap items-center gap-2">
                        <span
                          className={cn(
                            "px-2 py-0.5 rounded text-[10px] font-bold uppercase tracking-wider border",
                            selectedInspection.isSyntheticLifecycle
                              ? "bg-zinc-100 text-zinc-700 border-zinc-300 border-dashed"
                              : selectedInspection.isEscalated
                              ? "bg-amber-100 text-amber-900 border-amber-300"
                              : selectedInspection.isPlannedOnly
                              ? "bg-white text-zinc-700 border-zinc-300 border-dashed"
                              : "bg-zinc-950 text-white border-zinc-950"
                          )}
                        >
                          {selectedInspection.isSyntheticLifecycle
                            ? "System Lifecycle Marker (0 model calls)"
                            : selectedInspection.isEscalated
                            ? `Recovery · ${selectedInspection.agentRole} (R${selectedInspection.escalationRound ?? 1})`
                            : selectedInspection.isPlannedOnly
                            ? `Planned (Not Executed) · ${selectedInspection.agentRole}`
                            : `Executed · ${selectedInspection.agentRole}`}
                        </span>
                        <span className="px-2 py-0.5 rounded border border-zinc-200 bg-white text-[10px] font-semibold capitalize text-zinc-800">
                          {selectedInspection.status}
                        </span>
                        {selectedInspection.isSuperseded && (
                          <span className="px-2 py-0.5 rounded border border-zinc-300 bg-zinc-100 text-[10px] font-semibold text-zinc-700">
                            Superseded by recovery
                          </span>
                        )}
                        {selectedInspection.retries > 0 && (
                          <span className="px-2 py-0.5 rounded border border-amber-200 bg-amber-50 text-[10px] font-semibold text-amber-800">
                            {selectedInspection.retries} retr
                            {selectedInspection.retries === 1 ? "y" : "ies"}
                          </span>
                        )}
                      </div>
                      <h3 className="text-sm font-bold text-zinc-950 flex flex-wrap items-center gap-2">
                        <span>{selectedInspection.title}</span>
                        <span className="text-xs font-mono font-normal text-zinc-600 break-all">
                          {selectedInspection.component} · {selectedInspection.id}
                        </span>
                      </h3>
                    </div>
                    <button
                      type="button"
                      onClick={() => setSelectedNodeId(null)}
                      aria-label="Close node inspector"
                      className="p-1.5 rounded-lg border border-zinc-200 bg-white text-zinc-600 hover:text-zinc-950 hover:bg-zinc-100 shrink-0"
                    >
                      <X className="w-4 h-4" />
                    </button>
                  </div>

                  {/* Grounded Metadata Grid */}
                  <div className="grid grid-cols-2 sm:grid-cols-5 gap-2.5 text-xs">
                    <div className="rounded-xl bg-white border border-zinc-200 p-2.5">
                      <div className="text-[10px] text-zinc-600 uppercase font-semibold">
                        Role &amp; Provider
                      </div>
                      <div className="font-mono text-zinc-950 mt-0.5 truncate capitalize">
                        {selectedInspection.agentRole}
                      </div>
                      <div className="text-[10px] font-mono text-zinc-600 truncate">
                        {selectedInspection.provider ??
                          (selectedInspection.status === "pending" ||
                          selectedInspection.status === "running"
                            ? "pending"
                            : "unavailable")}
                      </div>
                    </div>
                    <div className="rounded-xl bg-white border border-zinc-200 p-2.5">
                      <div className="text-[10px] text-zinc-600 uppercase font-semibold">
                        Model / Component
                      </div>
                      <div className="font-mono text-zinc-950 mt-0.5 truncate">
                        {selectedInspection.model || selectedInspection.component}
                      </div>
                    </div>
                    <div className="rounded-xl bg-white border border-zinc-200 p-2.5">
                      <div className="text-[10px] text-zinc-600 uppercase font-semibold">
                        Timing
                      </div>
                      <div className="font-mono text-zinc-950 mt-0.5">
                        {selectedInspection.durationMs !== null
                          ? `${selectedInspection.durationMs} ms`
                          : selectedInspection.status === "running"
                          ? "In progress"
                          : selectedInspection.isPlannedOnly
                          ? "Not run"
                          : "Unavailable"}
                      </div>
                      {selectedInspection.durationNote && (
                        <div className="text-[10px] text-zinc-500 truncate">
                          {selectedInspection.durationNote}
                        </div>
                      )}
                    </div>
                    <div className="rounded-xl bg-white border border-zinc-200 p-2.5">
                      <div className="text-[10px] text-zinc-600 uppercase font-semibold">
                        Cost
                      </div>
                      <div className="font-mono text-zinc-950 mt-0.5">
                        {selectedInspection.isSyntheticLifecycle
                          ? "N/A (0 calls)"
                          : selectedInspection.costUsd !== null
                          ? selectedInspection.costUsd === 0
                            ? "$0.0000 (zero)"
                            : formatCost(selectedInspection.costUsd)
                          : "Unavailable"}
                      </div>
                      {selectedInspection.costBasis && !selectedInspection.isSyntheticLifecycle && (
                        <div className="text-[10px] text-zinc-500 capitalize">
                          {selectedInspection.costBasis}
                        </div>
                      )}
                    </div>
                    <div className="rounded-xl bg-white border border-zinc-200 p-2.5 col-span-2 sm:col-span-1">
                      <div className="text-[10px] text-zinc-600 uppercase font-semibold">
                        Verification
                      </div>
                      <div className="mt-0.5 font-semibold text-zinc-950 flex items-center gap-1">
                        {selectedInspection.verification ? (
                          selectedInspection.verification.passed ? (
                            <>
                              <CheckCircle className="w-3.5 h-3.5 text-emerald-600 shrink-0" />
                              <span className="text-emerald-700">Passed</span>
                            </>
                          ) : (
                            <>
                              <XCircle className="w-3.5 h-3.5 text-rose-600 shrink-0" />
                              <span className="text-rose-700">Failed</span>
                            </>
                          )
                        ) : (
                          <span className="text-zinc-500 font-normal">
                            {selectedInspection.isSyntheticLifecycle ? "See Gate" : "Not run"}
                          </span>
                        )}
                      </div>
                    </div>
                  </div>

                  {/* Selection Reason, Safe Truncated I/O Summary, Verification & Recovery, Dependencies */}
                  <div className="grid grid-cols-1 lg:grid-cols-3 gap-3 text-xs">
                    <div className="lg:col-span-2 rounded-xl bg-white border border-zinc-200 p-3.5 space-y-2.5">
                      <div>
                        <div className="text-[10px] font-bold uppercase tracking-wider text-zinc-600">
                          Why This Component Was Selected
                        </div>
                        <p className="text-zinc-900 leading-relaxed mt-0.5">
                          {selectedInspection.explanation}
                        </p>
                        {selectedInspection.nextStepNote && (
                          <p className="text-zinc-600 mt-1">
                            <span className="font-semibold text-zinc-800">Downstream: </span>
                            {selectedInspection.nextStepNote}
                          </p>
                        )}
                      </div>

                      {(selectedInspection.inputSummary || selectedInspection.outputSummary) && (
                        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5 pt-2 border-t border-zinc-100">
                          <div className="rounded-lg bg-zinc-50 border border-zinc-200/80 p-2.5">
                            <div className="text-[10px] font-semibold uppercase text-zinc-500">
                              Input Summary (Truncated)
                            </div>
                            <p className="text-[11px] text-zinc-800 mt-0.5 break-words">
                              {selectedInspection.inputSummary ?? "No explicit input payload"}
                            </p>
                          </div>
                          <div className="rounded-lg bg-zinc-50 border border-zinc-200/80 p-2.5">
                            <div className="text-[10px] font-semibold uppercase text-zinc-500">
                              Output Summary (Truncated)
                            </div>
                            <p className="text-[11px] text-zinc-800 mt-0.5 break-words">
                              {selectedInspection.outputSummary ?? "No execution output recorded"}
                            </p>
                          </div>
                        </div>
                      )}

                      {selectedInspection.verification && (
                        <div className="pt-2 border-t border-zinc-100 space-y-1.5">
                          <div className="text-[10px] font-bold uppercase tracking-wider text-zinc-600">
                            Verification Findings
                          </div>
                          {selectedInspection.verification.checks.length > 0 && (
                            <div className="flex flex-wrap gap-1">
                              {selectedInspection.verification.checks.map((chk) => (
                                <span
                                  key={chk}
                                  className="px-2 py-0.5 rounded border border-zinc-200 bg-zinc-50 font-mono text-[10px] text-zinc-700"
                                >
                                  {chk}
                                </span>
                              ))}
                            </div>
                          )}
                          {selectedInspection.verification.failedChecks.length > 0 && (
                            <p className="text-[11px] text-rose-700">
                              Flagged: {selectedInspection.verification.failedChecks.join("; ")}
                            </p>
                          )}
                        </div>
                      )}

                      {selectedInspection.recoveryInfo && (
                        <div className="rounded-lg border border-amber-200 bg-amber-50/70 p-2.5 space-y-1">
                          <div className="text-[10px] font-bold uppercase tracking-wider text-amber-900">
                            Recovery Context
                            {selectedInspection.recoveryInfo.addedInRound
                              ? ` · Round ${selectedInspection.recoveryInfo.addedInRound}`
                              : ""}
                          </div>
                          {selectedInspection.recoveryInfo.reason && (
                            <p className="text-[11px] text-amber-900">
                              {selectedInspection.recoveryInfo.reason}
                            </p>
                          )}
                          {selectedInspection.recoveryInfo.supersededByRecovery && (
                            <p className="text-[11px] text-amber-800">
                              Output from this node was superseded after recovery completed.
                            </p>
                          )}
                          {selectedInspection.recoveryInfo.feedbackItems.length > 0 && (
                            <p className="text-[11px] font-mono text-amber-900">
                              Feedback targeted: {selectedInspection.recoveryInfo.feedbackItems.join("; ")}
                            </p>
                          )}
                        </div>
                      )}
                    </div>

                    <div className="rounded-xl bg-white border border-zinc-200 p-3.5 space-y-2.5">
                      <div className="text-[10px] font-bold uppercase tracking-wider text-zinc-600">
                        Upstream &amp; Downstream Dependencies
                      </div>
                      <div className="space-y-2">
                        <div>
                          <div className="text-[10px] text-zinc-500">Depends on</div>
                          <div className="flex flex-wrap gap-1 mt-1">
                            {selectedInspection.dependencies.length > 0 ? (
                              selectedInspection.dependencies.map((d) => (
                                <button
                                  key={d.id}
                                  type="button"
                                  onClick={() => setSelectedNodeId(d.id)}
                                  className="px-2 py-0.5 rounded bg-zinc-100 hover:bg-zinc-200 text-zinc-800 text-[10px] font-medium"
                                >
                                  {d.label}
                                </button>
                              ))
                            ) : (
                              <span className="text-zinc-500">Entry stage</span>
                            )}
                          </div>
                        </div>
                        <div>
                          <div className="text-[10px] text-zinc-500">Feeds into</div>
                          <div className="flex flex-wrap gap-1 mt-1">
                            {selectedInspection.dependents.length > 0 ? (
                              selectedInspection.dependents.map((d) => (
                                <button
                                  key={d.id}
                                  type="button"
                                  onClick={() => setSelectedNodeId(d.id)}
                                  className="px-2 py-0.5 rounded bg-zinc-100 hover:bg-zinc-200 text-zinc-800 text-[10px] font-medium inline-flex items-center gap-1"
                                >
                                  <ArrowRight className="w-2.5 h-2.5" />
                                  {d.label}
                                </button>
                              ))
                            ) : (
                              <span className="text-zinc-500">Terminal stage</span>
                            )}
                          </div>
                        </div>
                      </div>
                    </div>
                  </div>

                  {/* Progressive Disclosure: Recorded Events & Raw Sanitized I/O */}
                  <div className="space-y-2">
                    <button
                      type="button"
                      onClick={() => setShowRawNodePayload((v) => !v)}
                      className="inline-flex items-center gap-1.5 text-xs font-medium text-zinc-700 hover:text-zinc-950"
                    >
                      {showRawNodePayload ? (
                        <ChevronDown className="w-3.5 h-3.5" />
                      ) : (
                        <ChevronRight className="w-3.5 h-3.5" />
                      )}
                      <span>
                        Raw event timeline ({selectedInspection.recordedEvents.length}) &amp; sanitized JSON payload
                      </span>
                    </button>

                    {showRawNodePayload && (
                      <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                        <div className="rounded-xl bg-white border border-zinc-200 p-3 space-y-1.5 max-h-48 overflow-y-auto">
                          <div className="text-[10px] font-bold text-zinc-500 uppercase">
                            Events
                          </div>
                          {selectedInspection.recordedEvents.length > 0 ? (
                            <ul className="space-y-1 text-[11px] font-mono text-zinc-700">
                              {selectedInspection.recordedEvents.map((ev) => (
                                <li key={ev.event_id}>
                                  {ev.event_type} ({ev.status}) ·{" "}
                                  {new Date(ev.timestamp).toLocaleTimeString([], { hour12: false })}
                                </li>
                              ))}
                            </ul>
                          ) : (
                            <p className="text-[11px] text-zinc-500">
                              No direct node-scoped SSE events recorded.
                            </p>
                          )}
                        </div>
                        <div className="rounded-xl bg-white border border-zinc-200 p-3 max-h-48 overflow-auto">
                          <div className="text-[10px] font-bold text-zinc-500 uppercase mb-1">
                            Sanitized Input / Output
                          </div>
                          <pre className="text-[10px] font-mono text-zinc-700">
                            {JSON.stringify(
                              {
                                input: selectedInspection.sanitizedInput,
                                output: selectedInspection.outputPreview,
                              },
                              null,
                              2
                            )}
                          </pre>
                        </div>
                      </div>
                    )}
                  </div>
                </div>
              )}
            </section>

            {/* Compact Bounded Recovery Notice (when triggered, below graph so Graph immediately follows Assessment) */}
            {escalationRounds > 0 && (
              <div className="rounded-xl border border-amber-200 bg-amber-50 px-4 py-2.5 space-y-1.5">
                <div className="flex items-start gap-2.5">
                  <TrendingUp className="w-4 h-4 text-amber-700 shrink-0 mt-0.5" />
                  <p className="text-xs text-amber-900">
                    <strong className="font-semibold">
                      Bounded Recovery ({escalationRounds} round{escalationRounds > 1 ? "s" : ""}):
                    </strong>{" "}
                    {escalationReason ||
                      "Initial route triggered bounded verification recovery within budget."}
                  </p>
                </div>
                {receipt?.escalation_history && receipt.escalation_history.length > 0 && (
                  <ul className="pl-6 space-y-1 text-[11px] text-amber-900/90">
                    {receipt.escalation_history.map((h) => (
                      <li key={h.round} className="font-mono">
                        R{h.round}: {h.triggering_failure || h.trigger || "trigger"} →{" "}
                        {h.selected_action || h.added_components.join(", ")}
                        {h.observed_result ? ` → ${h.observed_result}` : ""}
                        {typeof h.resolved === "boolean"
                          ? h.resolved
                            ? " [resolved]"
                            : " [unresolved]"
                          : ""}
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            )}

            {/* Compact Run Summary Strip (Verification, Cost Basis, Model Calls, Tool Executions, Stop Reason) */}
            {receipt && verifSummary && perfSummary && (
              <section
                aria-label="Run summary metrics"
                className="rounded-2xl border border-zinc-200 bg-white px-4 py-3 shadow-2xs grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-3 text-xs"
              >
                <div className="min-w-0">
                  <div className="text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
                    Verification
                  </div>
                  <div className="font-semibold text-zinc-950 mt-0.5 truncate">
                    {verifSummary.label}
                  </div>
                </div>
                <div className="min-w-0">
                  <div className="text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
                    Cost Basis
                  </div>
                  <div className="font-mono font-semibold text-zinc-950 mt-0.5 truncate">
                    {perfSummary.costDisplay} · {perfSummary.costBasisLabel}
                  </div>
                </div>
                <div className="min-w-0">
                  <div className="text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
                    Model Calls
                  </div>
                  <div className="font-mono font-semibold text-zinc-950 mt-0.5 truncate">
                    {perfSummary.modelCallsDisplay}
                  </div>
                </div>
                <div className="min-w-0">
                  <div className="text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
                    Tool Executions
                  </div>
                  <div className="font-mono font-semibold text-zinc-950 mt-0.5 truncate">
                    {receipt.tool_executions ?? 0} tool step
                    {(receipt.tool_executions ?? 0) === 1 ? "" : "s"}
                  </div>
                </div>
                <div className="min-w-0 col-span-2 sm:col-span-1">
                  <div className="text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
                    Stop Reason
                  </div>
                  <div className="font-mono font-semibold text-zinc-950 mt-0.5 truncate">
                    {receipt.stop_reason}
                    {receipt.evidence?.[0]?.task_outcome
                      ? ` · ${receipt.evidence[0].task_outcome}`
                      : ""}
                  </div>
                </div>
              </section>
            )}

            {/* 3. ANSWER, EVIDENCE, VERIFICATION & NON-DUPLICATED GUARDRAILS */}
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
              <div className="lg:col-span-8 min-w-0">
                {receipt ? (
                  <ResultPanel run={run} receipt={receipt} events={events} />
                ) : derived.runStatus === "failed" || derived.runStatus === "cancelled" ? (
                  <div className="rounded-2xl border border-rose-200 bg-rose-50/70 p-6 text-sm text-rose-900 shadow-2xs space-y-2">
                    <div className="font-semibold">
                      Execution ended ({derived.runStatus})
                    </div>
                    <p className="text-xs text-rose-800">
                      {run.error || derived.currentStepLabel}
                    </p>
                  </div>
                ) : (
                  <div className="nr-card-surface bg-white rounded-2xl border border-zinc-200 p-6 space-y-4">
                    <div className="flex items-center gap-2.5 text-sm font-semibold text-zinc-900">
                      <span className="w-2 h-2 rounded-full bg-emerald-500 animate-pulse motion-reduce:animate-none" />
                      <span>
                        Executing adaptive pipeline… Node states stream live into the graph above.
                      </span>
                    </div>
                    <div className="space-y-2.5" aria-hidden="true">
                      <div className="h-3.5 w-3/4 rounded-full nr-shimmer" />
                      <div className="h-3.5 w-full rounded-full nr-shimmer" />
                      <div className="h-3.5 w-5/6 rounded-full nr-shimmer" />
                    </div>
                  </div>
                )}

                {/* Interactive Follow-Up Console */}
                <form
                  onSubmit={handleFollowUpSubmit}
                  className="mt-4 nr-console-surface bg-white rounded-2xl border border-zinc-200 p-4 space-y-3"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <span className="w-1.5 h-1.5 rounded-full bg-emerald-500" aria-hidden="true" />
                      <label
                        htmlFor="nr-followup-input"
                        className="text-[11px] font-bold uppercase tracking-[0.08em] text-zinc-700"
                      >
                        Follow-up or New Run
                      </label>
                    </div>
                    {receipt?.answer && (
                      <label className="inline-flex items-center gap-1.5 text-[11px] text-zinc-600 cursor-pointer select-none">
                        <input
                          type="checkbox"
                          checked={includePriorContext}
                          onChange={(e) => setIncludePriorContext(e.target.checked)}
                          className="rounded border-zinc-300 accent-zinc-950"
                        />
                        <span>Include prior prompt &amp; answer context</span>
                      </label>
                    )}
                  </div>

                  <div className="rounded-xl border border-zinc-200 bg-zinc-50 focus-within:bg-white focus-within:border-zinc-950 focus-within:ring-4 focus-within:ring-zinc-950/[0.06] transition-all duration-150 p-2.5 flex flex-col sm:flex-row sm:items-end gap-2.5">
                    <textarea
                      id="nr-followup-input"
                      value={followUpQuery}
                      maxLength={3200}
                      rows={2}
                      onChange={(e) => setFollowUpQuery(e.target.value)}
                      onKeyDown={(e) => {
                        if ((e.metaKey || e.ctrlKey) && e.key === "Enter" && followUpQuery.trim() && !followUpSubmitting) {
                          e.preventDefault();
                          e.currentTarget.form?.requestSubmit();
                        }
                      }}
                      placeholder="Ask a follow-up question or run a related task…"
                      className="flex-1 bg-transparent px-1.5 py-1 text-sm text-zinc-950 placeholder:text-zinc-400 outline-none resize-none"
                    />
                    <div className="flex items-center justify-between sm:justify-end gap-2 shrink-0">
                      <select
                        value={followUpMode}
                        onChange={(e) => setFollowUpMode(e.target.value as RunMode)}
                        aria-label="Follow-up response mode"
                        className="rounded-lg border border-zinc-200 bg-white px-2.5 py-1.5 text-xs font-medium text-zinc-800 outline-none focus:border-zinc-900"
                      >
                        <option value="fast">Fast</option>
                        <option value="balanced">Balanced</option>
                        <option value="high_assurance">High Assurance</option>
                      </select>
                      <button
                        type="submit"
                        disabled={!followUpQuery.trim() || followUpSubmitting}
                        className={cn(
                          "inline-flex items-center gap-1.5 rounded-xl px-3.5 py-2 text-xs font-semibold transition-all duration-150",
                          !followUpQuery.trim() || followUpSubmitting
                            ? "bg-zinc-200 text-zinc-400 cursor-not-allowed"
                            : "bg-zinc-950 text-white hover:bg-zinc-800 active:scale-[0.98] motion-reduce:active:scale-100"
                        )}
                      >
                        {followUpSubmitting ? (
                          <>
                            <Zap className="w-3.5 h-3.5 animate-pulse" />
                            <span>Running…</span>
                          </>
                        ) : (
                          <>
                            <Send className="w-3.5 h-3.5" />
                            <span>Run</span>
                          </>
                        )}
                      </button>
                    </div>
                  </div>
                  {followUpError && (
                    <p className="text-xs text-rose-700 bg-rose-50 border border-rose-200 rounded-lg px-3 py-1.5">
                      {followUpError}
                    </p>
                  )}
                </form>
              </div>

              <div className="lg:col-span-4 min-w-0 space-y-4">
                {receipt ? (
                  <ReceiptCard receipt={receipt} run={run} analysis={analysis} />
                ) : (
                  <div className="rounded-2xl border border-zinc-200 bg-white p-5 text-xs text-zinc-600 shadow-xs space-y-2">
                    <div className="font-bold uppercase tracking-wider text-zinc-700">
                      Guardrails &amp; Receipt
                    </div>
                    <p>Waiting for execution completion and budget accounting…</p>
                  </div>
                )}
              </div>
            </div>
          </>
        )}

        {/* TAB 2: ROUTE REPLAY & PROOF */}
        {activeTab === "replay" && (
          <div className="space-y-6">
            <div className="rounded-2xl border border-zinc-200 bg-white p-6 space-y-4 shadow-sm">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                <div>
                  <h3 className="text-lg font-bold text-zinc-950 flex items-center gap-2">
                    <GitCompare className="w-5 h-5 text-zinc-900" />
                    Route Replay &amp; Counterfactual Comparison
                  </h3>
                  <p className="text-xs text-zinc-600 mt-0.5">
                    Compare this recorded NeuroRoute run against counterfactual reruns on the same input.
                  </p>
                </div>
                <button
                  type="button"
                  onClick={handleRunReplayProof}
                  disabled={replayLoading || !isTerminal}
                  className="px-4 py-2 rounded-xl bg-zinc-950 hover:bg-zinc-800 disabled:opacity-50 text-xs font-semibold text-white flex items-center gap-1.5"
                >
                  <Play className="w-3.5 h-3.5" />
                  {replayLoading ? "Running Counterfactuals…" : "Re-run Counterfactuals"}
                </button>
              </div>

              {replayError && <p className="text-xs text-rose-700">{replayError}</p>}

              {timelineEvents.length > 0 && (
                <div className="rounded-xl border border-zinc-200 bg-zinc-50 p-4 space-y-3">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-semibold text-zinc-800">
                      Recorded Execution Timeline Replay ({activeScrubberIdx + 1} /{" "}
                      {timelineEvents.length})
                    </span>
                    <div className="flex items-center gap-2">
                      <button
                        type="button"
                        onClick={() => setScrubberIndex(Math.max(0, activeScrubberIdx - 1))}
                        className="p-1 rounded bg-white border border-zinc-200 hover:bg-zinc-100 text-zinc-700"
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
                        className="p-1 rounded bg-white border border-zinc-200 hover:bg-zinc-100 text-zinc-700"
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
                    className="w-full accent-zinc-900"
                  />
                  {scrubbedEvent && (
                    <div className="text-xs bg-white border border-zinc-200 rounded-lg p-3 flex flex-col gap-1">
                      <div className="flex items-center justify-between">
                        <span className="font-mono font-semibold text-zinc-900">
                          {scrubbedEvent.event_type} ({scrubbedEvent.status})
                        </span>
                        <span className="text-[10px] font-mono text-zinc-500">
                          {new Date(scrubbedEvent.timestamp).toLocaleTimeString()}
                        </span>
                      </div>
                      {scrubbedEvent.payload && (
                        <pre className="text-[10px] text-zinc-600 overflow-x-auto">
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
                    <div className="rounded-xl border border-zinc-900 bg-zinc-50 p-4 space-y-2.5">
                      <div className="flex items-center justify-between">
                        <span className="text-xs font-bold text-zinc-950 uppercase">
                          NeuroRoute Adaptive
                        </span>
                        <span className="text-[10px] px-2 py-0.5 rounded bg-zinc-950 text-white">
                          recorded_execution
                        </span>
                      </div>
                      <div className="text-xs font-mono text-zinc-800">
                        {replayData.recorded_run.route.map(componentLabel).join(" → ")}
                      </div>
                      <div className="grid grid-cols-2 gap-2 text-xs">
                        <div>
                          <div className="text-[10px] text-zinc-500">Cost</div>
                          <div className="font-bold text-emerald-700">
                            {formatCost(replayData.recorded_run.cost_usd)}
                          </div>
                        </div>
                        <div>
                          <div className="text-[10px] text-zinc-500">Latency</div>
                          <div className="font-bold text-zinc-950">
                            {formatMs(replayData.recorded_run.elapsed_ms)}
                          </div>
                        </div>
                      </div>
                      <div className="text-[11px] text-zinc-600">
                        Validation:{" "}
                        <strong className="text-zinc-900">
                          {replayData.recorded_run.validation_status}
                        </strong>{" "}
                        • Citations: {replayData.recorded_run.citations_count}
                      </div>
                    </div>

                    <div className="rounded-xl border border-zinc-200 bg-zinc-50 p-4 space-y-2.5">
                      <div className="flex items-center justify-between">
                        <span className="text-xs font-bold text-zinc-700 uppercase">
                          Fixed Baseline
                        </span>
                        <span className="text-[10px] px-2 py-0.5 rounded bg-zinc-200 text-zinc-700">
                          experimental_rerun
                        </span>
                      </div>
                      <div className="text-xs font-mono text-zinc-600">
                        {replayData.counterfactuals.fixed_baseline.route
                          .map(componentLabel)
                          .join(" → ")}
                      </div>
                      <div className="grid grid-cols-2 gap-2 text-xs">
                        <div>
                          <div className="text-[10px] text-zinc-500">Cost</div>
                          <div className="font-bold text-zinc-900">
                            {formatCost(replayData.counterfactuals.fixed_baseline.cost_usd)}
                          </div>
                        </div>
                        <div>
                          <div className="text-[10px] text-zinc-500">Latency</div>
                          <div className="font-bold text-zinc-900">
                            {formatMs(replayData.counterfactuals.fixed_baseline.elapsed_ms)}
                          </div>
                        </div>
                      </div>
                      <div className="text-[11px] text-zinc-600 line-clamp-2">
                        {replayData.counterfactuals.fixed_baseline.output}
                      </div>
                    </div>

                    <div className="rounded-xl border border-zinc-200 bg-zinc-50 p-4 space-y-2.5">
                      <div className="flex items-center justify-between">
                        <span className="text-xs font-bold text-zinc-700 uppercase">
                          Fast-Only (Unverified)
                        </span>
                        <span className="text-[10px] px-2 py-0.5 rounded bg-zinc-200 text-zinc-700">
                          experimental_rerun
                        </span>
                      </div>
                      <div className="text-xs font-mono text-zinc-600">
                        {(replayData.counterfactuals.fast_only.route ?? []).length > 0
                          ? (replayData.counterfactuals.fast_only.route ?? [])
                              .map(componentLabel)
                              .join(" → ")
                          : "Unavailable"}
                      </div>
                      <div className="grid grid-cols-2 gap-2 text-xs">
                        <div>
                          <div className="text-[10px] text-zinc-500">Cost</div>
                          <div className="font-bold text-zinc-900">
                            {formatCost(replayData.counterfactuals.fast_only.cost_usd)}
                          </div>
                        </div>
                        <div>
                          <div className="text-[10px] text-zinc-500">Latency</div>
                          <div className="font-bold text-zinc-900">
                            {formatMs(replayData.counterfactuals.fast_only.elapsed_ms)}
                          </div>
                        </div>
                      </div>
                      <div className="text-[11px] text-zinc-600 line-clamp-2">
                        {replayData.counterfactuals.fast_only.output || "—"}
                      </div>
                    </div>
                  </div>

                  <div className="grid grid-cols-1 md:grid-cols-2 gap-3 pt-2">
                    {replayData.proof_questions.map((pq, i) => (
                      <div
                        key={i}
                        className="rounded-xl border border-zinc-200 bg-zinc-50 p-4 space-y-1"
                      >
                        <div className="text-xs font-semibold text-zinc-950">{pq.question}</div>
                        <p className="text-xs text-zinc-600">{pq.answer}</p>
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
            <div className="rounded-2xl border border-zinc-200 bg-white p-5 space-y-3 shadow-xs">
              <h3 className="text-xs font-bold text-zinc-500 uppercase tracking-wider">
                Sanitized Execution Receipt (JSON)
              </h3>
              <pre className="text-[11px] text-zinc-800 bg-zinc-50 border border-zinc-200 rounded-xl p-4 overflow-x-auto max-h-[420px]">
                {JSON.stringify(receipt ?? { status: run.status, plan: run.plan }, null, 2)}
              </pre>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
