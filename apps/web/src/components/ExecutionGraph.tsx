"use client";

import {
  ReactFlow,
  ReactFlowProvider,
  Controls,
  Background,
  BackgroundVariant,
  Handle,
  Position,
  useReactFlow,
  useNodesInitialized,
  type Node,
  type NodeProps,
  type NodeTypes,
  type Edge,
  MarkerType,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import { useEffect, useMemo, useState, useCallback, useSyncExternalStore } from "react";
import {
  Calculator,
  CheckCircle2,
  Compass,
  Cpu,
  Flag,
  Image as ImageIcon,
  Maximize2,
  ScanSearch,
  Search,
  ShieldCheck,
  Sparkles,
  Workflow,
} from "lucide-react";
import type { GraphLayoutResult, PositionedGraphNode } from "@/lib/graphLayout";
import { cn } from "@/lib/utils";

interface ExecutionGraphProps {
  layout: GraphLayoutResult;
  selectedNodeId?: string | null;
  onSelectNode?: (nodeId: string) => void;
}

function subscribeReducedMotion(callback: () => void): () => void {
  if (typeof window === "undefined" || typeof window.matchMedia !== "function") {
    return () => {};
  }
  const mq = window.matchMedia("(prefers-reduced-motion: reduce)");
  mq.addEventListener?.("change", callback);
  return () => mq.removeEventListener?.("change", callback);
}

function getReducedMotionSnapshot(): boolean {
  if (typeof window === "undefined" || typeof window.matchMedia !== "function") {
    return false;
  }
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

function usePrefersReducedMotion(): boolean {
  return useSyncExternalStore(
    subscribeReducedMotion,
    getReducedMotionSnapshot,
    () => false
  );
}

function roleDisplayLabel(role: string): string {
  switch (role) {
    case "research":
      return "Research";
    case "solver":
      return "Solver";
    case "verifier":
      return "Verifier";
    case "multimodal":
      return "Multimodal";
    case "calculator":
      return "Calculator";
    case "triage":
      return "Triage";
    case "planner":
      return "Planner";
    case "recovery":
      return "Recovery";
    case "termination":
      return "Outcome";
    default:
      return role.replace(/_/g, " ");
  }
}

function ComponentVectorIcon({
  component,
  isSyntheticLifecycle,
  isEscalated,
}: {
  component: string;
  isSyntheticLifecycle: boolean;
  isEscalated: boolean;
}) {
  const iconClass = cn(
    "w-3.5 h-3.5 shrink-0",
    isEscalated
      ? "text-amber-700"
      : isSyntheticLifecycle
      ? "text-zinc-500"
      : "text-zinc-800"
  );

  switch (component) {
    case "request-analyzer":
      return <ScanSearch className={iconClass} />;
    case "routing-planner":
      return <Compass className={iconClass} />;
    case "verification-gate":
      return <CheckCircle2 className={iconClass} />;
    case "termination-node":
      return <Flag className={iconClass} />;
    case "calculator":
      return <Calculator className={iconClass} />;
    case "vector-retrieval":
    case "mock-retrieval":
      return <Search className={iconClass} />;
    case "verifier":
      return <ShieldCheck className={iconClass} />;
    case "multimodal-processor":
      return <ImageIcon className={iconClass} />;
    case "gemini-model":
    case "gemini-model-light":
    case "hf-model":
    case "hf-model-light":
      return <Sparkles className={iconClass} />;
    case "mock-model":
    case "mock-model-stronger":
      return <Cpu className={iconClass} />;
    default:
      return <Workflow className={iconClass} />;
  }
}

type ExecutionNodeData = {
  node: PositionedGraphNode;
  selected: boolean;
  reducedMotion: boolean;
};

function ExecutionNode({
  data,
}: NodeProps<Node<ExecutionNodeData, "execution">>) {
  const { node, selected, reducedMotion } = data;
  const {
    label,
    component,
    agentRole,
    isSyntheticLifecycle,
    isPlannedOnly,
    isEscalated,
    isSuperseded,
    escalationRound,
    status,
    retries,
    durationMs,
    costUsd,
    costBasis,
    provider,
    model,
    width,
    height,
  } = node;

  const isRunning = status === "running" || status === "retrying";

  const statusStyles: Record<string, string> = isSyntheticLifecycle
    ? {
        completed: "bg-zinc-50 text-zinc-900 border-zinc-300 border-dashed",
        failed: "bg-rose-50 text-rose-900 border-rose-300 border-dashed",
        running:
          "bg-white text-zinc-950 border-zinc-900 border-dashed ring-2 ring-zinc-900/15 shadow-xs",
        pending: "bg-zinc-50/80 text-zinc-600 border-zinc-200 border-dashed",
        skipped: "bg-amber-50/80 text-amber-900 border-amber-300 border-dashed",
        retrying: "bg-amber-50 text-amber-900 border-amber-400 border-dashed",
        cancelled: "bg-zinc-100 text-zinc-600 border-zinc-300 border-dashed",
        unsupported: "bg-zinc-100 text-zinc-700 border-zinc-300 border-dashed",
      }
    : isSuperseded
    ? {
        completed: "bg-zinc-50/90 text-zinc-700 border-zinc-300 border-dashed",
        failed: "bg-rose-50/80 text-rose-900 border-rose-300 border-dashed",
        running: "bg-white text-zinc-950 border-zinc-900 ring-2 ring-zinc-900/15 shadow-xs",
        pending: "bg-zinc-50 text-zinc-700 border-zinc-200 border-dashed",
        skipped: "bg-amber-50 text-amber-900 border-amber-300 border-dashed",
        retrying: "bg-amber-50 text-amber-900 border-amber-400 border-dashed",
        cancelled: "bg-zinc-100 text-zinc-600 border-zinc-300 border-dashed",
        unsupported: "bg-zinc-100 text-zinc-700 border-zinc-300 border-dashed",
      }
    : {
        completed: isEscalated
          ? "bg-amber-50/35 text-zinc-950 border-amber-400 shadow-xs"
          : "bg-white text-zinc-950 border-emerald-400 shadow-xs",
        failed: "bg-rose-50 text-rose-950 border-rose-300 shadow-xs",
        running:
          "bg-white text-zinc-950 border-zinc-950 ring-2 ring-zinc-900/15 shadow-sm",
        pending: "bg-zinc-50 text-zinc-700 border-zinc-300 border-dashed",
        skipped: "bg-amber-50 text-amber-900 border-amber-300 border-dashed",
        retrying: "bg-amber-50 text-amber-900 border-amber-400 ring-2 ring-amber-400/20",
        cancelled: "bg-zinc-100 text-zinc-600 border-zinc-300 border-dashed",
        unsupported: "bg-zinc-100 text-zinc-800 border-zinc-300",
      };

  const dotStyles: Record<string, string> = {
    completed: isSuperseded ? "bg-zinc-400" : isEscalated ? "bg-amber-500" : "bg-emerald-500",
    running: reducedMotion ? "bg-zinc-950" : "bg-zinc-950 animate-pulse",
    failed: "bg-rose-600",
    retrying: reducedMotion ? "bg-amber-500" : "bg-amber-500 animate-pulse",
    skipped: "bg-amber-500",
    cancelled: "bg-zinc-400",
    unsupported: "bg-zinc-500",
    pending: "bg-zinc-300",
  };

  const durationText =
    durationMs != null
      ? node.id === "__termination__"
        ? `Total ${durationMs} ms`
        : `${durationMs} ms`
      : null;

  const costText = isSyntheticLifecycle
    ? null
    : costUsd != null
    ? costUsd === 0
      ? "$0.0000"
      : `$${costUsd.toFixed(4)}`
    : status === "completed" || status === "failed" || status === "unsupported"
    ? costBasis === "unavailable"
      ? "cost n/a"
      : null
    : null;

  const roleText = roleDisplayLabel(agentRole);
  const providerDisplay = !isSyntheticLifecycle
    ? provider || model || (status === "pending" || isRunning ? null : "provider n/a")
    : null;

  return (
    <div
      style={{ width, minHeight: height }}
      className={cn(
        "rounded-xl border px-3 py-2.5 flex flex-col justify-between gap-1.5 transition-colors duration-150 cursor-pointer select-none",
        statusStyles[status] ?? statusStyles.pending,
        selected && "ring-2 ring-zinc-950 ring-offset-2 ring-offset-zinc-50"
      )}
    >
      <Handle
        type="target"
        position={Position.Left}
        className="!bg-zinc-400 !w-1.5 !h-1.5 !border-0"
      />

      {/* Row 1: Icon + Title + Role + Status dot */}
      <div className="flex items-start justify-between gap-2">
        <div className="flex items-center gap-2 min-w-0">
          <span
            className={cn(
              "w-6 h-6 rounded-lg border flex items-center justify-center shrink-0",
              isSyntheticLifecycle
                ? "bg-white border-zinc-200"
                : isEscalated
                ? "bg-amber-100/80 border-amber-200"
                : "bg-zinc-100 border-zinc-200"
            )}
          >
            <ComponentVectorIcon
              component={component}
              isSyntheticLifecycle={isSyntheticLifecycle}
              isEscalated={isEscalated}
            />
          </span>
          <div className="min-w-0">
            <div className="text-[11px] font-bold text-zinc-950 truncate leading-tight">
              {label}
            </div>
            <div className="flex items-center gap-1 mt-0.5 min-w-0">
              <span className="text-[9px] font-semibold uppercase tracking-wider text-zinc-600 shrink-0">
                {roleText}
              </span>
              {providerDisplay && (
                <span className="text-[9px] font-mono text-zinc-500 truncate">
                  · {providerDisplay}
                </span>
              )}
            </div>
          </div>
        </div>
        <span
          className={cn(
            "w-2 h-2 rounded-full shrink-0 mt-1",
            dotStyles[status] ?? "bg-zinc-300"
          )}
          aria-hidden="true"
        />
      </div>

      {/* Row 2: Execution / Stage badges + Measured metrics */}
      <div className="flex items-center justify-between gap-1.5 pt-1 border-t border-zinc-200/70">
        <div className="flex items-center gap-1 min-w-0 flex-wrap">
          <span
            className={cn(
              "px-1.5 py-0.5 rounded border text-[9px] font-semibold capitalize leading-none",
              status === "completed"
                ? isSuperseded
                  ? "bg-zinc-100 border-zinc-300 text-zinc-700"
                  : "bg-emerald-50 border-emerald-200 text-emerald-800"
                : status === "failed"
                ? "bg-rose-100 border-rose-200 text-rose-800"
                : status === "running"
                ? "bg-zinc-900 border-zinc-900 text-white"
                : status === "retrying" || status === "skipped"
                ? "bg-amber-100 border-amber-200 text-amber-900"
                : "bg-white border-zinc-200 text-zinc-700"
            )}
          >
            {isPlannedOnly && status === "pending"
              ? "Planned"
              : isSuperseded
              ? "Superseded"
              : status}
          </span>
          {isSyntheticLifecycle ? (
            <span className="px-1.5 py-0.5 rounded bg-zinc-200/80 text-zinc-700 text-[9px] font-medium leading-none">
              Stage (0 calls)
            </span>
          ) : isEscalated ? (
            <span className="px-1.5 py-0.5 rounded bg-amber-100 border border-amber-300 text-amber-900 text-[9px] font-semibold leading-none">
              Recovery{escalationRound ? ` R${escalationRound}` : ""}
            </span>
          ) : retries > 0 ? (
            <span className="px-1.5 py-0.5 rounded bg-amber-100 border border-amber-200 text-amber-900 text-[9px] font-semibold leading-none">
              Retry ×{retries}
            </span>
          ) : null}
        </div>

        <div className="text-[9px] font-mono text-zinc-600 shrink-0 text-right">
          {!isSyntheticLifecycle
            ? [durationText, costText].filter(Boolean).join(" · ") ||
              (status === "running" ? "running" : isPlannedOnly ? "not executed" : "—")
            : durationText || "stage"}
        </div>
      </div>

      <Handle
        type="source"
        position={Position.Right}
        className="!bg-zinc-700 !w-1.5 !h-1.5 !border-0"
      />
    </div>
  );
}

const NODE_TYPES: NodeTypes = { execution: ExecutionNode };

function GraphViewportController({
  layoutKey,
  reducedMotion,
  onRegisterReset,
}: {
  layoutKey: string;
  reducedMotion: boolean;
  onRegisterReset: (fn: () => void) => void;
}) {
  const { fitView } = useReactFlow();
  const initialized = useNodesInitialized();

  const triggerFit = useCallback(() => {
    fitView({
      padding: 0.14,
      duration: reducedMotion ? 0 : 200,
      minZoom: 0.35,
      maxZoom: 1.05,
    });
  }, [fitView, reducedMotion]);

  useEffect(() => {
    onRegisterReset(triggerFit);
  }, [onRegisterReset, triggerFit]);

  useEffect(() => {
    const t = setTimeout(() => {
      triggerFit();
    }, 35);
    return () => clearTimeout(t);
  }, [layoutKey, initialized, triggerFit]);

  return null;
}

function ExecutionGraphInner({
  layout,
  selectedNodeId,
  onSelectNode,
}: ExecutionGraphProps) {
  const reducedMotion = usePrefersReducedMotion();
  const [resetFn, setResetFn] = useState<(() => void) | null>(null);

  const registerReset = useCallback((fn: () => void) => {
    setResetFn(() => fn);
  }, []);

  const { flowNodes, flowEdges } = useMemo(() => {
    const computedNodes: Node[] = layout.nodes.map((n) => ({
      id: n.id,
      type: "execution",
      initialWidth: n.width,
      initialHeight: n.height,
      position: n.position,
      data: {
        node: n,
        selected: selectedNodeId === n.id,
        reducedMotion,
      },
    }));

    const computedEdges: Edge[] = layout.edges.map((e) => {
      const isActive = e.status === "active";
      const stroke = e.isRecoveryEdge
        ? "#d97706"
        : isActive
        ? "#18181b"
        : e.status === "completed"
        ? "#059669"
        : e.status === "failed"
        ? "#e11d48"
        : e.isLifecycleTransition
        ? "#a1a1aa"
        : "#71717a";

      const dash = e.isRecoveryEdge
        ? "6 3"
        : e.isLifecycleTransition
        ? "4 4"
        : undefined;

      return {
        id: e.id,
        source: e.source,
        target: e.target,
        type: "smoothstep",
        animated: isActive && !reducedMotion,
        markerEnd: {
          type: MarkerType.ArrowClosed,
          height: 12,
          width: 12,
          color: stroke,
        },
        style: {
          stroke,
          strokeWidth: isActive || e.isRecoveryEdge ? 2 : 1.5,
          strokeDasharray: dash,
        },
      };
    });

    return { flowNodes: computedNodes, flowEdges: computedEdges };
  }, [layout, selectedNodeId, reducedMotion]);

  if (layout.nodes.length === 0) {
    return (
      <div className="h-[260px] w-full flex items-center justify-center bg-zinc-50 text-xs text-zinc-500">
        No execution graph events recorded yet.
      </div>
    );
  }

  const rowDrivenHeight = layout.maxRowsPerColumn * 134 + 68;
  const densityBump = layout.nodes.length > 6 ? 24 : 0;
  const canvasHeight = Math.min(460, Math.max(260, rowDrivenHeight + densityBump));
  const layoutKey = `${layout.nodes.length}-${layout.maxColumns}-${layout.maxRowsPerColumn}`;

  return (
    <div className="flex flex-col w-full">
      <div
        style={{ height: canvasHeight }}
        className="relative w-full bg-zinc-50/80"
      >
        <div className="absolute top-3 left-3 z-10 flex items-center gap-2 pointer-events-none">
          <button
            type="button"
            onClick={() => resetFn?.()}
            className="pointer-events-auto inline-flex items-center gap-1.5 rounded-lg border border-zinc-200 bg-white/95 px-2.5 py-1.5 text-[11px] font-medium text-zinc-800 shadow-xs hover:bg-zinc-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-zinc-900"
            title="Reset zoom and center graph"
          >
            <Maximize2 className="w-3 h-3 text-zinc-600" />
            <span>Reset view</span>
          </button>
        </div>

        <ReactFlow
          nodes={flowNodes}
          edges={flowEdges}
          nodeTypes={NODE_TYPES}
          onNodeClick={(_, node) => onSelectNode?.(node.id)}
          className="light"
          nodesDraggable={false}
          nodesConnectable={false}
          elementsSelectable={true}
          fitView
          fitViewOptions={{ padding: 0.14, minZoom: 0.35, maxZoom: 1.05 }}
          minZoom={0.3}
          maxZoom={1.65}
          panOnScroll={false}
          preventScrolling={false}
          proOptions={{ hideAttribution: true }}
        >
          <GraphViewportController
            layoutKey={layoutKey}
            reducedMotion={reducedMotion}
            onRegisterReset={registerReset}
          />
          <Controls position="top-right" showInteractive={false} />
          <Background
            variant={BackgroundVariant.Dots}
            bgColor="#fafafa"
            gap={18}
            size={1.15}
            color="#d4d4d8"
          />
        </ReactFlow>
      </div>

      {/* Synchronized Stage & Component Strip (mobile-friendly quick selector) */}
      <div className="px-4 py-2.5 border-t border-zinc-200 bg-white flex flex-wrap items-center justify-between gap-2.5">
        <div className="flex flex-wrap items-center gap-1.5">
          {(() => {
            let execIdx = 0;
            return layout.nodes.map((n) => {
              const num = n.isSyntheticLifecycle ? null : ++execIdx;
              return (
                <button
                  key={n.id}
                  type="button"
                  onClick={() => onSelectNode?.(n.id)}
                  aria-pressed={selectedNodeId === n.id}
                  className={cn(
                    "inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg border text-[11px] transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-zinc-900",
                    selectedNodeId === n.id
                      ? "border-zinc-950 bg-zinc-950 text-white"
                      : n.isSyntheticLifecycle
                      ? "border-dashed border-zinc-300 bg-zinc-50 text-zinc-700 hover:border-zinc-400"
                      : n.isEscalated
                      ? "border-amber-300 bg-amber-50/70 text-amber-950 hover:border-amber-400"
                      : n.isPlannedOnly
                      ? "border-dashed border-zinc-300 bg-white text-zinc-600 hover:border-zinc-400"
                      : "border-zinc-200 bg-white text-zinc-800 hover:border-zinc-400"
                  )}
                >
                  <span
                    className={cn(
                      "w-1.5 h-1.5 rounded-full shrink-0",
                      n.status === "completed"
                        ? n.isEscalated
                          ? "bg-amber-500"
                          : "bg-emerald-500"
                        : n.status === "failed"
                        ? "bg-rose-600"
                        : n.status === "running"
                        ? reducedMotion
                          ? "bg-zinc-900"
                          : "bg-zinc-900 animate-pulse"
                        : n.status === "retrying" || n.status === "skipped"
                        ? "bg-amber-500"
                        : "bg-zinc-400"
                    )}
                  />
                  <span className="font-medium">
                    {num ? `${num}. ${n.label}` : n.label}
                  </span>
                </button>
              );
            });
          })()}
        </div>

        <div className="flex flex-wrap items-center gap-2.5 text-[10px] text-zinc-600 shrink-0">
          <span className="inline-flex items-center gap-1.5">
            <span className="w-4 h-0 border-t-2 border-emerald-600" />
            DAG dependency
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="w-4 h-0 border-t-2 border-dashed border-zinc-400" />
            Lifecycle
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="w-2 h-2 rounded-full bg-emerald-500" />
            Completed
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="w-2 h-2 rounded-full bg-zinc-900" />
            Running
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="w-2.5 h-2 rounded-xs border border-dashed border-zinc-400 bg-zinc-50" />
            Planned
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="w-2 h-2 rounded-full bg-rose-600" />
            Failed
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="w-2 h-2 rounded-full bg-amber-500" />
            Skipped/Retry
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="w-2 h-2 rounded-full bg-zinc-400" />
            Cancelled
          </span>
          {layout.nodes.some((n) => n.isEscalated) && (
            <span className="inline-flex items-center gap-1.5 text-amber-800 font-medium">
              <span className="w-4 h-0 border-t-2 border-dashed border-amber-600" />
              Recovery
            </span>
          )}
        </div>
      </div>
    </div>
  );
}

export default function ExecutionGraph(props: ExecutionGraphProps) {
  return (
    <ReactFlowProvider>
      <ExecutionGraphInner {...props} />
    </ReactFlowProvider>
  );
}
