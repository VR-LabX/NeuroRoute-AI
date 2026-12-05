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
  useUpdateNodeInternals,
  getSmoothStepPath,
  type Node,
  type NodeProps,
  type NodeTypes,
  type Edge,
  type EdgeProps,
  type EdgeTypes,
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
        pending: "bg-zinc-50 text-zinc-600 border-zinc-200 border-dashed",
        skipped: "bg-amber-50/80 text-amber-900 border-amber-300 border-dashed",
        retrying: "bg-amber-50 text-amber-900 border-amber-400 border-dashed",
        cancelled: "bg-zinc-100 text-zinc-600 border-zinc-300 border-dashed",
        unsupported: "bg-zinc-100 text-zinc-700 border-zinc-300 border-dashed",
      }
    : isSuperseded
    ? {
        completed: "bg-zinc-50 text-zinc-700 border-zinc-300 border-dashed",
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
        "relative rounded-xl border px-3 py-2.5 flex flex-col justify-between gap-1.5 transition-all duration-200 cursor-pointer select-none hover:border-zinc-500",
        statusStyles[status] ?? statusStyles.pending,
        isRunning && !reducedMotion && "nr-node-active",
        selected && "ring-2 ring-zinc-950 ring-offset-2 ring-offset-zinc-50 shadow-md"
      )}
    >
      {/* Subtle top status accent bar */}
      <span
        className="pointer-events-none absolute inset-x-0 top-0 h-1 overflow-hidden rounded-t-[11px]"
        aria-hidden="true"
      >
        <span
          className={cn(
            "block w-full h-[2.5px] transition-colors duration-200",
            isSyntheticLifecycle
              ? "bg-zinc-300"
              : isSuperseded
              ? "bg-zinc-300"
              : status === "completed"
              ? isEscalated
                ? "bg-amber-500"
                : "bg-emerald-500"
              : status === "failed"
              ? "bg-rose-500"
              : isRunning
              ? "bg-zinc-950"
              : "bg-zinc-200"
          )}
        />
      </span>
      <Handle
        type="target"
        position={Position.Left}
        className="bg-zinc-500! w-2! h-2! border-[1.5px]! border-white!"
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
        className={cn(
          "w-2! h-2! border-[1.5px]! border-white!",
          status === "completed" && !isSyntheticLifecycle && !isSuperseded
            ? isEscalated
              ? "bg-amber-500!"
              : "bg-emerald-600!"
            : "bg-zinc-700!"
        )}
      />
    </div>
  );
}

type PipelineEdgeData = {
  stroke: string;
  strokeWidth: number;
  strokeDasharray?: string;
  opacity: number;
};

function arrowPolygonPoints(
  tx: number,
  ty: number,
  pos: Position
): string {
  const len = 9;
  const half = 4.2;
  switch (pos) {
    case Position.Right:
      return `${tx + 1},${ty} ${tx + len},${ty - half} ${tx + len},${ty + half}`;
    case Position.Top:
      return `${tx},${ty - 1} ${tx - half},${ty - len} ${tx + half},${ty - len}`;
    case Position.Bottom:
      return `${tx},${ty + 1} ${tx - half},${ty + len} ${tx + half},${ty + len}`;
    case Position.Left:
    default:
      return `${tx - 1},${ty} ${tx - len},${ty - half} ${tx - len},${ty + half}`;
  }
}

function PipelineEdge({
  id,
  sourceX,
  sourceY,
  targetX,
  targetY,
  sourcePosition,
  targetPosition,
  data,
  style,
}: EdgeProps<Edge<PipelineEdgeData, "pipeline">>) {
  const [edgePath] = getSmoothStepPath({
    sourceX,
    sourceY,
    sourcePosition,
    targetX,
    targetY,
    targetPosition,
    borderRadius: 10,
  });

  const stroke = data?.stroke ?? (typeof style?.stroke === "string" ? style.stroke : "#52525b");
  const strokeWidth =
    data?.strokeWidth ?? (typeof style?.strokeWidth === "number" ? style.strokeWidth : 2);
  const dash =
    data?.strokeDasharray ??
    (typeof style?.strokeDasharray === "string" ? style.strokeDasharray : undefined);
  const opacity = data?.opacity ?? (typeof style?.opacity === "number" ? style.opacity : 1);

  return (
    <g className="react-flow__edge-pipeline" style={{ opacity }}>
      <path
        id={id}
        d={edgePath}
        fill="none"
        stroke={stroke}
        strokeWidth={strokeWidth}
        strokeDasharray={dash}
        strokeLinecap="round"
        className="react-flow__edge-path"
      />
      <polygon
        points={arrowPolygonPoints(targetX, targetY, targetPosition)}
        fill={stroke}
      />
    </g>
  );
}

const NODE_TYPES: NodeTypes = { execution: ExecutionNode };
const EDGE_TYPES: EdgeTypes = { pipeline: PipelineEdge };

function GraphViewportController({
  layoutKey,
  nodeIds,
  reducedMotion,
  onRegisterReset,
}: {
  layoutKey: string;
  nodeIds: string[];
  reducedMotion: boolean;
  onRegisterReset: (fn: () => void) => void;
}) {
  const { fitView } = useReactFlow();
  const initialized = useNodesInitialized();
  const updateNodeInternals = useUpdateNodeInternals();
  const nodeKey = nodeIds.join("|");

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
    if (nodeIds.length === 0) return;
    const raf = requestAnimationFrame(() => {
      updateNodeInternals(nodeIds);
    });
    const t = setTimeout(() => {
      updateNodeInternals(nodeIds);
      triggerFit();
    }, 45);
    return () => {
      cancelAnimationFrame(raf);
      clearTimeout(t);
    };
  }, [layoutKey, nodeKey, initialized, nodeIds, updateNodeInternals, triggerFit]);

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
      sourcePosition: Position.Right,
      targetPosition: Position.Left,
      position: n.position,
      data: {
        node: n,
        selected: selectedNodeId === n.id,
        reducedMotion,
      },
    }));

    const computedEdges: Edge[] = layout.edges.map((e) => {
      const isActive = e.status === "active";
      const connectedToSelected = Boolean(
        selectedNodeId && (e.source === selectedNodeId || e.target === selectedNodeId)
      );
      const dimmedBySelection = Boolean(selectedNodeId && !connectedToSelected);
      const stroke = e.isRecoveryEdge
        ? "#d97706"
        : isActive
        ? "#09090b"
        : connectedToSelected
        ? "#059669"
        : e.status === "completed"
        ? "#059669"
        : e.status === "failed"
        ? "#e11d48"
        : e.isLifecycleTransition
        ? "#71717a"
        : "#52525b";

      const dash = e.isRecoveryEdge
        ? "6 3"
        : e.isLifecycleTransition
        ? "5 4"
        : undefined;
      const strokeWidth = connectedToSelected ? 2.5 : isActive || e.isRecoveryEdge ? 2.2 : 1.8;
      const opacity = dimmedBySelection ? 0.45 : 1;

      return {
        id: e.id,
        source: e.source,
        target: e.target,
        type: "pipeline",
        animated: (isActive || connectedToSelected) && !reducedMotion,
        data: {
          stroke,
          strokeWidth,
          strokeDasharray: dash,
          opacity,
        },
        style: {
          stroke,
          strokeWidth,
          strokeDasharray: dash,
          opacity,
          transition: reducedMotion ? undefined : "stroke 180ms ease, stroke-width 180ms ease, opacity 180ms ease",
        },
      };
    });

    return { flowNodes: computedNodes, flowEdges: computedEdges };
  }, [layout, selectedNodeId, reducedMotion]);

  const nodeIds = useMemo(() => layout.nodes.map((n) => n.id), [layout.nodes]);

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
        className="relative w-full bg-zinc-50"
      >
        <div className="absolute top-3 left-3 z-10 flex items-center gap-2 pointer-events-none">
          <button
            type="button"
            onClick={() => resetFn?.()}
            className="pointer-events-auto inline-flex items-center gap-1.5 rounded-lg border border-zinc-200 bg-white px-2.5 py-1.5 text-[11px] font-medium text-zinc-800 shadow-xs hover:bg-zinc-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-zinc-900"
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
          edgeTypes={EDGE_TYPES}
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
            nodeIds={nodeIds}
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
