"use client";

import {
  ReactFlow,
  ReactFlowProvider,
  Controls,
  Background,
  Handle,
  Position,
  useReactFlow,
  useNodesInitialized,
  type Node,
  type Edge,
  MarkerType,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import { useEffect, useMemo } from "react";
import { cn, componentLabel } from "@/lib/utils";

export interface GraphNode {
  id: string;
  component: string;
  component_type: string;
  status: string;
  duration_ms: number | null;
  provider: string | null;
  cost_usd: number | null;
  depends_on: string[];
}

export interface GraphEdge {
  source: string;
  target: string;
}

interface ExecutionGraphProps {
  nodes: GraphNode[];
  edges: GraphEdge[];
  selectedNodeId?: string | null;
  onSelectNode?: (nodeId: string) => void;
}

const COMP_EMOJI: Record<string, string> = {
  calculator: "🧮",
  "mock-model": "⚡",
  "mock-model-stronger": "🧠",
  "mock-retrieval": "🔍",
  verifier: "🛡️",
  "multimodal-processor": "🖼️",
  "hf-model": "🤗",
  "hf-model-light": "🤗",
  "request-analyzer": "🔎",
  "routing-planner": "🧭",
  "verification-gate": "✅",
  "termination-node": "🏁",
};

function ExecutionNode({
  data,
}: {
  data: {
    label: string;
    component: string;
    sublabel: string;
    status: string;
    duration: string;
    cost: string;
    provider: string;
    selected: boolean;
  };
}) {
  const statusStyles: Record<string, string> = {
    completed: "bg-emerald-950/75 text-emerald-200 border-emerald-500/50 shadow-[0_0_16px_rgba(16,185,129,0.2)]",
    failed: "bg-rose-950/75 text-rose-200 border-rose-500/50",
    running: "bg-blue-950/75 text-blue-200 border-blue-500/60 animate-pulse shadow-[0_0_16px_rgba(59,130,246,0.3)]",
    pending: "bg-slate-900 text-slate-200 border-slate-600/70",
    skipped: "bg-amber-950/75 text-amber-200 border-amber-500/50",
    retrying: "bg-orange-950/75 text-orange-200 border-orange-500/50 animate-pulse",
    cancelled: "bg-slate-900 text-slate-400 border-slate-600/70",
  };

  const dotStyles: Record<string, string> = {
    completed: "bg-emerald-400",
    running: "bg-blue-400",
    failed: "bg-rose-400",
    retrying: "bg-orange-400",
    skipped: "bg-amber-400",
    cancelled: "bg-slate-400",
    pending: "bg-slate-500",
  };

  return (
    <div
      className={cn(
        "w-[220px] min-h-[96px] rounded-2xl border p-3.5 shadow-xl flex flex-col justify-between gap-1.5 transition-all duration-200 cursor-pointer select-none",
        statusStyles[data.status] ?? statusStyles.pending,
        data.selected && "ring-2 ring-indigo-400 ring-offset-2 ring-offset-slate-950"
      )}
    >
      <Handle type="target" position={Position.Left} className="!bg-slate-400 !w-2 !h-2" />
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2 min-w-0">
          <span className="text-sm shrink-0">{COMP_EMOJI[data.component] ?? "⚙️"}</span>
          <span className="text-xs font-bold text-slate-100 truncate">{data.label}</span>
        </div>
        <span
          className={cn(
            "w-2 h-2 rounded-full shrink-0",
            dotStyles[data.status] ?? "bg-slate-500"
          )}
        />
      </div>
      <div className="text-[10px] text-slate-400 capitalize flex items-center justify-between gap-1">
        <span className="truncate">{data.sublabel}</span>
        <span className="font-mono text-[9px] text-slate-500 shrink-0">{data.provider}</span>
      </div>
      <div className="mt-1 flex items-center justify-between">
        <span className="px-2 py-0.5 rounded bg-black/35 text-[10px] font-semibold capitalize">
          {data.status}
        </span>
        <div className="flex items-center gap-1.5 text-[10px] font-mono text-slate-300">
          <span>{data.duration}</span>
          <span className="text-slate-500">•</span>
          <span>{data.cost}</span>
        </div>
      </div>
      <Handle type="source" position={Position.Right} className="!bg-indigo-400 !w-2 !h-2" />
    </div>
  );
}

const NODE_TYPES = { execution: ExecutionNode as any };

function FitViewHelper({ nodeCount }: { nodeCount: number }) {
  const { fitView } = useReactFlow();
  const initialized = useNodesInitialized();

  useEffect(() => {
    if (nodeCount === 0) return;
    const t = setTimeout(() => {
      fitView({ padding: 0.22, duration: 180 });
    }, 40);
    return () => clearTimeout(t);
  }, [nodeCount, initialized, fitView]);

  return null;
}

function ExecutionGraphInner({
  nodes,
  edges,
  selectedNodeId,
  onSelectNode,
}: ExecutionGraphProps) {
  const { flowNodes, flowEdges } = useMemo(() => {
    const depthMap = new Map<string, number>();

    function getDepth(id: string, visiting = new Set<string>()): number {
      if (depthMap.has(id)) return depthMap.get(id)!;
      if (visiting.has(id)) return 0;
      visiting.add(id);
      const node = nodes.find((n) => n.id === id);
      const deps = node?.depends_on ?? [];
      if (deps.length === 0) {
        depthMap.set(id, 0);
        return 0;
      }
      const depth = Math.max(...deps.map((d) => getDepth(d, visiting))) + 1;
      depthMap.set(id, depth);
      return depth;
    }

    const computedNodes: Node[] = nodes.map((n) => {
      const depth = getDepth(n.id);
      const sameDepth = nodes.filter((nn) => getDepth(nn.id) === depth);
      const index = sameDepth.findIndex((nn) => nn.id === n.id);
      return {
        id: n.id,
        type: "execution",
        initialWidth: 220,
        initialHeight: 100,
        position: { x: depth * 270 + 30, y: index * 130 + 40 },
        data: {
          label: componentLabel(n.component),
          component: n.component,
          sublabel: n.component_type,
          status: n.status,
          duration: n.duration_ms != null ? `${n.duration_ms} ms` : "—",
          cost: n.cost_usd != null ? `$${n.cost_usd.toFixed(4)}` : "—",
          provider: n.provider ?? "pending",
          selected: selectedNodeId === n.id,
        },
      };
    });

    const nodeIds = new Set(nodes.map((n) => n.id));
    const computedEdges: Edge[] = edges
      .filter((e) => nodeIds.has(e.source) && nodeIds.has(e.target))
      .map((e) => ({
        id: `e-${e.source}-${e.target}`,
        source: e.source,
        target: e.target,
        type: "smoothstep",
        animated: true,
        markerEnd: { type: MarkerType.ArrowClosed, height: 14, width: 14, color: "#818cf8" },
        style: { stroke: "#818cf8", strokeWidth: 2 },
      }));

    return { flowNodes: computedNodes, flowEdges: computedEdges };
  }, [nodes, edges, selectedNodeId]);

  if (nodes.length === 0) {
    return (
      <div className="h-[360px] w-full flex items-center justify-center bg-slate-950/60 text-xs text-slate-400">
        No execution graph events recorded yet.
      </div>
    );
  }

  return (
    <div className="flex flex-col">
      <div style={{ width: "100%", height: 400 }} className="relative bg-slate-950/60">
        <ReactFlow
          nodes={flowNodes}
          edges={flowEdges}
          nodeTypes={NODE_TYPES}
          onNodeClick={(_, node) => onSelectNode?.(node.id)}
          fitView
          fitViewOptions={{ padding: 0.22 }}
          minZoom={0.25}
          maxZoom={1.8}
          panOnScroll
          proOptions={{ hideAttribution: true }}
        >
          <FitViewHelper nodeCount={flowNodes.length} />
          <Controls position="top-right" />
          <Background gap={18} color="#1e293b" />
        </ReactFlow>
      </div>

      {/* Synchronized Stage Summary Strip */}
      <div className="px-4 py-2.5 border-t border-slate-800 bg-slate-950/80 flex flex-wrap items-center gap-2">
        {nodes.map((n, idx) => (
          <button
            key={n.id}
            type="button"
            onClick={() => onSelectNode?.(n.id)}
            className={cn(
              "inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg border text-[11px] transition-colors",
              selectedNodeId === n.id
                ? "border-indigo-400 bg-indigo-500/20 text-white"
                : "border-slate-800 bg-slate-900 text-slate-300 hover:border-slate-700"
            )}
          >
            <span
              className={cn(
                "w-1.5 h-1.5 rounded-full",
                n.status === "completed"
                  ? "bg-emerald-400"
                  : n.status === "failed"
                  ? "bg-rose-400"
                  : n.status === "running"
                  ? "bg-blue-400 animate-pulse"
                  : n.status === "skipped"
                  ? "bg-amber-400"
                  : "bg-slate-500"
              )}
            />
            <span className="font-medium">
              {idx + 1}. {componentLabel(n.component)}
            </span>
          </button>
        ))}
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
