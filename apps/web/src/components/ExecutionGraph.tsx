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
  "gemini-model-light": "✦",
  "gemini-model": "✦",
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
    completed: "bg-white text-zinc-950 border-emerald-300 shadow-xs",
    failed: "bg-rose-50 text-rose-900 border-rose-300",
    running: "bg-white text-zinc-950 border-zinc-900 animate-pulse motion-reduce:animate-none shadow-sm",
    pending: "bg-zinc-50 text-zinc-700 border-zinc-200",
    skipped: "bg-amber-50 text-amber-900 border-amber-300",
    retrying: "bg-amber-50 text-amber-900 border-amber-400 animate-pulse motion-reduce:animate-none",
    cancelled: "bg-zinc-100 text-zinc-500 border-zinc-300",
    unsupported: "bg-zinc-100 text-zinc-700 border-zinc-300",
  };

  const dotStyles: Record<string, string> = {
    completed: "bg-emerald-500",
    running: "bg-zinc-900",
    failed: "bg-rose-500",
    retrying: "bg-amber-500",
    skipped: "bg-amber-500",
    cancelled: "bg-zinc-400",
    unsupported: "bg-zinc-500",
    pending: "bg-zinc-300",
  };

  return (
    <div
      className={cn(
        "w-[220px] min-h-[96px] rounded-2xl border p-3.5 shadow-xs flex flex-col justify-between gap-1.5 transition-all duration-200 cursor-pointer select-none",
        statusStyles[data.status] ?? statusStyles.pending,
        data.selected && "ring-2 ring-zinc-900 ring-offset-2 ring-offset-zinc-50"
      )}
    >
      <Handle type="target" position={Position.Left} className="!bg-zinc-400 !w-2 !h-2" />
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2 min-w-0">
          <span className="text-sm shrink-0">{COMP_EMOJI[data.component] ?? "⚙️"}</span>
          <span className="text-xs font-bold text-zinc-950 truncate">{data.label}</span>
        </div>
        <span
          className={cn(
            "w-2 h-2 rounded-full shrink-0",
            dotStyles[data.status] ?? "bg-zinc-400"
          )}
        />
      </div>
      <div className="text-[10px] text-zinc-500 capitalize flex items-center justify-between gap-1">
        <span className="truncate">{data.sublabel}</span>
        <span className="font-mono text-[9px] text-zinc-500 shrink-0">{data.provider}</span>
      </div>
      <div className="mt-1 flex items-center justify-between">
        <span className="px-2 py-0.5 rounded bg-zinc-100 border border-zinc-200 text-zinc-800 text-[10px] font-semibold capitalize">
          {data.status}
        </span>
        <div className="flex items-center gap-1.5 text-[10px] font-mono text-zinc-600">
          <span>{data.duration}</span>
          <span className="text-zinc-400">•</span>
          <span>{data.cost}</span>
        </div>
      </div>
      <Handle type="source" position={Position.Right} className="!bg-zinc-900 !w-2 !h-2" />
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

    const nodeById = new Map(nodes.map((n) => [n.id, n]));
    const computedEdges: Edge[] = edges
      .filter((e) => nodeById.has(e.source) && nodeById.has(e.target))
      .map((e) => {
        const tgtStatus = nodeById.get(e.target)?.status;
        const srcStatus = nodeById.get(e.source)?.status;
        const isActive = tgtStatus === "running" || tgtStatus === "retrying" || srcStatus === "running";
        const isDone = tgtStatus === "completed" && srcStatus === "completed";
        const stroke = isActive ? "#18181b" : isDone ? "#059669" : "#71717a";
        return {
          id: `e-${e.source}-${e.target}`,
          source: e.source,
          target: e.target,
          type: "smoothstep",
          animated: isActive,
          markerEnd: { type: MarkerType.ArrowClosed, height: 14, width: 14, color: stroke },
          style: { stroke, strokeWidth: isActive ? 2 : 1.5 },
        };
      });

    return { flowNodes: computedNodes, flowEdges: computedEdges };
  }, [nodes, edges, selectedNodeId]);

  if (nodes.length === 0) {
    return (
      <div className="h-[360px] w-full flex items-center justify-center bg-zinc-50 text-xs text-zinc-500">
        No execution graph events recorded yet.
      </div>
    );
  }

  return (
    <div className="flex flex-col">
      <div style={{ width: "100%", height: 400 }} className="relative bg-zinc-50">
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
          <Background variant={BackgroundVariant.Dots} gap={18} size={1.25} color="#a1a1aa" />
        </ReactFlow>
      </div>

      {/* Synchronized Stage Summary Strip */}
      <div className="px-4 py-2.5 border-t border-zinc-200 bg-white flex flex-wrap items-center gap-2">
        {nodes.map((n, idx) => (
          <button
            key={n.id}
            type="button"
            onClick={() => onSelectNode?.(n.id)}
            className={cn(
              "inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg border text-[11px] transition-colors",
              selectedNodeId === n.id
                ? "border-zinc-900 bg-zinc-900 text-white"
                : "border-zinc-200 bg-zinc-50 text-zinc-700 hover:border-zinc-300"
            )}
          >
            <span
              className={cn(
                "w-1.5 h-1.5 rounded-full",
                n.status === "completed"
                  ? "bg-emerald-500"
                  : n.status === "failed"
                  ? "bg-rose-500"
                  : n.status === "running"
                  ? "bg-zinc-900 animate-pulse motion-reduce:animate-none"
                  : n.status === "skipped"
                  ? "bg-amber-500"
                  : "bg-zinc-400"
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
