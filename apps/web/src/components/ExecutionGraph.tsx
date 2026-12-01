"use client";

import {
  ReactFlow,
  Controls,
  Background,
  Handle,
  Position,
  type Node,
  type Edge,
  MarkerType,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import { useMemo } from "react";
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
    completed: "bg-emerald-950/60 text-emerald-300 border-emerald-500/40 shadow-[0_0_15px_rgba(16,185,129,0.2)]",
    failed: "bg-rose-950/60 text-rose-300 border-rose-500/40",
    running: "bg-blue-950/60 text-blue-300 border-blue-500/40 animate-pulse shadow-[0_0_15px_rgba(59,130,246,0.25)]",
    pending: "bg-slate-900 text-slate-300 border-slate-600/60",
    skipped: "bg-amber-950/60 text-amber-300 border-amber-500/40",
    retrying: "bg-orange-950/60 text-orange-300 border-orange-500/40 animate-pulse",
  };

  const dotStyles: Record<string, string> = {
    completed: "bg-emerald-400",
    running: "bg-blue-400",
    failed: "bg-rose-400",
    retrying: "bg-orange-400",
    skipped: "bg-amber-400",
    pending: "bg-slate-500",
  };

  return (
    <div
      className={cn(
        "w-[220px] rounded-2xl border p-3.5 shadow-xl flex flex-col gap-1.5 transition-all duration-200 cursor-pointer select-none",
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
      <div className="text-[10px] text-slate-400 capitalize flex items-center justify-between">
        <span>{data.sublabel}</span>
        <span className="font-mono text-[9px] text-slate-500">{data.provider}</span>
      </div>
      <div className="mt-1.5 flex items-center justify-between">
        <span className="px-2 py-0.5 rounded bg-black/30 text-[10px] font-semibold capitalize">
          {data.status}
        </span>
        <div className="flex items-center gap-2 text-[10px] font-mono text-slate-300">
          <span>{data.duration}</span>
          <span className="text-slate-500">•</span>
          <span>{data.cost}</span>
        </div>
      </div>
      <Handle type="source" position={Position.Right} className="!bg-indigo-400 !w-2 !h-2" />
    </div>
  );
}

const NODE_TYPES = { default: ExecutionNode as any };

export default function ExecutionGraph({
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
        type: "default",
        position: { x: depth * 290 + 40, y: index * 140 + 40 },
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

    const computedEdges: Edge[] = edges.map((e) => ({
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

  return (
    <div className="h-[420px] w-full bg-slate-950/50">
      <ReactFlow
        nodes={flowNodes}
        edges={flowEdges}
        nodeTypes={NODE_TYPES}
        onNodeClick={(_, node) => onSelectNode?.(node.id)}
        fitView
        fitViewOptions={{ padding: 0.35 }}
        minZoom={0.4}
        maxZoom={1.8}
        panOnScroll
      >
        <Controls position="top-right" />
        <Background gap={18} color="#1e293b" />
      </ReactFlow>
    </div>
  );
}
