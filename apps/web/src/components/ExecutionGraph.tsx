"use client";

import {
  ReactFlow,
  Controls,
  Background,
  Node,
  Edge,
  MarkerType,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import { useEffect, useMemo, useState } from "react";
import { cn } from "@/lib/utils";
import { componentLabel, componentIcon } from "@/lib/utils";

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

interface GraphEdge {
  source: string;
  target: string;
}

interface ExecutionGraphProps {
  nodes: GraphNode[];
  edges: GraphEdge[];
}

const ICON_MAP: Record<string, string> = {
  Calculator: "🧮",
  "Model (Light)": "🤖",
  "Model (Strong)": "🧠",
  Retrieval: "🔍",
};

function ExecutionNode({
  id,
  data,
}: Node<{
  label: string;
  sublabel: string;
  status: string;
  duration: string;
  cost: string;
  provider: string;
}>) {
  const statusStyles: Record<string, string> = {
    completed: "bg-emerald-500/20 text-emerald-400 border-emerald-500/30 shadow-[0_0_15px_rgba(16,185,129,0.3)]",
    failed: "bg-rose-500/20 text-rose-400 border-rose-500/30",
    running: "bg-blue-500/20 text-blue-400 border-blue-500/30 animate-pulse shadow-[0_0_15px_rgba(59,130,246,0.3)]",
    pending: "bg-slate-500/20 text-slate-400 border-slate-500/30",
    skipped: "bg-amber-500/20 text-amber-400 border-amber-500/30",
    retrying: "bg-orange-500/20 text-orange-400 border-orange-500/30 animate-pulse",
  };

  return (
    <div
      className={cn(
        "w-[210px] h-[100px] rounded-2xl border p-3 shadow-xl flex flex-col gap-1.5 transition-all duration-300",
        statusStyles[data.status]
      )}
    >
      <div className="flex items-start gap-2">
        <div
          className={`w-2.5 h-2.5 rounded-full ${
            data.status === "completed"
              ? "bg-emerald-400"
              : data.status === "running"
              ? "bg-blue-400"
              : "bg-slate-500"
          }`}
        />
        <span className="text-xs font-bold text-slate-200 truncate">
          {data.label}
        </span>
      </div>
      <div className="text-[9px] text-slate-500 truncate">{data.sublabel}</div>
      <div className="mt-2 flex items-center justify-between">
        <span
          className={cn(
            "px-2 py-0.5 rounded text-[9px] font-bold",
            statusStyles[data.status]
          )}
        >
          {data.status}
        </span>
        <div className="flex items-center gap-1">
          <span className="text-[9px] text-slate-400 font-mono">{data.duration}</span>
          <span className="text-[9px] text-slate-400">{data.cost}</span>
        </div>
      </div>
    </div>
  );
}

export default function ExecutionGraph({ nodes, edges }: ExecutionGraphProps) {
  const [flowNodes, setFlowNodes] = useState<Node[]>([]);
  const [flowEdges, setFlowEdges] = useState<Edge[]>([]);

  const { flowNodes: computedNodes, flowEdges: computedEdges } = useMemo(() => {
    const nodeMap = new Map<string, Node>();
    const depthMap = new Map<string, number>();

    function getDepth(id: string): number {
      if (depthMap.has(id)) return depthMap.get(id)!;
      const node = nodes.find((n) => n.id === id);
      const deps = node?.depends_on ?? [];
      if (deps.length === 0) {
        depthMap.set(id, 0);
        return 0;
      }
      const depth = Math.max(...deps.map(getDepth)) + 1;
      depthMap.set(id, depth);
      return depth;
    }

    nodes.forEach((n) => {
      const depth = getDepth(n.id);
      const sameDepth = nodes.filter((nn) => getDepth(nn.id) === depth);
      const index = sameDepth.findIndex((nn) => nn.id === n.id);
      nodeMap.set(n.id, {
        id: n.id,
        type: "default",
        position: { x: depth * 340 + 120, y: index * 150 + 60 },
        data: {
          label: componentLabel(n.component),
          sublabel: n.component_type,
          status: n.status,
          duration: n.duration_ms != null ? `${n.duration_ms} ms` : "—",
          cost: n.cost_usd != null ? `$${n.cost_usd.toFixed(4)}` : "—",
          provider: n.provider ?? "—",
        },
      });
    });

    const flowEdges: Edge[] = edges.map((e) => ({
      id: `e${e.source}-${e.target}`,
      source: e.source,
      target: e.target,
      type: "smoothstep",
      animated: true,
      markerEnd: { type: MarkerType.Arrow, height: 14, width: 14, color: "#94a3b8" } as any,
      style: { stroke: "#94a3b8", strokeWidth: 2 } as any,
    }));

    return { flowNodes: Array.from(nodeMap.values()), flowEdges };
  }, [nodes, edges]);

  useEffect(() => {
    setFlowNodes(computedNodes);
    setFlowEdges(computedEdges);
  }, [computedNodes, computedEdges]);

  return (
    <div className="h-full w-full flex flex-col">
      <div className="flex-1 relative">
        <ReactFlow
          nodes={flowNodes}
          edges={flowEdges}
          nodeTypes={{ default: ExecutionNode as any }}
          minZoom={0.4}
          maxZoom={2}
          panOnScroll={true}
        >
          <Controls position="top-right" />
          <Background gap={16} />
        </ReactFlow>
      </div>
    </div>
  );
}
