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
import { componentLabel } from "@/lib/utils";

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

function ExecutionNode({
  id,
  data,
}: Node<{
  label: string;
  sublabel: string;
  status: string;
  duration: string;
}>) {
  const statusStyles: Record<string, string> = {
    completed: "bg-green-100 text-green-800 border-green-200",
    failed: "bg-red-100 text-red-800 border-red-200",
    running: "bg-blue-100 text-blue-800 border-blue-200 animate-pulse",
    pending: "bg-slate-100 text-slate-600 border-slate-200",
    skipped: "bg-amber-100 text-amber-800 border-amber-200",
    retrying: "bg-orange-100 text-orange-800 border-orange-200 animate-pulse",
  };

  return (
    <div
      className={cn(
        "w-[200px] h-[90px] rounded-xl border p-3 shadow-sm flex flex-col gap-1",
        statusStyles[data.status]
      )}
    >
      <div className="flex items-start gap-2">
        <div
          className={`w-2 h-2 rounded-full ${
            data.status === "completed"
              ? "bg-green-500"
              : data.status === "running"
              ? "bg-blue-500"
              : "bg-slate-400"
          }`}
        />
        <span className="text-xs font-medium text-slate-700 truncate">
          {data.label}
        </span>
      </div>
      <div className="text-[10px] text-slate-500 truncate">{data.sublabel}</div>
      <div className="mt-2 flex items-center justify-between">
        <span
          className={cn(
            "px-1.5 py-0.5 rounded text-[10px] font-medium",
            statusStyles[data.status]
          )}
        >
          {data.status}
        </span>
        <span className="text-[10px] text-slate-400">{data.duration}</span>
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
        position: { x: depth * 320 + 100, y: index * 140 + 60 },
        data: {
          label: componentLabel(n.component),
          sublabel: n.component_type,
          status: n.status,
          duration: n.duration_ms != null ? `${n.duration_ms} ms` : "—",
        },
      });
    });

    const flowEdges: Edge[] = edges.map((e) => ({
      id: `e${e.source}-${e.target}`,
      source: e.source,
      target: e.target,
      type: "smoothstep",
      animated: true,
      markerEnd: { type: MarkerType.Arrow, height: 12, width: 12, color: "#94a3b8" } as any,
      style: { stroke: "#94a3b8", strokeWidth: 1.5 },
    }));

    return { flowNodes: Array.from(nodeMap.values()), flowEdges };
  }, [nodes, edges]);

  useEffect(() => {
    setFlowNodes(computedNodes);
    setFlowEdges(computedEdges);
  }, [computedNodes, computedEdges]);

  return (
    <div className="h-full w-full rounded-xl border border-slate-200 bg-white shadow-sm flex flex-col">
      <div className="px-4 py-2 border-b border-slate-100 bg-slate-50 flex items-center justify-between">
        <h3 className="text-sm font-semibold text-slate-800">Execution Graph</h3>
        <div className="flex items-center gap-2 text-xs text-slate-500">
          <span className="w-2 h-2 rounded-full bg-green-500" /> Completed{" "}
          <span className="w-2 h-2 rounded-full bg-blue-500 animate-pulse" /> Running{" "}
          <span className="w-2 h-2 rounded-full bg-slate-400" /> Pending{" "}
          <span className="w-2 h-2 rounded-full bg-red-500" /> Failed{" "}
          <span className="w-2 h-2 rounded-full bg-amber-500" /> Skipped
        </div>
      </div>
      <div className="flex-1 relative">
        <ReactFlow
          nodes={flowNodes}
          edges={flowEdges}
          nodeTypes={{ default: ExecutionNode as any }}
          minZoom={0.5}
          maxZoom={2}
        >
          <Controls position="top-right" />
          <Background gap={12} />
        </ReactFlow>
      </div>
    </div>
  );
}
