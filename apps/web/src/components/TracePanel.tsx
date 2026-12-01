"use client";

import { useEffect, useState } from "react";
import { formatMs } from "@/lib/utils";
import type { RunEvent } from "@/types";

interface TracePanelProps {
  events: RunEvent[];
}

export default function TracePanel({ events }: TracePanelProps) {
  const [expandedEventId, setExpandedEventId] = useState<string | null>(null);

  const eventIcons: Record<string, string> = {
    "run.created": "play",
    "plan.created": "list",
    "node.started": "play-circle",
    "node.completed": "check-circle",
    "node.failed": "alert-circle",
    "validation.completed": "check",
    "escalation.triggered": "alert-triangle",
    "run.completed": "check-circle-2",
    "run.abstained": "minus-circle",
  };

  return (
    <div className="rounded-xl border border-slate-200 bg-white shadow-sm p-4 h-full">
      <div className="flex items-center justify-between mb-3">
        <h3 className="text-sm font-semibold text-slate-800">Execution Trace</h3>
        <button
          onClick={() => setExpandedEventId(null)}
          className="text-[10px] text-indigo-600 hover:text-indigo-800 font-medium"
        >
          Collapse all
        </button>
      </div>

      <div className="space-y-2 max-h-[500px] overflow-y-auto">
        {events.length === 0 ? (
          <div className="text-center py-8 text-slate-400 text-sm">
            No events yet
          </div>
        ) : (
          events.map((ev) => {
            const isExpanded = expandedEventId === ev.event_id;
            return (
              <div
                key={ev.event_id}
                className="rounded-lg border border-slate-100 bg-slate-50 p-2 hover:border-slate-200 transition-colors cursor-pointer group"
                onClick={() =>
                  setExpandedEventId(isExpanded ? null : ev.event_id)
                }
              >
                <div className="flex items-center justify-between mb-1">
                  <span className="text-[10px] font-medium text-indigo-600 capitalize">
                    {ev.event_type.replace(/^run\./, "").replace(/_/g, " ")}
                  </span>
                  <span className="text-[10px] text-slate-400 font-mono">
                    {new Date(ev.timestamp).toLocaleTimeString()}
                  </span>
                </div>
                {ev.node_id && (
                  <div className="flex items-center gap-2 text-[10px] text-slate-500 mb-1">
                    <span className="w-1 h-2 rounded-full bg-slate-400" />
                    <span className="font-mono">{ev.node_id}</span>
                    <span className="text-slate-400">•</span>
                    <span className="capitalize">{ev.status}</span>
                  </div>
                )}
                {isExpanded && ev.payload && (
                  <div className="mt-1 pt-2 border-t border-slate-100">
                    <pre className="text-[9px] text-slate-600 bg-white p-2 rounded overflow-x-auto">
                      {JSON.stringify(ev.payload, null, 2)}
                    </pre>
                  </div>
                )}
              </div>
            );
          })
        )}
      </div>
    </div>
  );
}
