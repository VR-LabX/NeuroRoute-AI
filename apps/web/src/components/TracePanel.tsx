"use client";

import { useState } from "react";
import { formatMs } from "@/lib/utils";
import type { RunEvent } from "@/types";
import { ChevronRight, ChevronDown, PlayCircle, CheckCircle, AlertCircle, List, Code } from "lucide-react";

interface TracePanelProps {
  events: RunEvent[];
  showTrace: boolean;
  onToggle: () => void;
}

const EVENT_ICONS: Record<string, string> = {
  "run.created": "PlayCircle",
  "plan.created": "List",
  "node.started": "PlayCircle",
  "node.completed": "CheckCircle",
  "node.failed": "AlertCircle",
  "validation.completed": "CheckCircle",
  "escalation.triggered": "AlertCircle",
  "run.completed": "CheckCircle",
  "run.aborted": "AlertCircle",
};

const EVENT_COLORS: Record<string, string> = {
  "run.created": "text-blue-400",
  "plan.created": "text-indigo-400",
  "node.started": "text-blue-400",
  "node.completed": "text-emerald-400",
  "node.failed": "text-rose-400",
  "validation.completed": "text-emerald-400",
  "escalation.triggered": "text-amber-400",
  "run.completed": "text-emerald-400",
  "run.aborted": "text-rose-400",
};

export default function TracePanel({ events, showTrace, onToggle }: TracePanelProps) {
  return (
    <div className="rounded-2xl border border-slate-800 bg-slate-900 shadow-lg overflow-hidden">
      <div className="px-4 py-3 border-b border-slate-800 bg-slate-800/50 flex items-center justify-between cursor-pointer" onClick={onToggle}>
        <div className="flex items-center gap-2">
          <List className="w-4 h-4 text-slate-400" />
          <h3 className="font-semibold text-slate-100">Execution Trace</h3>
        </div>
        <button className="text-xs text-slate-400">
          {showTrace ? <ChevronDown className="w-3 h-3" /> : <ChevronRight className="w-3 h-3" />}
        </button>
      </div>

      {showTrace && (
        <div className="max-h-[400px] overflow-y-auto py-2">
          {events.length === 0 ? (
            <div className="flex flex-col items-center justify-center py-10 text-center">
              <div className="w-12 h-12 rounded-full bg-slate-800 flex items-center justify-center mb-3 text-slate-500">
                <Code className="w-6 h-6" />
              </div>
              <p className="text-sm text-slate-400">No execution events yet</p>
            </div>
          ) : (
            <div className="relative space-y-1">
              <div className="absolute left-2 top-2 bottom-2 w-0.5 bg-slate-700" />
              {events.map((ev, i) => {
                const isLast = i === events.length - 1;
                const Icon = EVENT_ICONS[ev.event_type] as any || Code;
                const color = EVENT_COLORS[ev.event_type] || "text-slate-400";
                return (
                  <div key={ev.event_id} className="flex items-start gap-3 pl-4">
                    <div className="relative z-10">
                      <div className={`w-7 h-7 rounded-full border-2 ${color} flex items-center justify-center mb-1`}>
                        <Icon className="w-3 h-3" />
                      </div>
                      {!isLast && (
                        <div className="absolute left-2.5 top-7 bottom-[calc(100%-3.5px)] w-[1px] bg-slate-700" />
                      )}
                    </div>
                    <div className="ml-1">
                      <div className="flex items-center justify-between text-xs">
                        <span className={`font-medium ${color} capitalize`}>
                          {ev.event_type.replace(/^run\./, "").replace(/_/g, " ")}
                        </span>
                        <span className="text-slate-500 font-mono">
                          {new Date(ev.timestamp).toLocaleTimeString([], { hour12: false })}
                        </span>
                      </div>
                      {ev.node_id && (
                        <div className="flex items-center gap-1.5 text-[10px] text-slate-400 mb-1">
                          <span className="w-1 h-1 rounded-full bg-slate-500" />
                          <span className="font-mono">{ev.node_id.slice(0, 8)}...</span>
                          <span className="text-slate-600">•</span>
                          <span className="capitalize">{ev.status}</span>
                        </div>
                      )}
                      {ev.payload && (
                        <div className="mt-1 pt-2 border-t border-slate-800">
                          <pre className="text-[9px] text-slate-500 bg-black/20 p-2 rounded overflow-x-auto max-w-full">
                            {JSON.stringify(ev.payload, null, 2).slice(0, 300)}
                            {JSON.stringify(ev.payload).length > 300 ? "..." : ""}
                          </pre>
                        </div>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
