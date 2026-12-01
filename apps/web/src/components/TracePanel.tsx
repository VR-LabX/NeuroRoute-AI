"use client";

import type { RunEvent } from "@/types";
import {
  ChevronRight,
  ChevronDown,
  PlayCircle,
  CheckCircle,
  AlertCircle,
  List,
  Code,
  ShieldCheck,
  TrendingUp,
  type LucideIcon,
} from "lucide-react";

interface TracePanelProps {
  events: RunEvent[];
  showTrace: boolean;
  onToggle: () => void;
}

const EVENT_ICONS: Record<string, LucideIcon> = {
  "run.created": PlayCircle,
  "plan.created": List,
  "node.started": PlayCircle,
  "node.completed": CheckCircle,
  "node.failed": AlertCircle,
  "validation.completed": ShieldCheck,
  "escalation.triggered": TrendingUp,
  "run.completed": CheckCircle,
  "run.abstained": AlertCircle,
};

const EVENT_COLORS: Record<string, string> = {
  "run.created": "text-blue-400 border-blue-500/40 bg-blue-500/10",
  "plan.created": "text-indigo-400 border-indigo-500/40 bg-indigo-500/10",
  "node.started": "text-blue-400 border-blue-500/40 bg-blue-500/10",
  "node.completed": "text-emerald-400 border-emerald-500/40 bg-emerald-500/10",
  "node.failed": "text-rose-400 border-rose-500/40 bg-rose-500/10",
  "validation.completed": "text-emerald-400 border-emerald-500/40 bg-emerald-500/10",
  "escalation.triggered": "text-amber-400 border-amber-500/40 bg-amber-500/10",
  "run.completed": "text-emerald-400 border-emerald-500/40 bg-emerald-500/10",
  "run.abstained": "text-amber-400 border-amber-500/40 bg-amber-500/10",
};

export default function TracePanel({ events, showTrace, onToggle }: TracePanelProps) {
  return (
    <div className="rounded-2xl border border-slate-800 bg-slate-900 shadow-lg overflow-hidden">
      <div
        className="px-4 py-3 border-b border-slate-800 bg-slate-800/50 flex items-center justify-between cursor-pointer"
        onClick={onToggle}
      >
        <div className="flex items-center gap-2">
          <List className="w-4 h-4 text-slate-400" />
          <h3 className="font-semibold text-slate-100 text-sm">Execution Trace</h3>
          <span className="text-[10px] font-mono text-slate-400 bg-slate-800 px-1.5 py-0.5 rounded">
            {events.length}
          </span>
        </div>
        <button type="button" className="text-xs text-slate-400">
          {showTrace ? <ChevronDown className="w-4 h-4" /> : <ChevronRight className="w-4 h-4" />}
        </button>
      </div>

      {showTrace && (
        <div className="max-h-[400px] overflow-y-auto p-3">
          {events.length === 0 ? (
            <div className="flex flex-col items-center justify-center py-8 text-center">
              <div className="w-10 h-10 rounded-full bg-slate-800 flex items-center justify-center mb-2 text-slate-500">
                <Code className="w-5 h-5" />
              </div>
              <p className="text-xs text-slate-400">No execution events yet</p>
            </div>
          ) : (
            <div className="space-y-3">
              {events.map((ev) => {
                const Icon = EVENT_ICONS[ev.event_type] || Code;
                const colorClass =
                  EVENT_COLORS[ev.event_type] || "text-slate-400 border-slate-700 bg-slate-800";
                const textColor = colorClass.split(" ")[0];

                return (
                  <div key={ev.event_id} className="flex items-start gap-3">
                    <div
                      className={`w-6 h-6 rounded-full border flex items-center justify-center shrink-0 mt-0.5 ${colorClass}`}
                    >
                      <Icon className="w-3 h-3" />
                    </div>
                    <div className="flex-1 min-w-0">
                      <div className="flex items-center justify-between gap-2 text-xs">
                        <span className={`font-medium ${textColor} capitalize truncate`}>
                          {ev.event_type.replace(/\./g, " ")}
                        </span>
                        <span className="text-[10px] text-slate-500 font-mono shrink-0">
                          {new Date(ev.timestamp).toLocaleTimeString([], { hour12: false })}
                        </span>
                      </div>
                      {ev.node_id && (
                        <div className="flex items-center gap-1.5 text-[10px] text-slate-400 mt-0.5">
                          <span className="font-mono">{ev.node_id.slice(0, 10)}</span>
                          <span className="text-slate-600">•</span>
                          <span className="capitalize">{ev.status}</span>
                        </div>
                      )}
                      {ev.payload && (
                        <pre className="mt-1.5 text-[10px] text-slate-400 bg-slate-950/60 border border-slate-800 p-2 rounded overflow-x-auto">
                          {JSON.stringify(ev.payload, null, 2).slice(0, 280)}
                          {JSON.stringify(ev.payload).length > 280 ? "…" : ""}
                        </pre>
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
