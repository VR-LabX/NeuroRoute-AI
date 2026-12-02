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
  "run.created": "text-zinc-700 border-zinc-300 bg-zinc-100",
  "plan.created": "text-zinc-900 border-zinc-400 bg-zinc-100",
  "node.started": "text-zinc-900 border-zinc-300 bg-zinc-100",
  "node.completed": "text-emerald-700 border-emerald-200 bg-emerald-50",
  "node.failed": "text-rose-700 border-rose-200 bg-rose-50",
  "validation.completed": "text-emerald-700 border-emerald-200 bg-emerald-50",
  "escalation.triggered": "text-amber-700 border-amber-200 bg-amber-50",
  "run.completed": "text-emerald-700 border-emerald-200 bg-emerald-50",
  "run.abstained": "text-amber-700 border-amber-200 bg-amber-50",
};

export default function TracePanel({ events, showTrace, onToggle }: TracePanelProps) {
  return (
    <div className="rounded-2xl border border-zinc-200 bg-white shadow-xs overflow-hidden">
      <div
        className="px-4 py-3 border-b border-zinc-200 bg-zinc-50 flex items-center justify-between cursor-pointer"
        onClick={onToggle}
      >
        <div className="flex items-center gap-2">
          <List className="w-4 h-4 text-zinc-500" />
          <h3 className="font-semibold text-zinc-900 text-sm">Execution Trace</h3>
          <span className="text-[10px] font-mono text-zinc-600 bg-zinc-200/70 px-1.5 py-0.5 rounded">
            {events.length}
          </span>
        </div>
        <button type="button" className="text-xs text-zinc-500">
          {showTrace ? <ChevronDown className="w-4 h-4" /> : <ChevronRight className="w-4 h-4" />}
        </button>
      </div>

      {showTrace && (
        <div className="max-h-[400px] overflow-y-auto p-3">
          {events.length === 0 ? (
            <div className="flex flex-col items-center justify-center py-8 text-center">
              <div className="w-10 h-10 rounded-full bg-zinc-100 flex items-center justify-center mb-2 text-zinc-400">
                <Code className="w-5 h-5" />
              </div>
              <p className="text-xs text-zinc-500">No execution events yet</p>
            </div>
          ) : (
            <div className="space-y-3">
              {events.map((ev) => {
                const Icon = EVENT_ICONS[ev.event_type] || Code;
                const colorClass =
                  EVENT_COLORS[ev.event_type] || "text-zinc-600 border-zinc-200 bg-zinc-100";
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
                        <span className="text-[10px] text-zinc-500 font-mono shrink-0">
                          {new Date(ev.timestamp).toLocaleTimeString([], { hour12: false })}
                        </span>
                      </div>
                      {ev.node_id && (
                        <div className="flex items-center gap-1.5 text-[10px] text-zinc-500 mt-0.5">
                          <span className="font-mono">{ev.node_id.slice(0, 10)}</span>
                          <span className="text-zinc-300">•</span>
                          <span className="capitalize">{ev.status}</span>
                        </div>
                      )}
                      {ev.payload && (
                        <pre className="mt-1.5 text-[10px] text-zinc-600 bg-zinc-50 border border-zinc-200 p-2 rounded overflow-x-auto">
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
