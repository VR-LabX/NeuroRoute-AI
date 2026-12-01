import { type ClassValue, clsx as clsxFn } from "clsx";
import { twMerge } from "tailwind-merge";
import type { NodeStatus, RunMode } from "@/types";

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsxFn(inputs));
}

export const API_BASE = process.env.NEXT_PUBLIC_API_BASE || "http://localhost:8000";

export function formatMs(ms: number | null | undefined): string {
  if (ms == null) return "—";
  if (ms < 1000) return `${ms} ms`;
  return `${(ms / 1000).toFixed(1)} s`;
}

export function formatCost(usd: number | null | undefined): string {
  if (usd == null) return "—";
  return `$${usd.toFixed(4)}`;
}

export function statusColor(status: NodeStatus): string {
  switch (status) {
    case "completed": return "bg-green-100 text-green-800 border-green-200";
    case "failed": return "bg-red-100 text-red-800 border-red-200";
    case "running": return "bg-blue-100 text-blue-800 border-blue-200 animate-pulse";
    case "pending": return "bg-slate-100 text-slate-600 border-slate-200";
    case "skipped": return "bg-amber-100 text-amber-800 border-amber-200";
    case "retrying": return "bg-orange-100 text-orange-800 border-orange-200 animate-pulse";
    default: return "bg-slate-100 text-slate-600 border-slate-200";
  }
}

export function componentLabel(component: string): string {
  const labels: Record<string, string> = {
    calculator: "Calculator",
    "mock-model": "Model (lightweight)",
    "mock-model-stronger": "Model (stronger)",
    "mock-retrieval": "Retrieval",
  };
  return labels[component] || component;
}

export function taskTypeLabel(taskType: string): string {
  const labels: Record<string, string> = {
    arithmetic: "Arithmetic",
    document_qa: "Document QA",
    current_facts: "Current Facts",
    general: "General",
    unknown: "Unknown",
  };
  return labels[taskType] || taskType;
}

export function modeLabel(mode: RunMode): string {
  const labels: Record<RunMode, string> = {
    fast: "Fast",
    balanced: "Balanced",
    high_assurance: "High Assurance",
  };
  return labels[mode];
}
