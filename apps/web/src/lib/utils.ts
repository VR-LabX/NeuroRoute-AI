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
  return `${(ms / 1000).toFixed(2)} s`;
}

export function formatCost(usd: number | null | undefined): string {
  if (usd == null) return "—";
  return `$${usd.toFixed(4)}`;
}

export function statusColor(status: NodeStatus): string {
  switch (status) {
    case "completed": return "bg-emerald-500/20 text-emerald-400 border-emerald-500/30";
    case "failed": return "bg-rose-500/20 text-rose-400 border-rose-500/30";
    case "running": return "bg-blue-500/20 text-blue-400 border-blue-500/30 animate-pulse";
    case "pending": return "bg-slate-500/20 text-slate-400 border-slate-500/30";
    case "skipped": return "bg-amber-500/20 text-amber-400 border-amber-500/30";
    case "retrying": return "bg-orange-500/20 text-orange-400 border-orange-500/30 animate-pulse";
    case "cancelled": return "bg-slate-700/40 text-slate-300 border-slate-600/50";
    default: return "bg-slate-500/20 text-slate-400 border-slate-500/30";
  }
}

export function componentLabel(component: string): string {
  const labels: Record<string, string> = {
    calculator: "Calculator",
    "mock-model": "Model (Light)",
    "mock-model-stronger": "Model (Strong)",
    "mock-retrieval": "Retrieval",
    verifier: "Verifier",
    "multimodal-processor": "Multimodal",
    "hf-model": "HF Strong (Qwen-27B)",
    "hf-model-light": "HF Light (Llama-3B)",
    "request-analyzer": "Request Analyzer",
    "routing-planner": "Routing Planner",
    "verification-gate": "Verification Gate",
    "termination-node": "Termination",
  };
  return labels[component] || component;
}

export function componentIcon(component: string): string {
  const icons: Record<string, string> = {
    calculator: "Calculator",
    "mock-model": "Cpu",
    "mock-model-stronger": "Brain",
    "mock-retrieval": "Search",
    verifier: "ShieldCheck",
    "multimodal-processor": "Image",
    "hf-model": "Sparkles",
  };
  return icons[component] || "Hexagon";
}

export function taskTypeLabel(taskType: string): string {
  const labels: Record<string, string> = {
    arithmetic: "Arithmetic",
    technical_diagnosis: "Technical Diagnosis",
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

export function modeColor(mode: RunMode): string {
  const colors: Record<RunMode, string> = {
    fast: "bg-emerald-500/20 text-emerald-400 border-emerald-500/30",
    balanced: "bg-blue-500/20 text-blue-400 border-blue-500/30",
    high_assurance: "bg-purple-500/20 text-purple-400 border-purple-500/30",
  };
  return colors[mode];
}

export function riskColor(risk: string): string {
  const colors: Record<string, string> = {
    low: "text-emerald-400 border-emerald-500/30 bg-emerald-500/10",
    moderate: "text-amber-400 border-amber-500/30 bg-amber-500/10",
    high: "text-rose-400 border-rose-500/30 bg-rose-500/10",
  };
  return colors[risk] || colors.low;
}

export function confidenceColor(level: string): string {
  const colors: Record<string, string> = {
    high: "text-emerald-400",
    medium: "text-amber-400",
    low: "text-rose-400",
    insufficient: "text-slate-400",
  };
  return colors[level] || colors.insufficient;
}
