import { type ClassValue, clsx as clsxFn } from "clsx";
import { twMerge } from "tailwind-merge";
import type { NodeStatus, RunMode } from "@/types";

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsxFn(inputs));
}

export const API_BASE = (
  typeof window === "undefined"
    ? process.env.INTERNAL_API_BASE || process.env.NEXT_PUBLIC_API_BASE || "http://localhost:8000"
    : process.env.NEXT_PUBLIC_API_BASE || "http://localhost:8000"
).replace(/\/+$/, "");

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
    case "completed": return "bg-emerald-50 text-emerald-700 border-emerald-200";
    case "failed": return "bg-rose-50 text-rose-700 border-rose-200";
    case "running": return "bg-zinc-900 text-white border-zinc-900 animate-pulse motion-reduce:animate-none";
    case "pending": return "bg-zinc-100 text-zinc-600 border-zinc-200";
    case "skipped": return "bg-amber-50 text-amber-700 border-amber-200";
    case "retrying": return "bg-amber-50 text-amber-800 border-amber-300 animate-pulse motion-reduce:animate-none";
    case "cancelled": return "bg-zinc-100 text-zinc-500 border-zinc-300";
    default: return "bg-zinc-100 text-zinc-600 border-zinc-200";
  }
}

export function componentLabel(component: string): string {
  const labels: Record<string, string> = {
    calculator: "Calculator",
    "mock-model": "Model (Light)",
    "mock-model-stronger": "Model (Strong)",
    "vector-retrieval": "Vector Retrieval",
    "mock-retrieval": "Retrieval",
    verifier: "Verifier",
    "multimodal-processor": "Multimodal",
    "hf-model": "HF Strong (Qwen-27B)",
    "hf-model-light": "HF Light (Llama-3B)",
    "gemini-model": "Gemini Strong",
    "gemini-model-light": "Gemini Light",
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
    "vector-retrieval": "Search",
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
    fast: "bg-emerald-50 text-emerald-700 border-emerald-200",
    balanced: "bg-zinc-100 text-zinc-800 border-zinc-200",
    high_assurance: "bg-zinc-900 text-white border-zinc-900",
  };
  return colors[mode];
}

export function riskColor(risk: string): string {
  const colors: Record<string, string> = {
    low: "text-emerald-700 border-emerald-200 bg-emerald-50",
    moderate: "text-amber-700 border-amber-200 bg-amber-50",
    high: "text-rose-700 border-rose-200 bg-rose-50",
  };
  return colors[risk] || colors.low;
}

export function confidenceColor(level: string): string {
  const colors: Record<string, string> = {
    high: "text-emerald-700",
    medium: "text-amber-700",
    low: "text-rose-700",
    insufficient: "text-zinc-500",
  };
  return colors[level] || colors.insufficient;
}
