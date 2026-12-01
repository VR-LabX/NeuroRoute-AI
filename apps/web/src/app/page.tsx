"use client";

import { useState } from "react";
import { useRouter } from "next/navigation";
import { Plus, FileText, Zap, Shield, Brain } from "lucide-react";
import ModeSelector from "@/components/ModeSelector";
import ExamplePrompts from "@/components/ExamplePrompts";
import { cn } from "@/lib/utils";
import { createRun } from "@/lib/api";
import type { RunRequest } from "@/types";

export default function Home() {
  const router = useRouter();
  const [query, setQuery] = useState("");
  const [mode, setMode] = useState<"fast" | "balanced" | "high_assurance">("balanced");
  const [maxCost, setMaxCost] = useState("");
  const [latencyTarget, setLatencyTarget] = useState("");
  const [allowedTools, setAllowedTools] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError("");

    const request: RunRequest = {
      query,
      mode,
    };

    if (maxCost) request.max_cost_usd = parseFloat(maxCost);
    if (latencyTarget) request.latency_target_ms = parseInt(latencyTarget);
    if (allowedTools) {
      request.allowed_tools = allowedTools.split(",").map((t) => t.trim()).filter(Boolean);
    }

    setLoading(true);
    try {
      const res = await createRun(request);
      router.push(`/run/${res.run_id}`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to create run");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-slate-50">
      {/* Header */}
      <header className="border-b border-slate-200 bg-white">
        <div className="max-w-5xl mx-auto px-4 py-4 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-8 h-8 rounded-lg bg-indigo-600 flex items-center justify-center">
              <Zap className="w-5 h-5 text-white" />
            </div>
            <div>
              <h1 className="text-lg font-bold text-slate-900 tracking-tight">NeuroRoute</h1>
              <p className="text-sm text-slate-500">Adaptive AI Inference Engine</p>
            </div>
          </div>
          <div className="flex items-center gap-3">
            <a href="/" className="text-sm text-slate-600 hover:text-indigo-600">Home</a>
            <a href="/docs" className="text-sm text-slate-600 hover:text-indigo-600">Docs</a>
          </div>
        </div>
      </header>

      <main className="max-w-5xl mx-auto px-4 py-8">
        {/* Intro */}
        <div className="max-w-2xl mb-8">
          <h2 className="text-2xl font-bold text-slate-900 mb-2">What would you like to solve?</h2>
          <p className="text-slate-600">
            NeuroRoute designs a task-specific computational path for every input — selecting
            the right model, tools, retrieval, and verification only when needed.
          </p>
        </div>

        {/* Form */}
        <form onSubmit={handleSubmit} className="rounded-xl border border-slate-200 bg-white shadow-sm p-6">
          <div className="mb-6">
            <label className="block text-sm font-medium text-slate-700 mb-2">Query</label>
            <textarea
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="e.g. What is 2 + 2 * 3? or Ask about an uploaded document"
              className="w-full h-32 rounded-lg border border-slate-200 px-4 py-3 text-sm text-slate-900 focus:ring-2 focus:ring-indigo-500 focus:border-transparent outline-none resize-none"
              rows={4}
            ></textarea>
            {error && (
              <p className="mt-2 text-sm text-red-600">{error}</p>
            )}
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4 mb-6">
            <ModeSelector value={mode} onChange={setMode} />

            <div className="flex flex-col">
              <label className="text-xs font-medium text-slate-600 mb-1">Max cost (USD)</label>
              <input
                type="number"
                step="0.01"
                value={maxCost}
                onChange={(e) => setMaxCost(e.target.value)}
                placeholder="1.00"
                className="rounded-lg border border-slate-200 px-3 py-2 text-sm focus:ring-2 focus:ring-indigo-500 focus:border-transparent outline-none"
              />
            </div>

            <div className="flex flex-col">
              <label className="text-xs font-medium text-slate-600 mb-1">Latency target (ms)</label>
              <input
                type="number"
                value={latencyTarget}
                onChange={(e) => setLatencyTarget(e.target.value)}
                placeholder="5000"
                className="rounded-lg border border-slate-200 px-3 py-2 text-sm focus:ring-2 focus:ring-indigo-500 focus:border-transparent outline-none"
              />
            </div>

            <div className="flex flex-col">
              <label className="text-xs font-medium text-slate-600 mb-1">Allowed tools</label>
              <input
                type="text"
                value={allowedTools}
                onChange={(e) => setAllowedTools(e.target.value)}
                placeholder="calculator, mock-model"
                className="rounded-lg border border-slate-200 px-3 py-2 text-sm focus:ring-2 focus:ring-indigo-500 focus:border-transparent outline-none"
              />
              <p className="text-[10px] text-slate-400 mt-1">Comma-separated</p>
            </div>
          </div>

          <button
            type="submit"
            disabled={loading || !query.trim()}
            className={cn(
              "w-full py-3 rounded-lg text-sm font-medium transition-all flex items-center justify-center gap-2",
              loading || !query.trim()
                ? "bg-slate-200 text-slate-500 cursor-not-allowed"
                : "bg-indigo-600 text-white hover:bg-indigo-700 shadow-sm hover:shadow-md"
            )}
          >
            {loading ? (
              <>
                <svg className="w-4 h-4 animate-spin" fill="none" viewBox="0 0 24 24">
                  <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"></circle>
                  <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path>
                </svg>
                Running…
              </>
            ) : (
              <>
                <Plus className="w-4 h-4" /> Run
              </>
            )}
          </button>
        </form>

        {/* Example prompts */}
        <ExamplePrompts onSelect={(text) => setQuery(text)} />
      </main>
    </div>
  );
}
