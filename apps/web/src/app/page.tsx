"use client";

import { useState, useCallback } from "react";
import { useRouter } from "next/navigation";
import { Zap, Layout, Calculator, Search, TrendingUp, Brain, Shield } from "lucide-react";
import { cn } from "@/lib/utils";
import { createRun } from "@/lib/api";
import type { RunRequest, DemoScenario, RunMode } from "@/types";

const DEMO_SCENARIOS: DemoScenario[] = [
  {
    id: "arithmetic",
    title: "Instant Math",
    description: "Simple arithmetic routes to the deterministic calculator — no LLM needed.",
    query: "What is (144 / 12) * 7 + 25?",
    mode: "fast",
    expectedRoute: ["calculator"],
    category: "Arithmetic",
    icon: "Calculator",
  },
  {
    id: "document",
    title: "Document Q&A",
    description: "PDF question routes to retrieval + model for cited answers.",
    query: "What does the document say about neurons and synapses?",
    mode: "balanced",
    expectedRoute: ["mock-retrieval", "mock-model"],
    category: "Document QA",
    icon: "Search",
  },
  {
    id: "current-facts",
    title: "Current Facts",
    description: "Time-sensitive queries trigger retrieval for fresh information.",
    query: "What is the latest news about AI inference architecture?",
    mode: "balanced",
    expectedRoute: ["mock-retrieval", "mock-model"],
    category: "Current Facts",
    icon: "TrendingUp",
  },
  {
    id: "general",
    title: "General Reasoning",
    description: "Open-ended questions use the appropriate model tier.",
    query: "Explain quantum computing in simple terms.",
    mode: "balanced",
    expectedRoute: ["mock-model"],
    category: "General",
    icon: "Brain",
  },
  {
    id: "high-assurance",
    title: "High Assurance",
    description: "Complex/high-risk tasks get stronger models + verification.",
    query: "Analyze the security implications of this system design.",
    mode: "high_assurance",
    expectedRoute: ["mock-model-stronger"],
    category: "High Risk",
    icon: "Shield",
  },
];

const ICON_MAP: Record<string, string> = {
  Calculator: "🧮",
  Search: "🔍",
  TrendingUp: "📈",
  Brain: "🧠",
  Shield: "🛡️",
};

export default function Home() {
  const router = useRouter();
  const [query, setQuery] = useState("");
  const [mode, setMode] = useState<RunMode>("balanced");
  const [maxCost, setMaxCost] = useState("");
  const [latencyTarget, setLatencyTarget] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [selectedDemo, setSelectedDemo] = useState<string | null>(null);

  const modes: Array<{ value: RunMode; label: string; desc: string }> = [
    { value: "fast", label: "Fast", desc: "Quick answers for simple tasks" },
    { value: "balanced", label: "Balanced", desc: "Best for most queries" },
    { value: "high_assurance", label: "High Assurance", desc: "Stricter verification for important tasks" },
  ];

  const handleSelectDemo = useCallback((scenario: DemoScenario) => {
    setQuery(scenario.query);
    setMode(scenario.mode);
    setSelectedDemo(scenario.id);
  }, []);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError("");

    const request: RunRequest = {
      query,
      mode,
    };
    if (maxCost) request.max_cost_usd = parseFloat(maxCost);
    if (latencyTarget) request.latency_target_ms = parseInt(latencyTarget);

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
    <div className="min-h-screen bg-slate-950 text-slate-100">
      {/* Navbar */}
      <nav className="border-b border-slate-800 bg-slate-950/80 backdrop-blur sticky top-0 z-50">
        <div className="max-w-7xl mx-auto px-4 py-3 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-xl bg-gradient-to-br from-indigo-500 to-purple-600 flex items-center justify-center shadow-lg shadow-purple-500/30">
              <Zap className="w-5 h-5 text-white" />
            </div>
            <div>
              <h1 className="text-xl font-bold text-white tracking-tight">NeuroRoute</h1>
              <p className="text-xs text-slate-400">Adaptive AI Inference Engine</p>
            </div>
          </div>
          <div className="flex items-center gap-4">
            <a href="/" className="text-sm text-slate-300 hover:text-white">Home</a>
            <a href="/benchmark" className="text-sm text-slate-300 hover:text-white">Benchmark</a>
          </div>
        </div>
      </nav>

      {/* Hero */}
      <section className="max-w-7xl mx-auto px-4 py-12">
        <div className="max-w-3xl">
          <h2 className="text-4xl md:text-5xl font-bold text-white mb-4 leading-tight">
            Adaptive{" "}
            <span className="text-transparent bg-clip-text bg-gradient-to-r from-indigo-400 to-purple-400">
              Inference
            </span>
          </h2>
          <p className="text-lg text-slate-400 mb-8">
            NeuroRoute designs a task-specific computational path for every input — selecting
            the right model, tools, retrieval, and verification <strong>only when needed</strong>.
          </p>

          {/* Input Card */}
          <form onSubmit={handleSubmit} className="rounded-2xl border border-slate-700 bg-slate-900 p-6 shadow-2xl mb-8">
            <div className="flex flex-col lg:flex-row gap-4">
              <div className="flex-1">
                <label className="block text-xs font-medium text-slate-400 mb-2 uppercase tracking-wider">
                  What would you like to solve?
                </label>
                <textarea
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  placeholder="e.g. What is 2 + 2 * 3? or Ask about an uploaded document"
                  className="w-full h-32 rounded-xl border border-slate-700 bg-slate-950 px-4 py-3 text-sm text-slate-100 focus:ring-2 focus:ring-indigo-500 focus:border-transparent outline-none resize-none"
                  rows={4}
                ></textarea>
                {error && (
                  <p className="mt-2 text-sm text-rose-400">{error}</p>
                )}
              </div>
              <div className="flex flex-col gap-3 w-full lg:w-auto">
                <div className="flex gap-2">
                  {modes.map((m) => {
                    const isSelected = mode === m.value;
                    return (
                      <button
                        key={m.value}
                        type="button"
                        onClick={() => setMode(m.value)}
                        className={cn(
                          "flex-1 px-3 py-2 text-sm rounded-lg border transition-all",
                          isSelected
                            ? "bg-indigo-500/20 text-indigo-400 border-indigo-500/50 shadow-lg shadow-indigo-500/20"
                            : "bg-slate-800 text-slate-300 border-slate-600 hover:bg-slate-700 hover:border-slate-500"
                        )}
                      >
                        <div className="font-medium">{m.label}</div>
                        <div className="text-[10px] opacity-60">{m.desc}</div>
                      </button>
                    );
                  })}
                </div>
                <button
                  type="submit"
                  disabled={loading || !query.trim()}
                  className={cn(
                    "w-full py-3.5 rounded-xl text-sm font-semibold transition-all flex items-center justify-center gap-2",
                    loading || !query.trim()
                      ? "bg-slate-700 text-slate-500 cursor-not-allowed"
                      : "bg-gradient-to-r from-indigo-600 to-purple-600 text-white hover:from-indigo-500 hover:to-purple-500 shadow-lg shadow-indigo-500/30"
                  )}
                >
                  {loading ? (
                    <>
                      <svg className="w-4 h-4 animate-spin" fill="none" viewBox="0 0 24 24">
                        <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"></circle>
                        <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path>
                      </svg>
                      Routing…
                    </>
                  ) : (
                    <>
                      <Zap className="w-4 h-4" /> Route
                    </>
                  )}
                </button>
              </div>
            </div>
          </form>

          {/* Demo Scenarios */}
          <div className="mt-8">
            <h3 className="text-sm font-semibold text-slate-400 uppercase tracking-wider mb-4">
              Demo Scenarios
            </h3>
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
              {DEMO_SCENARIOS.map((scenario) => {
                const isSelected = selectedDemo === scenario.id;
                return (
                  <button
                    key={scenario.id}
                    onClick={() => handleSelectDemo(scenario)}
                    className={cn(
                      "group relative p-4 rounded-xl border transition-all hover:border-indigo-500/50 hover:bg-indigo-500/5",
                      isSelected
                        ? "border-indigo-500 bg-indigo-500/10 shadow-lg shadow-indigo-500/10"
                        : "border-slate-700 bg-slate-900 hover:border-slate-500"
                    )}
                  >
                    <div className="w-8 h-8 rounded-lg flex items-center justify-center mb-2 group-hover:scale-110 transition-transform">
                      <span className="text-sm">{ICON_MAP[scenario.icon]}</span>
                    </div>
                    <div className="flex-1">
                      <div className="font-medium text-slate-200">{scenario.title}</div>
                      <div className="text-xs text-slate-500 mt-1">{scenario.description}</div>
                      <div className="mt-2 flex items-center gap-1">
                        <span className="text-[10px] font-semibold text-emerald-400 bg-emerald-500/10 px-1.5 py-0.5 rounded">
                          {scenario.category}
                        </span>
                        <span className="text-[10px] text-slate-500">•</span>
                        <span className="text-[10px] text-slate-500">{modeLabel(scenario.mode)}</span>
                      </div>
                    </div>
                    <div className="absolute top-2 right-2">
                      {isSelected ? (
                        <div className="w-2 h-2 rounded-full bg-emerald-400" />
                      ) : null}
                    </div>
                  </button>
                );
              })}
            </div>
          </div>
        </div>
      </section>

      {/* Features */}
      <section className="max-w-7xl mx-auto px-4 py-16 border-t border-slate-800">
        <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
          {[{
            title: "Smart Routing",
            desc: "Every input gets its own computational path — calculator, retrieval, or model tiers.",
            icon: <Layout className="w-5 h-5 text-indigo-400" />
          }, {
            title: "Bounded Execution",
            desc: "Hard limits on nodes, depth, timeouts, and retries — enforced outside the model.",
            icon: <Shield className="w-5 h-5 text-emerald-400" />
          }, {
            title: "Evidence Verification",
            desc: "Task-specific checks with confidence scoring — never trust self-reported scores.",
            icon: <Brain className="w-5 h-5 text-purple-400" />
          }].map((feature, i) => (
            <div key={i} className="rounded-xl border border-slate-800 bg-slate-900 p-5">
              <div className="w-10 h-10 rounded-lg bg-slate-800 flex items-center justify-center mb-3">
                {feature.icon}
              </div>
              <h4 className="font-medium text-slate-100 mb-2">{feature.title}</h4>
              <p className="text-sm text-slate-400">{feature.desc}</p>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}

function modeLabel(mode: RunMode): string {
  const labels: Record<RunMode, string> = {
    fast: "Fast",
    balanced: "Balanced",
    high_assurance: "High Assurance",
  };
  return labels[mode];
}
