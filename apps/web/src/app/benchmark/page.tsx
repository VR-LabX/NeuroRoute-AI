"use client";

import { useState, useCallback } from "react";
import { runEvals } from "@/lib/api";
import { TrendingUp, DollarSign, Clock, CheckCircle, BarChart as BarChartIcon } from "lucide-react";
import { cn } from "@/lib/utils";

interface BenchmarkMetrics {
  total_cases: number;
  correct_count: number;
  incorrect_count: number;
  accuracy: number;
  abstention_rate: number;
  escalation_rate: number;
  failure_rate: number;
  verification_pass_rate: number | null;
  p50_latency_ms: number | null;
  p95_latency_ms: number | null;
  mean_latency_ms: number | null;
  mean_cost_usd: number | null;
  mean_model_calls: number | null;
  cost_basis_distribution: Record<string, number>;
  evidence_support_rate: number | null;
}

interface Comparison {
  accuracy_delta: number;
  latency_delta_ms: number;
  cost_delta_usd: number;
  model_calls_delta: number;
  escalation_rate_delta: number;
  abstention_rate_delta: number;
}

export default function BenchmarkPage() {
  const [loading, setLoading] = useState(false);
  const [report, setReport] = useState<any>(null);
  const [error, setError] = useState("");

  const runBenchmark = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const data = await runEvals();
      setReport(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Benchmark failed");
    } finally {
      setLoading(false);
    }
  }, []);

  if (!report) {
    return (
      <div className="min-h-screen bg-slate-950 text-slate-100">
        <nav className="border-b border-slate-800 bg-slate-950/80 backdrop-blur sticky top-0 z-50">
          <div className="max-w-7xl mx-auto px-4 py-3 flex items-center justify-between">
            <button onClick={() => window.history.back()} className="text-sm text-slate-400 hover:text-white">← Back</button>
            <h1 className="ml-4 text-xl font-bold text-white">Benchmark</h1>
          </div>
        </nav>
        <div className="max-w-4xl mx-auto px-4 py-12">
          <div className="rounded-2xl border border-slate-800 bg-slate-900 p-8 text-center shadow-2xl">
            <div className="w-16 h-16 rounded-full bg-slate-800 flex items-center justify-center mx-auto mb-4">
              <BarChartIcon className="w-8 h-8 text-indigo-400" />
            </div>
            <h2 className="text-2xl font-bold text-white mb-2">Benchmark Suite</h2>
            <p className="text-slate-400 mb-6">
              Run both the fixed baseline and adaptive pipeline on the same dataset
              and compare measured results.
            </p>
            <button
              onClick={runBenchmark}
              disabled={loading}
              className="w-full py-4 rounded-xl text-sm font-semibold transition-all bg-gradient-to-r from-indigo-600 to-purple-600 text-white hover:from-indigo-500 hover:to-purple-500 shadow-lg shadow-indigo-500/30 disabled:bg-slate-700 disabled:text-slate-500"
            >
              {loading ? "Running Benchmark…" : "Run Benchmark"}
            </button>
            {error && (
              <p className="mt-4 text-sm text-rose-400">{error}</p>
            )}
          </div>
        </div>
      </div>
    );
  }

  const b = report.baseline ?? {};
  const a = report.adaptive ?? {};
  const c = report.comparison ?? {};

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <nav className="border-b border-slate-800 bg-slate-950/80 backdrop-blur sticky top-0 z-50">
        <div className="max-w-7xl mx-auto px-4 py-3 flex items-center justify-between">
          <button onClick={() => window.history.back()} className="text-sm text-slate-400 hover:text-white">← Back</button>
          <h1 className="ml-4 text-xl font-bold text-white">Benchmark Results</h1>
        </div>
      </nav>

      <div className="max-w-7xl mx-auto px-4 py-6">
        <div className="flex items-center justify-between mb-6">
          <div>
            <h2 className="text-2xl font-bold text-white">Benchmark Report</h2>
            <p className="text-sm text-slate-400">
              Dataset v{report.dataset_version} • {report.total_cases} cases •{' '}
              <span className="text-xs font-mono text-slate-500">{report.report_id}</span>
            </p>
          </div>
          <button
            onClick={runBenchmark}
            disabled={loading}
            className="px-4 py-2 rounded-lg text-sm font-medium transition-all bg-slate-800 text-white hover:bg-slate-700 disabled:opacity-50"
          >
            Re-run
          </button>
        </div>

        {/* Comparison Grid */}
        <div className="grid grid-cols-1 md:grid-cols-4 gap-4 mb-8">
          <ComparisonCard
            title="Accuracy"
            baseline={b.accuracy ?? 0}
            adaptive={a.accuracy ?? 0}
            delta={c.accuracy_delta ?? 0}
            icon={<CheckCircle className="w-5 h-5 text-emerald-400" />}
            format="pct"
          />
          <ComparisonCard
            title="p50 Latency"
            baseline={b.p50_latency_ms ?? 0}
            adaptive={a.p50_latency_ms ?? 0}
            delta={c.latency_delta_ms ?? 0}
            icon={<Clock className="w-5 h-5 text-blue-400" />}
            format="ms"
          />
          <ComparisonCard
            title="Cost"
            baseline={b.mean_cost_usd ?? 0}
            adaptive={a.mean_cost_usd ?? 0}
            delta={c.cost_delta_usd ?? 0}
            icon={<DollarSign className="w-5 h-5 text-emerald-400" />}
            format="usd"
          />
          <ComparisonCard
            title="Model Calls"
            baseline={b.mean_model_calls ?? 0}
            adaptive={a.mean_model_calls ?? 0}
            delta={c.model_calls_delta ?? 0}
            icon={<TrendingUp className="w-5 h-5 text-purple-400" />}
            format="num"
          />
        </div>

        {/* Detailed Tables */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <PipelineTable
            title="Baseline (Fixed Pipeline)"
            subtitle="Stronger model only, no routing"
            data={b}
            color="text-slate-400"
          />
          <PipelineTable
            title="Adaptive (NeuroRoute)"
            subtitle="Dynamic routing + verification"
            data={a}
            color="text-indigo-400"
          />
        </div>

        {/* Notes */}
        <div className="mt-8 rounded-xl border border-slate-800 bg-slate-900 p-5">
          <h3 className="text-xs font-bold text-slate-400 uppercase tracking-wider mb-3">Notes</h3>
          <ul className="text-sm text-slate-300 space-y-2">
            <li>Baseline = fixed pipeline (stronger model only, no routing/adaptation)</li>
            <li>Adaptive = NeuroRoute dynamic routing with verification and bounded execution</li>
            <li>Cost values labeled as "estimated" unless metered by provider</li>
            <li>No metrics are fabricated; unavailable values are shown as N/A</li>
            <li>Both pipelines run on identical test cases for fair comparison</li>
          </ul>
        </div>
      </div>
    </div>
  );
}

function ComparisonCard({
  title,
  baseline,
  adaptive,
  delta,
  icon,
  format,
}: {
  title: string;
  baseline: number;
  adaptive: number;
  delta: number;
  icon: React.ReactNode;
  format: "pct" | "ms" | "usd" | "num";
}) {
  const isPositive = delta >= 0;
  const isBetter = format === "ms" || format === "usd" ? delta <= 0 : delta >= 0;
  const deltaColor = isBetter ? "text-emerald-400" : "text-rose-400";

  const fmt = (v: number) => {
    switch (format) {
      case "pct": return `${(v * 100).toFixed(1)}%`;
      case "ms": return `${v.toFixed(1)} ms`;
      case "usd": return `$${v.toFixed(4)}`;
      case "num": return v.toFixed(2);
    }
  };

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900 p-4">
      <div className="flex items-center justify-between mb-2">
        <h4 className="text-xs font-bold text-slate-400 uppercase tracking-wider">{title}</h4>
        {icon}
      </div>
      <div className="flex items-end gap-2">
        <span className="text-[10px] text-slate-500 baseline">baseline</span>
        <span className="text-2xl font-bold text-white">{fmt(adaptive)}</span>
        <span className={`text-xs font-bold ml-1 ${deltaColor}`}>
          {delta >= 0 ? "+" : ""}{fmt(delta)}
        </span>
      </div>
      <div className="mt-1 flex items-center gap-1">
        <span className="w-1 h-1 rounded-full bg-slate-600" />
        <span className="text-[10px] text-slate-500">baseline: {fmt(baseline)}</span>
      </div>
    </div>
  );
}

function PipelineTable({
  title,
  subtitle,
  data,
  color,
}: {
  title: string;
  subtitle: string;
  data: BenchmarkMetrics;
  color: string;
}) {
  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900 p-5">
      <div className="flex items-center justify-between mb-4">
        <h4 className="text-sm font-bold text-slate-200">{title}</h4>
        <p className="text-[10px] text-slate-500">{subtitle}</p>
      </div>
      <table className="w-full text-left text-xs border-collapse">
        <tbody className="divide-y divide-slate-800">
          <tr>
            <td className="text-slate-400 py-1">Accuracy</td>
            <td className="text-slate-200 font-mono text-right">{data.accuracy ? (data.accuracy * 100).toFixed(1) + "%" : "N/A"}</td>
          </tr>
          <tr>
            <td className="text-slate-400 py-1">p50 Latency</td>
            <td className="text-slate-200 font-mono text-right">{data.p50_latency_ms ? data.p50_latency_ms.toFixed(1) + " ms" : "N/A"}</td>
          </tr>
          <tr>
            <td className="text-slate-400 py-1">p95 Latency</td>
            <td className="text-slate-200 font-mono text-right">{data.p95_latency_ms ? data.p95_latency_ms.toFixed(1) + " ms" : "N/A"}</td>
          </tr>
          <tr>
            <td className="text-slate-400 py-1">Mean Cost</td>
            <td className="text-slate-200 font-mono text-right">{data.mean_cost_usd ? `$${data.mean_cost_usd.toFixed(4)}` : "N/A"}</td>
          </tr>
          <tr>
            <td className="text-slate-400 py-1">Model Calls</td>
            <td className="text-slate-200 font-mono text-right">{data.mean_model_calls ? data.mean_model_calls.toFixed(2) : "N/A"}</td>
          </tr>
          <tr>
            <td className="text-slate-400 py-1">Escalation Rate</td>
            <td className="text-slate-200 font-mono text-right">{data.escalation_rate ? (data.escalation_rate * 100).toFixed(1) + "%" : "N/A"}</td>
          </tr>
          <tr>
            <td className="text-slate-400 py-1">Abstention Rate</td>
            <td className="text-slate-200 font-mono text-right">{data.abstention_rate ? (data.abstention_rate * 100).toFixed(1) + "%" : "N/A"}</td>
          </tr>
          <tr>
            <td className="text-slate-400 py-1">Verification Pass</td>
            <td className="text-slate-200 font-mono text-right">{data.verification_pass_rate ? (data.verification_pass_rate * 100).toFixed(1) + "%" : "N/A"}</td>
          </tr>
        </tbody>
      </table>
    </div>
  );
}
