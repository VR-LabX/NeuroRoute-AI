"use client";

import { useState, useCallback, useEffect } from "react";
import { useRouter } from "next/navigation";
import {
  runEvals,
  getLatestEvals,
  getComponents,
  getLatestPolicyEval,
  evaluatePolicy,
} from "@/lib/api";
import { componentLabel } from "@/lib/utils";
import {
  TrendingUp,
  DollarSign,
  Clock,
  CheckCircle,
  BarChart as BarChartIcon,
  ArrowLeft,
} from "lucide-react";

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
  budget_violation_count?: number;
  mock_case_count?: number;
  live_case_count?: number;
  mean_confidence_correct?: number | null;
  mean_confidence_incorrect?: number | null;
}

export default function BenchmarkPage() {
  const router = useRouter();
  const [loading, setLoading] = useState(false);
  const [report, setReport] = useState<any>(null);
  const [error, setError] = useState("");
  const [components, setComponents] = useState<any[]>([]);
  const [policyReport, setPolicyReport] = useState<any>(null);
  const [policyLoading, setPolicyLoading] = useState(false);
  const [policyError, setPolicyError] = useState("");

  useEffect(() => {
    getLatestEvals()
      .then((data) => {
        if (data?.available) setReport(data);
      })
      .catch(() => {});
    getComponents()
      .then((list) => setComponents(list))
      .catch(() => {});
    getLatestPolicyEval()
      .then((data) => {
        if (data?.available || data?.active_policy_id) setPolicyReport(data);
      })
      .catch(() => {});
  }, []);

  const runPolicyEvaluation = useCallback(async (promote = false) => {
    setPolicyLoading(true);
    setPolicyError("");
    try {
      const data = await evaluatePolicy(promote);
      setPolicyReport({ ...data, available: true });
    } catch (err) {
      setPolicyError(err instanceof Error ? err.message : "Policy evaluation failed");
    } finally {
      setPolicyLoading(false);
    }
  }, []);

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
      <div className="min-h-screen bg-grid-pattern text-slate-100">
        <nav className="border-b border-white/10 bg-[#060913]/80 backdrop-blur-xl sticky top-0 z-50">
          <div className="max-w-6xl mx-auto px-5 py-3.5 flex items-center justify-between">
            <button
              onClick={() => router.push("/")}
              className="text-sm text-slate-400 hover:text-white flex items-center gap-1.5"
            >
              <ArrowLeft className="w-4 h-4" /> Workspace
            </button>
            <div className="flex items-center gap-1.5 bg-slate-900/90 border border-white/10 rounded-xl p-1">
              <a
                href="/"
                className="px-3.5 py-1.5 rounded-lg text-xs font-medium text-slate-300 hover:text-white hover:bg-white/5"
              >
                Workspace
              </a>
              <a
                href="/benchmark"
                className="px-3.5 py-1.5 rounded-lg text-xs font-semibold bg-indigo-600 text-white"
              >
                Benchmark Proof
              </a>
            </div>
          </div>
        </nav>
        <div className="max-w-3xl mx-auto px-5 py-16">
          <div className="rounded-3xl border border-white/10 bg-slate-900/80 backdrop-blur-xl p-8 text-center shadow-[0_24px_70px_-15px_rgba(0,0,0,0.75)]">
            <div className="w-16 h-16 rounded-full bg-slate-800 flex items-center justify-center mx-auto mb-4">
              <BarChartIcon className="w-8 h-8 text-indigo-400" />
            </div>
            <h2 className="text-2xl font-bold text-white mb-2">
              Fixed Baseline vs. NeuroRoute Adaptive
            </h2>
            <p className="text-slate-400 mb-6 text-sm">
              Execute both pipelines on the exact same benchmark dataset (arithmetic, document Q&A,
              current facts, general reasoning, high-risk, controlled recovery, and multimodal) and
              compare measured accuracy, evidence support, latency, and cost.
            </p>
            <button
              onClick={runBenchmark}
              disabled={loading}
              className="w-full py-4 rounded-xl text-sm font-semibold transition-all bg-gradient-to-r from-indigo-600 to-purple-600 text-white hover:from-indigo-500 hover:to-purple-500 shadow-lg shadow-indigo-500/30 disabled:bg-slate-700 disabled:text-slate-500"
            >
              {loading ? "Running Benchmark…" : "Run Benchmark"}
            </button>
            {error && <p className="mt-4 text-sm text-rose-400">{error}</p>}
          </div>
        </div>
      </div>
    );
  }

  const b: BenchmarkMetrics = report.baseline_summary ?? report.baseline ?? {};
  const a: BenchmarkMetrics = report.adaptive_summary ?? report.adaptive ?? {};
  const c = report.comparison ?? {};
  const cases: any[] = report.cases ?? [];

  return (
    <div className="min-h-screen bg-grid-pattern text-slate-100">
      <nav className="border-b border-white/10 bg-[#060913]/80 backdrop-blur-xl sticky top-0 z-50">
        <div className="max-w-7xl mx-auto px-5 py-3.5 flex items-center justify-between">
          <button
            onClick={() => router.push("/")}
            className="text-sm text-slate-400 hover:text-white flex items-center gap-1.5"
          >
            <ArrowLeft className="w-4 h-4" /> Workspace
          </button>
          <div className="flex items-center gap-1.5 bg-slate-900/90 border border-white/10 rounded-xl p-1">
            <a
              href="/"
              className="px-3.5 py-1.5 rounded-lg text-xs font-medium text-slate-300 hover:text-white hover:bg-white/5"
            >
              Workspace
            </a>
            <a
              href="/benchmark"
              className="px-3.5 py-1.5 rounded-lg text-xs font-semibold bg-indigo-600 text-white"
            >
              Benchmark Proof
            </a>
          </div>
        </div>
      </nav>

      <div className="max-w-7xl mx-auto px-4 py-6 space-y-6">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div>
            <h2 className="text-2xl font-bold text-white">Benchmark Comparison Report</h2>
            <p className="text-sm text-slate-400">
              Dataset v{report.dataset_version} • {report.total_cases} cases
              {report.policy_version ? (
                <>
                  {" "}• <span className="text-indigo-300 font-mono text-xs">{report.policy_version}</span>
                </>
              ) : null}
              {" "}• <span className="text-xs font-mono text-slate-500">{report.report_id}</span>
            </p>
          </div>
          <button
            onClick={runBenchmark}
            disabled={loading}
            className="px-4 py-2 rounded-lg text-sm font-medium transition-all bg-indigo-600 text-white hover:bg-indigo-500 disabled:opacity-50"
          >
            {loading ? "Re-running…" : "Re-run Benchmark"}
          </button>
        </div>

        {/* Comparison Grid */}
        <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
          <ComparisonCard
            title="Accuracy"
            baseline={b.accuracy ?? 0}
            adaptive={a.accuracy ?? 0}
            delta={c.accuracy_delta ?? 0}
            icon={<CheckCircle className="w-5 h-5 text-emerald-400" />}
            format="pct"
            lowerIsBetter={false}
          />
          <ComparisonCard
            title="p50 Latency"
            baseline={b.p50_latency_ms ?? 0}
            adaptive={a.p50_latency_ms ?? 0}
            delta={(a.p50_latency_ms ?? 0) - (b.p50_latency_ms ?? 0)}
            icon={<Clock className="w-5 h-5 text-blue-400" />}
            format="ms"
            lowerIsBetter
          />
          <ComparisonCard
            title="Mean Cost"
            baseline={b.mean_cost_usd ?? 0}
            adaptive={a.mean_cost_usd ?? 0}
            delta={c.cost_delta_usd ?? 0}
            icon={<DollarSign className="w-5 h-5 text-emerald-400" />}
            format="usd"
            lowerIsBetter
          />
          <ComparisonCard
            title="Mean Model Calls"
            baseline={b.mean_model_calls ?? 0}
            adaptive={a.mean_model_calls ?? 0}
            delta={c.model_calls_delta ?? 0}
            icon={<TrendingUp className="w-5 h-5 text-purple-400" />}
            format="num"
            lowerIsBetter
          />
        </div>

        {/* Paired Statistical & Compliance Telemetry */}
        <div className="grid grid-cols-2 md:grid-cols-4 gap-3 rounded-xl border border-slate-800 bg-slate-900/90 px-4 py-3 text-xs">
          <div>
            <p className="text-[10px] uppercase tracking-wider text-slate-400">Paired Outcome (W / T / L)</p>
            <p className="font-mono text-slate-100 mt-0.5">
              <span className="text-emerald-400">{c.adaptive_wins ?? 0}</span>
              {" / "}
              <span className="text-slate-300">{c.ties ?? 0}</span>
              {" / "}
              <span className="text-rose-400">{c.losses ?? 0}</span>
            </p>
          </div>
          <div>
            <p className="text-[10px] uppercase tracking-wider text-slate-400">Accuracy Delta (95% CI)</p>
            <p className="font-mono text-slate-100 mt-0.5">
              {Array.isArray(c.accuracy_delta_ci95) && c.accuracy_delta_ci95.length === 2
                ? `[${(c.accuracy_delta_ci95[0] * 100).toFixed(1)}%, ${(c.accuracy_delta_ci95[1] * 100).toFixed(1)}%]`
                : "N/A"}
            </p>
          </div>
          <div>
            <p className="text-[10px] uppercase tracking-wider text-slate-400">Budget Violations</p>
            <p className="font-mono text-slate-100 mt-0.5">
              Adaptive: {a.budget_violation_count ?? 0} · Baseline: {b.budget_violation_count ?? 0}
            </p>
          </div>
          <div>
            <p className="text-[10px] uppercase tracking-wider text-slate-400">Provider Split (Live / Mock)</p>
            <p className="font-mono text-slate-100 mt-0.5">
              {a.live_case_count ?? 0} live / {a.mock_case_count ?? 0} mock
            </p>
          </div>
        </div>

        {/* Visual Trade-off Bars */}
        <div className="rounded-2xl border border-slate-800 bg-slate-900 p-5 space-y-4">
          <h3 className="text-xs font-bold text-slate-400 uppercase tracking-wider">
            Baseline vs. Adaptive Visual Comparison
          </h3>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
            <ComparisonBar
              label="Task Accuracy"
              baselineVal={(b.accuracy ?? 0) * 100}
              adaptiveVal={(a.accuracy ?? 0) * 100}
              maxVal={100}
              unit="%"
            />
            <ComparisonBar
              label="Evidence Support (Doc/Facts)"
              baselineVal={(b.evidence_support_rate ?? 0) * 100}
              adaptiveVal={(a.evidence_support_rate ?? 0) * 100}
              maxVal={100}
              unit="%"
            />
            <ComparisonBar
              label="Mean Cost (USD × 1000)"
              baselineVal={(b.mean_cost_usd ?? 0) * 1000}
              adaptiveVal={(a.mean_cost_usd ?? 0) * 1000}
              maxVal={Math.max((b.mean_cost_usd ?? 0) * 1000, (a.mean_cost_usd ?? 0) * 1000, 1)}
              unit="m$"
            />
          </div>
        </div>

        {/* Detailed Tables */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <PipelineTable
            title="Baseline (Fixed Pipeline)"
            subtitle="Stronger model only, no routing or verification"
            data={b}
          />
          <PipelineTable
            title="Adaptive (NeuroRoute)"
            subtitle="Dynamic routing, retrieval, multimodal, and verification"
            data={a}
          />
        </div>

        {/* Per-Case Breakdown Table */}
        {cases.length > 0 && (
          <div className="rounded-2xl border border-slate-800 bg-slate-900 overflow-hidden">
            <div className="px-5 py-3.5 border-b border-slate-800 flex items-center justify-between">
              <h3 className="text-xs font-bold text-slate-400 uppercase tracking-wider">
                Per-Case Execution Comparison ({cases.length} cases)
              </h3>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-950/60 text-slate-400 uppercase text-[10px]">
                  <tr>
                    <th className="px-4 py-2.5">Case</th>
                    <th className="px-4 py-2.5">Category</th>
                    <th className="px-4 py-2.5">Query</th>
                    <th className="px-4 py-2.5">Baseline</th>
                    <th className="px-4 py-2.5">NeuroRoute Adaptive</th>
                    <th className="px-4 py-2.5">Adaptive Route</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800">
                  {cases.map((row) => (
                    <tr key={row.case_id} className="hover:bg-slate-800/30">
                      <td className="px-4 py-2.5 font-mono text-slate-400">{row.case_id}</td>
                      <td className="px-4 py-2.5 capitalize text-slate-300">{row.category}</td>
                      <td className="px-4 py-2.5 text-slate-200 max-w-xs truncate" title={row.query}>
                        {row.query}
                      </td>
                      <td className="px-4 py-2.5">
                        <span
                          className={
                            row.baseline?.correctness === "correct"
                              ? "text-emerald-400 font-semibold"
                              : "text-rose-400 font-semibold"
                          }
                        >
                          {row.baseline?.correctness ?? "—"}
                        </span>{" "}
                        <span className="text-slate-500 font-mono">
                          (${Number(row.baseline?.cost_usd ?? 0).toFixed(4)})
                        </span>
                      </td>
                      <td className="px-4 py-2.5">
                        <span
                          className={
                            row.adaptive?.correctness === "correct"
                              ? "text-emerald-400 font-semibold"
                              : "text-rose-400 font-semibold"
                          }
                        >
                          {row.adaptive?.correctness ?? "—"}
                        </span>{" "}
                        <span className="text-slate-500 font-mono">
                          (${Number(row.adaptive?.cost_usd ?? 0).toFixed(4)})
                        </span>
                      </td>
                      <td className="px-4 py-2.5 font-mono text-[11px] text-indigo-300">
                        {(row.adaptive?.components_used ?? []).map(componentLabel).join(" → ")}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {/* Evaluation Methodology & Sample Size */}
        <div className="rounded-xl border border-slate-800 bg-slate-900 p-5 space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-xs font-bold text-slate-400 uppercase tracking-wider">
              Evaluation Methodology (n = {report.total_cases})
            </h3>
            <span className="text-[11px] font-mono text-slate-400">
              Cost basis: {JSON.stringify(a.cost_basis_distribution ?? {})}
            </span>
          </div>
          <p className="text-xs text-slate-300 leading-relaxed">
            {report.evaluation_methodology ||
              "Both fixed baseline and adaptive NeuroRoute pipelines executed on identical benchmark cases under identical adapter conditions. Cost values are labeled as estimated unless metered by a live provider."}
          </p>
        </div>

        {/* Self-Optimization & Held-Out Policy Promotion */}
        <div className="rounded-2xl border border-slate-800 bg-slate-900 p-5 space-y-4">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
            <div>
              <h3 className="text-xs font-bold text-slate-400 uppercase tracking-wider">
                Self-Optimization & Held-Out Policy Gates
              </h3>
              <p className="text-xs text-slate-400 mt-0.5">
                Active policy:{" "}
                <span className="font-mono text-indigo-300">
                  {policyReport?.active_policy_after ?? policyReport?.active_policy_id ?? "v1_incumbent"}
                </span>
                {policyReport?.heldout_case_count
                  ? ` • Held-out n=${policyReport.heldout_case_count}`
                  : ""}
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <button
                onClick={() => runPolicyEvaluation(false)}
                disabled={policyLoading}
                className="px-3 py-1.5 rounded-lg text-xs font-medium bg-slate-800 text-slate-200 border border-slate-700 hover:bg-slate-700 disabled:opacity-50"
              >
                {policyLoading ? "Evaluating…" : "Evaluate Held-Out Policy"}
              </button>
              <button
                onClick={() => runPolicyEvaluation(true)}
                disabled={policyLoading}
                className="px-3 py-1.5 rounded-lg text-xs font-medium bg-indigo-600/90 text-white hover:bg-indigo-500 disabled:opacity-50"
              >
                Evaluate & Promote (If Gates Pass)
              </button>
            </div>
          </div>

          {policyError && (
            <div className="text-xs text-rose-300 bg-rose-500/10 border border-rose-500/30 rounded-lg px-3 py-2">
              {policyError}
            </div>
          )}

          {policyReport?.promotion_gates && (
            <div className="grid grid-cols-1 md:grid-cols-4 gap-3 text-xs">
              <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-3">
                <p className="text-[10px] uppercase text-slate-400">Gate Status</p>
                <p
                  className={`font-mono font-bold mt-1 ${
                    policyReport.promotion_gates.passed ? "text-emerald-400" : "text-rose-400"
                  }`}
                >
                  {policyReport.promotion_gates.passed ? "PASSED" : "BLOCKED"}
                  {policyReport.promoted ? " (PROMOTED)" : " (READ-ONLY)"}
                </p>
              </div>
              <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-3">
                <p className="text-[10px] uppercase text-slate-400">Held-Out Accuracy Delta</p>
                <p className="font-mono text-slate-100 mt-1">
                  {policyReport.promotion_gates.deltas?.accuracy_delta != null
                    ? `${(policyReport.promotion_gates.deltas.accuracy_delta * 100).toFixed(1)}%`
                    : "N/A"}
                </p>
              </div>
              <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-3">
                <p className="text-[10px] uppercase text-slate-400">Held-Out Cost Delta</p>
                <p className="font-mono text-emerald-300 mt-1">
                  ${Number(policyReport.promotion_gates.deltas?.cost_delta_usd ?? 0).toFixed(4)}
                </p>
              </div>
              <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-3">
                <p className="text-[10px] uppercase text-slate-400">Utility Score Delta</p>
                <p className="font-mono text-indigo-300 mt-1">
                  {Number(policyReport.promotion_gates.deltas?.utility_delta ?? 0) >= 0 ? "+" : ""}
                  {Number(policyReport.promotion_gates.deltas?.utility_delta ?? 0).toFixed(4)}
                </p>
              </div>
            </div>
          )}
        </div>

        {/* Registered Computational Components */}
        {components.length > 0 && (
          <div className="rounded-2xl border border-slate-800 bg-slate-900 overflow-hidden">
            <div className="px-5 py-3.5 border-b border-slate-800 flex items-center justify-between">
              <h3 className="text-xs font-bold text-slate-400 uppercase tracking-wider">
                Registered Computational Components ({components.length})
              </h3>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-950/60 text-slate-400 uppercase text-[10px]">
                  <tr>
                    <th className="px-4 py-2.5">Component</th>
                    <th className="px-4 py-2.5">Type</th>
                    <th className="px-4 py-2.5">Provider / Model</th>
                    <th className="px-4 py-2.5">Capabilities</th>
                    <th className="px-4 py-2.5 text-right">Timeout</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800">
                  {components.map((comp) => (
                    <tr key={comp.component_id} className="hover:bg-slate-800/30">
                      <td className="px-4 py-2.5 font-mono text-indigo-300">
                        {comp.component_id}
                      </td>
                      <td className="px-4 py-2.5 text-slate-300">{comp.component_type}</td>
                      <td className="px-4 py-2.5 font-mono text-slate-300">
                        {comp.provider ?? "builtin"} / {comp.model ?? "deterministic"}
                        {comp.is_mock ? " (mock)" : ""}
                      </td>
                      <td className="px-4 py-2.5 text-slate-400">
                        {(comp.capabilities ?? []).join(", ")}
                      </td>
                      <td className="px-4 py-2.5 font-mono text-right text-slate-400">
                        {comp.timeout_ms} ms
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

function ComparisonBar({
  label,
  baselineVal,
  adaptiveVal,
  maxVal,
  unit,
}: {
  label: string;
  baselineVal: number;
  adaptiveVal: number;
  maxVal: number;
  unit: string;
}) {
  const bPct = Math.min(100, (baselineVal / Math.max(maxVal, 1e-6)) * 100);
  const aPct = Math.min(100, (adaptiveVal / Math.max(maxVal, 1e-6)) * 100);

  return (
    <div className="space-y-2">
      <div className="text-xs font-medium text-slate-300">{label}</div>
      <div className="space-y-1.5 text-[11px]">
        <div className="flex items-center justify-between text-slate-400">
          <span>Baseline</span>
          <span className="font-mono">{baselineVal.toFixed(1)}{unit}</span>
        </div>
        <div className="h-2 bg-slate-800 rounded-full overflow-hidden">
          <div className="h-full bg-slate-500" style={{ width: `${bPct}%` }} />
        </div>
        <div className="flex items-center justify-between text-indigo-300">
          <span>NeuroRoute</span>
          <span className="font-mono">{adaptiveVal.toFixed(1)}{unit}</span>
        </div>
        <div className="h-2 bg-slate-800 rounded-full overflow-hidden">
          <div className="h-full bg-gradient-to-r from-indigo-500 to-purple-500" style={{ width: `${aPct}%` }} />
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
  lowerIsBetter,
}: {
  title: string;
  baseline: number;
  adaptive: number;
  delta: number;
  icon: React.ReactNode;
  format: "pct" | "ms" | "usd" | "num";
  lowerIsBetter: boolean;
}) {
  const isBetter = lowerIsBetter ? delta <= 0 : delta >= 0;
  const deltaColor = isBetter ? "text-emerald-400" : "text-rose-400";

  const fmt = (v: number) => {
    switch (format) {
      case "pct":
        return `${(v * 100).toFixed(1)}%`;
      case "ms":
        return `${v.toFixed(1)} ms`;
      case "usd":
        return `$${v.toFixed(4)}`;
      case "num":
        return v.toFixed(2);
    }
  };

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900 p-4">
      <div className="flex items-center justify-between mb-2">
        <h4 className="text-xs font-bold text-slate-400 uppercase tracking-wider">{title}</h4>
        {icon}
      </div>
      <div className="flex items-baseline gap-2">
        <span className="text-2xl font-bold text-white">{fmt(adaptive)}</span>
        <span className={`text-xs font-bold ${deltaColor}`}>
          {delta >= 0 ? "+" : ""}
          {fmt(delta)}
        </span>
      </div>
      <div className="mt-1 text-[11px] text-slate-500">baseline: {fmt(baseline)}</div>
    </div>
  );
}

function PipelineTable({
  title,
  subtitle,
  data,
}: {
  title: string;
  subtitle: string;
  data: BenchmarkMetrics;
}) {
  const fmtPct = (v: number | null | undefined) =>
    v != null ? `${(v * 100).toFixed(1)}%` : "N/A";
  const fmtMs = (v: number | null | undefined) =>
    v != null ? `${v.toFixed(1)} ms` : "N/A";
  const fmtUsd = (v: number | null | undefined) =>
    v != null ? `$${v.toFixed(4)}` : "N/A";
  const fmtNum = (v: number | null | undefined) =>
    v != null ? v.toFixed(2) : "N/A";

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900 p-5">
      <div className="flex items-center justify-between mb-4">
        <h4 className="text-sm font-bold text-slate-200">{title}</h4>
        <p className="text-[10px] text-slate-500">{subtitle}</p>
      </div>
      <table className="w-full text-left text-xs border-collapse">
        <tbody className="divide-y divide-slate-800">
          <tr>
            <td className="text-slate-400 py-1.5">Accuracy</td>
            <td className="text-slate-200 font-mono text-right">{fmtPct(data.accuracy)}</td>
          </tr>
          <tr>
            <td className="text-slate-400 py-1.5">Evidence Support</td>
            <td className="text-slate-200 font-mono text-right">{fmtPct(data.evidence_support_rate)}</td>
          </tr>
          <tr>
            <td className="text-slate-400 py-1.5">p50 Latency</td>
            <td className="text-slate-200 font-mono text-right">{fmtMs(data.p50_latency_ms)}</td>
          </tr>
          <tr>
            <td className="text-slate-400 py-1.5">p95 Latency</td>
            <td className="text-slate-200 font-mono text-right">{fmtMs(data.p95_latency_ms)}</td>
          </tr>
          <tr>
            <td className="text-slate-400 py-1.5">Mean Cost</td>
            <td className="text-slate-200 font-mono text-right">{fmtUsd(data.mean_cost_usd)}</td>
          </tr>
          <tr>
            <td className="text-slate-400 py-1.5">Mean Model Calls</td>
            <td className="text-slate-200 font-mono text-right">{fmtNum(data.mean_model_calls)}</td>
          </tr>
          <tr>
            <td className="text-slate-400 py-1.5">Escalation Rate</td>
            <td className="text-slate-200 font-mono text-right">{fmtPct(data.escalation_rate)}</td>
          </tr>
          <tr>
            <td className="text-slate-400 py-1.5">Abstention Rate</td>
            <td className="text-slate-200 font-mono text-right">{fmtPct(data.abstention_rate)}</td>
          </tr>
          <tr>
            <td className="text-slate-400 py-1.5">Verification Pass Rate</td>
            <td className="text-slate-200 font-mono text-right">{fmtPct(data.verification_pass_rate)}</td>
          </tr>
          <tr>
            <td className="text-slate-400 py-1.5">Budget Violations</td>
            <td className="text-slate-200 font-mono text-right">{data.budget_violation_count ?? 0}</td>
          </tr>
          <tr>
            <td className="text-slate-400 py-1.5">Confidence (Correct / Incorrect)</td>
            <td className="text-slate-200 font-mono text-right">
              {fmtNum(data.mean_confidence_correct)} / {fmtNum(data.mean_confidence_incorrect)}
            </td>
          </tr>
          <tr>
            <td className="text-slate-400 py-1.5">Cases (Live / Mock)</td>
            <td className="text-slate-200 font-mono text-right">
              {data.live_case_count ?? 0} / {data.mock_case_count ?? 0}
            </td>
          </tr>
        </tbody>
      </table>
    </div>
  );
}
