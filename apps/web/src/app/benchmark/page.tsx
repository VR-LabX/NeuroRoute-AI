"use client";

import { useState, useCallback, useEffect } from "react";
import {
  runEvals,
  getLatestEvals,
  getComponents,
  getLatestPolicyEval,
  evaluatePolicy,
  rollbackPolicy,
} from "@/lib/api";
import type {
  BenchmarkCaseComparison,
  BenchmarkMetricsSummary,
  BenchmarkReportData,
  ComponentInfo,
  PolicyEvalResponse,
} from "@/types";
import { componentLabel } from "@/lib/utils";
import { buildBenchmarkComparisonSummary } from "@/lib/presentation";
import Navbar from "@/components/Navbar";
import InfoTooltip from "@/components/InfoTooltip";
import {
  TrendingUp,
  DollarSign,
  Clock,
  CheckCircle,
  BarChart as BarChartIcon,
  AlertTriangle,
  Info,
} from "lucide-react";

type BenchmarkMetrics = BenchmarkMetricsSummary;

function nullableDelta(
  a: number | null | undefined,
  b: number | null | undefined
): number | null {
  if (typeof a !== "number" || typeof b !== "number") return null;
  return a - b;
}

function formatOptionalCaseCost(cost: number | null | undefined, basis?: string): string {
  if (typeof cost !== "number") return "Cost N/A";
  const suffix = basis === "metered" ? " metered" : basis === "estimated" ? " est." : "";
  return `$${cost.toFixed(4)}${suffix}`;
}

export default function BenchmarkPage() {
  const [loading, setLoading] = useState(false);
  const [report, setReport] = useState<BenchmarkReportData | null>(null);
  const [error, setError] = useState("");
  const [components, setComponents] = useState<ComponentInfo[]>([]);
  const [policyReport, setPolicyReport] = useState<PolicyEvalResponse | null>(null);
  const [policyLoading, setPolicyLoading] = useState(false);
  const [policyError, setPolicyError] = useState("");
  const [policyMessage, setPolicyMessage] = useState("");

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
    setPolicyMessage("");
    try {
      const data = await evaluatePolicy(promote);
      setPolicyReport({ ...data, available: true });
      if (promote && data.promoted) {
        setPolicyMessage(`Promoted policy to ${data.active_policy_after ?? data.active_policy_id}.`);
      } else if (promote && !data.promoted) {
        setPolicyMessage("Promotion blocked by held-out gates; active policy unchanged.");
      } else {
        setPolicyMessage("Held-out dry-run completed (read-only).");
      }
    } catch (err) {
      setPolicyError(err instanceof Error ? err.message : "Policy evaluation failed");
    } finally {
      setPolicyLoading(false);
    }
  }, []);

  const runPolicyRollback = useCallback(async () => {
    setPolicyLoading(true);
    setPolicyError("");
    setPolicyMessage("");
    try {
      const data = await rollbackPolicy();
      setPolicyReport((prev) => ({ ...(prev ?? {}), ...data, available: true }));
      setPolicyMessage(
        data.rolled_back
          ? `Rolled back active policy to ${data.active_policy_id}.`
          : `Policy remains ${data.active_policy_id} (no previous policy to roll back to).`
      );
    } catch (err) {
      setPolicyError(err instanceof Error ? err.message : "Policy rollback failed");
    } finally {
      setPolicyLoading(false);
    }
  }, []);

  const runBenchmark = useCallback(
    async (opts?: { mode?: "auto" | "mock" | "live"; smoke?: boolean }) => {
      setLoading(true);
      setError("");
      try {
        const data = await runEvals(opts);
        setReport(data);
      } catch (err) {
        setError(err instanceof Error ? err.message : "Benchmark failed");
      } finally {
        setLoading(false);
      }
    },
    []
  );

  if (!report) {
    return (
      <div className="min-h-screen bg-grid-pattern text-zinc-950 overflow-x-hidden">
        <Navbar
          activeRoute="benchmark"
          rightSlot={
            <span className="hidden sm:inline-flex items-center rounded-full border border-zinc-200 bg-zinc-50 px-3 py-1 text-[11px] font-medium text-zinc-600">
              Paired Eval Suite
            </span>
          }
        />
        <div className="max-w-3xl mx-auto px-5 py-16">
          <div className="rounded-3xl border border-zinc-200 bg-white p-8 text-center shadow-sm">
            <div className="w-16 h-16 rounded-full bg-zinc-100 border border-zinc-200 flex items-center justify-center mx-auto mb-4">
              <BarChartIcon className="w-8 h-8 text-zinc-900" />
            </div>
            <h2 className="text-2xl font-bold text-zinc-950 mb-2">
              Benchmark: Fixed Baseline vs. Adaptive Execution
            </h2>
            <p className="text-zinc-600 mb-6 text-sm">
              Evaluate both pipelines on identical benchmark cases across arithmetic, document Q&amp;A,
              current facts, general reasoning, technical diagnosis, and multimodal inputs to compare
              accuracy, evidence support, latency, and estimated cost.
            </p>
            <div className="flex flex-col sm:flex-row gap-2.5">
              <button
                onClick={() => runBenchmark({ mode: "mock" })}
                disabled={loading}
                className="flex-1 py-3.5 px-4 rounded-xl text-sm font-semibold transition-all bg-zinc-950 text-white hover:bg-zinc-800 shadow-xs disabled:bg-zinc-300 disabled:text-zinc-500"
              >
                {loading ? "Running Benchmark…" : "Run Offline Benchmark (Mock)"}
              </button>
              <button
                onClick={() => runBenchmark({ mode: "live", smoke: true })}
                disabled={loading}
                className="flex-1 py-3.5 px-4 rounded-xl text-sm font-semibold transition-all border border-emerald-300 bg-emerald-50 text-emerald-900 hover:bg-emerald-100 disabled:opacity-50"
              >
                {loading ? "Running…" : "Run Live Smoke Test (6 cases)"}
              </button>
            </div>
            {error && <p className="mt-4 text-sm text-rose-600">{error}</p>}
          </div>
        </div>
      </div>
    );
  }

  const b: BenchmarkMetrics = report.baseline_summary ?? report.baseline ?? {};
  const a: BenchmarkMetrics = report.adaptive_summary ?? report.adaptive ?? {};
  const c = report.comparison ?? {};
  const cases: BenchmarkCaseComparison[] = report.cases ?? [];
  const categoryBreakdown = report.category_breakdown ?? {};
  const summary = buildBenchmarkComparisonSummary(report);

  return (
    <div className="min-h-screen bg-grid-pattern text-zinc-950 overflow-x-hidden">
      <Navbar
        activeRoute="benchmark"
        wide
        rightSlot={
          <span className="hidden sm:inline-flex items-center rounded-full border border-zinc-200 bg-zinc-50 px-3 py-1 text-[11px] font-mono text-zinc-700">
            n={summary.totalCases} · {summary.executionProvenance.replace(/_/g, " ")}
          </span>
        }
      />

      <div className="max-w-7xl mx-auto px-4 py-8 space-y-6">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div>
            <h2 className="text-2xl font-bold text-zinc-950">Benchmark Comparison Report</h2>
            <p className="text-sm text-zinc-600">
              Mode: <span className="font-mono text-zinc-900">{report.benchmark_mode ?? "auto"}</span> • Dataset v
              {summary.datasetVersion} • {summary.totalCases} cases
              {typeof report.attempted_cases === "number" && report.attempted_cases !== summary.totalCases
                ? ` (${report.completed_cases ?? summary.totalCases}/${report.attempted_cases} completed)`
                : ""}
              {typeof report.seed === "number" ? ` • seed ${report.seed}` : ""} • Policy{" "}
              <span className="text-zinc-900 font-mono text-xs">{summary.policyVersion}</span>
              {" "}• <span className="text-xs font-mono text-zinc-500">{report.report_id}</span>
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button
              onClick={() => runBenchmark({ mode: "mock" })}
              disabled={loading}
              className="px-3.5 py-2 rounded-lg text-xs font-medium transition-all bg-zinc-950 text-white hover:bg-zinc-800 disabled:opacity-50"
            >
              {loading ? "Running…" : "Re-run Offline (Mock)"}
            </button>
            <button
              onClick={() => runBenchmark({ mode: "live", smoke: true })}
              disabled={loading}
              className="px-3.5 py-2 rounded-lg text-xs font-medium transition-all border border-emerald-300 bg-emerald-50 text-emerald-900 hover:bg-emerald-100 disabled:opacity-50"
            >
              {loading ? "Running…" : "Run Live Smoke (6 cases)"}
            </button>
          </div>
        </div>
        {error && (
          <div className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-2.5 text-xs text-rose-800">
            <strong>Benchmark Error:</strong> {error}
          </div>
        )}

        {/* Plain-Language Executive Summary */}
        <section
          aria-label="Executive benchmark comparison"
          className="rounded-2xl border border-zinc-200 bg-white p-5 space-y-3 shadow-2xs"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-xs font-bold text-zinc-500 uppercase tracking-wider">
              Fixed Baseline vs. Adaptive Execution Summary
            </h3>
            <div className="flex flex-wrap items-center gap-2">
              <span
                className={`px-2.5 py-0.5 rounded-full border text-[11px] font-medium ${
                  summary.executionProvenance === "live_only"
                    ? "bg-emerald-50 text-emerald-700 border-emerald-200"
                    : summary.executionProvenance === "mixed"
                    ? "bg-amber-50 text-amber-800 border-amber-200"
                    : "bg-zinc-100 text-zinc-700 border-zinc-300"
                }`}
              >
                {summary.liveCases} live · {summary.deterministicCases} deterministic ·{" "}
                {summary.mockCases} mock
              </span>
              <span
                className={`px-2.5 py-0.5 rounded-full border text-[11px] font-medium ${
                  report.live_comparison_status === "executed"
                    ? "bg-emerald-50 text-emerald-700 border-emerald-200"
                    : "bg-amber-50 text-amber-800 border-amber-200"
                }`}
              >
                {report.live_comparison_status === "executed"
                  ? "Live Comparison Executed"
                  : report.live_comparison_status === "partial_or_interrupted"
                  ? "Live Run Partial / Interrupted"
                  : report.live_comparison_status === "failed_provider_unavailable"
                  ? "Live Provider Failed"
                  : "Offline / Mock Only (Live Not Run)"}
              </span>
              <span
                className={`px-2.5 py-0.5 rounded-full border text-[11px] font-medium ${
                  summary.statisticallySignificant
                    ? "bg-emerald-50 text-emerald-700 border-emerald-200"
                    : "bg-zinc-100 text-zinc-700 border-zinc-200"
                }`}
              >
                {summary.ci95Display
                  ? summary.statisticallySignificant
                    ? `95% CI: ${summary.ci95Display}`
                    : `95% CI overlaps 0: ${summary.ci95Display}`
                  : "95% CI unavailable"}
              </span>
            </div>
          </div>
          <p className="text-sm text-zinc-800 leading-relaxed">{summary.plainLanguageSummary}</p>
          {(report.is_incomplete_run || report.case_reconciliation?.reconciles === false) && (
            <div className="rounded-xl border border-rose-200 bg-rose-50 px-3.5 py-2.5 text-xs text-rose-900 space-y-1">
              <div className="font-semibold flex items-center gap-1.5">
                <AlertTriangle className="w-3.5 h-3.5 text-rose-700 shrink-0" />
                <span>
                  {report.case_reconciliation?.reconciles === false
                    ? "Incomplete or Unreconciled Benchmark Report"
                    : "Incomplete Benchmark Run"}
                </span>
              </div>
              {report.incomplete_run_warning && <p>{report.incomplete_run_warning}</p>}
              {Array.isArray(report.case_reconciliation?.diagnostics) &&
                report.case_reconciliation.diagnostics.length > 0 && (
                  <ul className="list-disc pl-5 font-mono text-[11px] space-y-0.5">
                    {report.case_reconciliation.diagnostics.slice(0, 5).map((diag, idx) => (
                      <li key={idx}>{diag}</li>
                    ))}
                  </ul>
                )}
            </div>
          )}
          {summary.sampleSizeWarning && (
            <div className="rounded-xl border border-amber-200 bg-amber-50 px-3.5 py-2 text-xs text-amber-900 flex items-start gap-2">
              <AlertTriangle className="w-3.5 h-3.5 text-amber-700 shrink-0 mt-0.5" />
              <span>{summary.sampleSizeWarning}</span>
            </div>
          )}
          <p className="text-xs text-zinc-600 flex items-start gap-1.5">
            <Info className="w-3.5 h-3.5 text-zinc-500 shrink-0 mt-0.5" />
            <span>{summary.significanceNote}</span>
          </p>
          {report.cost_calculation_method && (
            <p className="text-[11px] text-zinc-500">
              <span className="font-semibold text-zinc-700">Cost method:</span>{" "}
              {report.cost_calculation_method}
            </p>
          )}
          {Array.isArray(report.adaptive_worse_cases) && report.adaptive_worse_cases.length > 0 && (
            <div className="rounded-xl border border-amber-200 bg-amber-50/70 px-3.5 py-2.5 text-xs text-amber-950 space-y-1">
              <div className="font-semibold">
                Paired Trade-offs / Regressions ({report.adaptive_worse_cases.length} cases where adaptive scored lower or incurred extra latency/cost):
              </div>
              <ul className="list-disc pl-5 font-mono text-[11px] space-y-0.5">
                {report.adaptive_worse_cases.slice(0, 6).map((w) => (
                  <li key={`${w.case_id}-${w.reason}`}>
                    {w.case_id} ({w.category ?? "unknown"}): {w.reason} — baseline{" "}
                    {w.baseline_correctness ?? "—"} ({w.baseline_ms ?? "—"}ms) vs adaptive{" "}
                    {w.adaptive_correctness ?? "—"} ({w.adaptive_ms ?? "—"}ms)
                  </li>
                ))}
              </ul>
            </div>
          )}
        </section>

        {/* Comparison Grid (Quality, Latency, Cost, Failure, Model Calls) */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-4">
          <ComparisonCard
            title="Accuracy"
            tooltip="Share of benchmark cases passing evaluation checks on identical tasks."
            baseline={b.accuracy}
            adaptive={a.accuracy}
            delta={c.accuracy_delta ?? nullableDelta(a.accuracy, b.accuracy)}
            icon={<CheckCircle className="w-5 h-5 text-emerald-600" />}
            format="pct"
            lowerIsBetter={false}
          />
          <ComparisonCard
            title="p50 Latency"
            tooltip="Median end-to-end execution duration across benchmark cases."
            baseline={b.p50_latency_ms}
            adaptive={a.p50_latency_ms}
            delta={nullableDelta(a.p50_latency_ms, b.p50_latency_ms)}
            icon={<Clock className="w-5 h-5 text-zinc-700" />}
            format="ms"
            lowerIsBetter
          />
          <ComparisonCard
            title="Mean Cost"
            tooltip="Average estimated or simulated cost per request in USD; actual provider billing is not verified."
            baseline={b.mean_cost_usd}
            adaptive={a.mean_cost_usd}
            delta={c.cost_delta_usd ?? nullableDelta(a.mean_cost_usd, b.mean_cost_usd)}
            icon={<DollarSign className="w-5 h-5 text-emerald-600" />}
            format="usd"
            lowerIsBetter
          />
          <ComparisonCard
            title="Failure Rate"
            tooltip="Share of attempted cases that terminated with an execution error (excludes timeouts and abstentions; see Timeout Rate and Abstention Rate below)."
            baseline={b.failure_rate}
            adaptive={a.failure_rate}
            delta={nullableDelta(a.failure_rate, b.failure_rate)}
            icon={<AlertTriangle className="w-5 h-5 text-amber-600" />}
            format="pct"
            lowerIsBetter
          />
          <ComparisonCard
            title="Model Calls"
            tooltip="Average LLM calls per case; deterministic tools run without LLM calls."
            baseline={b.mean_model_calls}
            adaptive={a.mean_model_calls}
            delta={c.model_calls_delta ?? nullableDelta(a.mean_model_calls, b.mean_model_calls)}
            icon={<TrendingUp className="w-5 h-5 text-zinc-800" />}
            format="num"
            lowerIsBetter
          />
        </div>

        {/* Paired Statistical & Compliance Telemetry */}
        <div className="grid grid-cols-2 md:grid-cols-4 gap-3 rounded-xl border border-zinc-200 bg-white px-4 py-3 text-xs shadow-2xs">
          <div>
            <p className="text-[10px] uppercase tracking-wider text-zinc-500 flex items-center gap-1">
              <span>Paired Outcome (W / T / L)</span>
              <InfoTooltip
                label="Paired Win/Tie/Loss"
                description="Pairwise case comparison where Adaptive scored higher (W), tied (T), or lower (L) than Fixed Baseline on matching case IDs."
              />
            </p>
            <p className="font-mono text-zinc-900 mt-0.5">
              <span className="text-emerald-700 font-semibold">{summary.wins}</span>
              {" / "}
              <span className="text-zinc-600">{summary.ties}</span>
              {" / "}
              <span className="text-rose-700 font-semibold">{summary.losses}</span>
              {summary.missingOrFailedPairs > 0 && (
                <span className="text-[10px] text-zinc-500 ml-1">
                  ({summary.missingOrFailedPairs} incomplete)
                </span>
              )}
            </p>
          </div>
          <div>
            <p className="text-[10px] uppercase tracking-wider text-zinc-500 flex items-center gap-1">
              <span>Accuracy Delta (95% CI)</span>
              <InfoTooltip
                label="95% Confidence Interval"
                description="Paired Student-t 95% confidence interval for paired accuracy delta (requires n>=10 for statistical claims)."
              />
            </p>
            <p className="font-mono text-zinc-900 mt-0.5">{summary.ci95Display ?? "N/A"}</p>
          </div>
          <div>
            <p className="text-[10px] uppercase tracking-wider text-zinc-500 flex items-center gap-1">
              <span>Budget Violations</span>
              <InfoTooltip
                label="Budget Violations"
                description="Runs that overspent a budget ceiling or stopped at budget_exhausted; bounded max_escalations_reached stops are tracked separately."
              />
            </p>
            <p className="font-mono text-zinc-900 mt-0.5">
              Adaptive: {a.budget_violation_count ?? "N/A"} · Baseline: {b.budget_violation_count ?? "N/A"}
            </p>
          </div>
          <div>
            <p className="text-[10px] uppercase tracking-wider text-zinc-500 flex items-center gap-1">
              <span>Live / Det / Mock</span>
              <InfoTooltip
                label="Execution Mode Breakdown"
                description="Live cases ran against a real external provider; Deterministic used 0-LLM tools (e.g., AST calculator); Mock used simulated local adapters."
              />
            </p>
            <p className="font-mono text-zinc-900 mt-0.5">
              {summary.liveCases} live / {summary.deterministicCases} det / {summary.mockCases} mock
            </p>
          </div>
        </div>

        {/* Live vs Mock Cost & Quality Separation */}
        {(a.live_summary || a.mock_summary || a.deterministic_summary) && (
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs">
            {[
              {
                title: "Live Inference Subset",
                bucket: a.live_summary,
                costNote: "provider metered / configured",
                zeroCostFallback: false,
              },
              {
                title: "Deterministic Tools Subset (0 LLM calls)",
                bucket: a.deterministic_summary,
                costNote: "no LLM calls",
                zeroCostFallback: true,
              },
              {
                title: "Mock / Simulated Subset",
                bucket: a.mock_summary,
                costNote: "estimated simulation only — not provider billing",
                zeroCostFallback: false,
              },
            ].map(({ title, bucket, costNote, zeroCostFallback }) => (
              <div key={title} className="rounded-xl border border-zinc-200 bg-white p-4 shadow-2xs space-y-1.5">
                <div className="flex items-center justify-between">
                  <h4 className="font-bold text-zinc-700 uppercase text-[10px] tracking-wider">{title}</h4>
                  <span className="font-mono text-[11px] text-zinc-500">n={bucket?.count ?? 0}</span>
                </div>
                {bucket && (bucket.count ?? 0) > 0 ? (
                  <div className="grid grid-cols-2 gap-2 pt-1 font-mono text-zinc-900">
                    <div>
                      <span className="text-[10px] text-zinc-500 block">Accuracy</span>
                      {bucket.accuracy != null ? `${(bucket.accuracy * 100).toFixed(1)}%` : "N/A"}
                    </div>
                    <div>
                      <span className="text-[10px] text-zinc-500 block">Cost ({costNote})</span>
                      {bucket.metered_mean_cost_usd != null
                        ? `$${bucket.metered_mean_cost_usd.toFixed(4)} metered`
                        : bucket.estimated_mean_cost_usd != null
                        ? `$${bucket.estimated_mean_cost_usd.toFixed(4)} est.`
                        : zeroCostFallback
                        ? "$0.0000"
                        : "Unavailable"}
                    </div>
                  </div>
                ) : (
                  <p className="text-zinc-500 text-[11px] pt-1">No cases executed in this mode.</p>
                )}
              </div>
            ))}
          </div>
        )}

        {/* Visual Trade-off Bars, Paired Outcome Bar & Category Chart */}
        <div className="nr-card-surface bg-white rounded-2xl border border-zinc-200 p-5 sm:p-6 space-y-6">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-xs font-bold text-zinc-600 uppercase tracking-[0.08em]">
              Baseline vs. Adaptive Visual Comparison
            </h3>
            <div className="flex items-center gap-3 text-[11px]">
              <span className="inline-flex items-center gap-1.5 text-zinc-600">
                <span className="w-2.5 h-2.5 rounded-xs bg-zinc-400" />
                Controlled Baseline
              </span>
              <span className="inline-flex items-center gap-1.5 text-zinc-950 font-medium">
                <span className="w-2.5 h-2.5 rounded-xs bg-emerald-600" />
                NeuroRoute Adaptive
              </span>
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
            <ComparisonBar
              label="Task Accuracy"
              baselineVal={typeof b.accuracy === "number" ? b.accuracy * 100 : null}
              adaptiveVal={typeof a.accuracy === "number" ? a.accuracy * 100 : null}
              maxVal={100}
              unit="%"
            />
            <ComparisonBar
              label="Evidence Support (Doc/Facts)"
              baselineVal={
                typeof b.evidence_support_rate === "number" ? b.evidence_support_rate * 100 : null
              }
              adaptiveVal={
                typeof a.evidence_support_rate === "number" ? a.evidence_support_rate * 100 : null
              }
              maxVal={100}
              unit="%"
            />
            <ComparisonBar
              label="Mean Cost (USD × 1000)"
              baselineVal={typeof b.mean_cost_usd === "number" ? b.mean_cost_usd * 1000 : null}
              adaptiveVal={typeof a.mean_cost_usd === "number" ? a.mean_cost_usd * 1000 : null}
              maxVal={Math.max(
                (typeof b.mean_cost_usd === "number" ? b.mean_cost_usd : 0) * 1000,
                (typeof a.mean_cost_usd === "number" ? a.mean_cost_usd : 0) * 1000,
                1
              )}
              unit="m$"
            />
          </div>

          {/* Paired Outcomes Stacked Bar + Category Accuracy Visual Bars */}
          {(summary.wins + summary.ties + summary.losses > 0 ||
            Object.keys(categoryBreakdown).length > 0) && (
            <div className="pt-5 border-t border-zinc-200/80 grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
              {summary.wins + summary.ties + summary.losses > 0 && (
                <div className="lg:col-span-5 space-y-2.5">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-semibold text-zinc-900">Paired Win / Tie / Loss Split</span>
                    <span className="font-mono text-[11px] text-zinc-500 nr-tabular">
                      n = {summary.wins + summary.ties + summary.losses} pairs
                    </span>
                  </div>
                  <div
                    className="h-3.5 w-full rounded-full bg-zinc-100 overflow-hidden flex border border-zinc-200/80"
                    role="img"
                    aria-label={`Paired outcomes: ${summary.wins} adaptive wins, ${summary.ties} ties, ${summary.losses} losses`}
                  >
                    <div
                      className="h-full bg-emerald-600 transition-all duration-500 motion-reduce:transition-none"
                      style={{
                        width: `${(summary.wins / Math.max(1, summary.wins + summary.ties + summary.losses)) * 100}%`,
                      }}
                    />
                    <div
                      className="h-full bg-zinc-300 transition-all duration-500 motion-reduce:transition-none"
                      style={{
                        width: `${(summary.ties / Math.max(1, summary.wins + summary.ties + summary.losses)) * 100}%`,
                      }}
                    />
                    <div
                      className="h-full bg-rose-500 transition-all duration-500 motion-reduce:transition-none"
                      style={{
                        width: `${(summary.losses / Math.max(1, summary.wins + summary.ties + summary.losses)) * 100}%`,
                      }}
                    />
                  </div>
                  <div className="flex flex-wrap items-center gap-3 text-[11px] font-mono nr-tabular">
                    <span className="inline-flex items-center gap-1.5 text-emerald-700 font-semibold">
                      <span className="w-2 h-2 rounded-full bg-emerald-600" />
                      {summary.wins} Adaptive wins
                    </span>
                    <span className="inline-flex items-center gap-1.5 text-zinc-600">
                      <span className="w-2 h-2 rounded-full bg-zinc-400" />
                      {summary.ties} Ties
                    </span>
                    <span className="inline-flex items-center gap-1.5 text-rose-700 font-semibold">
                      <span className="w-2 h-2 rounded-full bg-rose-500" />
                      {summary.losses} Baseline wins
                    </span>
                  </div>
                </div>
              )}

              {Object.keys(categoryBreakdown).length > 0 && (
                <div className={`${summary.wins + summary.ties + summary.losses > 0 ? "lg:col-span-7" : "lg:col-span-12"} space-y-2.5`}>
                  <div className="text-xs font-semibold text-zinc-900">
                    Accuracy by Benchmark Category
                  </div>
                  <div className="space-y-2">
                    {Object.entries(categoryBreakdown).map(([cat, stats]) => {
                      const bPct = typeof stats.baseline_accuracy === "number" ? stats.baseline_accuracy * 100 : 0;
                      const aPct = typeof stats.adaptive_accuracy === "number" ? stats.adaptive_accuracy * 100 : 0;
                      return (
                        <div key={cat} className="grid grid-cols-12 items-center gap-2 text-[11px]">
                          <div className="col-span-4 sm:col-span-3 truncate font-medium text-zinc-700 capitalize">
                            {cat.replace(/_/g, " ")}{" "}
                            <span className="font-mono text-[10px] text-zinc-400">({stats.count})</span>
                          </div>
                          <div className="col-span-5 sm:col-span-6 space-y-1">
                            <div className="h-1.5 rounded-full bg-zinc-100 overflow-hidden">
                              <div
                                className="h-full rounded-full bg-zinc-400 transition-all duration-500 motion-reduce:transition-none"
                                style={{ width: `${bPct}%` }}
                              />
                            </div>
                            <div className="h-1.5 rounded-full bg-zinc-100 overflow-hidden">
                              <div
                                className="h-full rounded-full bg-emerald-600 transition-all duration-500 motion-reduce:transition-none"
                                style={{ width: `${aPct}%` }}
                              />
                            </div>
                          </div>
                          <div className="col-span-3 text-right font-mono text-[10px] nr-tabular text-zinc-700">
                            <span className="text-zinc-500">{stats.baseline_accuracy != null ? `${bPct.toFixed(0)}%` : "N/A"}</span>
                            {" / "}
                            <span className="font-semibold text-emerald-700">
                              {stats.adaptive_accuracy != null ? `${aPct.toFixed(0)}%` : "N/A"}
                            </span>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}
            </div>
          )}
        </div>

        {/* Detailed Tables */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <PipelineTable
            title="Baseline (Fixed Pipeline)"
            subtitle="Fixed stronger model without routing, tools, or verification"
            data={b}
          />
          <PipelineTable
            title="Adaptive (NeuroRoute)"
            subtitle="Adaptive routing with retrieval, tools, and verification when supported"
            data={a}
          />
        </div>

        {/* Category Breakdown Table */}
        {Object.keys(categoryBreakdown).length > 0 && (
          <div className="rounded-2xl border border-zinc-200 bg-white overflow-hidden shadow-2xs">
            <div className="px-5 py-3.5 border-b border-zinc-200">
              <h3 className="text-xs font-bold text-zinc-500 uppercase tracking-wider">
                Category-Level Breakdown
              </h3>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="bg-zinc-50 text-zinc-500 uppercase text-[10px]">
                  <tr>
                    <th className="px-4 py-2.5">Category</th>
                    <th className="px-4 py-2.5 text-right">n</th>
                    <th className="px-4 py-2.5 text-right">Baseline Acc</th>
                    <th className="px-4 py-2.5 text-right">Adaptive Acc</th>
                    <th className="px-4 py-2.5 text-right">Baseline Mean Cost</th>
                    <th className="px-4 py-2.5 text-right">Adaptive Mean Cost</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-zinc-200">
                  {Object.entries(categoryBreakdown).map(([cat, stats]) => (
                    <tr key={cat} className="hover:bg-zinc-50">
                      <td className="px-4 py-2.5 font-medium capitalize text-zinc-900">
                        {cat.replace(/_/g, " ")}
                      </td>
                      <td className="px-4 py-2.5 font-mono text-right text-zinc-600">{stats.count}</td>
                      <td className="px-4 py-2.5 font-mono text-right text-zinc-800">
                        {stats.baseline_accuracy != null ? `${(stats.baseline_accuracy * 100).toFixed(1)}%` : "N/A"}
                      </td>
                      <td className="px-4 py-2.5 font-mono text-right font-semibold text-emerald-700">
                        {stats.adaptive_accuracy != null ? `${(stats.adaptive_accuracy * 100).toFixed(1)}%` : "N/A"}
                      </td>
                      <td className="px-4 py-2.5 font-mono text-right text-zinc-700">
                        {formatOptionalCaseCost(stats.baseline_mean_cost_usd)}
                      </td>
                      <td className="px-4 py-2.5 font-mono text-right text-zinc-900">
                        {formatOptionalCaseCost(stats.adaptive_mean_cost_usd)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {/* Per-Case Breakdown Table */}
        {cases.length > 0 && (
          <div className="rounded-2xl border border-zinc-200 bg-white overflow-hidden shadow-2xs">
            <div className="px-5 py-3.5 border-b border-zinc-200 flex items-center justify-between">
              <h3 className="text-xs font-bold text-zinc-500 uppercase tracking-wider">
                Per-Case Execution Comparison ({cases.length} matched cases)
              </h3>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="bg-zinc-50 text-zinc-500 uppercase text-[10px]">
                  <tr>
                    <th className="px-4 py-2.5">Case</th>
                    <th className="px-4 py-2.5">Category</th>
                    <th className="px-4 py-2.5">Query</th>
                    <th className="px-4 py-2.5">Baseline</th>
                    <th className="px-4 py-2.5">NeuroRoute Adaptive</th>
                    <th className="px-4 py-2.5">Calls / Mode</th>
                    <th className="px-4 py-2.5">Adaptive Route</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-zinc-200">
                  {cases.map((row) => (
                    <tr key={row.case_id} className="hover:bg-zinc-50">
                      <td className="px-4 py-2.5 font-mono text-zinc-500">{row.case_id}</td>
                      <td className="px-4 py-2.5 capitalize text-zinc-700">{row.category}</td>
                      <td className="px-4 py-2.5 text-zinc-900 max-w-xs truncate" title={row.query}>
                        {row.query}
                      </td>
                      <td className="px-4 py-2.5">
                        <span
                          className={
                            row.baseline?.correctness === "correct"
                              ? "text-emerald-700 font-semibold"
                              : "text-rose-700 font-semibold"
                          }
                        >
                          {row.baseline?.correctness ?? "—"}
                        </span>{" "}
                        <span className="text-zinc-500 font-mono">
                          ({formatOptionalCaseCost(row.baseline?.cost_usd, row.baseline?.cost_basis)})
                        </span>
                      </td>
                      <td className="px-4 py-2.5">
                        <span
                          className={
                            row.adaptive?.correctness === "correct"
                              ? "text-emerald-700 font-semibold"
                              : "text-rose-700 font-semibold"
                          }
                        >
                          {row.adaptive?.correctness ?? "—"}
                        </span>{" "}
                        <span className="text-zinc-500 font-mono">
                          ({formatOptionalCaseCost(row.adaptive?.cost_usd, row.adaptive?.cost_basis)})
                        </span>
                        {row.adaptive?.escalated && (
                          <span className="ml-1.5 px-1.5 py-0.5 rounded bg-amber-100 text-amber-900 text-[10px] font-medium">
                            escalated
                          </span>
                        )}
                        {row.adaptive?.abstained && (
                          <span className="ml-1.5 px-1.5 py-0.5 rounded bg-zinc-200 text-zinc-800 text-[10px] font-medium">
                            abstained
                          </span>
                        )}
                      </td>
                      <td className="px-4 py-2.5 font-mono text-[11px] text-zinc-600">
                        {row.adaptive?.model_calls ?? "N/A"} LLM · {row.adaptive?.tool_executions ?? "N/A"} tool ·{" "}
                        {row.adaptive?.execution_mode ?? "unknown"}
                      </td>
                      <td className="px-4 py-2.5 font-mono text-[11px] text-zinc-800">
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
        <div className="rounded-xl border border-zinc-200 bg-white p-5 space-y-2 shadow-2xs">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-xs font-bold text-zinc-500 uppercase tracking-wider">
              Evaluation Methodology (n = {report.total_cases})
            </h3>
            <span className="text-[11px] font-mono text-zinc-500">
              Cost basis: {JSON.stringify(a.cost_basis_distribution ?? {})}
            </span>
          </div>
          <p className="text-xs text-zinc-700 leading-relaxed">
            {report.evaluation_methodology ||
              "Both fixed baseline and adaptive NeuroRoute pipelines executed on identical benchmark cases under identical adapter conditions. Cost values are labeled as estimated unless metered by a live provider."}
          </p>
        </div>

        {/* Routing Policy Evaluation & Promotion Gates */}
        <div className="rounded-2xl border border-zinc-200 bg-white p-5 space-y-4 shadow-2xs">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
            <div>
              <h3 className="text-xs font-bold text-zinc-500 uppercase tracking-wider">
                Routing Policy Evaluation &amp; Promotion Gates
              </h3>
              <p className="text-xs text-zinc-600 mt-0.5">
                Active policy:{" "}
                <span className="font-mono text-zinc-950 font-semibold">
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
                className="px-3 py-1.5 rounded-lg text-xs font-medium bg-zinc-100 text-zinc-800 border border-zinc-200 hover:bg-zinc-200 disabled:opacity-50"
              >
                {policyLoading ? "Evaluating…" : "Evaluate Held-Out Policy"}
              </button>
              <button
                onClick={() => runPolicyEvaluation(true)}
                disabled={policyLoading}
                className="px-3 py-1.5 rounded-lg text-xs font-medium bg-zinc-950 text-white hover:bg-zinc-800 disabled:opacity-50"
              >
                Evaluate &amp; Promote (If Gates Pass)
              </button>
              <button
                onClick={runPolicyRollback}
                disabled={policyLoading || (!policyReport?.previous_policy_id && (policyReport?.active_policy_after ?? policyReport?.active_policy_id ?? "v1_incumbent") === "v1_incumbent")}
                className="px-3 py-1.5 rounded-lg text-xs font-medium bg-white text-zinc-800 border border-zinc-200 hover:bg-zinc-100 disabled:opacity-40"
              >
                Rollback Policy
              </button>
            </div>
          </div>

          {policyMessage && (
            <div className="text-xs text-emerald-800 bg-emerald-50 border border-emerald-200 rounded-lg px-3 py-2">
              {policyMessage}
            </div>
          )}

          {policyError && (
            <div className="text-xs text-rose-700 bg-rose-50 border border-rose-200 rounded-lg px-3 py-2">
              {policyError}
            </div>
          )}

          {policyReport?.promotion_gates && (
            <div className="grid grid-cols-1 md:grid-cols-4 gap-3 text-xs">
              <div className="rounded-xl border border-zinc-200 bg-zinc-50 p-3">
                <p className="text-[10px] uppercase text-zinc-500">Gate Status</p>
                <p
                  className={`font-mono font-bold mt-1 ${
                    policyReport.promotion_gates.passed ? "text-emerald-700" : "text-rose-700"
                  }`}
                >
                  {policyReport.promotion_gates.passed ? "PASSED" : "BLOCKED"}
                  {policyReport.promoted ? " (PROMOTED)" : " (READ-ONLY)"}
                </p>
              </div>
              <div className="rounded-xl border border-zinc-200 bg-zinc-50 p-3">
                <p className="text-[10px] uppercase text-zinc-500">Held-Out Accuracy Delta</p>
                <p className="font-mono text-zinc-950 mt-1">
                  {policyReport.promotion_gates.deltas?.accuracy_delta != null
                    ? `${(policyReport.promotion_gates.deltas.accuracy_delta * 100).toFixed(1)}%`
                    : "N/A"}
                </p>
              </div>
              <div className="rounded-xl border border-zinc-200 bg-zinc-50 p-3">
                <p className="text-[10px] uppercase text-zinc-500">Held-Out Cost Delta</p>
                <p className="font-mono text-emerald-700 mt-1">
                  {typeof policyReport.promotion_gates.deltas?.cost_delta_usd === "number"
                    ? `$${policyReport.promotion_gates.deltas.cost_delta_usd.toFixed(4)}`
                    : "N/A"}
                </p>
              </div>
              <div className="rounded-xl border border-zinc-200 bg-zinc-50 p-3">
                <p className="text-[10px] uppercase text-zinc-500">Utility Score Delta</p>
                <p className="font-mono text-zinc-950 mt-1">
                  {typeof policyReport.promotion_gates.deltas?.utility_delta === "number"
                    ? `${policyReport.promotion_gates.deltas.utility_delta >= 0 ? "+" : ""}${policyReport.promotion_gates.deltas.utility_delta.toFixed(4)}`
                    : "N/A"}
                </p>
              </div>
            </div>
          )}
        </div>

        {/* Registered Computational Components */}
        {components.length > 0 && (
          <div className="rounded-2xl border border-zinc-200 bg-white overflow-hidden shadow-2xs">
            <div className="px-5 py-3.5 border-b border-zinc-200 flex items-center justify-between">
              <h3 className="text-xs font-bold text-zinc-500 uppercase tracking-wider">
                Registered Computational Components ({components.length})
              </h3>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="bg-zinc-50 text-zinc-500 uppercase text-[10px]">
                  <tr>
                    <th className="px-4 py-2.5">Component</th>
                    <th className="px-4 py-2.5">Type</th>
                    <th className="px-4 py-2.5">Provider / Model</th>
                    <th className="px-4 py-2.5">Capabilities</th>
                    <th className="px-4 py-2.5 text-right">Timeout</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-zinc-200">
                  {components.map((comp) => (
                    <tr key={comp.component_id} className="hover:bg-zinc-50">
                      <td className="px-4 py-2.5 font-mono text-zinc-950 font-medium">
                        {comp.component_id}
                      </td>
                      <td className="px-4 py-2.5 text-zinc-700">{comp.component_type}</td>
                      <td className="px-4 py-2.5 font-mono text-zinc-700">
                        {comp.provider ?? "builtin"} / {comp.model ?? "deterministic"}
                        {comp.is_mock ? " (mock)" : ""}
                      </td>
                      <td className="px-4 py-2.5 text-zinc-500">
                        {(comp.capabilities ?? []).join(", ")}
                      </td>
                      <td className="px-4 py-2.5 font-mono text-right text-zinc-500">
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
  baselineVal: number | null | undefined;
  adaptiveVal: number | null | undefined;
  maxVal: number;
  unit: string;
}) {
  const bPct =
    typeof baselineVal === "number"
      ? Math.min(100, (baselineVal / Math.max(maxVal, 1e-6)) * 100)
      : 0;
  const aPct =
    typeof adaptiveVal === "number"
      ? Math.min(100, (adaptiveVal / Math.max(maxVal, 1e-6)) * 100)
      : 0;

  return (
    <div className="space-y-2">
      <div className="text-xs font-medium text-zinc-800">{label}</div>
      <div className="space-y-1.5 text-[11px]">
        <div className="flex items-center justify-between text-zinc-500">
          <span>Baseline</span>
          <span className="font-mono">
            {typeof baselineVal === "number" ? `${baselineVal.toFixed(1)}${unit}` : "N/A"}
          </span>
        </div>
        <div className="h-2 bg-zinc-100 rounded-full overflow-hidden">
          <div
            className="h-full bg-zinc-400 rounded-full transition-all duration-500 motion-reduce:transition-none"
            style={{ width: `${bPct}%` }}
          />
        </div>
        <div className="flex items-center justify-between text-zinc-950 font-medium">
          <span>NeuroRoute</span>
          <span className="font-mono nr-tabular">
            {typeof adaptiveVal === "number" ? `${adaptiveVal.toFixed(1)}${unit}` : "N/A"}
          </span>
        </div>
        <div className="h-2 bg-zinc-100 rounded-full overflow-hidden">
          <div
            className="h-full bg-emerald-600 rounded-full transition-all duration-500 motion-reduce:transition-none"
            style={{ width: `${aPct}%` }}
          />
        </div>
      </div>
    </div>
  );
}

function ComparisonCard({
  title,
  tooltip,
  baseline,
  adaptive,
  delta,
  icon,
  format,
  lowerIsBetter,
}: {
  title: string;
  tooltip?: string;
  baseline: number | null | undefined;
  adaptive: number | null | undefined;
  delta: number | null | undefined;
  icon: React.ReactNode;
  format: "pct" | "ms" | "usd" | "num";
  lowerIsBetter: boolean;
}) {
  const isBetter =
    typeof delta === "number" ? (lowerIsBetter ? delta <= 0 : delta >= 0) : true;

  const fmt = (v: number | null | undefined) => {
    if (typeof v !== "number") return "N/A";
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
    <div className="nr-card-surface bg-white rounded-2xl border border-zinc-200 p-4 transition-all hover:border-zinc-300">
      <div className="flex items-center justify-between mb-2.5">
        <div className="flex items-center gap-1.5">
          <h4 className="text-[11px] font-bold text-zinc-600 uppercase tracking-[0.06em]">
            {title}
          </h4>
          {tooltip && <InfoTooltip label={title} description={tooltip} />}
        </div>
        {icon}
      </div>
      <div className="flex items-baseline gap-2 nr-tabular">
        <span className="text-2xl font-bold text-zinc-950 tracking-tight">{fmt(adaptive)}</span>
        <span
          className={`text-[11px] font-mono font-bold px-1.5 py-0.5 rounded-md ${
            typeof delta !== "number"
              ? "text-zinc-500 bg-zinc-100"
              : isBetter
              ? "text-emerald-700 bg-emerald-50 border border-emerald-200/80"
              : "text-rose-700 bg-rose-50 border border-rose-200/80"
          }`}
        >
          {typeof delta === "number" ? `${delta >= 0 ? "+" : ""}${fmt(delta)}` : "—"}
        </span>
      </div>
      <div className="mt-1.5 text-[11px] font-mono text-zinc-500 nr-tabular">
        baseline: {fmt(baseline)}
      </div>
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
    <div className="rounded-xl border border-zinc-200 bg-white p-5 shadow-2xs">
      <div className="flex items-center justify-between mb-4">
        <h4 className="text-sm font-bold text-zinc-950">{title}</h4>
        <p className="text-[10px] text-zinc-500">{subtitle}</p>
      </div>
      <table className="w-full text-left text-xs border-collapse">
        <tbody className="divide-y divide-zinc-200">
          <tr>
            <td className="text-zinc-600 py-1.5">Accuracy</td>
            <td className="text-zinc-950 font-mono text-right">{fmtPct(data.accuracy)}</td>
          </tr>
          <tr>
            <td className="text-zinc-600 py-1.5">Non-Simulated Accuracy</td>
            <td className="text-zinc-950 font-mono text-right">{fmtPct(data.non_simulated_accuracy)}</td>
          </tr>
          <tr>
            <td className="text-zinc-600 py-1.5">Arithmetic Strict / Prose Equiv</td>
            <td className="text-zinc-950 font-mono text-right">
              {fmtPct(data.arithmetic_strict_accuracy)} / {fmtPct(data.arithmetic_semantic_accuracy)}
            </td>
          </tr>
          <tr>
            <td className="text-zinc-600 py-1.5">Simulated Plumbing Cases</td>
            <td className="text-zinc-950 font-mono text-right">
              {data.simulated_plumbing_count ?? 0}
            </td>
          </tr>
          <tr>
            <td className="text-zinc-600 py-1.5">Evidence Support</td>
            <td className="text-zinc-950 font-mono text-right">{fmtPct(data.evidence_support_rate)}</td>
          </tr>
          <tr>
            <td className="text-zinc-600 py-1.5">Relevant Source Hit Rate</td>
            <td className="text-zinc-950 font-mono text-right">{fmtPct(data.relevant_source_hit_rate)}</td>
          </tr>
          <tr>
            <td className="text-zinc-600 py-1.5">Total / Mean Tokens</td>
            <td className="text-zinc-950 font-mono text-right">
              {data.total_tokens ?? 0} ({fmtNum(data.mean_tokens)} / case)
            </td>
          </tr>
          <tr>
            <td className="text-zinc-600 py-1.5">p50 Latency</td>
            <td className="text-zinc-950 font-mono text-right">{fmtMs(data.p50_latency_ms)}</td>
          </tr>
          <tr>
            <td className="text-zinc-600 py-1.5">p95 Latency</td>
            <td className="text-zinc-950 font-mono text-right">{fmtMs(data.p95_latency_ms)}</td>
          </tr>
          <tr>
            <td className="text-zinc-600 py-1.5">Mean Cost</td>
            <td className="text-zinc-950 font-mono text-right">{fmtUsd(data.mean_cost_usd)}</td>
          </tr>
          <tr>
            <td className="text-zinc-600 py-1.5">Mean Model Calls</td>
            <td className="text-zinc-950 font-mono text-right">{fmtNum(data.mean_model_calls)}</td>
          </tr>
          <tr>
            <td className="text-zinc-600 py-1.5">Escalation Rate</td>
            <td className="text-zinc-950 font-mono text-right">{fmtPct(data.escalation_rate)}</td>
          </tr>
          <tr>
            <td className="text-zinc-600 py-1.5">Timeout Rate</td>
            <td className="text-zinc-950 font-mono text-right">{fmtPct(data.timeout_rate)}</td>
          </tr>
          <tr>
            <td className="text-zinc-600 py-1.5">Abstention Rate</td>
            <td className="text-zinc-950 font-mono text-right">{fmtPct(data.abstention_rate)}</td>
          </tr>
          <tr>
            <td className="text-zinc-600 py-1.5">Verification Pass Rate</td>
            <td className="text-zinc-950 font-mono text-right">{fmtPct(data.verification_pass_rate)}</td>
          </tr>
          <tr>
            <td className="text-zinc-600 py-1.5">Mean Tool Executions</td>
            <td className="text-zinc-950 font-mono text-right">{fmtNum(data.mean_tool_executions)}</td>
          </tr>
          <tr>
            <td className="text-zinc-600 py-1.5">Budget Violations</td>
            <td className="text-zinc-950 font-mono text-right">
              {data.budget_violation_count != null ? data.budget_violation_count : "N/A"}
            </td>
          </tr>
          <tr>
            <td className="text-zinc-600 py-1.5">Confidence (Correct / Incorrect)</td>
            <td className="text-zinc-950 font-mono text-right">
              {fmtNum(data.mean_confidence_correct)} / {fmtNum(data.mean_confidence_incorrect)}
            </td>
          </tr>
          <tr>
            <td className="text-zinc-600 py-1.5">Cases (Live / Mock)</td>
            <td className="text-zinc-950 font-mono text-right">
              {data.live_case_count ?? 0} / {data.mock_case_count ?? 0}
            </td>
          </tr>
        </tbody>
      </table>
    </div>
  );
}
