import type { Plan, Receipt, Run } from "@/types";
import { componentLabel, formatCost, formatMs } from "@/lib/utils";

export type VerificationLabel =
  | "Verified"
  | "Partially verified"
  | "Unverified"
  | "Failed"
  | "Unsupported";

export interface VerificationSummary {
  label: VerificationLabel;
  tone: "verified" | "partial" | "unverified" | "failed" | "unsupported";
  explanation: string;
  checks: Array<{ nodeId: string; taskType: string; checks: string[]; passed: boolean }>;
}

export interface EvidenceSourceItem {
  sourceId: string;
  title: string;
  url: string | null;
  timestamp: string | null;
  snippet: string | null;
}

export interface EvidenceSummary {
  retrievalExecuted: boolean;
  sources: EvidenceSourceItem[];
  groundedByVerification: boolean | null;
  statusNote: string;
}

export interface PerformanceSummary {
  latencyDisplay: string;
  costDisplay: string;
  costBasisLabel: "Actual (provider metered)" | "Estimated" | "Unavailable";
  executionModeLabel: string;
  isMockExecution: boolean;
  mockNote: string | null;
  modelCallsDisplay: string;
  tokensDisplay: string | null;
  retriesCount: number;
}

export interface BenchmarkComparisonSummary {
  hasData: boolean;
  totalCases: number;
  datasetVersion: string;
  policyVersion: string;
  executionProvenance: "live_only" | "mock_only" | "mixed" | "unknown";
  liveCases: number;
  mockCases: number;
  baselineAccuracyPct: string;
  adaptiveAccuracyPct: string;
  baselineLatencyDisplay: string;
  adaptiveLatencyDisplay: string;
  baselineCostDisplay: string;
  adaptiveCostDisplay: string;
  baselineFailurePct: string;
  adaptiveFailurePct: string;
  wins: number;
  ties: number;
  losses: number;
  ci95Display: string | null;
  statisticallySignificant: boolean;
  significanceNote: string;
  plainLanguageSummary: string;
}

export async function copyTextToClipboard(
  text: string,
  clipboard?: Pick<Clipboard, "writeText"> | null
): Promise<{ ok: boolean; error?: string }> {
  if (!text) return { ok: false, error: "Nothing to copy" };
  const target =
    clipboard !== undefined
      ? clipboard
      : typeof navigator !== "undefined"
      ? navigator.clipboard
      : null;

  if (target && typeof target.writeText === "function") {
    try {
      await target.writeText(text);
      return { ok: true };
    } catch (err) {
      return {
        ok: false,
        error: err instanceof Error ? err.message : "Clipboard write failed",
      };
    }
  }

  if (typeof document !== "undefined") {
    try {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.setAttribute("readonly", "");
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      const ok = document.execCommand("copy");
      document.body.removeChild(ta);
      return ok ? { ok: true } : { ok: false, error: "Copy command declined" };
    } catch (err) {
      return {
        ok: false,
        error: err instanceof Error ? err.message : "Copy failed",
      };
    }
  }

  return { ok: false, error: "Clipboard unavailable" };
}

export function sanitizeExternalUrl(url: unknown): string | null {
  if (typeof url !== "string") return null;
  const trimmed = url.trim();
  if (/^https?:\/\//i.test(trimmed)) return trimmed;
  return null;
}

export function buildRouteExplanation(
  plan: Plan | null | undefined,
  receipt: Receipt | null | undefined
): string {
  const analysis = (plan?.dependencies?.analysis || {}) as Record<string, unknown>;
  const rationale = typeof analysis.rationale === "string" ? analysis.rationale.trim() : "";
  if (rationale) return rationale;

  const nodeReasons = (plan?.dependencies?.node_reasons || {}) as Record<string, string>;
  const reasons = Object.values(nodeReasons).filter((r) => typeof r === "string" && r.trim());
  if (reasons.length > 0) return reasons.join(" ");

  const route = receipt?.executed_components?.length
    ? receipt.executed_components
    : receipt?.route || plan?.route || [];
  if (route.length > 0) {
    return `Executed ${route.map(componentLabel).join(" → ")} based on the recorded execution plan.`;
  }
  return "No planner rationale was recorded for this run.";
}

export function extractEvidenceSummary(
  run: Run | null | undefined,
  receipt: Receipt | null | undefined
): EvidenceSummary {
  const planNodes = run?.plan?.nodes || [];
  const executed = receipt?.executed_components || receipt?.route || [];
  const retrievalExecuted =
    planNodes.some((n) => n.component_type === "retrieval" || n.component.includes("retrieval")) ||
    executed.some((c) => c.includes("retrieval"));

  const byKey = new Map<string, EvidenceSourceItem>();
  const allResults = { ...(run?.results || {}), ...(receipt?.node_results || {}) };

  // Collect passage snippets indexed by source_id
  const snippetBySource = new Map<string, { snippet: string; url: string | null; title: string | null }>();
  for (const res of Object.values(allResults)) {
    const out = res?.output;
    if (out && typeof out === "object") {
      const passages = Array.isArray((out as Record<string, unknown>).passages)
        ? ((out as Record<string, unknown>).passages as Array<Record<string, unknown>>)
        : [];
      for (const p of passages) {
        const sid = String(p.source_id || p.chunk_id || "");
        if (!sid) continue;
        const snippet = typeof p.snippet === "string" ? p.snippet : null;
        if (snippet && !snippetBySource.has(sid)) {
          snippetBySource.set(sid, {
            snippet,
            url: sanitizeExternalUrl(p.source_url),
            title: typeof p.source_title === "string" ? p.source_title : null,
          });
        }
      }
    }
  }

  for (const cit of receipt?.citations || []) {
    const sid = cit.source_id || cit.title;
    const extra = snippetBySource.get(cit.source_id);
    byKey.set(sid, {
      sourceId: cit.source_id,
      title: cit.title || extra?.title || cit.source_id,
      url: sanitizeExternalUrl(cit.url) || extra?.url || null,
      timestamp: cit.timestamp || null,
      snippet: extra?.snippet || null,
    });
  }

  const verificationEntries = receipt?.evidence?.[0]?.verification || [];
  const hasFailedVerification = verificationEntries.some((v) => !v.passed);
  const hasSupportedClaims = verificationEntries.some(
    (v) => v.passed && Array.isArray(v.supported_claims) && v.supported_claims.length > 0
  );
  const sources = Array.from(byKey.values());

  let groundedByVerification: boolean | null = null;
  let statusNote = "";
  if (sources.length === 0 && !retrievalExecuted) {
    statusNote = "No retrieval component was executed for this request.";
  } else if (sources.length === 0 && retrievalExecuted) {
    groundedByVerification = false;
    statusNote =
      "Retrieval ran, but no supporting source passages were returned; response is ungrounded.";
  } else if (hasFailedVerification) {
    groundedByVerification = false;
    statusNote =
      "Retrieved sources are listed below, but verification checks did not confirm grounding.";
  } else if (
    hasSupportedClaims ||
    receipt?.verification_outcome === "verified" ||
    receipt?.verification_outcome === "partially_verified"
  ) {
    groundedByVerification = true;
    statusNote =
      "Retrieved sources shown separately from the model-generated response below.";
  } else {
    groundedByVerification = false;
    statusNote =
      "Sources were retrieved, but claims have not been independently verified against them.";
  }

  return {
    retrievalExecuted,
    sources,
    groundedByVerification,
    statusNote,
  };
}

export function formatVerificationSummary(
  receipt: Receipt | null | undefined,
  runStatus?: string
): VerificationSummary {
  const verificationList = receipt?.evidence?.[0]?.verification || [];
  const checks = verificationList.map((v) => ({
    nodeId: v.node_id,
    taskType: v.task_type,
    checks: v.checks || [],
    passed: Boolean(v.passed),
  }));

  const outcome = receipt?.verification_outcome || receipt?.validation_status;
  const checkNames = Array.from(new Set(checks.flatMap((c) => c.checks)));
  const isMock =
    (receipt?.simulated_model_calls ?? 0) > 0 ||
    outcome === "demo" ||
    receipt?.execution_mode === "demo_mock";

  if (runStatus === "failed" || outcome === "failed" || outcome === "timeout") {
    const failedNames = checks.filter((c) => !c.passed).flatMap((c) => c.checks);
    return {
      label: "Failed",
      tone: "failed",
      explanation:
        failedNames.length > 0
          ? `Verification failed on: ${failedNames.join(", ")}.`
          : receipt?.stop_reason
          ? `Execution stopped (${receipt.stop_reason.replace(/_/g, " ")}).`
          : "Execution or verification failed.",
      checks,
    };
  }

  if (outcome === "unsupported") {
    return {
      label: "Unsupported",
      tone: "unsupported",
      explanation:
        receipt?.limitations?.[0] ||
        "Required semantic capability (such as vision or speech understanding) is unavailable.",
      checks,
    };
  }

  if (outcome === "abstained" || runStatus === "abstained" || runStatus === "cancelled") {
    return {
      label: "Failed",
      tone: "failed",
      explanation:
        receipt?.stop_reason
          ? `Run ended without a verified result (${receipt.stop_reason.replace(/_/g, " ")}).`
          : "Run cancelled or abstained before passing verification.",
      checks,
    };
  }

  if (outcome === "verified") {
    return {
      label: "Verified",
      tone: "verified",
      explanation:
        checkNames.length > 0
          ? `Checked and passed: ${checkNames.join(", ")}.`
          : "All required verification checks passed.",
      checks,
    };
  }

  if (outcome === "partially_verified") {
    return {
      label: "Partially verified",
      tone: "partial",
      explanation:
        checkNames.length > 0
          ? `Partial checks passed (${checkNames.join(", ")}), without full independent grounding.`
          : "Only partial checks completed under fast/bounded policy.",
      checks,
    };
  }

  // Never report "Verified" for demo/mock or unverified answers
  return {
    label: "Unverified",
    tone: "unverified",
    explanation: isMock
      ? "Simulated local fallback executed; response was not independently verified against a live model."
      : checkNames.length > 0
      ? `Checks recorded (${checkNames.join(", ")}), but outcome remains unverified.`
      : "No independent verification gate verified the final response.",
    checks,
  };
}

export function formatPerformanceSummary(receipt: Receipt | null | undefined): PerformanceSummary {
  const latencyDisplay = receipt ? formatMs(receipt.elapsed_ms) : "—";
  const basis = receipt?.cost_basis || "unavailable";

  let costBasisLabel: PerformanceSummary["costBasisLabel"] = "Unavailable";
  if (basis === "metered" && receipt?.cost_usd !== null && receipt?.cost_usd !== undefined) {
    costBasisLabel = "Actual (provider metered)";
  } else if (basis === "estimated" && receipt?.cost_usd !== null && receipt?.cost_usd !== undefined) {
    costBasisLabel = "Estimated";
  }

  const costDisplay =
    costBasisLabel === "Unavailable" ? "Unavailable" : formatCost(receipt?.cost_usd);

  const liveCalls = receipt?.live_model_calls ?? 0;
  const simCalls = receipt?.simulated_model_calls ?? 0;
  const toolCalls = receipt?.tool_executions ?? 0;
  const isMockExecution =
    simCalls > 0 ||
    receipt?.verification_outcome === "demo" ||
    receipt?.execution_mode === "demo_mock" ||
    receipt?.execution_mode === "mixed";

  let executionModeLabel = "Live provider";
  if (liveCalls === 0 && simCalls === 0 && toolCalls > 0) {
    executionModeLabel = "Deterministic tool (0 LLM calls)";
  } else if (liveCalls > 0 && simCalls > 0) {
    executionModeLabel = "Mixed (live + simulated)";
  } else if (simCalls > 0 || receipt?.execution_mode === "demo_mock") {
    executionModeLabel = "Simulated local mock";
  }

  const mockNote = isMockExecution
    ? "Latency/cost reflect simulated local adapter execution for mock steps rather than an external LLM billing invoice."
    : null;

  const usage = receipt?.usage_summary;
  const tokensDisplay =
    usage && (usage.total_tokens ?? 0) > 0
      ? `${usage.prompt_tokens ?? 0} in / ${usage.completion_tokens ?? 0} out`
      : null;

  return {
    latencyDisplay,
    costDisplay,
    costBasisLabel,
    executionModeLabel,
    isMockExecution,
    mockNote,
    modelCallsDisplay: `${liveCalls} live · ${simCalls} sim · ${toolCalls} tools`,
    tokensDisplay,
    retriesCount: receipt?.retry_count ?? 0,
  };
}

export function extractAdvancedTraceSummary(run: Run, receipt: Receipt | null) {
  const deps = (run.plan?.dependencies || {}) as Record<string, unknown>;
  const analysis = (deps.analysis || {}) as Record<string, unknown>;
  const constraintsApplied = Array.isArray(deps.constraints_applied)
    ? (deps.constraints_applied as string[])
    : Array.isArray(analysis.constraints_applied)
    ? (analysis.constraints_applied as string[])
    : [];

  const chosenComponents =
    receipt?.executed_components?.length
      ? receipt.executed_components
      : receipt?.route || run.plan?.route || [];

  const skippedNodes = Object.values(run.results || {})
    .filter((r) => r.status === "skipped")
    .map((r) => r.node_id);

  const rejectedAlternatives: string[] = [];
  for (const c of constraintsApplied) {
    rejectedAlternatives.push(c);
  }
  for (const nid of skippedNodes) {
    const pn = run.plan?.nodes.find((n) => n.node_id === nid);
    rejectedAlternatives.push(
      pn ? `${componentLabel(pn.component)} (${nid.slice(0, 8)} skipped)` : `${nid} skipped`
    );
  }
  const omittedReason = deps.omitted_components || analysis.rejected_alternatives;
  if (Array.isArray(omittedReason)) {
    for (const item of omittedReason) rejectedAlternatives.push(String(item));
  }

  const providers = Array.from(
    new Set(
      Object.values(run.results || {})
        .map((r) => r.provider)
        .filter((p): p is string => Boolean(p))
    )
  );

  return {
    taskType: typeof analysis.task_type === "string" ? analysis.task_type : "unknown",
    complexity: typeof analysis.complexity === "string" ? analysis.complexity : "unknown",
    risk: typeof analysis.risk === "string" ? analysis.risk : "unknown",
    evidenceRequired:
      typeof analysis.evidence_required === "string" ? analysis.evidence_required : "moderate",
    modalities: Array.isArray(analysis.modalities)
      ? (analysis.modalities as string[])
      : ["text"],
    chosenComponents,
    rejectedAlternatives,
    providers,
    modelsUsed: receipt?.models_used || [],
    stopReason: receipt?.stop_reason || run.status,
    escalationRounds: receipt?.evidence?.[0]?.escalation_rounds ?? 0,
    retries: receipt?.retry_count ?? 0,
    budget: receipt?.budget_consumption || null,
  };
}

export function buildBenchmarkComparisonSummary(report: any): BenchmarkComparisonSummary {
  if (!report) {
    return {
      hasData: false,
      totalCases: 0,
      datasetVersion: "—",
      policyVersion: "—",
      executionProvenance: "unknown",
      liveCases: 0,
      mockCases: 0,
      baselineAccuracyPct: "—",
      adaptiveAccuracyPct: "—",
      baselineLatencyDisplay: "—",
      adaptiveLatencyDisplay: "—",
      baselineCostDisplay: "—",
      adaptiveCostDisplay: "—",
      baselineFailurePct: "—",
      adaptiveFailurePct: "—",
      wins: 0,
      ties: 0,
      losses: 0,
      ci95Display: null,
      statisticallySignificant: false,
      significanceNote: "Run the benchmark suite to inspect paired results.",
      plainLanguageSummary: "No benchmark report is currently loaded.",
    };
  }

  const b = report.baseline_summary ?? report.baseline ?? {};
  const a = report.adaptive_summary ?? report.adaptive ?? {};
  const c = report.comparison ?? {};

  const totalCases = Number(report.total_cases ?? a.total_cases ?? c.sample_size ?? 0);
  const datasetVersion = String(report.dataset_version ?? "unknown");
  const policyVersion = String(report.policy_version ?? "default");

  const liveCases = Number(a.live_case_count ?? 0);
  const mockCases = Number(a.mock_case_count ?? 0);
  let executionProvenance: BenchmarkComparisonSummary["executionProvenance"] = "unknown";
  if (liveCases > 0 && mockCases > 0) executionProvenance = "mixed";
  else if (liveCases > 0) executionProvenance = "live_only";
  else if (mockCases > 0) executionProvenance = "mock_only";

  const bAcc = typeof b.accuracy === "number" ? `${(b.accuracy * 100).toFixed(1)}%` : "—";
  const aAcc = typeof a.accuracy === "number" ? `${(a.accuracy * 100).toFixed(1)}%` : "—";
  const bLat = typeof b.p50_latency_ms === "number" ? `${b.p50_latency_ms.toFixed(1)} ms` : "—";
  const aLat = typeof a.p50_latency_ms === "number" ? `${a.p50_latency_ms.toFixed(1)} ms` : "—";
  const bCost = typeof b.mean_cost_usd === "number" ? `$${b.mean_cost_usd.toFixed(4)}` : "—";
  const aCost = typeof a.mean_cost_usd === "number" ? `$${a.mean_cost_usd.toFixed(4)}` : "—";
  const bFail = typeof b.failure_rate === "number" ? `${(b.failure_rate * 100).toFixed(1)}%` : "0.0%";
  const aFail = typeof a.failure_rate === "number" ? `${(a.failure_rate * 100).toFixed(1)}%` : "0.0%";

  const wins = Number(c.adaptive_wins ?? 0);
  const ties = Number(c.ties ?? 0);
  const losses = Number(c.losses ?? 0);

  const ci = Array.isArray(c.accuracy_delta_ci95) && c.accuracy_delta_ci95.length === 2
    ? c.accuracy_delta_ci95.map(Number)
    : null;
  const ci95Display = ci
    ? `[${(ci[0] * 100).toFixed(1)}%, ${(ci[1] * 100).toFixed(1)}%]`
    : null;

  const statisticallySignificant =
    typeof c.statistically_significant === "boolean"
      ? c.statistically_significant
      : Boolean(ci && totalCases >= 10 && (ci[0] > 0 || ci[1] < 0));
  let significanceNote = "Statistical significance was not computed (insufficient sample size).";
  if (ci) {
    if (totalCases < 10) {
      significanceNote = `Sample size (n=${totalCases}) is too small for reliable normal/t significance claims even though 95% CI is ${ci95Display}.`;
    } else if (ci[0] > 0) {
      significanceNote = `95% paired CI (${ci95Display}) lies strictly above 0, indicating a statistically reliable accuracy advantage under this test configuration.`;
    } else if (ci[1] < 0) {
      significanceNote = `95% paired CI (${ci95Display}) lies strictly below 0, indicating the fixed baseline outperformed adaptive on accuracy.`;
    } else {
      significanceNote = `95% paired CI (${ci95Display}) spans zero; accuracy difference is not statistically decisive.`;
    }
  }

  const provenanceText =
    executionProvenance === "mock_only"
      ? `All ${mockCases} cases used local mock/deterministic adapters (no live external LLM calls).`
      : executionProvenance === "live_only"
      ? `All ${liveCases} cases used live provider inference.`
      : executionProvenance === "mixed"
      ? `${liveCases} cases used live inference and ${mockCases} used mock/deterministic adapters.`
      : "Execution provenance breakdown unavailable.";

  const plainLanguageSummary = `Across ${totalCases} paired tasks (dataset v${datasetVersion}, policy ${policyVersion}), Adaptive NeuroRoute achieved ${aAcc} accuracy at ${aCost} mean cost and ${aLat} median latency, compared to ${bAcc} accuracy at ${bCost} mean cost and ${bLat} median latency for the Fixed Baseline. ${provenanceText}`;

  return {
    hasData: totalCases > 0,
    totalCases,
    datasetVersion,
    policyVersion,
    executionProvenance,
    liveCases,
    mockCases,
    baselineAccuracyPct: bAcc,
    adaptiveAccuracyPct: aAcc,
    baselineLatencyDisplay: bLat,
    adaptiveLatencyDisplay: aLat,
    baselineCostDisplay: bCost,
    adaptiveCostDisplay: aCost,
    baselineFailurePct: bFail,
    adaptiveFailurePct: aFail,
    wins,
    ties,
    losses,
    ci95Display,
    statisticallySignificant,
    significanceNote,
    plainLanguageSummary,
  };
}
