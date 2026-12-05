import type { Plan, Receipt, Run, RunEvent } from "@/types";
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
  filename?: string | null;
  url: string | null;
  timestamp: string | null;
  snippet: string | null;
  pageNumbers?: number[];
  chunkIds?: string[];
  similarityScore?: number | null;
  similarityMetric?: string | null;
  supportsAnswer?: "supported" | "unconfirmed" | "unsupported";
}

export interface EvidenceSummary {
  retrievalExecuted: boolean;
  retrievalError: string | null;
  unsupportedByDocuments: boolean;
  sources: EvidenceSourceItem[];
  groundedByVerification: boolean | null;
  statusNote: string;
}

export interface PerformanceSummary {
  latencyDisplay: string;
  costDisplay: string;
  costBasisLabel: "Actual (provider metered)" | "Estimated" | "Unavailable";
  tokenUsageBasisLabel: "Provider-reported" | "Estimated" | "Simulated" | "Mixed" | "Unavailable";
  latencyBasisLabel:
    | "Live provider timing"
    | "Local deterministic timing"
    | "Simulated local execution"
    | "Mixed live + simulated"
    | "Unavailable";
  executionModeLabel: string;
  isMockExecution: boolean;
  mockNote: string | null;
  modelCallsDisplay: string;
  tokensDisplay: string | null;
  retrievalQueries: number;
  retrievedSourcesCount: number;
  retriesCount: number;
}

export interface BenchmarkComparisonSummary {
  hasData: boolean;
  totalCases: number;
  evaluatedPairs: number;
  missingOrFailedPairs: number;
  datasetVersion: string;
  policyVersion: string;
  executionProvenance: "live_only" | "mock_only" | "mixed" | "deterministic_only" | "unknown";
  liveCases: number;
  mockCases: number;
  deterministicCases: number;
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
  smallSample: boolean;
  sampleSizeWarning: string | null;
  provenanceLimitationNote: string;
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

export interface DecisionTrailItem {
  label: string;
  detail: string;
}

export function buildRouteExplanation(
  plan: Plan | null | undefined,
  receipt: Receipt | null | undefined,
  events: RunEvent[] = []
): string {
  const analysis = (plan?.dependencies?.analysis || {}) as Record<string, unknown>;
  const rawRationale = typeof analysis.rationale === "string" ? analysis.rationale.trim() : "";

  const executed = receipt?.executed_components?.length
    ? receipt.executed_components
    : [];
  const planned = receipt?.route?.length ? receipt.route : plan?.route || [];
  const effectiveRoute = executed.length > 0 ? executed : planned;

  const parts: string[] = [];

  // Never repeat a stale planner claim that contradicts what actually ran
  const contradictsCalc =
    /calculator/i.test(rawRationale) && !effectiveRoute.includes("calculator");
  const contradictsRetrieval =
    /retrieval selected/i.test(rawRationale) &&
    !effectiveRoute.some((c) => c.includes("retrieval"));

  if (rawRationale && !contradictsCalc && !contradictsRetrieval) {
    parts.push(rawRationale);
  } else {
    const nodeReasons = (plan?.dependencies?.node_reasons || {}) as Record<string, string>;
    const reasons = Object.values(nodeReasons).filter((r) => typeof r === "string" && r.trim());
    if (reasons.length > 0 && !contradictsCalc && !contradictsRetrieval) {
      parts.push(reasons.join(" "));
    } else if (effectiveRoute.length > 0) {
      parts.push(
        `Executed ${effectiveRoute.map(componentLabel).join(" → ")} from allowlisted components.`
      );
    }
  }

  const escFromReceipt =
    receipt?.escalation_history?.length ??
    receipt?.evidence?.[0]?.escalation_rounds ??
    0;
  const escEvents = events.filter((e) => e.event_type === "escalation.triggered");
  const escCount = Math.max(escFromReceipt, escEvents.length);

  const abstainedEvent = events.find((e) => e.event_type === "run.abstained");
  const stopReason =
    receipt?.stop_reason ||
    (typeof abstainedEvent?.payload?.stop_reason === "string"
      ? abstainedEvent.payload.stop_reason
      : "");
  const verifOutcome = receipt?.verification_outcome || receipt?.validation_status || "";

  if (escCount > 0) {
    if (stopReason === "budget_exhausted" || verifOutcome === "failed") {
      parts.push(
        `Verification failed; recovery was attempted within the configured budget (${escCount} round${escCount === 1 ? "" : "s"}).`
      );
    } else {
      parts.push(
        `Verification flagged an issue; bounded recovery ran (${escCount} round${escCount === 1 ? "" : "s"}).`
      );
    }
  }

  if (stopReason === "budget_exhausted") {
    parts.push("Execution stopped because the remaining budget was insufficient.");
  } else if (stopReason === "max_escalations_reached") {
    parts.push("Execution stopped after reaching the maximum recovery limit.");
  } else if (stopReason === "escalation_incomplete" || stopReason === "no_progress_repeated") {
    parts.push("Execution stopped because bounded recovery did not resolve the failure (escalation_incomplete).");
  } else if (stopReason === "global_timeout") {
    parts.push("Execution stopped because the global timeout limit was reached.");
  } else if (stopReason === "cancelled_by_user") {
    parts.push("Execution stopped cleanly after user cancellation.");
  } else if (verifOutcome === "failed" && escCount === 0) {
    parts.push("Verification checks failed before completion.");
  }

  return parts.length > 0
    ? parts.join(" ")
    : "No planner rationale was recorded for this run.";
}

export function extractDecisionTrail(
  plan: Plan | null | undefined,
  receipt: Receipt | null | undefined,
  events: RunEvent[] = []
): DecisionTrailItem[] {
  const items: DecisionTrailItem[] = [];
  const analysis = (plan?.dependencies?.analysis || {}) as Record<string, unknown>;
  const taskType = typeof analysis.task_type === "string" ? analysis.task_type : null;
  const risk = typeof analysis.risk === "string" ? analysis.risk : null;
  const complexity = typeof analysis.complexity === "string" ? analysis.complexity : null;

  if (taskType || complexity || risk) {
    items.push({
      label: "Triage signals",
      detail: [
        taskType ? taskType.replace(/_/g, " ") : null,
        complexity ? `${complexity} complexity` : null,
        risk ? `${risk} risk` : null,
      ]
        .filter(Boolean)
        .join(" · "),
    });
  }

  const executed = receipt?.executed_components?.length
    ? receipt.executed_components
    : receipt?.route || plan?.route || [];
  if (executed.length > 0) {
    items.push({
      label: "Observable actions",
      detail: executed.map(componentLabel).join(" → "),
    });
  }

  const citationsCount = receipt?.citations?.length ?? 0;
  const retrievalRan = executed.some((c) => c.includes("retrieval"));
  if (retrievalRan) {
    items.push({
      label: "Evidence",
      detail:
        citationsCount > 0
          ? `${citationsCount} retrieved source(s) attached`
          : "Retrieval ran; no matching passages returned",
    });
  }

  const verifOutcome = receipt?.verification_outcome || receipt?.validation_status;
  if (verifOutcome) {
    items.push({
      label: "Verification",
      detail: `${verifOutcome.replace(/_/g, " ")}${receipt?.stop_reason ? ` (stop: ${receipt.stop_reason})` : ""}`,
    });
  } else if (events.some((e) => e.event_type === "run.abstained")) {
    items.push({
      label: "Stopping decision",
      detail: "Abstained within guardrails",
    });
  }

  return items;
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

  const retrievalNodeIds = new Set(
    planNodes
      .filter((n) => n.component_type === "retrieval" || n.component.includes("retrieval"))
      .map((n) => n.node_id)
  );
  let retrievalError: string | null = null;
  for (const [nid, res] of Object.entries(allResults)) {
    const isRetNode = retrievalNodeIds.has(nid) || nid.startsWith("ret");
    if (isRetNode && res?.status === "failed" && res.error) {
      retrievalError = res.error;
      break;
    }
  }

  // Collect passage snippets indexed by source_id
  const snippetBySource = new Map<
    string,
    {
      snippet: string;
      url: string | null;
      title: string | null;
      filename: string | null;
      pageNumbers: number[];
      chunkIds: string[];
      similarityScore: number | null;
      similarityMetric: string | null;
    }
  >();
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
        const pageNum = typeof p.page_number === "number" && p.page_number > 0 ? p.page_number : null;
        const chunkId = typeof p.chunk_id === "string" && p.chunk_id ? p.chunk_id : null;
        const simScore = typeof p.similarity_score === "number" ? p.similarity_score : null;
        const simMetric = typeof p.similarity_metric === "string" ? p.similarity_metric : null;

        const prev = snippetBySource.get(sid);
        if (!prev) {
          if (snippet) {
            snippetBySource.set(sid, {
              snippet,
              url: sanitizeExternalUrl(p.source_url),
              title: typeof p.source_title === "string" ? p.source_title : null,
              filename: typeof p.filename === "string" ? p.filename : null,
              pageNumbers: pageNum !== null ? [pageNum] : [],
              chunkIds: chunkId !== null ? [chunkId] : [],
              similarityScore: simScore,
              similarityMetric: simMetric,
            });
          }
        } else {
          if (pageNum !== null && !prev.pageNumbers.includes(pageNum)) {
            prev.pageNumbers.push(pageNum);
          }
          if (chunkId !== null && !prev.chunkIds.includes(chunkId)) {
            prev.chunkIds.push(chunkId);
          }
          if (simScore !== null && (prev.similarityScore === null || simScore > prev.similarityScore)) {
            prev.similarityScore = simScore;
            prev.similarityMetric = simMetric;
          }
        }
      }
    }
  }

  for (const cit of receipt?.citations || []) {
    const sid = cit.source_id || cit.title;
    const extra = snippetBySource.get(cit.source_id);
    const citPages = Array.isArray(cit.page_numbers) ? cit.page_numbers : [];
    const citChunks = Array.isArray(cit.chunk_ids) ? cit.chunk_ids : [];
    byKey.set(sid, {
      sourceId: cit.source_id,
      title: cit.title || extra?.title || cit.source_id,
      filename: cit.filename || extra?.filename || null,
      url: sanitizeExternalUrl(cit.url) || extra?.url || null,
      timestamp: cit.timestamp || null,
      snippet: extra?.snippet || null,
      pageNumbers: citPages.length > 0 ? citPages : extra?.pageNumbers || [],
      chunkIds: citChunks.length > 0 ? citChunks : extra?.chunkIds || [],
      similarityScore: extra?.similarityScore ?? null,
      similarityMetric: extra?.similarityMetric ?? null,
    });
  }

  const verificationEntries = receipt?.evidence?.[0]?.verification || [];
  const hasFailedVerification = verificationEntries.some((v) => !v.passed);
  const hasSupportedClaims = verificationEntries.some(
    (v) => v.passed && Array.isArray(v.supported_claims) && v.supported_claims.length > 0
  );
  const answerLower = (receipt?.answer || "").toLowerCase();
  const supportedClaimsText = verificationEntries
    .flatMap((v) => (Array.isArray(v.supported_claims) ? v.supported_claims : []))
    .join(" ")
    .toLowerCase();

  let groundedByVerification: boolean | null = null;
  let statusNote = "";
  const unsupportedByDocuments =
    receipt?.stop_reason === "abstained_insufficient_evidence" ||
    receipt?.verification_outcome === "abstained" ||
    (retrievalExecuted &&
      verificationEntries.some((v) =>
        Array.isArray(v.evidence)
          ? (v.evidence as Array<Record<string, unknown>>).some(
              (ev) =>
                (ev.check === "document_grounding" || ev.check === "source_support") &&
                (ev.status === "unsupported" || ev.status === "failed" || ev.passed === false)
            )
          : false
      ));

  const rawSources = Array.from(byKey.values());
  if (retrievalError) {
    groundedByVerification = false;
    statusNote = `Vector retrieval failed (${retrievalError}); claims cannot be treated as document-grounded.`;
  } else if (rawSources.length === 0 && !retrievalExecuted) {
    statusNote = "No retrieval component was executed for this request.";
  } else if (rawSources.length === 0 && retrievalExecuted) {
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
      "Document-derived statements are traced to the retrieved passages marked below.";
  } else {
    groundedByVerification = false;
    statusNote =
      "Sources were retrieved, but claims have not been independently verified against them.";
  }

  const sources: EvidenceSourceItem[] = rawSources.map((src) => {
    let supportsAnswer: "supported" | "unconfirmed" | "unsupported" = "unconfirmed";
    if (hasFailedVerification || unsupportedByDocuments || retrievalError) {
      supportsAnswer = "unsupported";
    } else if (groundedByVerification === true) {
      const snippetWords = (src.snippet || "")
        .toLowerCase()
        .split(/[^a-z0-9]+/)
        .filter((w) => w.length >= 5);
      const overlapsAnswerOrClaims =
        snippetWords.length === 0 ||
        snippetWords.some((w) => answerLower.includes(w) || supportedClaimsText.includes(w));
      supportsAnswer = overlapsAnswerOrClaims ? "supported" : "unconfirmed";
    }
    return { ...src, supportsAnswer };
  });

  return {
    retrievalExecuted,
    retrievalError,
    unsupportedByDocuments,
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
  const passedCheckNames: string[] = [];
  const inconclusiveCheckNames: string[] = [];
  const unsupportedCheckNames: string[] = [];

  for (const v of verificationList) {
    const evList = Array.isArray(v.evidence)
      ? (v.evidence as Array<Record<string, unknown>>)
      : [];
    if (evList.length > 0) {
      for (const item of evList) {
        const name = typeof item.check === "string" ? item.check : "";
        if (!name) continue;
        const st = typeof item.status === "string" ? item.status : item.passed ? "passed" : "failed";
        if (st === "inconclusive") {
          inconclusiveCheckNames.push(name);
        } else if (st === "unsupported") {
          unsupportedCheckNames.push(name);
        } else if (st === "passed") {
          passedCheckNames.push(name);
        }
      }
    } else if (v.passed) {
      passedCheckNames.push(...(v.checks || []));
    }
  }

  const checkNames = Array.from(new Set(passedCheckNames.length > 0 ? passedCheckNames : checks.flatMap((c) => c.checks)));
  const uniqueInconclusive = Array.from(new Set(inconclusiveCheckNames));
  const uniqueUnsupported = Array.from(new Set(unsupportedCheckNames));
  const isMock =
    (receipt?.simulated_model_calls ?? 0) > 0 ||
    outcome === "demo" ||
    receipt?.execution_mode === "demo_mock";

  if (runStatus === "failed" || outcome === "failed" || outcome === "timeout") {
    const failedEvidenceNames = Array.from(
      new Set(
        verificationList.flatMap((v) =>
          (Array.isArray(v.evidence) ? (v.evidence as Array<Record<string, unknown>>) : [])
            .filter((item) => item.status === "failed" || item.passed === false)
            .map((item) => (typeof item.check === "string" ? item.check : ""))
            .filter(Boolean)
        )
      )
    );
    const failedNames =
      failedEvidenceNames.length > 0
        ? failedEvidenceNames
        : checks.filter((c) => !c.passed).flatMap((c) => c.checks);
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

  const taskOutcome = receipt?.evidence?.[0]?.task_outcome;

  if (outcome === "partially_verified" || (outcome === "verified" && uniqueInconclusive.length > 0)) {
    const parts: string[] = [];
    if (checkNames.length > 0) parts.push(`Passed: ${checkNames.join(", ")}.`);
    if (uniqueInconclusive.length > 0) parts.push(`Inconclusive: ${uniqueInconclusive.join(", ")}.`);
    if (uniqueUnsupported.length > 0) parts.push(`Unsupported: ${uniqueUnsupported.join(", ")}.`);
    if (taskOutcome === "partial_success") {
      parts.push("Task coverage was only partially supported by retrieved evidence.");
    }
    return {
      label: "Partially verified",
      tone: "partial",
      explanation:
        parts.length > 0
          ? parts.join(" ")
          : "Only partial checks completed under fast/bounded policy.",
      checks,
    };
  }

  if (outcome === "verified") {
    const baseMsg =
      checkNames.length > 0
        ? `Checked and passed: ${checkNames.join(", ")}.`
        : "All required verification checks passed.";
    const note =
      uniqueUnsupported.length > 0
        ? ` (Unsupported checks: ${uniqueUnsupported.join(", ")}.)`
        : "";
    return {
      label: "Verified",
      tone: "verified",
      explanation: baseMsg + note,
      checks,
    };
  }

  // Never report "Verified" for demo/mock or unverified answers
  return {
    label: "Unverified",
    tone: "unverified",
    explanation: isMock
      ? taskOutcome === "partial_success"
        ? "Simulated local fallback executed with partial evidence/scope; not independently verified against a live model."
        : "Simulated local fallback executed; response was not independently verified against a live model."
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

  let executionModeLabel =
    receipt?.execution_mode === "live_gemini_multimodal"
      ? "Live provider (multimodal inlineData)"
      : receipt?.execution_mode?.endsWith("_error")
      ? "Live provider error"
      : "Live provider";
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

  let tokenUsageBasisLabel: PerformanceSummary["tokenUsageBasisLabel"] = "Unavailable";
  if (usage?.token_usage_basis === "provider_reported") {
    tokenUsageBasisLabel = "Provider-reported";
  } else if (usage?.token_usage_basis === "estimated") {
    tokenUsageBasisLabel = "Estimated";
  } else if (usage?.token_usage_basis === "simulated") {
    tokenUsageBasisLabel = "Simulated";
  } else if (usage?.token_usage_basis === "mixed") {
    tokenUsageBasisLabel = "Mixed";
  } else if (isMockExecution && (usage?.total_tokens ?? 0) > 0) {
    tokenUsageBasisLabel = "Simulated";
  } else if ((usage?.total_tokens ?? 0) > 0) {
    tokenUsageBasisLabel = basis === "metered" ? "Provider-reported" : "Estimated";
  }

  let latencyBasisLabel: PerformanceSummary["latencyBasisLabel"] = "Unavailable";
  const rawExecMode = receipt?.execution_mode || "";
  if (usage?.latency_basis === "measured_live_provider") {
    latencyBasisLabel = "Live provider timing";
  } else if (usage?.latency_basis === "measured_local_deterministic") {
    latencyBasisLabel = "Local deterministic timing";
  } else if (usage?.latency_basis === "simulated_mock") {
    latencyBasisLabel = "Simulated local execution";
  } else if (usage?.latency_basis === "mixed") {
    latencyBasisLabel = "Mixed live + simulated";
  } else if (rawExecMode === "live_gemini" || rawExecMode === "live_gemini_multimodal" || rawExecMode === "live_hf") {
    latencyBasisLabel = "Live provider timing";
  } else if (rawExecMode === "deterministic") {
    latencyBasisLabel = "Local deterministic timing";
  } else if (rawExecMode === "demo_mock") {
    latencyBasisLabel = "Simulated local execution";
  } else if (rawExecMode === "mixed") {
    latencyBasisLabel = "Mixed live + simulated";
  }

  const retrievalQueries = usage?.retrieval_queries ?? 0;
  const retrievedSourcesCount = Array.isArray(usage?.retrieved_source_ids)
    ? usage.retrieved_source_ids.length
    : 0;

  return {
    latencyDisplay,
    costDisplay,
    costBasisLabel,
    tokenUsageBasisLabel,
    latencyBasisLabel,
    executionModeLabel,
    isMockExecution,
    mockNote,
    modelCallsDisplay: `${liveCalls} live · ${simCalls} sim · ${toolCalls} tools`,
    tokensDisplay,
    retrievalQueries,
    retrievedSourcesCount,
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

export function buildBenchmarkComparisonSummary(
  report: import("../types").BenchmarkReportData | null | undefined
): BenchmarkComparisonSummary {
  if (!report) {
    return {
      hasData: false,
      totalCases: 0,
      evaluatedPairs: 0,
      missingOrFailedPairs: 0,
      datasetVersion: "—",
      policyVersion: "—",
      executionProvenance: "unknown",
      liveCases: 0,
      mockCases: 0,
      deterministicCases: 0,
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
      smallSample: false,
      sampleSizeWarning: null,
      provenanceLimitationNote: "Run the benchmark suite to inspect paired results.",
      significanceNote: "Run the benchmark suite to inspect paired results.",
      plainLanguageSummary: "No benchmark report is currently loaded.",
    };
  }

  const b = report.baseline_summary ?? report.baseline ?? {};
  const a = report.adaptive_summary ?? report.adaptive ?? {};
  const c = report.comparison ?? {};
  const execSummary = report.execution_mode_summary ?? {};

  const totalCases = Number(report.total_cases ?? a.total_cases ?? c.sample_size ?? 0);
  const evaluatedPairs = Number(c.evaluated_pairs ?? totalCases);
  const missingOrFailedPairs = Number(c.missing_or_failed_pairs ?? 0);
  const datasetVersion = String(report.dataset_version ?? "unknown");
  const policyVersion = String(report.policy_version ?? "default");

  const liveCases = Number(a.live_case_count ?? execSummary.live_cases ?? 0);
  const mockCases = Number(a.mock_case_count ?? execSummary.mock_cases ?? 0);
  const deterministicCases = Number(
    a.deterministic_case_count ?? execSummary.deterministic_cases ?? 0
  );
  let executionProvenance: BenchmarkComparisonSummary["executionProvenance"] = "unknown";
  if (liveCases > 0 && (mockCases > 0 || deterministicCases > 0)) executionProvenance = "mixed";
  else if (liveCases > 0) executionProvenance = "live_only";
  else if (mockCases > 0) executionProvenance = "mock_only";
  else if (deterministicCases > 0) executionProvenance = "deterministic_only";

  const bAcc = typeof b.accuracy === "number" ? `${(b.accuracy * 100).toFixed(1)}%` : "N/A";
  const aAcc = typeof a.accuracy === "number" ? `${(a.accuracy * 100).toFixed(1)}%` : "N/A";
  const bLat = typeof b.p50_latency_ms === "number" ? `${b.p50_latency_ms.toFixed(1)} ms` : "N/A";
  const aLat = typeof a.p50_latency_ms === "number" ? `${a.p50_latency_ms.toFixed(1)} ms` : "N/A";
  const bCost = typeof b.mean_cost_usd === "number" ? `$${b.mean_cost_usd.toFixed(4)}` : "N/A";
  const aCost = typeof a.mean_cost_usd === "number" ? `$${a.mean_cost_usd.toFixed(4)}` : "N/A";
  const bFail = typeof b.failure_rate === "number" ? `${(b.failure_rate * 100).toFixed(1)}%` : "N/A";
  const aFail = typeof a.failure_rate === "number" ? `${(a.failure_rate * 100).toFixed(1)}%` : "N/A";

  const wins = Number(c.adaptive_wins ?? 0);
  const ties = Number(c.ties ?? 0);
  const losses = Number(c.losses ?? 0);

  const bootCi =
    Array.isArray(c.accuracy_delta_bootstrap_ci95) && c.accuracy_delta_bootstrap_ci95.length === 2
      ? c.accuracy_delta_bootstrap_ci95.map(Number)
      : null;
  const studentCi =
    Array.isArray(c.accuracy_delta_ci95) && c.accuracy_delta_ci95.length === 2
      ? c.accuracy_delta_ci95.map(Number)
      : null;
  const ci = bootCi ?? studentCi;
  const ci95Display = ci
    ? `[${(ci[0] * 100).toFixed(1)}%, ${(ci[1] * 100).toFixed(1)}%]`
    : null;

  const smallSample = Boolean(c.small_sample ?? execSummary.small_sample ?? evaluatedPairs < 10);
  const sampleSizeWarning =
    typeof execSummary.sample_size_warning === "string"
      ? execSummary.sample_size_warning
      : smallSample
      ? `Small sample size (n=${evaluatedPairs}): treat results as preliminary; avoid strong statistical conclusions.`
      : null;

  const statisticallySignificant =
    typeof c.statistically_significant === "boolean"
      ? c.statistically_significant
      : Boolean(ci && evaluatedPairs >= 10 && (ci[0] > 0 || ci[1] < 0));
  let significanceNote =
    typeof c.sample_size_note === "string"
      ? c.sample_size_note
      : "Statistical significance was not computed (insufficient sample size).";
  if (ci) {
    if (evaluatedPairs < 10) {
      significanceNote = `Sample size (n=${evaluatedPairs}) is too small for reliable statistical conclusions even though 95% CI is ${ci95Display}.`;
    } else if (ci[0] > 0) {
      significanceNote = `95% paired CI (${ci95Display}) lies strictly above 0, indicating a statistically reliable accuracy advantage under this test configuration.`;
    } else if (ci[1] < 0) {
      significanceNote = `95% paired CI (${ci95Display}) lies strictly below 0, indicating the fixed baseline outperformed adaptive on accuracy.`;
    } else {
      significanceNote = `95% paired CI (${ci95Display}) spans zero; accuracy difference is not statistically decisive.`;
    }
  }

  const provenanceLimitationNote =
    typeof execSummary.limitation_note === "string" && execSummary.limitation_note
      ? execSummary.limitation_note
      : executionProvenance === "mock_only"
      ? `Mock/local evaluation (${mockCases} mock cases): estimated mock costs do not represent actual provider billing.`
      : executionProvenance === "live_only"
      ? `All ${liveCases} cases used live provider inference.`
      : executionProvenance === "mixed"
      ? deterministicCases > 0
        ? `${liveCases} cases used live inference, ${deterministicCases} deterministic (0-LLM), and ${mockCases} used mock adapters (mock costs are estimates, not actual provider billing).`
        : `${liveCases} cases used live inference and ${mockCases} used mock/deterministic adapters (mock costs are estimates, not actual provider billing).`
      : executionProvenance === "deterministic_only"
      ? `All ${deterministicCases} cases used deterministic 0-LLM tools.`
      : "Execution provenance breakdown unavailable.";

  const plainLanguageSummary = `Across ${totalCases} paired tasks (dataset v${datasetVersion}, policy ${policyVersion}), Adaptive NeuroRoute achieved ${aAcc} accuracy at ${aCost} mean cost and ${aLat} median latency, compared to ${bAcc} accuracy at ${bCost} mean cost and ${bLat} median latency for the Fixed Baseline. ${provenanceLimitationNote}`;

  return {
    hasData: totalCases > 0,
    totalCases,
    evaluatedPairs,
    missingOrFailedPairs,
    datasetVersion,
    policyVersion,
    executionProvenance,
    liveCases,
    mockCases,
    deterministicCases,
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
    smallSample,
    sampleSizeWarning,
    provenanceLimitationNote,
    significanceNote,
    plainLanguageSummary,
  };
}
