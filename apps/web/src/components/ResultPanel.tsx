"use client";

import React, { useState } from "react";
import {
  AlertCircle,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Clock,
  Copy,
  Database,
  DollarSign,
  ExternalLink,
  GitBranch,
  Info,
  ShieldAlert,
  ShieldCheck,
  Terminal,
  XCircle,
} from "lucide-react";
import {
  buildRouteExplanation,
  copyTextToClipboard,
  extractAdvancedTraceSummary,
  extractDecisionTrail,
  extractEvidenceSummary,
  formatPerformanceSummary,
  formatVerificationSummary,
} from "@/lib/presentation";
import { componentLabel, cn, taskTypeLabel } from "@/lib/utils";
import type { Receipt, Run, RunEvent } from "@/types";
import MarkdownRenderer from "@/components/MarkdownRenderer";
import TracePanel from "@/components/TracePanel";

interface ResultPanelProps {
  run: Run;
  receipt: Receipt;
  events: RunEvent[];
}

function verificationBadgeClasses(tone: string): string {
  switch (tone) {
    case "verified":
      return "bg-emerald-50 text-emerald-700 border-emerald-200";
    case "partial":
      return "bg-amber-50 text-amber-800 border-amber-200";
    case "failed":
      return "bg-rose-50 text-rose-700 border-rose-200";
    case "unsupported":
      return "bg-zinc-100 text-zinc-800 border-zinc-300";
    default:
      return "bg-zinc-100 text-zinc-700 border-zinc-300";
  }
}

function VerificationIcon({ tone }: { tone: string }) {
  switch (tone) {
    case "verified":
      return <ShieldCheck className="w-4 h-4 text-emerald-600 shrink-0" />;
    case "partial":
      return <ShieldAlert className="w-4 h-4 text-amber-600 shrink-0" />;
    case "failed":
      return <XCircle className="w-4 h-4 text-rose-600 shrink-0" />;
    default:
      return <Info className="w-4 h-4 text-zinc-600 shrink-0" />;
  }
}

export default function ResultPanel({ run, receipt, events }: ResultPanelProps) {
  const [copied, setCopied] = useState(false);
  const [copyError, setCopyError] = useState<string | null>(null);
  const [showAdvanced, setShowAdvanced] = useState(false);

  const answerText = receipt.answer?.trim() || "";
  const routeWhy = buildRouteExplanation(run.plan, receipt, events);
  const decisionTrail = extractDecisionTrail(run.plan, receipt, events);
  const evidence = extractEvidenceSummary(run, receipt);
  const verification = formatVerificationSummary(receipt, run.status);
  const perf = formatPerformanceSummary(receipt);
  const traceSummary = extractAdvancedTraceSummary(run, receipt);

  const handleCopy = async () => {
    setCopyError(null);
    const res = await copyTextToClipboard(answerText);
    if (res.ok) {
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } else {
      setCopyError(res.error || "Unable to copy");
    }
  };

  return (
    <div className="space-y-4">
      <div className="nr-fade-slide-in nr-card-surface bg-white rounded-2xl border border-zinc-200 overflow-hidden divide-y divide-zinc-200">
        {/* 1. ANSWER */}
        <section aria-labelledby="section-answer" className="p-5 sm:p-6 space-y-3.5 bg-white">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2.5">
              <span
                className="w-6 h-6 rounded-lg bg-zinc-950 text-white flex items-center justify-center shadow-2xs shrink-0"
                aria-hidden="true"
              >
                <span className="w-1.5 h-1.5 rounded-full bg-emerald-400" />
              </span>
              <h2
                id="section-answer"
                className="text-xs font-bold text-zinc-700 uppercase tracking-[0.08em]"
              >
                1. Answer
              </h2>
            </div>
            <div className="flex items-center gap-2">
              {answerText && (
                <button
                  type="button"
                  onClick={handleCopy}
                  aria-label="Copy answer"
                  className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-200 bg-zinc-50 px-2.5 py-1 text-xs font-medium text-zinc-700 hover:bg-zinc-100 hover:text-zinc-950 transition-all active:scale-[0.98] motion-reduce:active:scale-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-zinc-900"
                >
                  {copied ? (
                    <>
                      <Check className="w-3.5 h-3.5 text-emerald-600" />
                      <span className="text-emerald-700">Copied</span>
                    </>
                  ) : (
                    <>
                      <Copy className="w-3.5 h-3.5" />
                      <span>Copy</span>
                    </>
                  )}
                </button>
              )}
              <span
                className={cn(
                  "px-2.5 py-1 rounded-full text-[11px] font-semibold border",
                  verificationBadgeClasses(verification.tone)
                )}
              >
                {verification.label}
              </span>
            </div>
          </div>

          {copyError && <p className="text-xs text-rose-600">{copyError}</p>}

          {answerText ? (
            <div className="pt-0.5 pl-0 sm:pl-8">
              <MarkdownRenderer content={answerText} />
            </div>
          ) : (
            <div className="rounded-xl border border-zinc-200 bg-zinc-50 p-4 text-sm text-zinc-600 flex items-center gap-2.5">
              <AlertCircle className="w-4 h-4 text-zinc-500 shrink-0" />
              <span>
                No final answer was produced (status: <strong>{run.status}</strong>).
              </span>
            </div>
          )}
        </section>

        {/* 2. WHY THIS ROUTE? */}
        <section aria-labelledby="section-why-route" className="p-5 sm:px-6 bg-zinc-50 space-y-2">
          <div className="flex items-center gap-2">
            <GitBranch className="w-3.5 h-3.5 text-zinc-700" />
            <h3
              id="section-why-route"
              className="text-xs font-bold text-zinc-500 uppercase tracking-wider"
            >
              2. Why This Route?
            </h3>
          </div>
          <p className="text-sm text-zinc-800 leading-relaxed">{routeWhy}</p>
          {decisionTrail.length > 0 && (
            <dl className="grid grid-cols-1 sm:grid-cols-2 gap-2 pt-1.5 text-xs">
              {decisionTrail.map((item) => (
                <div
                  key={item.label}
                  className="rounded-lg border border-zinc-200/80 bg-white px-2.5 py-1.5"
                >
                  <dt className="text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
                    {item.label}
                  </dt>
                  <dd className="text-zinc-800 mt-0.5 break-words">{item.detail}</dd>
                </div>
              ))}
            </dl>
          )}
        </section>

        {/* 3. EVIDENCE */}
        <section aria-labelledby="section-evidence" className="p-5 sm:px-6 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Database className="w-3.5 h-3.5 text-zinc-700" />
              <h3
                id="section-evidence"
                className="text-xs font-bold text-zinc-500 uppercase tracking-wider"
              >
                3. Evidence
              </h3>
            </div>
            <span
              className={cn(
                "px-2 py-0.5 rounded-full border text-[11px] font-medium",
                evidence.groundedByVerification === true
                  ? "bg-emerald-50 text-emerald-700 border-emerald-200"
                  : "bg-zinc-100 text-zinc-700 border-zinc-200"
              )}
            >
              {evidence.sources.length === 0
                ? evidence.retrievalExecuted
                  ? "Retrieval empty"
                  : "No retrieval used"
                : evidence.groundedByVerification
                ? `${evidence.sources.length} retrieved source(s) · checked`
                : `${evidence.sources.length} retrieved source(s) · unconfirmed`}
            </span>
          </div>

          <p className="text-xs text-zinc-600">{evidence.statusNote}</p>

          {evidence.retrievalError && (
            <div className="rounded-xl border border-rose-200 bg-rose-50 px-3.5 py-2.5 text-xs text-rose-900">
              <strong>Vector Retrieval Error:</strong> {evidence.retrievalError}
            </div>
          )}

          {!evidence.retrievalError && evidence.unsupportedByDocuments && (
            <div className="rounded-xl border border-amber-200 bg-amber-50 px-3.5 py-2.5 text-xs text-amber-950">
              <strong>Unsupported by Documents:</strong> Available retrieved passages did not sufficiently support this question; unsupported claims were withheld.
            </div>
          )}

          {evidence.sources.length > 0 && (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5 pt-1">
              {evidence.sources.map((src, i) => (
                <div
                  key={`${src.sourceId}-${i}`}
                  className="rounded-xl border border-zinc-200 bg-zinc-50 hover:bg-white p-3.5 space-y-2 transition-colors"
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <div className="flex flex-wrap items-center gap-1.5 mb-1">
                        <span
                          className={cn(
                            "text-[10px] font-semibold uppercase tracking-wider px-1.5 py-0.5 rounded border",
                            src.supportsAnswer === "supported"
                              ? "bg-emerald-50 text-emerald-700 border-emerald-200"
                              : src.supportsAnswer === "unsupported"
                              ? "bg-rose-50 text-rose-700 border-rose-200"
                              : "bg-white text-zinc-600 border-zinc-200"
                          )}
                        >
                          {src.supportsAnswer === "supported"
                            ? "Supports Answer"
                            : src.supportsAnswer === "unsupported"
                            ? "Not Grounded"
                            : "Retrieved · Unconfirmed"}
                        </span>
                        {typeof src.similarityScore === "number" && (
                          <span className="text-[10px] font-mono text-emerald-700 bg-emerald-50/70 border border-emerald-200/80 px-1.5 py-0.5 rounded nr-tabular">
                            sim {(src.similarityScore * 100).toFixed(0)}%
                          </span>
                        )}
                      </div>
                      <div className="text-xs font-semibold text-zinc-950 truncate">
                        {src.title}
                      </div>
                      <div className="text-[10px] font-mono text-zinc-500 mt-0.5">
                        ID: {src.sourceId}
                        {src.pageNumbers && src.pageNumbers.length > 0
                          ? ` • p. ${src.pageNumbers.join(", ")}`
                          : ""}
                        {src.chunkIds && src.chunkIds.length > 0
                          ? ` • ${src.chunkIds[0]}`
                          : ""}
                        {typeof src.similarityScore === "number"
                          ? ` • cos ${src.similarityScore.toFixed(2)}`
                          : ""}
                        {src.timestamp ? ` • ${src.timestamp}` : ""}
                      </div>
                    </div>
                    {src.url && (
                      <a
                        href={src.url}
                        target="_blank"
                        rel="noopener noreferrer"
                        aria-label={`Open source ${src.title}`}
                        className="inline-flex items-center gap-1 rounded-md border border-zinc-200 bg-white px-2 py-1 text-[11px] font-medium text-zinc-800 hover:bg-zinc-100 shrink-0 transition-colors"
                      >
                        <span>Source</span>
                        <ExternalLink className="w-3 h-3" />
                      </a>
                    )}
                  </div>
                  {src.snippet && (
                    <p className="text-[11px] text-zinc-600 line-clamp-2 border-t border-zinc-200/80 pt-1.5">
                      {src.snippet}
                    </p>
                  )}
                </div>
              ))}
            </div>
          )}
        </section>

        {/* 4. VERIFICATION */}
        <section aria-labelledby="section-verification" className="p-5 sm:px-6 bg-zinc-50 space-y-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <VerificationIcon tone={verification.tone} />
              <h3
                id="section-verification"
                className="text-xs font-bold text-zinc-500 uppercase tracking-wider"
              >
                4. Verification
              </h3>
            </div>
            <span
              className={cn(
                "px-2.5 py-0.5 rounded-full text-[11px] font-semibold border",
                verificationBadgeClasses(verification.tone)
              )}
            >
              {verification.label}
            </span>
          </div>
          <p className="text-xs text-zinc-700 leading-relaxed">{verification.explanation}</p>
          {verification.checks.length > 0 && (
            <div className="flex flex-wrap gap-1.5 pt-0.5">
              {verification.checks.map((chk, idx) => (
                <span
                  key={`${chk.nodeId}-${idx}`}
                  className={cn(
                    "inline-flex items-center gap-1 rounded-md border px-2 py-0.5 text-[11px] font-mono",
                    chk.passed
                      ? "bg-emerald-50 border-emerald-200 text-emerald-700"
                      : "bg-rose-50 border-rose-200 text-rose-700"
                  )}
                >
                  {chk.passed ? (
                    <CheckCircle2 className="w-3 h-3" />
                  ) : (
                    <XCircle className="w-3 h-3" />
                  )}
                  {chk.checks.join(", ") || chk.taskType}
                </span>
              ))}
            </div>
          )}
        </section>

        {/* 5. PERFORMANCE */}
        <section aria-labelledby="section-performance" className="p-5 sm:px-6 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Clock className="w-3.5 h-3.5 text-zinc-700" />
              <h3
                id="section-performance"
                className="text-xs font-bold text-zinc-500 uppercase tracking-wider"
              >
                5. Performance
              </h3>
            </div>
            <span className="text-[11px] font-mono text-zinc-600">{perf.executionModeLabel}</span>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
            <div className="rounded-xl border border-zinc-200 bg-zinc-50 p-3">
              <div className="text-[10px] font-semibold uppercase text-zinc-500">
                Latency
              </div>
              <div className="font-mono font-bold text-sm text-zinc-950 mt-0.5">
                {perf.latencyDisplay}
              </div>
            </div>
            <div className="rounded-xl border border-zinc-200 bg-zinc-50 p-3">
              <div className="text-[10px] font-semibold uppercase text-zinc-500 flex items-center gap-1">
                <DollarSign className="w-3 h-3" />
                <span>Cost</span>
              </div>
              <div className="font-mono font-bold text-sm text-zinc-950 mt-0.5">
                {perf.costDisplay}
              </div>
              <div className="text-[10px] text-zinc-500">{perf.costBasisLabel}</div>
            </div>
            <div className="rounded-xl border border-zinc-200 bg-zinc-50 p-3">
              <div className="text-[10px] font-semibold uppercase text-zinc-500">Calls</div>
              <div className="font-mono font-semibold text-xs text-zinc-900 mt-1">
                {perf.modelCallsDisplay}
              </div>
            </div>
            <div className="rounded-xl border border-zinc-200 bg-zinc-50 p-3">
              <div className="text-[10px] font-semibold uppercase text-zinc-500">
                Tokens / Retries
              </div>
              <div className="font-mono font-semibold text-xs text-zinc-900 mt-1">
                {perf.tokensDisplay ?? "N/A"} · {perf.retriesCount} retries
              </div>
            </div>
          </div>

          {perf.mockNote && (
            <div className="rounded-xl border border-zinc-200 bg-zinc-50 px-3.5 py-2 text-xs text-zinc-600 flex items-start gap-2">
              <Info className="w-3.5 h-3.5 text-zinc-500 shrink-0 mt-0.5" />
              <span>{perf.mockNote}</span>
            </div>
          )}
        </section>
      </div>

      {/* Collapsible Advanced Trace */}
      <div className="rounded-2xl border border-zinc-200 bg-white shadow-2xs overflow-hidden">
        <button
          type="button"
          onClick={() => setShowAdvanced((v) => !v)}
          aria-expanded={showAdvanced}
          className="w-full px-5 py-3.5 flex items-center justify-between text-left hover:bg-zinc-50 transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-zinc-900"
        >
          <div className="flex items-center gap-2">
            {showAdvanced ? (
              <ChevronDown className="w-4 h-4 text-zinc-500" />
            ) : (
              <ChevronRight className="w-4 h-4 text-zinc-500" />
            )}
            <Terminal className="w-4 h-4 text-zinc-700" />
            <span className="text-xs font-bold uppercase tracking-wider text-zinc-800">
              Advanced Trace &amp; Technical Details
            </span>
          </div>
          <span className="text-[11px] font-mono text-zinc-500">
            {traceSummary.chosenComponents.length} components · {events.length} events
          </span>
        </button>

        {showAdvanced && (
          <div className="border-t border-zinc-200 p-5 space-y-5 bg-zinc-50">
            {/* Classification, Components, Rejected Alternatives, Budget */}
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs">
              <div className="rounded-xl border border-zinc-200 bg-white p-4 space-y-2">
                <div className="text-[10px] font-bold uppercase tracking-wider text-zinc-500">
                  Request Classification &amp; Signals
                </div>
                <dl className="grid grid-cols-2 gap-y-1.5 gap-x-3">
                  <dt className="text-zinc-500">Task Type</dt>
                  <dd className="font-medium text-zinc-900">{taskTypeLabel(traceSummary.taskType)}</dd>
                  <dt className="text-zinc-500">Complexity</dt>
                  <dd className="font-medium capitalize text-zinc-900">{traceSummary.complexity}</dd>
                  <dt className="text-zinc-500">Risk</dt>
                  <dd className="font-medium capitalize text-zinc-900">{traceSummary.risk}</dd>
                  <dt className="text-zinc-500">Evidence Req.</dt>
                  <dd className="font-medium capitalize text-zinc-900">
                    {traceSummary.evidenceRequired}
                  </dd>
                  <dt className="text-zinc-500">Modalities</dt>
                  <dd className="font-mono text-zinc-900">{traceSummary.modalities.join(", ")}</dd>
                </dl>
              </div>

              <div className="rounded-xl border border-zinc-200 bg-white p-4 space-y-2">
                <div className="text-[10px] font-bold uppercase tracking-wider text-zinc-500">
                  Providers, Models &amp; Stopping State
                </div>
                <dl className="grid grid-cols-2 gap-y-1.5 gap-x-3">
                  <dt className="text-zinc-500">Providers</dt>
                  <dd className="font-mono text-zinc-900">
                    {traceSummary.providers.join(", ") || "—"}
                  </dd>
                  <dt className="text-zinc-500">Models</dt>
                  <dd className="font-mono text-zinc-900 truncate">
                    {traceSummary.modelsUsed.join(", ") || "none"}
                  </dd>
                  <dt className="text-zinc-500">Escalations</dt>
                  <dd className="font-mono text-zinc-900">{traceSummary.escalationRounds}</dd>
                  <dt className="text-zinc-500">Retries</dt>
                  <dd className="font-mono text-zinc-900">{traceSummary.retries}</dd>
                  <dt className="text-zinc-500">Stop Reason</dt>
                  <dd className="font-mono text-zinc-900">{traceSummary.stopReason}</dd>
                </dl>
              </div>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs">
              <div className="rounded-xl border border-zinc-200 bg-white p-4 space-y-2">
                <div className="text-[10px] font-bold uppercase tracking-wider text-zinc-500">
                  Chosen Components
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {traceSummary.chosenComponents.map((c, idx) => (
                    <span
                      key={`${c}-${idx}`}
                      className="rounded-md border border-zinc-200 bg-zinc-50 px-2 py-0.5 font-mono text-[11px] text-zinc-800"
                    >
                      {componentLabel(c)} ({c})
                    </span>
                  ))}
                </div>
              </div>

              <div className="rounded-xl border border-zinc-200 bg-white p-4 space-y-2">
                <div className="text-[10px] font-bold uppercase tracking-wider text-zinc-500">
                  Constraints &amp; Skipped / Rejected Alternatives
                </div>
                {traceSummary.rejectedAlternatives.length > 0 ? (
                  <ul className="space-y-1 text-zinc-700 font-mono text-[11px]">
                    {traceSummary.rejectedAlternatives.map((item, idx) => (
                      <li key={idx}>• {item}</li>
                    ))}
                  </ul>
                ) : (
                  <p className="text-zinc-500">None recorded by planner.</p>
                )}
              </div>
            </div>

            <TracePanel events={events} showTrace={true} onToggle={() => {}} />

            <details className="rounded-xl border border-zinc-200 bg-white p-4">
              <summary className="cursor-pointer text-xs font-semibold text-zinc-800">
                Raw Response &amp; Receipt Metadata
              </summary>
              <pre className="mt-2.5 max-h-72 overflow-auto rounded-lg border border-zinc-200 bg-zinc-50 p-3 font-mono text-[11px] text-zinc-700">
                {JSON.stringify(
                  { run_id: run.run_id, status: run.status, plan: run.plan, receipt },
                  null,
                  2
                )}
              </pre>
            </details>
          </div>
        )}
      </div>
    </div>
  );
}
