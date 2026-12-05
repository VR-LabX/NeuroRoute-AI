"use client";

import React from "react";
import { Shield, Gauge, AlertCircle, Layers } from "lucide-react";
import type { AnalysisSummary, Receipt, Run } from "@/types";
import { formatPerformanceSummary, formatVerificationSummary } from "@/lib/presentation";
import { cn, componentLabel, confidenceColor, formatMs } from "@/lib/utils";

interface ReceiptCardProps {
  receipt: Receipt;
  run?: Run;
  analysis?: AnalysisSummary | null;
}

export default function ReceiptCard({ receipt, run, analysis }: ReceiptCardProps) {
  const budget = receipt.budget_consumption;
  const confidenceLevel = receipt.evidence?.[0]?.confidence_level ?? "—";
  const confidenceScore = receipt.evidence?.[0]?.confidence_score ?? null;
  const escalationReason = receipt.evidence?.[0]?.escalation_reason;

  const verif = formatVerificationSummary(receipt, run?.status);
  const perf = formatPerformanceSummary(receipt);

  const costUnavailable =
    receipt.cost_usd == null && receipt.cost_basis === "unavailable";
  const maxCost = Number(budget?.max_cost_usd ?? 1.0);
  const costUsed =
    receipt.cost_usd != null
      ? Number(receipt.cost_usd)
      : budget?.cost_used_usd != null
      ? Number(budget.cost_used_usd)
      : null;
  const costPct =
    !costUnavailable && costUsed != null && maxCost > 0
      ? Math.min(100, Math.round((costUsed / maxCost) * 100))
      : 0;

  const maxCalls = Number(budget?.max_model_calls ?? 5);
  const callsUsed = Number(budget?.model_calls_used ?? receipt.model_calls ?? 0);
  const callsPct = maxCalls > 0 ? Math.min(100, Math.round((callsUsed / maxCalls) * 100)) : 0;

  const timeoutMs = Number(budget?.timeout_ms ?? 30000);
  const elapsedMs = Number(budget?.elapsed_ms ?? receipt.elapsed_ms ?? 0);
  const timePct = timeoutMs > 0 ? Math.min(100, Math.round((elapsedMs / timeoutMs) * 100)) : 0;

  const remainingCost =
    budget?.remaining_cost_usd != null ? Number(budget.remaining_cost_usd) : null;
  const remainingCalls =
    budget?.remaining_model_calls != null ? Number(budget.remaining_model_calls) : null;
  const remainingMs =
    budget?.remaining_ms != null ? Number(budget.remaining_ms) : null;
  const tokensUsed = Number(budget?.tokens_used ?? receipt.usage_summary?.total_tokens ?? 0);
  const maxTokens = budget?.max_tokens != null ? Number(budget.max_tokens) : null;
  const remainingTokens =
    budget?.remaining_tokens != null ? Number(budget.remaining_tokens) : null;
  const tokensPct =
    maxTokens != null && maxTokens > 0
      ? Math.min(100, Math.round((tokensUsed / maxTokens) * 100))
      : 0;

  const executedCount = receipt.executed_components?.length ?? receipt.route.length;
  const plannedCount = receipt.route.length;

  return (
    <div className="nr-card-surface bg-white rounded-2xl border border-zinc-200 p-5 space-y-5">
      <div className="flex items-center justify-between gap-2">
        <h3 className="text-xs font-bold text-zinc-700 uppercase tracking-[0.08em] flex items-center gap-2">
          <Gauge className="w-3.5 h-3.5 text-zinc-900" /> Guardrails &amp; Receipt
        </h3>
        <span className="px-2 py-0.5 rounded-md bg-zinc-100 border border-zinc-200 text-[10px] font-mono text-zinc-700 nr-tabular">
          {executedCount}/{plannedCount} steps run
        </span>
      </div>

      {/* Compact Run Accounting Summary */}
      <dl className="grid grid-cols-2 gap-2.5 text-[11px] rounded-xl border border-zinc-200 bg-zinc-50 p-3">
        <div>
          <dt className="text-[10px] text-zinc-500 uppercase font-semibold">Verification</dt>
          <dd className="font-semibold text-zinc-950 mt-0.5">{verif.label}</dd>
        </div>
        <div>
          <dt className="text-[10px] text-zinc-500 uppercase font-semibold">Cost Basis</dt>
          <dd className="font-mono text-zinc-900 mt-0.5 truncate">{perf.costBasisLabel}</dd>
        </div>
        <div>
          <dt className="text-[10px] text-zinc-500 uppercase font-semibold">Token Basis</dt>
          <dd className="font-mono text-zinc-900 mt-0.5 truncate">{perf.tokenUsageBasisLabel}</dd>
        </div>
        <div>
          <dt className="text-[10px] text-zinc-500 uppercase font-semibold">Timing Basis</dt>
          <dd className="font-mono text-zinc-900 mt-0.5 truncate">{perf.latencyBasisLabel}</dd>
        </div>
        <div>
          <dt className="text-[10px] text-zinc-500 uppercase font-semibold">Model Calls</dt>
          <dd className="font-mono text-zinc-900 mt-0.5">{perf.modelCallsDisplay}</dd>
        </div>
        <div>
          <dt className="text-[10px] text-zinc-500 uppercase font-semibold">Tool Steps</dt>
          <dd className="font-mono text-zinc-900 mt-0.5">{receipt.tool_executions ?? 0}</dd>
        </div>
        <div>
          <dt className="text-[10px] text-zinc-500 uppercase font-semibold">Retrieval</dt>
          <dd className="font-mono text-zinc-900 mt-0.5">
            {perf.retrievalQueries} queries · {perf.retrievedSourcesCount} src
          </dd>
        </div>
        <div>
          <dt className="text-[10px] text-zinc-500 uppercase font-semibold">Retries</dt>
          <dd className="font-mono text-zinc-900 mt-0.5">{perf.retriesCount}</dd>
        </div>
      </dl>

      {/* Confidence Rubric (non-probabilistic) */}
      <div className="rounded-xl border border-zinc-200 bg-zinc-50 p-3.5 space-y-2.5">
        <div className="flex items-center justify-between text-xs">
          <span className="font-semibold text-zinc-700 flex items-center gap-1.5">
            <Shield className="w-3.5 h-3.5 text-zinc-600" /> Evidence Rubric
          </span>
          <span className={cn("font-semibold capitalize", confidenceColor(confidenceLevel))}>
            {confidenceLevel}
            {confidenceScore !== null ? ` (${confidenceScore.toFixed(2)})` : ""}
          </span>
        </div>
        <div className="w-full bg-zinc-200 h-1.5 rounded-full overflow-hidden">
          <div
            className="h-full bg-zinc-900 transition-all duration-300 motion-reduce:transition-none"
            style={{
              width: `${
                confidenceScore !== null
                  ? Math.max(0, Math.min(100, confidenceScore * 100))
                  : 0
              }%`,
            }}
          />
        </div>
        {analysis && (
          <div className="flex items-center justify-between text-[11px] text-zinc-600 pt-0.5">
            <span>Risk vs. Complexity</span>
            <span className="font-medium text-zinc-900 capitalize">
              {analysis.risk ?? "low"} risk / {analysis.complexity ?? "low"} complexity
            </span>
          </div>
        )}
      </div>

      {/* Hard Budget Consumption */}
      {budget && (
        <div className="space-y-3">
          <div className="text-[11px] font-bold text-zinc-600 uppercase tracking-wider">
            External Budget Caps
          </div>
          <div className="space-y-2.5 text-[11px]">
            <div>
              <div className="flex justify-between text-zinc-600 mb-1">
                <span>Cost ceiling</span>
                <span className="font-mono text-zinc-900">
                  {costUnavailable || costUsed == null
                    ? `Unavailable / $${maxCost.toFixed(2)}`
                    : `$${costUsed.toFixed(4)} / $${maxCost.toFixed(2)}${
                        remainingCost != null ? ` ($${remainingCost.toFixed(4)} left)` : ""
                      }`}
                </span>
              </div>
              <div className="w-full bg-zinc-100 h-1.5 rounded-full overflow-hidden">
                <div
                  className={cn(
                    "h-full transition-all duration-300 motion-reduce:transition-none rounded-full",
                    costPct >= 90 ? "bg-rose-600" : costPct >= 70 ? "bg-amber-500" : "bg-emerald-600"
                  )}
                  style={{ width: `${costPct}%` }}
                />
              </div>
            </div>

            <div>
              <div className="flex justify-between text-zinc-600 mb-1">
                <span>Model call limit</span>
                <span className="font-mono text-zinc-900">
                  {callsUsed} / {maxCalls} calls
                  {remainingCalls != null ? ` (${remainingCalls} left)` : ""}
                </span>
              </div>
              <div className="w-full bg-zinc-100 h-1.5 rounded-full overflow-hidden">
                <div className="h-full bg-zinc-800" style={{ width: `${callsPct}%` }} />
              </div>
            </div>

            {(maxTokens != null || tokensUsed > 0) && (
              <div>
                <div className="flex justify-between text-zinc-600 mb-1">
                  <span>Token consumption</span>
                  <span className="font-mono text-zinc-900">
                    {maxTokens != null
                      ? `${tokensUsed} / ${maxTokens} tok${remainingTokens != null ? ` (${remainingTokens} left)` : ""}`
                      : `${tokensUsed} tok (${perf.tokenUsageBasisLabel})`}
                  </span>
                </div>
                {maxTokens != null && (
                  <div className="w-full bg-zinc-100 h-1.5 rounded-full overflow-hidden">
                    <div
                      className={cn(
                        "h-full transition-all duration-300 motion-reduce:transition-none rounded-full",
                        tokensPct >= 90 ? "bg-rose-600" : tokensPct >= 70 ? "bg-amber-500" : "bg-zinc-900"
                      )}
                      style={{ width: `${tokensPct}%` }}
                    />
                  </div>
                )}
              </div>
            )}

            <div>
              <div className="flex justify-between text-zinc-600 mb-1">
                <span>Timeout ceiling</span>
                <span className="font-mono text-zinc-900">
                  {formatMs(elapsedMs)} / {formatMs(timeoutMs)}
                  {remainingMs != null ? ` (${formatMs(remainingMs)} left)` : ""}
                </span>
              </div>
              <div className="w-full bg-zinc-100 h-1.5 rounded-full overflow-hidden">
                <div className="h-full bg-zinc-600" style={{ width: `${timePct}%` }} />
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Executed Component Order */}
      <div className="space-y-2 pt-1 border-t border-zinc-200">
        <div className="flex items-center justify-between text-[11px]">
          <span className="font-bold text-zinc-600 uppercase tracking-wider flex items-center gap-1.5">
            <Layers className="w-3.5 h-3.5 text-zinc-600" /> Planned &amp; Executed Steps
          </span>
          <span className="font-mono text-[10px] text-zinc-600">{receipt.stop_reason}</span>
        </div>
        <div className="flex flex-wrap gap-1.5">
          {receipt.route.map((comp, i) => (
            <span
              key={`${comp}-${i}`}
              className="px-2 py-0.5 rounded-md border border-zinc-200 bg-zinc-50 text-[11px] font-mono text-zinc-800"
            >
              {componentLabel(comp)}
            </span>
          ))}
        </div>
      </div>

      {/* Escalations & Limitations */}
      {(escalationReason ||
        (receipt.escalation_history && receipt.escalation_history.length > 0) ||
        (receipt.limitations && receipt.limitations.length > 0)) && (
        <div className="pt-3 border-t border-zinc-200 space-y-2">
          {escalationReason && (
            <div className="text-[11px] text-amber-900 bg-amber-50 border border-amber-200 rounded-lg px-2.5 py-2">
              <span className="font-semibold">Recovery: </span>
              {escalationReason}
            </div>
          )}
          {receipt.escalation_history && receipt.escalation_history.length > 0 && (
            <div className="text-[10px] text-zinc-600 space-y-1 font-mono">
              {receipt.escalation_history.map((h) => (
                <div key={h.round}>
                  Round {h.round}: added {h.added_components.map(componentLabel).join(" + ")}
                </div>
              ))}
            </div>
          )}
          {receipt.limitations && receipt.limitations.length > 0 && (
            <div className="rounded-lg border border-zinc-200 bg-zinc-50 p-2.5 space-y-1">
              <div className="text-[10px] font-bold uppercase tracking-wider text-zinc-600 flex items-center gap-1">
                <AlertCircle className="w-3 h-3" /> Disclosures &amp; Limits
              </div>
              <ul className="space-y-1 text-[11px] text-zinc-700">
                {receipt.limitations.map((lim, idx) => (
                  <li key={idx}>• {lim}</li>
                ))}
              </ul>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
