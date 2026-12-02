"use client";

import { formatMs, formatCost, componentLabel } from "@/lib/utils";
import type { Receipt } from "@/types";
import { FileText, ArrowRight, Clock, DollarSign, Cpu, RotateCcw } from "lucide-react";
import React from "react";

interface ReceiptCardProps {
  receipt: Receipt;
  analysis?: any;
}

export default function ReceiptCard({ receipt }: ReceiptCardProps) {
  const outcome = receipt.verification_outcome || receipt.validation_status;
  const outcomeStyle =
    outcome === "verified" || outcome === "passed"
      ? "bg-emerald-50 text-emerald-700 border border-emerald-200"
      : outcome === "partially_verified"
      ? "bg-amber-50 text-amber-800 border border-amber-200"
      : outcome === "demo"
      ? "bg-zinc-100 text-zinc-700 border border-zinc-300"
      : outcome === "failed"
      ? "bg-rose-50 text-rose-700 border border-rose-200"
      : "bg-zinc-100 text-zinc-700 border border-zinc-200";

  const liveCalls = receipt.live_model_calls ?? 0;
  const simCalls = receipt.simulated_model_calls ?? 0;
  const toolCalls = receipt.tool_executions ?? 0;
  const callsLabel = `${liveCalls} live · ${simCalls} sim · ${toolCalls} tool`;

  const budget = receipt.budget_consumption;
  const usage = receipt.usage_summary;

  return (
    <div className="rounded-2xl border border-zinc-200 bg-white shadow-xs p-5 space-y-4">
      <div className="flex items-center justify-between gap-2">
        <h3 className="text-xs font-bold text-zinc-500 uppercase tracking-wider flex items-center gap-2">
          <FileText className="w-3.5 h-3.5 text-zinc-900" /> Execution Receipt
        </h3>
        <span className={`${outcomeStyle} px-2 py-0.5 rounded text-[10px] font-semibold uppercase`}>
          {outcome.replace(/_/g, " ")}
        </span>
      </div>

      {/* Route Visualization */}
      <div>
        <div className="flex items-center justify-between text-xs text-zinc-500 mb-2">
          <span>Executed Route</span>
          <span>
            {(receipt.executed_components?.length ?? receipt.route.length)} executed /{" "}
            {receipt.route.length} planned
          </span>
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          {receipt.route.map((comp, i) => {
            const isLast = i === receipt.route.length - 1;
            return (
              <React.Fragment key={`${comp}-${i}`}>
                <div
                  className={
                    "flex items-center justify-center px-2.5 py-1 rounded-lg text-[11px] font-mono font-semibold border transition-all" +
                    (isLast
                      ? " bg-zinc-950 text-white border-zinc-950"
                      : " bg-zinc-100 text-zinc-800 border-zinc-200")
                  }
                >
                  {componentLabel(comp)}
                </div>
                {!isLast && <ArrowRight className="w-3 h-3 text-zinc-400 shrink-0" />}
              </React.Fragment>
            );
          })}
        </div>
      </div>

      {/* Key Metrics */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
        <StatItem label="Elapsed" value={formatMs(receipt.elapsed_ms)} icon={<Clock className="w-3 h-3 text-zinc-500" />} />
        <StatItem label="Cost" value={formatCost(receipt.cost_usd)} icon={<DollarSign className="w-3 h-3 text-zinc-500" />} />
        <StatItem label="Calls" value={callsLabel} icon={<Cpu className="w-3 h-3 text-zinc-500" />} />
        <StatItem label="Retries" value={String(receipt.retry_count ?? 0)} icon={<RotateCcw className="w-3 h-3 text-zinc-500" />} />
      </div>

      {/* Usage & Budget Consumption */}
      {(budget || usage) && (
        <div className="rounded-xl border border-zinc-200 bg-zinc-50 p-3 space-y-1.5 text-[11px]">
          <div className="flex items-center justify-between text-zinc-500">
            <span>Execution Mode</span>
            <span className="font-mono text-zinc-900">{receipt.execution_mode ?? "demo_mock"}</span>
          </div>
          {receipt.models_used && receipt.models_used.length > 0 && (
            <div className="flex items-center justify-between gap-2 text-zinc-500">
              <span>Model(s)</span>
              <span className="font-mono text-zinc-900 truncate">{receipt.models_used.join(", ")}</span>
            </div>
          )}
          <div className="flex items-center justify-between text-zinc-500">
            <span>Cost Basis</span>
            <span className="font-mono text-zinc-900 capitalize">{receipt.cost_basis}</span>
          </div>
          {usage && (usage.total_tokens ?? 0) > 0 && (
            <div className="flex items-center justify-between text-zinc-500">
              <span>Token Usage</span>
              <span className="font-mono text-zinc-900">
                {usage.prompt_tokens ?? 0} in / {usage.completion_tokens ?? 0} out ({usage.total_tokens} total)
              </span>
            </div>
          )}
          {budget && (
            <div className="flex items-center justify-between text-zinc-500">
              <span>Budget Consumed</span>
              <span className="font-mono text-zinc-900">
                ${Number(budget.cost_used_usd ?? 0).toFixed(4)} / ${Number(budget.max_cost_usd ?? 1).toFixed(2)} •{" "}
                {budget.model_calls_used ?? 0}/{budget.max_model_calls ?? 5} calls
              </span>
            </div>
          )}
          <div className="flex items-center justify-between text-zinc-500">
            <span>Termination</span>
            <span className="font-mono text-zinc-900">{receipt.stop_reason}</span>
          </div>
        </div>
      )}

      {/* Confidence & Escalation */}
      {receipt.evidence.length > 0 && (
        <div className="pt-3 border-t border-zinc-200 space-y-2">
          <div className="flex items-center justify-between text-xs">
            <span className="text-zinc-500">Evidence Status</span>
            <span className="font-mono text-zinc-900">
              {receipt.evidence[0].confidence_level} ({receipt.evidence[0].confidence_score?.toFixed(2)})
            </span>
          </div>
          {receipt.evidence[0].escalation_reason && (
            <div className="text-[11px] text-amber-800 bg-amber-50 border border-amber-200 rounded-lg px-2.5 py-1.5">
              {receipt.evidence[0].escalation_reason}
            </div>
          )}
          {receipt.escalation_history && receipt.escalation_history.length > 0 && (
            <div className="text-[10px] text-zinc-500 space-y-1">
              {receipt.escalation_history.map((h) => (
                <div key={h.round} className="font-mono">
                  Round {h.round}: added {h.added_components.map(componentLabel).join(" + ")}
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

function StatItem({ label, value, icon }: { label: string; value: string; icon: React.ReactNode }) {
  return (
    <div className="rounded-lg border border-zinc-200 bg-zinc-50 p-2">
      <div className="flex items-center gap-1 mb-0.5">
        {icon}
        <span className="text-[9px] font-bold text-zinc-500 uppercase">{label}</span>
      </div>
      <div className="text-[11px] font-bold text-zinc-950 font-mono">{value}</div>
    </div>
  );
}
