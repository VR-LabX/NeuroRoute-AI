"use client";

import { formatMs, formatCost, componentLabel } from "@/lib/utils";
import type { Receipt } from "@/types";
import { FileText, ArrowRight, Clock, DollarSign, Tag, Cpu, RotateCcw } from "lucide-react";
import React from "react";

interface ReceiptCardProps {
  receipt: Receipt;
  analysis: any;
}

export default function ReceiptCard({ receipt }: ReceiptCardProps) {
  const outcome = receipt.verification_outcome || receipt.validation_status;
  const outcomeStyle =
    outcome === "verified" || outcome === "passed"
      ? "bg-emerald-500/20 text-emerald-300 border border-emerald-500/30"
      : outcome === "partially_verified"
      ? "bg-blue-500/20 text-blue-300 border border-blue-500/30"
      : outcome === "demo"
      ? "bg-purple-500/20 text-purple-300 border border-purple-500/30"
      : outcome === "failed"
      ? "bg-rose-500/20 text-rose-300 border border-rose-500/30"
      : "bg-amber-500/20 text-amber-300 border border-amber-500/30";

  const liveCalls = receipt.live_model_calls ?? 0;
  const simCalls = receipt.simulated_model_calls ?? 0;
  const callsLabel =
    simCalls > 0
      ? `${liveCalls} live (${simCalls} demo)`
      : String(receipt.model_calls ?? liveCalls);

  const budget = receipt.budget_consumption;
  const usage = receipt.usage_summary;

  return (
    <div className="rounded-2xl border border-slate-800 bg-slate-900 shadow-lg p-5 space-y-4">
      <div className="flex items-center justify-between gap-2">
        <h3 className="text-xs font-bold text-slate-400 uppercase tracking-wider flex items-center gap-2">
          <FileText className="w-3.5 h-3.5 text-indigo-400" /> Execution Receipt
        </h3>
        <span className={`${outcomeStyle} px-2 py-0.5 rounded text-[10px] font-semibold uppercase`}>
          {outcome.replace(/_/g, " ")}
        </span>
      </div>

      {/* Route Visualization */}
      <div>
        <div className="flex items-center justify-between text-xs text-slate-400 mb-2">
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
                      ? " bg-indigo-500/20 text-indigo-300 border-indigo-500/40"
                      : " bg-slate-800 text-slate-300 border-slate-700")
                  }
                >
                  {componentLabel(comp)}
                </div>
                {!isLast && <ArrowRight className="w-3 h-3 text-slate-500 shrink-0" />}
              </React.Fragment>
            );
          })}
        </div>
      </div>

      {/* Key Metrics */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
        <StatItem label="Elapsed" value={formatMs(receipt.elapsed_ms)} icon={<Clock className="w-3 h-3 text-slate-400" />} />
        <StatItem label="Cost" value={formatCost(receipt.cost_usd)} icon={<DollarSign className="w-3 h-3 text-slate-400" />} />
        <StatItem label="Model Calls" value={callsLabel} icon={<Cpu className="w-3 h-3 text-slate-400" />} />
        <StatItem label="Retries" value={String(receipt.retry_count ?? 0)} icon={<RotateCcw className="w-3 h-3 text-slate-400" />} />
      </div>

      {/* Usage & Budget Consumption */}
      {(budget || usage) && (
        <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-3 space-y-1.5 text-[11px]">
          <div className="flex items-center justify-between text-slate-400">
            <span>Execution Mode</span>
            <span className="font-mono text-slate-200">{receipt.execution_mode ?? "demo_mock"}</span>
          </div>
          {receipt.models_used && receipt.models_used.length > 0 && (
            <div className="flex items-center justify-between gap-2 text-slate-400">
              <span>Model(s)</span>
              <span className="font-mono text-slate-200 truncate">{receipt.models_used.join(", ")}</span>
            </div>
          )}
          <div className="flex items-center justify-between text-slate-400">
            <span>Cost Basis</span>
            <span className="font-mono text-slate-200 capitalize">{receipt.cost_basis}</span>
          </div>
          {usage && (usage.total_tokens ?? 0) > 0 && (
            <div className="flex items-center justify-between text-slate-400">
              <span>Token Usage</span>
              <span className="font-mono text-slate-200">
                {usage.prompt_tokens ?? 0} in / {usage.completion_tokens ?? 0} out ({usage.total_tokens} total)
              </span>
            </div>
          )}
          {budget && (
            <div className="flex items-center justify-between text-slate-400">
              <span>Budget Consumed</span>
              <span className="font-mono text-slate-200">
                ${Number(budget.cost_used_usd ?? 0).toFixed(4)} / ${Number(budget.max_cost_usd ?? 1).toFixed(2)} •{" "}
                {budget.model_calls_used ?? 0}/{budget.max_model_calls ?? 5} calls
              </span>
            </div>
          )}
          <div className="flex items-center justify-between text-slate-400">
            <span>Termination</span>
            <span className="font-mono text-slate-200">{receipt.stop_reason}</span>
          </div>
        </div>
      )}

      {/* Confidence & Escalation */}
      {receipt.evidence.length > 0 && (
        <div className="pt-3 border-t border-slate-800 space-y-2">
          <div className="flex items-center justify-between text-xs">
            <span className="text-slate-400">Evidence Status</span>
            <span className="font-mono text-slate-200">
              {receipt.evidence[0].confidence_level} ({receipt.evidence[0].confidence_score?.toFixed(2)})
            </span>
          </div>
          {receipt.evidence[0].escalation_reason && (
            <div className="text-[11px] text-amber-300 bg-amber-500/10 border border-amber-500/20 rounded-lg px-2.5 py-1.5">
              {receipt.evidence[0].escalation_reason}
            </div>
          )}
          {receipt.escalation_history && receipt.escalation_history.length > 0 && (
            <div className="text-[10px] text-slate-400 space-y-1">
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
    <div className="rounded-lg border border-slate-800 bg-slate-800/50 p-2">
      <div className="flex items-center gap-1 mb-0.5">
        {icon}
        <span className="text-[9px] font-bold text-slate-500 uppercase">{label}</span>
      </div>
      <div className="text-xs font-bold text-white font-mono">{value}</div>
    </div>
  );
}
