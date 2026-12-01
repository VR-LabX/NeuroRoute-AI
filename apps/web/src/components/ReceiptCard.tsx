"use client";

import { formatMs, formatCost } from "@/lib/utils";
import type { Receipt } from "@/types";
import { FileText, ArrowRight, Clock, DollarSign, Tag } from "lucide-react";
import React from "react";

interface ReceiptCardProps {
  receipt: Receipt;
  analysis: any;
}

export default function ReceiptCard({ receipt, analysis }: ReceiptCardProps) {
  const routeLabels = receipt.route.map((c) => {
    const labels: Record<string, string> = {
      calculator: "Calculator",
      "mock-model": "Model (Light)",
      "mock-model-stronger": "Model (Strong)",
      "mock-retrieval": "Retrieval",
    };
    return labels[c] || c;
  });

  return (
    <div className="rounded-2xl border border-slate-800 bg-slate-900 shadow-lg p-5">
      <div className="flex items-center justify-between mb-4">
        <h3 className="text-xs font-bold text-slate-400 uppercase tracking-wider flex items-center gap-2">
          <FileText className="w-3 h-3 text-indigo-400" /> Execution Receipt
        </h3>
        <span
          className={(
            receipt.validation_status === "passed"
              ? "bg-emerald-500/20 text-emerald-400 border-emerald-500/30"
            : receipt.validation_status === "failed"
            ? "bg-rose-500/20 text-rose-400 border-rose-500/30"
            : "bg-slate-500/20 text-slate-600 border-slate-500/30"
          ) + " px-2 py-1 rounded text-[10px] font-medium"
        }
        >
          {receipt.validation_status}
        </span>
      </div>

      {/* Route Visualization */}
      <div className="mb-4">
        <div className="flex items-center justify-between text-xs text-slate-400 mb-2">
          <span>Selected Route</span>
          <span>{receipt.route.length} components</span>
        </div>
        <div className="flex items-center gap-2">
          {receipt.route.map((comp, i) => {
            const isLast = i === receipt.route.length - 1;
            return (
              <React.Fragment key={comp}>
                <div
                  className={
                    "flex items-center justify-center px-3 py-1.5 rounded-lg text-xs font-mono font-bold border transition-all" +
                    (isLast
                      ? " bg-indigo-500/20 text-indigo-400 border-indigo-500/40 shadow-lg shadow-indigo-500/20"
                      : " bg-slate-800 text-slate-400 border-slate-700")
                  }
                >
                  {routeLabels[i] || comp}
                </div>
                {!isLast && <ArrowRight className="w-3 h-3 text-slate-500" />}
              </React.Fragment>
            );
          })}
        </div>
      </div>

      {/* Key Metrics */}
      <div className="grid grid-cols-3 gap-3">
        <StatItem label="Elapsed" value={formatMs(receipt.elapsed_ms)} icon={<Clock className="w-3 h-3" />} />
        <StatItem label="Cost" value={formatCost(receipt.cost_usd)} icon={<DollarSign className="w-3 h-3" />} />
        <StatItem label="Basis" value={receipt.cost_basis === "estimated" ? "est." : "metered"} icon={<Tag className="w-3 h-3" />} />
      </div>

      {/* Confidence & Escalation */}
      {receipt.evidence.length > 0 && (
        <div className="mt-4 pt-4 border-t border-slate-800">
          <div className="flex items-center justify-between mb-2">
            <span className="text-xs font-bold text-slate-400 uppercase tracking-wider">Confidence</span>
            <span className="text-xs font-mono text-slate-200">{receipt.evidence[0].confidence_score?.toFixed(2)}</span>
          </div>
          <div className="w-full bg-slate-800 h-1.5 rounded-full overflow-hidden mb-2">
            <div
              className="h-full bg-gradient-to-r from-indigo-500 to-purple-500 transition-all duration-1000"
              style={{ width: `${Math.max(0, Math.min(100, (receipt.evidence[0].confidence_score ?? 0) * 100))}%` }}
            />
          </div>
          <div className="flex items-center gap-2 text-xs text-slate-400">
            <span className="font-medium">{receipt.evidence[0].confidence_level}</span>
            {receipt.evidence[0].escalation_reason && (
              <span className="text-amber-400">{receipt.evidence[0].escalation_reason}</span>
            )}
          </div>
        </div>
      )}
    </div>
  );
}

function StatItem({ label, value, icon }: { label: string; value: string; icon: React.ReactNode }) {
  return (
    <div className="rounded-lg border border-slate-800 bg-slate-800/50 p-3">
      <div className="flex items-center gap-2 mb-1">
        {icon}
        <span className="text-[10px] font-bold text-slate-500 uppercase">{label}</span>
      </div>
      <div className="text-sm font-bold text-white">{value}</div>
    </div>
  );
}
