"use client";

import { formatMs, formatCost, componentLabel } from "@/lib/utils";
import type { Receipt } from "@/types";
import { FileText, ArrowRight, Clock, DollarSign, Tag } from "lucide-react";
import React from "react";

interface ReceiptCardProps {
  receipt: Receipt;
  analysis: any;
}

export default function ReceiptCard({ receipt }: ReceiptCardProps) {
  return (
    <div className="rounded-2xl border border-slate-800 bg-slate-900 shadow-lg p-5">
      <div className="flex items-center justify-between mb-4">
        <h3 className="text-xs font-bold text-slate-400 uppercase tracking-wider flex items-center gap-2">
          <FileText className="w-3.5 h-3.5 text-indigo-400" /> Execution Receipt
        </h3>
        <span
          className={
            (receipt.validation_status === "passed"
              ? "bg-emerald-500/20 text-emerald-400 border border-emerald-500/30"
              : receipt.validation_status === "failed"
              ? "bg-rose-500/20 text-rose-400 border border-rose-500/30"
              : "bg-amber-500/20 text-amber-300 border border-amber-500/30") +
            " px-2 py-0.5 rounded text-[10px] font-semibold uppercase"
          }
        >
          {receipt.validation_status}
        </span>
      </div>

      {/* Route Visualization */}
      <div className="mb-4">
        <div className="flex items-center justify-between text-xs text-slate-400 mb-2">
          <span>Executed Route</span>
          <span>{receipt.route.length} node{receipt.route.length === 1 ? "" : "s"}</span>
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
      <div className="grid grid-cols-3 gap-2.5">
        <StatItem label="Elapsed" value={formatMs(receipt.elapsed_ms)} icon={<Clock className="w-3 h-3 text-slate-400" />} />
        <StatItem label="Cost" value={formatCost(receipt.cost_usd)} icon={<DollarSign className="w-3 h-3 text-slate-400" />} />
        <StatItem label="Basis" value={receipt.cost_basis === "estimated" ? "est." : receipt.cost_basis} icon={<Tag className="w-3 h-3 text-slate-400" />} />
      </div>

      {/* Confidence & Escalation */}
      {receipt.evidence.length > 0 && (
        <div className="mt-4 pt-3 border-t border-slate-800 space-y-1.5">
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
        </div>
      )}
    </div>
  );
}

function StatItem({ label, value, icon }: { label: string; value: string; icon: React.ReactNode }) {
  return (
    <div className="rounded-lg border border-slate-800 bg-slate-800/50 p-2.5">
      <div className="flex items-center gap-1.5 mb-1">
        {icon}
        <span className="text-[10px] font-bold text-slate-500 uppercase">{label}</span>
      </div>
      <div className="text-xs font-bold text-white">{value}</div>
    </div>
  );
}
