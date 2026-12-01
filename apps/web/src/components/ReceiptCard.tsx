"use client";

import { formatMs, formatCost, cn } from "@/lib/utils";
import type { Receipt } from "@/types";

interface ReceiptCardProps {
  receipt: Receipt;
}

export default function ReceiptCard({ receipt }: ReceiptCardProps) {
  return (
    <div className="rounded-xl border border-slate-200 bg-white shadow-sm p-5">
      <div className="flex items-center justify-between mb-4">
        <h3 className="text-sm font-semibold text-slate-800">Execution Receipt</h3>
        <span
          className={cn(
            "px-2 py-1 rounded text-[10px] font-medium",
            receipt.validation_status === "passed"
              ? "bg-green-100 text-green-800 border-green-200"
              : receipt.validation_status === "failed"
              ? "bg-red-100 text-red-800 border-red-200"
              : receipt.validation_status === "abstained"
              ? "bg-amber-100 text-amber-800 border-amber-200"
              : "bg-slate-100 text-slate-600 border-slate-200"
          )}
        >
          {receipt.validation_status}
        </span>
      </div>

      <div className="space-y-3">
        <div className="flex items-center justify-between text-sm">
          <span className="text-slate-600">Route</span>
          <span className="text-slate-800 font-mono text-xs">
            {receipt.route.join(" → ")}
          </span>
        </div>
        <div className="flex items-center justify-between text-sm">
          <span className="text-slate-600">Elapsed time</span>
          <span className="text-slate-800">{formatMs(receipt.elapsed_ms)}</span>
        </div>
        <div className="flex items-center justify-between text-sm">
          <span className="text-slate-600">Cost</span>
          <span className="text-slate-800">
            {formatCost(receipt.cost_usd)} ({receipt.cost_basis})
          </span>
        </div>
        <div className="flex items-center justify-between text-sm">
          <span className="text-slate-600">Stop reason</span>
          <span className="text-slate-800 capitalize">{receipt.stop_reason.replace(/_/g, " ")}</span>
        </div>

        {receipt.evidence.length > 0 && (
          <div className="pt-3 border-t border-slate-100">
            <h4 className="text-[10px] font-semibold text-slate-500 uppercase tracking-wider mb-2">Evidence</h4>
            {receipt.evidence.map((ev, i) => (
              <div key={i} className="space-y-1">
                <span className="text-xs font-medium text-slate-700">
                  Confidence: {ev.confidence_level} ({ev.confidence_score})
                </span>
                {ev.escalation_action && ev.escalation_action !== "terminate" && (
                  <div className="flex items-center gap-2">
                    <span className="w-1 h-2 rounded-full bg-orange-500" />
                    <span className="text-xs text-orange-700">{ev.escalation_reason}</span>
                  </div>
                )}
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
