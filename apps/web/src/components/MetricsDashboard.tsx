"use client";

import { formatMs, formatCost, cn, confidenceColor, riskColor } from "@/lib/utils";
import type { AnalysisSummary, Receipt, Run } from "@/types";
import { DollarSign, Clock, AlertTriangle } from "lucide-react";

interface MetricsDashboardProps {
  run: Run;
  receipt: Receipt | null;
  analysis?: AnalysisSummary | null;
}

export default function MetricsDashboard({ receipt, analysis }: MetricsDashboardProps) {
  const confidence = receipt?.evidence?.[0]?.confidence_level ?? "—";
  const confidenceScore = receipt?.evidence?.[0]?.confidence_score ?? 0;
  const escalationRounds = receipt?.evidence?.[0]?.escalation_rounds ?? 0;
  const verification = receipt?.evidence?.[0]?.verification ?? [];

  return (
    <div className="space-y-4">
      {/* Confidence & Risk */}
      <div className="rounded-xl border border-zinc-200 bg-white p-5 shadow-xs">
        <div className="flex items-center justify-between mb-3">
          <h3 className="text-xs font-bold text-zinc-500 uppercase tracking-wider">
            Evidence Confidence & Risk
          </h3>
          <div className="flex items-center gap-1.5">
            <span className={`text-xs font-semibold capitalize ${confidenceColor(confidence)}`}>
              {confidence}
            </span>
          </div>
        </div>
        <div className="space-y-3">
          <div>
            <div className="flex justify-between text-xs mb-1">
              <span className="text-zinc-500">Evidence Score (non-probabilistic)</span>
              <span className="text-zinc-950 font-mono">
                {receipt ? confidenceScore.toFixed(2) : "—"}
              </span>
            </div>
            <div className="w-full bg-zinc-200 h-2 rounded-full overflow-hidden">
              <div
                className="h-full bg-zinc-900 transition-all duration-700"
                style={{ width: `${Math.max(0, Math.min(100, confidenceScore * 100))}%` }}
              />
            </div>
          </div>
          <div className="flex items-center justify-between gap-2 pt-1">
            <div className="flex items-center gap-2.5">
              <div
                className={`w-7 h-7 rounded-lg border flex items-center justify-center text-xs font-bold ${riskColor(
                  analysis?.risk ?? "low"
                )}`}
              >
                {(analysis?.risk ?? "L").charAt(0).toUpperCase()}
              </div>
              <div className="text-xs">
                <div className="text-zinc-500">Risk (≠ Complexity)</div>
                <div className="font-semibold text-zinc-900 capitalize">
                  {analysis?.risk ?? "—"} / {analysis?.complexity ?? "—"}
                </div>
              </div>
            </div>
            <div className="px-2 py-1 rounded bg-zinc-100 text-[11px] text-zinc-700 border border-zinc-200">
              Escalations: {escalationRounds}
            </div>
          </div>
        </div>
      </div>

      {/* Cost & Latency */}
      <div className="grid grid-cols-2 gap-3">
        <MetricTile
          icon={<DollarSign className="w-4 h-4 text-emerald-600" />}
          title="Cost"
          value={formatCost(receipt?.cost_usd)}
          sub={receipt?.cost_basis ? `${receipt.cost_basis}` : "pending"}
        />
        <MetricTile
          icon={<Clock className="w-4 h-4 text-zinc-700" />}
          title="Latency"
          value={formatMs(receipt?.elapsed_ms)}
          sub="end-to-end"
        />
      </div>

      {/* Verification */}
      <div className="rounded-xl border border-zinc-200 bg-white p-4 shadow-xs">
        <h3 className="text-xs font-bold text-zinc-500 uppercase tracking-wider mb-3">
          Verification Checks
        </h3>
        <div className="space-y-2">
          {verification.length > 0 ? (
            verification.map((v, i) => (
              <div key={i} className="flex items-center justify-between text-xs gap-2">
                <div className="flex items-center gap-2 min-w-0">
                  <span
                    className={`w-1.5 h-1.5 rounded-full shrink-0 ${
                      v.passed ? "bg-emerald-500" : "bg-rose-500"
                    }`}
                  />
                  <span className="text-zinc-700 truncate">{v.checks.join(", ")}</span>
                </div>
                <span
                  className={cn(
                    "px-1.5 py-0.5 rounded text-[10px] font-bold shrink-0",
                    v.passed
                      ? "bg-emerald-50 text-emerald-700"
                      : "bg-rose-50 text-rose-700"
                  )}
                >
                  {v.passed ? "PASS" : "FAIL"}
                </span>
              </div>
            ))
          ) : (
            <div className="text-center py-3 text-xs text-zinc-500">
              No verification checks recorded yet
            </div>
          )}
        </div>
      </div>

      {/* Stop Reason */}
      <div className="rounded-xl border border-zinc-200 bg-zinc-50 p-4">
        <div className="flex items-start gap-3">
          <AlertTriangle className="w-4 h-4 text-amber-600 mt-0.5 shrink-0" />
          <div>
            <div className="text-[10px] font-bold text-zinc-500 uppercase tracking-wider">
              Stop Reason
            </div>
            <div className="text-xs font-medium text-zinc-900 capitalize mt-0.5">
              {receipt?.stop_reason?.replace(/_/g, " ") ?? "in progress"}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

function MetricTile({
  icon,
  title,
  value,
  sub,
}: {
  icon: React.ReactNode;
  title: string;
  value: string;
  sub: string;
}) {
  return (
    <div className="rounded-xl border border-zinc-200 bg-white p-4 shadow-xs">
      <div className="flex items-center justify-between mb-2">
        <div className="w-7 h-7 rounded-lg bg-zinc-100 flex items-center justify-center">
          {icon}
        </div>
        <span className="text-[10px] font-bold text-zinc-500 uppercase">{title}</span>
      </div>
      <div className="text-xl font-bold text-zinc-950">{value}</div>
      <div className="text-[11px] text-zinc-500 mt-0.5 capitalize">{sub}</div>
    </div>
  );
}
