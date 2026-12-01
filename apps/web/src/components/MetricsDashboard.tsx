"use client";

import { formatMs, formatCost, cn, confidenceColor, riskColor } from "@/lib/utils";
import type { Run, Receipt } from "@/types";
import { TrendingUp, DollarSign, Clock, CheckCircle, AlertTriangle } from "lucide-react";

interface MetricsDashboardProps {
  run: Run;
  receipt: Receipt | null;
  analysis: any;
}

export default function MetricsDashboard({ run, receipt, analysis }: MetricsDashboardProps) {
  const confidence = receipt?.evidence?.[0]?.confidence_level ?? "—";
  const confidenceScore = receipt?.evidence?.[0]?.confidence_score ?? 0;
  const escalationRounds = receipt?.evidence?.[0]?.escalation_rounds ?? 0;
  const verification = receipt?.evidence?.[0]?.verification ?? [];

  return (
    <div className="space-y-5">
      {/* Confidence & Risk */}
      <div className="rounded-xl border border-slate-800 bg-slate-900 p-5 shadow-lg">
        <div className="flex items-center justify-between mb-4">
          <h3 className="text-xs font-bold text-slate-400 uppercase tracking-wider">Confidence & Risk</h3>
          <div className="flex items-center gap-1">
            <span className={`w-2 h-2 rounded-full ${confidenceColor(confidence)}`} />
            <span className="text-xs font-medium text-slate-300 capitalize">{confidence}</span>
          </div>
        </div>
        <div className="space-y-3">
          <div>
            <div className="flex justify-between text-xs mb-1">
              <span className="text-slate-400">Confidence Score</span>
              <span className="text-slate-100 font-mono">{confidenceScore.toFixed(2)}</span>
            </div>
            <div className="w-full bg-slate-800 h-2 rounded-full overflow-hidden">
              <div
                className={`h-full bg-gradient-to-r from-indigo-500 to-purple-500 transition-all duration-1000`}
                style={{ width: `${Math.max(0, Math.min(100, confidenceScore * 100))}%` }}
              />
            </div>
          </div>
          <div className="flex items-center gap-3">
            <div className={`w-8 h-8 rounded-lg flex items-center justify-center ${riskColor(analysis?.risk ?? "low")}`}>
              <span className="text-xs">{analysis?.risk?.charAt(0)?.toUpperCase() ?? "L"}</span>
            </div>
            <div className="text-sm text-slate-200">
              <div className="font-medium">Risk Level</div>
              <div className="text-xs text-slate-400 capitalize">{analysis?.risk ?? "—"}</div>
            </div>
            <div className="px-2 py-1 rounded bg-slate-800 text-xs text-slate-300 border border-slate-700">
              Escalations: {escalationRounds}
            </div>
          </div>
        </div>
      </div>

      {/* Cost & Latency */}
      <div className="grid grid-cols-2 gap-4">
        <MetricTile
          icon={<DollarSign className="w-5 h-5 text-emerald-400" />}
          title="Total Cost"
          value={formatCost(receipt?.cost_usd)}
          sub={receipt?.cost_basis === "estimated" ? "estimated" : "metered"}
          trend="+0.005 vs baseline"
          trendColor="text-emerald-400"
        />
        <MetricTile
          icon={<Clock className="w-5 h-5 text-blue-400" />}
          title="Latency"
          value={formatMs(receipt?.elapsed_ms)}
          sub="end-to-end"
          trend="p95 tracked"
          trendColor="text-blue-400"
        />
      </div>

      {/* Verification */}
      <div className="rounded-xl border border-slate-800 bg-slate-900 p-5 shadow-lg">
        <h3 className="text-xs font-bold text-slate-400 uppercase tracking-wider mb-3">Verification Checks</h3>
        <div className="space-y-2">
          {verification.length > 0 ? (
            verification.map((v, i) => (
              <div key={i} className="flex items-center justify-between text-sm">
                <div className="flex items-center gap-2">
                  <span className={`w-1.5 h-1.5 rounded-full ${v.passed ? "bg-emerald-400" : "bg-rose-400"}`} />
                  <span className="text-slate-300">{v.checks.join(", ")}</span>
                </div>
                <span
                  className={cn(
                    "px-1.5 py-0.5 rounded text-[10px] font-bold",
                    v.passed ? "bg-emerald-500/20 text-emerald-400" : "bg-rose-500/20 text-rose-400"
                  )}
                >
                  {v.passed ? "PASS" : "FAIL"}
                </span>
              </div>
            ))
          ) : (
            <div className="text-center py-4 text-sm text-slate-500">
              No verification checks recorded
            </div>
          )}
        </div>
      </div>

      {/* Stop Reason */}
      <div className="rounded-xl border border-slate-800 bg-slate-800/50 p-4">
        <div className="flex items-start gap-3">
          <AlertTriangle className="w-5 h-5 text-amber-400 mt-0.5" />
          <div>
            <div className="text-xs font-bold text-slate-400 uppercase tracking-wider">Termination</div>
            <div className="text-sm text-slate-200 capitalize">
              {receipt?.stop_reason?.replace(/_/g, " ") ?? "—"}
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
  trend,
  trendColor,
}: {
  icon: React.ReactNode;
  title: string;
  value: string;
  sub: string;
  trend?: string;
  trendColor?: string;
}) {
  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900 p-4 shadow-lg">
      <div className="flex items-center justify-between mb-2">
        <div className="w-8 h-8 rounded-lg bg-slate-800 flex items-center justify-center">
          {icon}
        </div>
        {trend && (
          <span className={`text-[10px] font-medium ${trendColor}`}>{trend}</span>
        )}
      </div>
      <div className="text-2xl font-bold text-white">{value}</div>
      <div className="text-xs text-slate-400 mt-1">{sub}</div>
    </div>
  );
}
