"use client";

import { useState } from "react";
import { cn } from "@/lib/utils";
import type { RunMode } from "@/types";

const MODES: Array<{ value: RunMode; label: string; description: string }> = [
  { value: "fast", label: "Fast", description: "Quick answers for simple tasks" },
  { value: "balanced", label: "Balanced", description: "Best for most queries" },
  {
    value: "high_assurance",
    label: "High Assurance",
    description: "Stricter verification for important tasks",
  },
];

interface ModeSelectorProps {
  value: RunMode;
  onChange: (value: RunMode) => void;
}

export default function ModeSelector({ value, onChange }: ModeSelectorProps) {
  return (
    <div className="flex items-center gap-4">
      <span className="text-sm font-medium text-slate-600">Mode</span>
      <div className="flex gap-1">
        {MODES.map((m) => {
          const isSelected = value === m.value;
          return (
            <button
              key={m.value}
              onClick={() => onChange(m.value)}
              className={cn(
                "px-4 py-2 text-sm rounded-lg border transition-all",
                isSelected
                  ? "bg-indigo-600 text-white border-indigo-600 shadow-sm"
                  : "bg-white text-slate-600 border-slate-200 hover:bg-slate-50 hover:border-slate-300"
              )}
            >
              <div className="font-medium">{m.label}</div>
              <div className="text-[10px] opacity-70">{m.description}</div>
            </button>
          );
        })}
      </div>
    </div>
  );
}
