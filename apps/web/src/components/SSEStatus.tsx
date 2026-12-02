"use client";

import { cn } from "@/lib/utils";

interface SSEStatusProps {
  connected: boolean;
}

export default function SSEStatus({ connected }: SSEStatusProps) {
  return (
    <div
      className={cn(
        "flex items-center gap-2 px-3 py-1.5 rounded-full border text-[10px] font-medium",
        connected
          ? "border-emerald-200 bg-emerald-50 text-emerald-700"
          : "border-zinc-200 bg-zinc-100 text-zinc-600"
      )}
    >
      <div
        className={cn(
          "w-2 h-2 rounded-full",
          connected ? "bg-emerald-500 animate-pulse motion-reduce:animate-none" : "bg-zinc-400"
        )}
      />
      <span>{connected ? "Live" : "Standby"}</span>
    </div>
  );
}
