"use client";

import { useEffect, useState } from "react";
import { cn } from "@/lib/utils";

interface SSEStatusProps {
  connected: boolean;
}

export default function SSEStatus({ connected }: SSEStatusProps) {
  return (
    <div className="flex items-center gap-2 px-3 py-1.5 rounded-full border text-[10px] font-medium">
      <div
        className={cn(
          "w-2 h-2 rounded-full",
          connected ? "bg-emerald-400 animate-pulse" : "bg-rose-400"
        )}
      />
      <span className={cn(connected ? "text-emerald-400" : "text-rose-400")}>
        {connected ? "Live" : "Standby"}
      </span>
    </div>
  );
}
