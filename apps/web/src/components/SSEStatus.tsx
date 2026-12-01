"use client";

import { useEffect, useState } from "react";
import { cn } from "@/lib/utils";

interface SSEStatusProps {
  connected: boolean;
}

export default function SSEStatus({ connected }: SSEStatusProps) {
  return (
    <div className="flex items-center gap-1 px-3 py-1.5 rounded-full border text-[10px] font-medium">
      <div
        className={cn(
          "w-2 h-2 rounded-full",
          connected ? "bg-green-500 animate-pulse" : "bg-red-500"
        )}
      />
      <span className={cn(connected ? "text-green-700" : "text-red-700")}>
        {connected ? "Live" : "Disconnected"}
      </span>
    </div>
  );
}
