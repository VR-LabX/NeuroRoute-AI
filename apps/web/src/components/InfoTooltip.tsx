"use client";

import React, { useId, useState } from "react";
import { HelpCircle } from "lucide-react";

interface InfoTooltipProps {
  label: string;
  description: string;
}

export default function InfoTooltip({ label, description }: InfoTooltipProps) {
  const [open, setOpen] = useState(false);
  const tooltipId = useId();

  return (
    <span className="relative inline-flex items-center">
      <button
        type="button"
        aria-label={`Explain ${label}`}
        aria-describedby={open ? tooltipId : undefined}
        onMouseEnter={() => setOpen(true)}
        onMouseLeave={() => setOpen(false)}
        onFocus={() => setOpen(true)}
        onBlur={() => setOpen(false)}
        onClick={() => setOpen((v) => !v)}
        className="text-zinc-400 hover:text-zinc-700 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-zinc-900 rounded-full"
      >
        <HelpCircle className="w-3.5 h-3.5" />
      </button>
      {open && (
        <span
          id={tooltipId}
          role="tooltip"
          className="absolute bottom-full left-1/2 -translate-x-1/2 mb-2 z-50 w-56 rounded-xl border border-zinc-200 bg-zinc-950 px-3 py-2 text-[11px] leading-relaxed text-zinc-100 shadow-lg pointer-events-none"
        >
          {description}
        </span>
      )}
    </span>
  );
}
