"use client";

import React from "react";
import Link from "next/link";
import { cn } from "@/lib/utils";

interface NavbarProps {
  activeRoute: "workspace" | "benchmark" | "run";
  wide?: boolean;
  rightSlot?: React.ReactNode;
  centerExtra?: React.ReactNode;
}

export default function Navbar({
  activeRoute,
  wide = false,
  rightSlot,
  centerExtra,
}: NavbarProps) {
  return (
    <div className="sticky top-3 z-50 px-4 sm:px-5 pointer-events-none">
      <nav
        aria-label="Primary navigation"
        className={cn(
          "pointer-events-auto mx-auto rounded-2xl border border-zinc-200 bg-white px-4 py-2.5 shadow-[0_8px_30px_-12px_rgba(9,9,11,0.12)] transition-all duration-200",
          wide ? "max-w-7xl" : "max-w-6xl"
        )}
      >
        <div className="flex items-center justify-between gap-3">
          {/* Left: Brand mark */}
          <Link
            href="/"
            className="group flex items-center gap-2.5 rounded-xl focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-zinc-900"
          >
            <div className="relative flex h-8.5 w-8.5 items-center justify-center rounded-xl bg-zinc-950 text-white shadow-xs transition-transform duration-150 group-hover:scale-[1.04] motion-reduce:group-hover:scale-100">
              <svg
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2"
                strokeLinecap="round"
                strokeLinejoin="round"
                className="h-4 w-4"
                aria-hidden="true"
              >
                <circle cx="5" cy="12" r="2" />
                <circle cx="19" cy="6" r="2" />
                <circle cx="19" cy="18" r="2" />
                <path d="M7 12h4l6-6" />
                <path d="M11 12l6 6" />
              </svg>
              <span
                className="absolute -top-0.5 -right-0.5 h-2 w-2 rounded-full bg-emerald-500 ring-2 ring-white"
                aria-hidden="true"
              />
            </div>
            <div className="flex items-center gap-2.5">
              <span className="text-sm sm:text-[15px] font-bold tracking-tight text-zinc-950">
                NeuroRoute
              </span>
              <span className="hidden lg:inline-block h-3.5 w-px bg-zinc-200" />
              <span className="hidden lg:inline-block text-[11px] font-medium tracking-tight text-zinc-500">
                Adaptive AI Inference
              </span>
            </div>
          </Link>

          {/* Center: Segmented Route + Optional Run Tabs */}
          <div className="flex items-center gap-2">
            <div className="inline-flex items-center gap-1 rounded-full border border-zinc-200/80 bg-zinc-100/90 p-1">
              <Link
                href="/"
                className={cn(
                  "inline-flex items-center gap-1.5 rounded-full px-3.5 py-1.5 text-xs font-medium transition-all duration-150 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-zinc-900",
                  activeRoute === "workspace"
                    ? "bg-zinc-950 text-white shadow-xs font-semibold"
                    : "text-zinc-600 hover:text-zinc-950 hover:bg-white"
                )}
              >
                {activeRoute === "workspace" && (
                  <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" aria-hidden="true" />
                )}
                Workspace
              </Link>
              <Link
                href="/benchmark"
                className={cn(
                  "inline-flex items-center gap-1.5 rounded-full px-3.5 py-1.5 text-xs font-medium transition-all duration-150 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-zinc-900",
                  activeRoute === "benchmark"
                    ? "bg-zinc-950 text-white shadow-xs font-semibold"
                    : "text-zinc-600 hover:text-zinc-950 hover:bg-white"
                )}
              >
                {activeRoute === "benchmark" && (
                  <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" aria-hidden="true" />
                )}
                Benchmark
              </Link>
            </div>

            {centerExtra && (
              <>
                <span className="hidden md:inline-block h-4 w-px bg-zinc-200" />
                {centerExtra}
              </>
            )}
          </div>

          {/* Right: Health / Controls */}
          <div className="flex items-center gap-2">{rightSlot}</div>
        </div>
      </nav>
    </div>
  );
}
