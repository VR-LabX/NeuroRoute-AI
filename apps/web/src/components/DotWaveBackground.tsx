"use client";

import { useEffect, useRef } from "react";

export default function DotWaveBackground() {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const motionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
    let reduceMotion = motionQuery.matches;
    let rafId = 0;
    let width = 0;
    let height = 0;
    let dpr = 1;

    const SPACING = 22;
    const BASE_RADIUS = 0.85;
    const CREST_RADIUS = 3.4;
    const BASE_ALPHA = 0.08;
    const CREST_ALPHA = 0.52;

    const resize = () => {
      width = window.innerWidth;
      height = window.innerHeight;
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.floor(width * dpr);
      canvas.height = Math.floor(height * dpr);
      canvas.style.width = `${width}px`;
      canvas.style.height = `${height}px`;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };

    const drawFrame = (timeSec: number) => {
      ctx.clearRect(0, 0, width, height);

      const cols = Math.ceil(width / SPACING) + 2;
      const rows = Math.ceil(height / SPACING) + 2;
      const offsetX = ((width % SPACING) || SPACING) * 0.5;
      const offsetY = ((height % SPACING) || SPACING) * 0.5;

      for (let r = 0; r < rows; r++) {
        const y = offsetY + r * SPACING;
        for (let c = 0; c < cols; c++) {
          const x = offsetX + c * SPACING;

          if (reduceMotion) {
            ctx.fillStyle = "rgba(24, 24, 27, 0.16)";
            ctx.beginPath();
            ctx.arc(x, y, 1.3, 0, Math.PI * 2);
            ctx.fill();
            continue;
          }

          // Clear rolling wave crests + cross-ripple with 3D vertical bob & radius swell
          const wave1 = Math.sin(x * 0.028 + y * 0.014 - timeSec * 4.2);
          const wave2 = Math.sin(x * 0.015 - y * 0.022 - timeSec * 3.1);
          const combined = (wave1 * 0.65 + wave2 * 0.35 + 1) * 0.5; // [0, 1]
          const crest = combined * combined * combined; // sharp wave ridge

          const radius = BASE_RADIUS + (CREST_RADIUS - BASE_RADIUS) * crest;
          const alpha = BASE_ALPHA + (CREST_ALPHA - BASE_ALPHA) * crest;
          const drawX = x + wave2 * 2.0;
          const drawY = y - crest * 4.5;

          ctx.fillStyle = `rgba(24, 24, 27, ${alpha.toFixed(3)})`;
          ctx.beginPath();
          ctx.arc(drawX, drawY, radius, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    };

    const startTime = performance.now();

    const tick = (now: number) => {
      if (document.hidden) return;
      const elapsedSec = (now - startTime) * 0.001;
      drawFrame(elapsedSec);
      if (!reduceMotion) {
        rafId = window.requestAnimationFrame(tick);
      }
    };

    const handleVisibility = () => {
      if (!document.hidden && !reduceMotion) {
        window.cancelAnimationFrame(rafId);
        rafId = window.requestAnimationFrame(tick);
      }
    };

    const handleMotionChange = (e: MediaQueryListEvent) => {
      reduceMotion = e.matches;
      window.cancelAnimationFrame(rafId);
      drawFrame((performance.now() - startTime) * 0.001);
      if (!reduceMotion) {
        rafId = window.requestAnimationFrame(tick);
      }
    };

    resize();
    drawFrame(0);
    if (!reduceMotion) {
      rafId = window.requestAnimationFrame(tick);
    }

    window.addEventListener("resize", resize);
    document.addEventListener("visibilitychange", handleVisibility);
    motionQuery.addEventListener("change", handleMotionChange);

    return () => {
      window.cancelAnimationFrame(rafId);
      window.removeEventListener("resize", resize);
      document.removeEventListener("visibilitychange", handleVisibility);
      motionQuery.removeEventListener("change", handleMotionChange);
    };
  }, []);

  return (
    <canvas
      ref={canvasRef}
      aria-hidden="true"
      className="pointer-events-none fixed inset-0 z-0"
    />
  );
}
