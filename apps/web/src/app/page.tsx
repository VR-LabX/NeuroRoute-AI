"use client";

import { useState, useCallback, useEffect } from "react";
import { useRouter } from "next/navigation";
import {
  Zap,
  Layout,
  Brain,
  Shield,
  Paperclip,
  SlidersHorizontal,
  X,
  ChevronDown,
  ChevronUp,
  Compass,
  ArrowRight,
  History,
  Sparkles,
  CheckCircle2,
  Database,
  Trash2,
  Upload,
} from "lucide-react";
import { cn, componentLabel, taskTypeLabel, riskColor, formatCost, formatMs } from "@/lib/utils";
import {
  createRun,
  deleteDocument,
  healthCheck,
  ingestDocuments,
  listDocuments,
  listRuns,
  previewPlan,
} from "@/lib/api";
import Navbar from "@/components/Navbar";
import type {
  RunRequest,
  DemoScenario,
  RunMode,
  UploadedFilePayload,
  PlanPreview,
  RunSummary,
  StoredDocumentItem,
  VectorStoreStats,
  DocumentIngestItem,
} from "@/types";

const DEMO_SCENARIOS: DemoScenario[] = [
  {
    id: "tech-diagnosis",
    title: "Production Error Diagnosis",
    description: "Parallel log + runbook retrieval, root-cause synthesis, and independent verifier.",
    query:
      "Analyze this production error: ConnectionTimeoutError after 5000ms on db.pool, identify root cause, and recommend a fix using our documentation.",
    mode: "balanced",
    expectedRoute: ["vector-retrieval", "vector-retrieval", "mock-model", "verifier"],
    category: "Parallel DAG",
    icon: "Wrench",
  },
  {
    id: "arithmetic",
    title: "Instant Math",
    description: "Natural-language math extracts & routes to the deterministic calculator — 0 LLM calls.",
    query: "What is (144 / 12) * 7 + 25?",
    mode: "fast",
    expectedRoute: ["calculator"],
    category: "Arithmetic",
    icon: "Calculator",
  },
  {
    id: "document",
    title: "Document Q&A",
    description: "Document query routes to retrieval + synthesis model with cited source provenance.",
    query: "What does the document say about neurons and synapses?",
    mode: "balanced",
    expectedRoute: ["vector-retrieval", "mock-model"],
    category: "Document QA",
    icon: "Search",
  },
  {
    id: "high-risk",
    title: "High Risk (Risk ≠ Complexity)",
    description: "Simple medical question still escalates to stronger tier + independent verifier.",
    query: "What is the dosage of this medication?",
    mode: "fast",
    expectedRoute: ["mock-model-stronger", "verifier"],
    category: "High Risk",
    icon: "Shield",
  },
  {
    id: "controlled-recovery",
    title: "Controlled Recovery",
    description: "Demonstrates failed initial evidence check triggering bounded escalation & recovery.",
    query: "[trigger-recovery] Verify NeuroRoute bounded escalation",
    mode: "balanced",
    expectedRoute: ["mock-model", "mock-model-stronger", "verifier"],
    category: "Recovery",
    icon: "Refresh",
  },
  {
    id: "multimodal",
    title: "Multimodal Vision",
    description: "Image/chart prompt triggers multimodal processor alongside reasoning model.",
    query: "Describe the latency chart in this uploaded image",
    mode: "balanced",
    expectedRoute: ["multimodal-processor", "mock-model"],
    category: "Multimodal",
    icon: "Image",
  },
];

const ICON_MAP: Record<string, string> = {
  Wrench: "🛠️",
  Calculator: "🧮",
  Search: "🔍",
  TrendingUp: "📈",
  Brain: "🧠",
  Shield: "🛡️",
  Refresh: "🔁",
  Image: "🖼️",
};

const ALL_TOOLS = [
  "calculator",
  "vector-retrieval",
  "mock-model",
  "mock-model-stronger",
  "gemini-model-light",
  "gemini-model",
  "hf-model-light",
  "hf-model",
  "verifier",
  "multimodal-processor",
];

const MAX_FILE_BYTES = 5 * 1024 * 1024;

export default function Home() {
  const router = useRouter();
  const [query, setQuery] = useState("");
  const [mode, setMode] = useState<RunMode>("balanced");
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [maxCost, setMaxCost] = useState("");
  const [latencyTarget, setLatencyTarget] = useState("");
  const [maxModelCalls, setMaxModelCalls] = useState("");
  const [allowedTools, setAllowedTools] = useState<string[]>([]);
  const [files, setFiles] = useState<UploadedFilePayload[]>([]);
  const [loading, setLoading] = useState(false);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [preview, setPreview] = useState<PlanPreview | null>(null);
  const [recentRuns, setRecentRuns] = useState<RunSummary[]>([]);
  const [healthStatus, setHealthStatus] = useState<{
    state: "checking" | "online" | "offline";
    adapters: number;
    executionMode: string;
  }>({ state: "checking", adapters: 0, executionMode: "demo_mock" });
  const [error, setError] = useState("");
  const [selectedDemo, setSelectedDemo] = useState<string | null>(null);
  const [kbOpen, setKbOpen] = useState(false);
  const [kbLoading, setKbLoading] = useState(false);
  const [kbIngesting, setKbIngesting] = useState(false);
  const [kbError, setKbError] = useState("");
  const [kbDocs, setKbDocs] = useState<StoredDocumentItem[]>([]);
  const [kbStats, setKbStats] = useState<VectorStoreStats | null>(null);
  const [lastIngested, setLastIngested] = useState<DocumentIngestItem[]>([]);

  const loadKnowledgeBase = useCallback(async () => {
    setKbLoading(true);
    setKbError("");
    try {
      const res = await listDocuments();
      setKbStats(res.stats);
      setKbDocs(res.documents ?? []);
    } catch (err) {
      setKbStats(null);
      setKbDocs([]);
      setKbError(err instanceof Error ? err.message : "Vector database unavailable");
    } finally {
      setKbLoading(false);
    }
  }, []);

  const checkEngineHealth = useCallback(() => {
    setHealthStatus((prev) => ({ ...prev, state: "checking" }));
    healthCheck()
      .then((h) => {
        const count = h?.adapters ? Object.keys(h.adapters).length : 0;
        setHealthStatus({
          state: "online",
          adapters: count,
          executionMode: h?.execution_mode || "demo_mock",
        });
      })
      .catch(() => setHealthStatus({ state: "offline", adapters: 0, executionMode: "offline" }));
  }, []);

  useEffect(() => {
    let active = true;
    listRuns(6)
      .then((rows) => {
        if (active) setRecentRuns(rows);
      })
      .catch(() => {});
    listDocuments()
      .then((res) => {
        if (!active) return;
        setKbStats(res.stats);
        setKbDocs(res.documents ?? []);
      })
      .catch((err) => {
        if (!active) return;
        setKbError(err instanceof Error ? err.message : "Vector database unavailable");
      });
    healthCheck()
      .then((h) => {
        if (!active) return;
        const count = h?.adapters ? Object.keys(h.adapters).length : 0;
        setHealthStatus({
          state: "online",
          adapters: count,
          executionMode: h?.execution_mode || "demo_mock",
        });
      })
      .catch(() => {
        if (active) {
          setHealthStatus({ state: "offline", adapters: 0, executionMode: "offline" });
        }
      });
    return () => {
      active = false;
    };
  }, []);

  const modes: Array<{ value: RunMode; label: string; desc: string; badge: string }> = [
    { value: "fast", label: "Fast", desc: "Minimize latency & cost", badge: "Tier 0–1" },
    { value: "balanced", label: "Balanced", desc: "Quality, cost, and speed", badge: "Recommended" },
    { value: "high_assurance", label: "High Assurance", desc: "Independent verification", badge: "Strict Gate" },
  ];

  const buildRequest = useCallback(
    (overrideQuery?: string, overrideMode?: RunMode): RunRequest => {
      const request: RunRequest = {
        query: overrideQuery ?? query,
        mode: overrideMode ?? mode,
      };
      if (maxCost) request.max_cost_usd = parseFloat(maxCost);
      if (latencyTarget) request.latency_target_ms = parseInt(latencyTarget, 10);
      if (maxModelCalls) request.max_model_calls = parseInt(maxModelCalls, 10);
      if (allowedTools.length > 0) request.allowed_tools = allowedTools;
      if (files.length > 0) request.files = files;
      return request;
    },
    [query, mode, maxCost, latencyTarget, maxModelCalls, allowedTools, files]
  );

  const handleSelectDemo = useCallback(
    async (scenario: DemoScenario) => {
      setQuery(scenario.query);
      setMode(scenario.mode);
      setSelectedDemo(scenario.id);
      setError("");
      try {
        const p = await previewPlan(buildRequest(scenario.query, scenario.mode));
        setPreview(p);
      } catch (err) {
        setPreview(null);
        setError(err instanceof Error ? err.message : "Failed to preview scenario route");
      }
    },
    [buildRequest]
  );

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const selected = Array.from(e.target.files ?? []);
    if (selected.length === 0) return;
    setError("");

    const nextFiles: UploadedFilePayload[] = [...files];
    for (const file of selected) {
      if (nextFiles.length >= 5) {
        setError("Maximum 5 files allowed.");
        break;
      }
      if (file.size > MAX_FILE_BYTES) {
        setError(`File '${file.name}' exceeds 5 MB limit.`);
        continue;
      }
      const mime = file.type || "text/plain";
      const extOk = /\.(txt|md|csv|json|pdf|png|jpe?g|webp|gif|svg|wav|mp3|m4a)$/i.test(file.name);
      const mimeOk =
        mime.startsWith("text/") ||
        mime.startsWith("image/") ||
        mime.startsWith("audio/") ||
        mime === "application/pdf" ||
        mime === "application/json";
      if (!extOk && !mimeOk) {
        setError(`Unsupported file type '${file.name}'. Allowed: PDF, TXT, MD, CSV, JSON, images, audio.`);
        continue;
      }
      if (
        mime.startsWith("text/") ||
        mime === "application/json" ||
        /\.(md|csv)$/i.test(file.name)
      ) {
        const text = await file.text();
        nextFiles.push({
          filename: file.name,
          mime_type: mime || "text/plain",
          size: file.size,
          content: text.slice(0, 20000),
        });
      } else {
        const buffer = await file.arrayBuffer();
        const bytes = new Uint8Array(buffer);
        let binary = "";
        for (let i = 0; i < bytes.byteLength; i++) {
          binary += String.fromCharCode(bytes[i]);
        }
        nextFiles.push({
          filename: file.name,
          mime_type: mime,
          size: file.size,
          base64_content: btoa(binary),
        });
      }
    }
    setFiles(nextFiles);
    setPreview(null);
    e.target.value = "";
  };

  const handleIngestDocuments = async (targetFiles: UploadedFilePayload[]) => {
    const docFiles = targetFiles.filter(
      (f) => !f.mime_type.startsWith("image/") && !f.mime_type.startsWith("audio/")
    );
    if (docFiles.length === 0) {
      setKbError("Attach at least one text, Markdown, CSV, JSON, or PDF document to index into ChromaDB.");
      return;
    }
    setKbIngesting(true);
    setKbError("");
    try {
      const res = await ingestDocuments(docFiles, "docs");
      setLastIngested(res.ingested ?? []);
      setKbStats(res.stats);
      setKbOpen(true);
      await loadKnowledgeBase();
    } catch (err) {
      setLastIngested([]);
      setKbError(err instanceof Error ? err.message : "Document ingestion failed");
    } finally {
      setKbIngesting(false);
    }
  };

  const handleDeleteKbDoc = async (docId: string) => {
    setKbError("");
    try {
      await deleteDocument(docId);
      setLastIngested((prev) => prev.filter((item) => item.document_id !== docId));
      await loadKnowledgeBase();
    } catch (err) {
      setKbError(err instanceof Error ? err.message : "Failed to delete document");
    }
  };

  const toggleTool = (tool: string) => {
    setAllowedTools((prev) =>
      prev.includes(tool) ? prev.filter((t) => t !== tool) : [...prev, tool]
    );
    setPreview(null);
  };

  const handlePreview = async () => {
    if (!query.trim()) return;
    setError("");
    setPreviewLoading(true);
    try {
      const p = await previewPlan(buildRequest());
      setPreview(p);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Preview failed");
    } finally {
      setPreviewLoading(false);
    }
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (loading) return;
    setError("");
    setLoading(true);
    try {
      const res = await createRun(buildRequest());
      router.push(`/run/${res.run_id}`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to create run");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-grid-pattern text-zinc-950">
      <Navbar
        activeRoute="workspace"
        rightSlot={
          <button
            type="button"
            onClick={checkEngineHealth}
            title="Click to re-check backend health"
            className={cn(
              "inline-flex items-center gap-1.5 text-[11px] font-medium px-3 py-1.5 rounded-full border transition-all",
              healthStatus.state === "online"
                ? "bg-emerald-50/90 text-emerald-700 border-emerald-200 hover:bg-emerald-100/70"
                : healthStatus.state === "offline"
                ? "bg-rose-50/90 text-rose-700 border-rose-200 hover:bg-rose-100/70"
                : "bg-zinc-100 text-zinc-600 border-zinc-200"
            )}
          >
            <span
              className={cn(
                "w-1.5 h-1.5 rounded-full",
                healthStatus.state === "online"
                  ? "bg-emerald-500 animate-pulse motion-reduce:animate-none"
                  : healthStatus.state === "offline"
                  ? "bg-rose-500"
                  : "bg-zinc-400"
              )}
            />
            <span className="hidden sm:inline">
              {healthStatus.state === "online"
                ? `${healthStatus.executionMode === "live_provider" ? "Live Provider" : "Local Engine"} · ${healthStatus.adapters}`
                : healthStatus.state === "offline"
                ? "Offline (Retry)"
                : "Checking…"}
            </span>
            <span className="sm:hidden">
              {healthStatus.state === "online"
                ? "Ready"
                : healthStatus.state === "offline"
                ? "Offline"
                : "…"}
            </span>
          </button>
        }
      />

      {/* Main Centered Container */}
      <main className="max-w-6xl mx-auto px-5 py-10 space-y-12">
        {/* Hero */}
        <section className="max-w-4xl mx-auto text-center space-y-4">
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-white border border-zinc-200 text-xs font-medium text-zinc-700 shadow-2xs">
            <Sparkles className="w-3.5 h-3.5 text-zinc-900" />
            SNH-AI-02 · Self-Optimizing AI Inference Architecture
          </div>
          <h2 className="text-4xl sm:text-5xl font-extrabold text-zinc-950 tracking-tight leading-[1.12]">
            Evidence-Aware{" "}
            <span className="text-zinc-700">
              Adaptive AI
            </span>
          </h2>
          <p className="text-base sm:text-lg text-zinc-600 max-w-2xl mx-auto leading-relaxed">
            Every input receives its own bounded compute graph, evidence-gated verification,
            and measurable cost &amp; latency proof against a fixed baseline.
          </p>
        </section>

        {/* Prompt Command Card */}
        <section className="max-w-4xl mx-auto">
          <form
            onSubmit={handleSubmit}
            className="rounded-3xl border border-zinc-200 bg-white p-6 sm:p-7 shadow-sm space-y-5"
          >
            <div className="flex flex-col lg:flex-row gap-5">
              {/* Left: Prompt + Attachments */}
              <div className="flex-1 flex flex-col">
                <div className="flex items-center justify-between mb-2">
                  <label className="text-xs font-semibold text-zinc-700 uppercase tracking-wider">
                    What would you like to solve?
                  </label>
                  <span className="text-[11px] text-zinc-500">{query.length} / 4000</span>
                </div>
                <textarea
                  value={query}
                  maxLength={4000}
                  onChange={(e) => {
                    setQuery(e.target.value);
                    setPreview(null);
                  }}
                  placeholder="Ask a question, paste an error log, enter math, or attach a document/image…"
                  className="w-full h-36 rounded-2xl border border-zinc-200 bg-zinc-50 px-4 py-3.5 text-sm text-zinc-950 placeholder:text-zinc-400 focus:ring-2 focus:ring-zinc-900/20 focus:border-zinc-900 focus:bg-white outline-none resize-none transition-all"
                  rows={4}
                />

                {/* Attachment bar */}
                <div className="mt-3 flex flex-wrap items-center gap-2">
                  <label className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl border border-zinc-200 bg-zinc-50 hover:bg-zinc-100 hover:border-zinc-300 text-xs font-medium text-zinc-700 cursor-pointer transition-all">
                    <Paperclip className="w-3.5 h-3.5 text-zinc-700" />
                    <span>Attach PDF / Text / Image / Audio</span>
                    <input
                      type="file"
                      multiple
                      accept=".txt,.md,.csv,.json,.pdf,image/*,audio/*"
                      onChange={handleFileChange}
                      className="hidden"
                    />
                  </label>
                  {files.length > 0 && (
                    <button
                      type="button"
                      onClick={() => handleIngestDocuments(files)}
                      disabled={kbIngesting}
                      className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl border border-emerald-200 bg-emerald-50 hover:bg-emerald-100 text-xs font-medium text-emerald-800 disabled:opacity-50 transition-all"
                    >
                      <Upload className="w-3.5 h-3.5" />
                      <span>{kbIngesting ? "Indexing…" : "Index in Vector Store"}</span>
                    </button>
                  )}
                  {files.map((f, idx) => (
                    <span
                      key={`${f.filename}-${idx}`}
                      className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-xl bg-zinc-100 border border-zinc-200 text-xs text-zinc-800"
                    >
                      <span className="truncate max-w-[160px]">{f.filename}</span>
                      <button
                        type="button"
                        onClick={() => setFiles((prev) => prev.filter((_, i) => i !== idx))}
                        className="text-zinc-500 hover:text-zinc-950"
                      >
                        <X className="w-3 h-3" />
                      </button>
                    </span>
                  ))}
                </div>
                {healthStatus.state === "offline" && (
                  <p className="mt-2.5 text-xs font-medium text-amber-800 bg-amber-50 border border-amber-200 rounded-lg px-3 py-2">
                    Backend engine unreachable right now — click &ldquo;Offline (Retry)&rdquo; in the top bar or verify the API server is running before executing.
                  </p>
                )}
                {error && (
                  <p className="mt-2.5 text-xs font-medium text-rose-700 bg-rose-50 border border-rose-200 rounded-lg px-3 py-2">
                    {error}
                  </p>
                )}
              </div>

              {/* Right: Mode Selection + Execute */}
              <div className="flex flex-col justify-between gap-3 w-full lg:w-72">
                <div className="space-y-2">
                  <div className="text-xs font-semibold text-zinc-700 uppercase tracking-wider">
                    Response Preference
                  </div>
                  <div className="flex flex-col gap-2">
                    {modes.map((m) => {
                      const isSelected = mode === m.value;
                      return (
                        <button
                          key={m.value}
                          type="button"
                          onClick={() => {
                            setMode(m.value);
                            setPreview(null);
                          }}
                          className={cn(
                            "px-3.5 py-2.5 text-left rounded-xl border transition-all",
                            isSelected
                              ? "bg-zinc-950 text-white border-zinc-950 shadow-xs"
                              : "bg-zinc-50 text-zinc-800 border-zinc-200 hover:bg-zinc-100 hover:border-zinc-300"
                          )}
                        >
                          <div className="flex items-center justify-between">
                            <span className="text-xs font-semibold">{m.label}</span>
                            <span
                              className={cn(
                                "text-[10px] px-1.5 py-0.5 rounded font-medium",
                                isSelected
                                  ? "bg-zinc-800 text-zinc-200"
                                  : "bg-zinc-200/70 text-zinc-600"
                              )}
                            >
                              {m.badge}
                            </span>
                          </div>
                          <div
                            className={cn(
                              "text-[11px] mt-0.5",
                              isSelected ? "text-zinc-300" : "text-zinc-500"
                            )}
                          >
                            {m.desc}
                          </div>
                        </button>
                      );
                    })}
                  </div>
                </div>

                <div className="flex gap-2 pt-1">
                  <button
                    type="button"
                    onClick={handlePreview}
                    disabled={loading || previewLoading || !query.trim()}
                    className="px-3.5 py-3 rounded-xl text-xs font-semibold border border-zinc-200 bg-zinc-50 text-zinc-800 hover:bg-zinc-100 disabled:opacity-40 flex items-center justify-center gap-1.5 transition-all"
                    title="Inspect proposed route without executing"
                  >
                    <Compass className="w-3.5 h-3.5 text-zinc-700" />
                    {previewLoading ? "…" : "Explore"}
                  </button>
                  <button
                    type="submit"
                    disabled={loading || previewLoading || !query.trim() || preview?.feasible === false}
                    className={cn(
                      "flex-1 py-3 px-4 rounded-xl text-sm font-semibold transition-all flex items-center justify-center gap-2",
                      loading || previewLoading || !query.trim() || preview?.feasible === false
                        ? "bg-zinc-200 text-zinc-400 cursor-not-allowed"
                        : "bg-zinc-950 text-white hover:bg-zinc-800 shadow-xs active:scale-[0.99] motion-reduce:active:scale-100"
                    )}
                  >
                    <Zap className="w-4 h-4" />
                    {loading ? "Routing…" : "Route & Execute"}
                  </button>
                </div>
              </div>
            </div>

            {/* Interactive Route Preview Card */}
            {preview && (
              <div
                className={cn(
                  "nr-fade-slide-in rounded-2xl border p-4 sm:p-5 space-y-3.5",
                  preview.feasible
                    ? "border-zinc-300 bg-zinc-50"
                    : "border-rose-300 bg-rose-50/70"
                )}
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <Compass className="w-4 h-4 text-zinc-900" />
                    <span className="text-xs font-bold text-zinc-900 uppercase tracking-wider">
                      Proposed Route Preview
                    </span>
                    <span
                      className={cn(
                        "text-[10px] px-2 py-0.5 rounded-full border",
                        preview.feasible
                          ? "bg-white text-zinc-600 border-zinc-200"
                          : "bg-rose-100 text-rose-800 border-rose-200 font-semibold"
                      )}
                    >
                      {preview.feasible
                        ? "Dry-run preview (not yet executed)"
                        : "Blocked by constraints"}
                    </span>
                  </div>
                  <span className="text-xs font-mono text-emerald-700 bg-emerald-50 border border-emerald-200 px-2.5 py-0.5 rounded-full">
                    Est. ${preview.estimated_cost_usd.toFixed(4)} • ~{preview.estimated_latency_ms} ms
                  </span>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5 text-xs">
                  <div className="rounded-xl bg-white border border-zinc-200 p-3">
                    <div className="text-[10px] text-zinc-500 uppercase font-semibold">
                      Task Complexity
                    </div>
                    <div className="font-semibold text-zinc-950 capitalize mt-1">
                      {preview.complexity} · {taskTypeLabel(preview.task_type)}
                    </div>
                  </div>
                  <div className="rounded-xl bg-white border border-zinc-200 p-3">
                    <div className="text-[10px] text-zinc-500 uppercase font-semibold">
                      Evidence Required
                    </div>
                    <div className="font-semibold text-zinc-950 capitalize mt-1">
                      {preview.evidence_required}
                    </div>
                  </div>
                  <div className="rounded-xl bg-white border border-zinc-200 p-3">
                    <div className="text-[10px] text-zinc-500 uppercase font-semibold">
                      Risk Sensitivity
                    </div>
                    <div
                      className={cn(
                        "font-semibold capitalize mt-1 inline-block px-2 py-0.5 rounded border text-[11px]",
                        riskColor(preview.risk)
                      )}
                    >
                      {preview.risk}
                    </div>
                  </div>
                </div>

                <div className="flex flex-wrap items-center gap-2 pt-0.5">
                  {preview.components.map((c, i) => (
                    <div key={`${c}-${i}`} className="flex items-center gap-2">
                      <span className="px-3 py-1 rounded-xl bg-zinc-950 border border-zinc-950 text-xs font-mono font-medium text-white">
                        {componentLabel(c)}
                      </span>
                      {i < preview.components.length - 1 && (
                        <ArrowRight className="w-3.5 h-3.5 text-zinc-400" />
                      )}
                    </div>
                  ))}
                </div>
                <p className="text-xs text-zinc-600 leading-relaxed">{preview.rationale}</p>
              </div>
            )}

            {/* Advanced Constraints */}
            <div className="pt-3 border-t border-zinc-200">
              <button
                type="button"
                onClick={() => setShowAdvanced((v) => !v)}
                className="flex items-center gap-2 text-xs font-medium text-zinc-600 hover:text-zinc-950 transition-colors"
              >
                <SlidersHorizontal className="w-3.5 h-3.5 text-zinc-800" />
                <span>Advanced Budget &amp; Policy Constraints</span>
                {showAdvanced ? (
                  <ChevronUp className="w-3.5 h-3.5" />
                ) : (
                  <ChevronDown className="w-3.5 h-3.5" />
                )}
              </button>

              {showAdvanced && (
                <div className="mt-4 grid grid-cols-1 md:grid-cols-4 gap-4 pt-4 border-t border-zinc-200">
                  <div>
                    <label className="block text-[11px] font-medium text-zinc-600 mb-1.5">
                      Max Cost Budget (USD, cap $1.00)
                    </label>
                    <input
                      type="number"
                      step="0.001"
                      min="0"
                      max="1"
                      value={maxCost}
                      onChange={(e) => setMaxCost(e.target.value)}
                      placeholder="e.g. 0.005"
                      className="w-full rounded-xl border border-zinc-200 bg-zinc-50 px-3 py-2 text-xs text-zinc-950 outline-none focus:ring-1 focus:ring-zinc-900 focus:bg-white"
                    />
                  </div>
                  <div>
                    <label className="block text-[11px] font-medium text-zinc-600 mb-1.5">
                      Latency Target (ms)
                    </label>
                    <input
                      type="number"
                      step="50"
                      min="50"
                      max="30000"
                      value={latencyTarget}
                      onChange={(e) => setLatencyTarget(e.target.value)}
                      placeholder="e.g. 500"
                      className="w-full rounded-xl border border-zinc-200 bg-zinc-50 px-3 py-2 text-xs text-zinc-950 outline-none focus:ring-1 focus:ring-zinc-900 focus:bg-white"
                    />
                  </div>
                  <div>
                    <label className="block text-[11px] font-medium text-zinc-600 mb-1.5">
                      Max Model Calls
                    </label>
                    <input
                      type="number"
                      step="1"
                      min="1"
                      max="20"
                      value={maxModelCalls}
                      onChange={(e) => setMaxModelCalls(e.target.value)}
                      placeholder="e.g. 2"
                      className="w-full rounded-xl border border-zinc-200 bg-zinc-50 px-3 py-2 text-xs text-zinc-950 outline-none focus:ring-1 focus:ring-zinc-900 focus:bg-white"
                    />
                  </div>
                  <div>
                    <label className="block text-[11px] font-medium text-zinc-600 mb-1.5">
                      Allowed Tools (empty = all allowlisted)
                    </label>
                    <div className="flex flex-wrap gap-1.5">
                      {ALL_TOOLS.map((tool) => {
                        const active = allowedTools.includes(tool);
                        return (
                          <button
                            key={tool}
                            type="button"
                            onClick={() => toggleTool(tool)}
                            className={cn(
                              "px-2.5 py-1 rounded-lg text-[10px] font-medium border transition-colors",
                              active
                                ? "bg-zinc-950 border-zinc-950 text-white"
                                : "bg-zinc-50 border-zinc-200 text-zinc-600 hover:text-zinc-950"
                            )}
                          >
                            {componentLabel(tool)}
                          </button>
                        );
                      })}
                    </div>
                  </div>
                </div>
              )}
            </div>
          </form>
        </section>

        {/* Persistent Document Knowledge Base (ChromaDB Ingestion & Status) */}
        <section className="max-w-4xl mx-auto">
          <div className="rounded-2xl border border-zinc-200 bg-white px-5 py-4 shadow-2xs space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <button
                type="button"
                onClick={() => setKbOpen((v) => !v)}
                className="flex items-center gap-2.5 text-left"
              >
                <Database className="w-4 h-4 text-zinc-800 shrink-0" />
                <div>
                  <div className="text-xs font-bold text-zinc-800 uppercase tracking-wider">
                    Document Vector Store
                  </div>
                  <div className="text-[11px] text-zinc-500">
                    {kbError
                      ? "Vector store unavailable — see error below"
                      : kbStats
                      ? `${kbStats.document_count} doc(s) · ${kbStats.vector_count} chunks · ${kbStats.embedding_model}`
                      : "Checking persistent ChromaDB index…"}
                  </div>
                </div>
                {kbOpen ? (
                  <ChevronUp className="w-4 h-4 text-zinc-500" />
                ) : (
                  <ChevronDown className="w-4 h-4 text-zinc-500" />
                )}
              </button>
              <div className="flex items-center gap-2">
                <label className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl border border-zinc-200 bg-zinc-50 hover:bg-zinc-100 text-xs font-medium text-zinc-800 cursor-pointer transition-colors">
                  <Upload className="w-3.5 h-3.5" />
                  <span>{kbIngesting ? "Ingesting…" : "Ingest Document"}</span>
                  <input
                    type="file"
                    multiple
                    accept=".txt,.md,.csv,.json,.pdf"
                    onChange={async (e) => {
                      const picked = Array.from(e.target.files ?? []);
                      if (picked.length === 0) return;
                      setKbError("");
                      const payloads: UploadedFilePayload[] = [];
                      for (const file of picked) {
                        if (file.size > MAX_FILE_BYTES) {
                          setKbError(`File '${file.name}' exceeds 5 MB limit.`);
                          continue;
                        }
                        const mime = file.type || "text/plain";
                        if (mime.startsWith("text/") || mime === "application/json" || /\.(md|csv)$/i.test(file.name)) {
                          payloads.push({
                            filename: file.name,
                            mime_type: mime,
                            size: file.size,
                            content: (await file.text()).slice(0, 20000),
                          });
                        } else {
                          const buf = await file.arrayBuffer();
                          const bytes = new Uint8Array(buf);
                          let bin = "";
                          for (let i = 0; i < bytes.byteLength; i++) bin += String.fromCharCode(bytes[i]);
                          payloads.push({
                            filename: file.name,
                            mime_type: mime || "application/pdf",
                            size: file.size,
                            base64_content: btoa(bin),
                          });
                        }
                      }
                      e.target.value = "";
                      if (payloads.length > 0) await handleIngestDocuments(payloads);
                    }}
                    className="hidden"
                  />
                </label>
                <button
                  type="button"
                  onClick={loadKnowledgeBase}
                  disabled={kbLoading}
                  className="px-2.5 py-1.5 rounded-xl border border-zinc-200 bg-white hover:bg-zinc-50 text-xs font-medium text-zinc-700 disabled:opacity-50"
                >
                  {kbLoading ? "Refreshing…" : "Refresh"}
                </button>
              </div>
            </div>

            {kbError && (
              <div className="rounded-xl border border-rose-200 bg-rose-50 px-3.5 py-2.5 text-xs text-rose-800">
                <strong>Vector DB / Ingestion Error:</strong> {kbError}
              </div>
            )}

            {lastIngested.length > 0 && (
              <div className="rounded-xl border border-emerald-200 bg-emerald-50/70 px-3.5 py-2.5 text-xs text-emerald-950 space-y-1">
                <div className="font-semibold">Ingestion Status</div>
                <ul className="space-y-0.5 font-mono text-[11px]">
                  {lastIngested.map((item) => (
                    <li key={item.document_id}>
                      {item.filename} ({item.document_id}): {item.status} · {item.chunk_count} chunks
                      {item.deduplicated ? " (deduplicated)" : item.replaced ? " (replaced)" : ""}
                    </li>
                  ))}
                </ul>
              </div>
            )}

            {kbOpen && !kbError && (
              <div className="pt-2 border-t border-zinc-100 space-y-2">
                {kbDocs.length === 0 ? (
                  <p className="text-xs text-zinc-500">No corpus documents stored yet.</p>
                ) : (
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                    {kbDocs.map((doc) => (
                      <div
                        key={doc.document_id}
                        className="rounded-xl border border-zinc-200 bg-zinc-50/70 px-3 py-2 flex items-center justify-between gap-2 text-xs"
                      >
                        <div className="min-w-0">
                          <div className="font-semibold text-zinc-900 truncate">{doc.filename}</div>
                          <div className="text-[10px] font-mono text-zinc-500 truncate">
                            {doc.document_id} · {doc.chunk_count} chunks
                            {doc.page_count ? ` · ${doc.page_count}p` : ""}
                          </div>
                        </div>
                        <button
                          type="button"
                          onClick={() => handleDeleteKbDoc(doc.document_id)}
                          aria-label={`Delete ${doc.filename}`}
                          className="p-1.5 rounded-lg text-zinc-500 hover:text-rose-700 hover:bg-rose-50 transition-colors shrink-0"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>
        </section>

        {/* Judge Demo Scenarios */}
        <section className="space-y-4">
          <div className="flex items-center justify-between">
            <h3 className="text-xs font-bold text-zinc-500 uppercase tracking-wider">
              Sample Scenarios — Click to Populate &amp; Preview Route
            </h3>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
            {DEMO_SCENARIOS.map((scenario) => {
              const isSelected = selectedDemo === scenario.id;
              return (
                <button
                  key={scenario.id}
                  type="button"
                  onClick={() => handleSelectDemo(scenario)}
                  className={cn(
                    "group p-5 rounded-2xl border text-left transition-all flex flex-col justify-between gap-3",
                    isSelected
                      ? "border-zinc-900 bg-white ring-1 ring-zinc-900 shadow-sm"
                      : "border-zinc-200 bg-white hover:border-zinc-400 hover:shadow-xs"
                  )}
                >
                  <div>
                    <div className="flex items-center justify-between mb-3">
                      <span className="w-9 h-9 rounded-xl bg-zinc-100 border border-zinc-200 flex items-center justify-center text-base group-hover:scale-105 motion-reduce:group-hover:scale-100 transition-transform">
                        {ICON_MAP[scenario.icon] ?? "⚙️"}
                      </span>
                      <span className="text-[10px] font-semibold text-emerald-700 bg-emerald-50 border border-emerald-200 px-2 py-0.5 rounded-full">
                        {scenario.category}
                      </span>
                    </div>
                    <div className="font-semibold text-sm text-zinc-950 flex items-center gap-1.5">
                      {scenario.title}
                      {isSelected && <CheckCircle2 className="w-3.5 h-3.5 text-zinc-900" />}
                    </div>
                    <p className="text-xs text-zinc-600 mt-1.5 leading-relaxed">
                      {scenario.description}
                    </p>
                  </div>
                  <div className="pt-2.5 border-t border-zinc-100 text-[10px] font-mono text-zinc-500 truncate">
                    {scenario.expectedRoute.map(componentLabel).join(" → ")}
                  </div>
                </button>
              );
            })}
          </div>
        </section>

        {/* Recent Runs */}
        {recentRuns.length > 0 && (
          <section className="space-y-3">
            <div className="flex items-center gap-2">
              <History className="w-4 h-4 text-zinc-700" />
              <h3 className="text-xs font-bold text-zinc-500 uppercase tracking-wider">
                Recent Executions (Click to Inspect Graph &amp; Replay Proof)
              </h3>
            </div>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
              {recentRuns.map((r) => (
                <button
                  key={r.run_id}
                  type="button"
                  onClick={() => router.push(`/run/${r.run_id}`)}
                  className="rounded-2xl border border-zinc-200 bg-white hover:border-zinc-400 hover:shadow-xs p-4 text-left transition-all flex items-center justify-between gap-4"
                >
                  <div className="min-w-0">
                    <div className="text-xs font-semibold text-zinc-950 truncate">
                      {r.query || r.run_id}
                    </div>
                    <div className="text-[11px] text-zinc-600 mt-1 font-mono truncate">
                      {r.route.map(componentLabel).join(" → ")}
                    </div>
                  </div>
                  <div className="text-right shrink-0">
                    <div className="text-xs font-mono font-semibold text-emerald-700">
                      {formatCost(r.cost_usd)}
                    </div>
                    <div className="text-[10px] text-zinc-500 mt-0.5">{formatMs(r.elapsed_ms)}</div>
                  </div>
                </button>
              ))}
            </div>
          </section>
        )}

        {/* Core Pillars */}
        <section className="pt-8 border-t border-zinc-200">
          <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
            {[
              {
                title: "Adaptive Compute Graph",
                desc: "Dynamically adds, parallelizes, or skips steps per input — from 0-LLM math to multi-source DAGs.",
                icon: <Layout className="w-5 h-5 text-zinc-900" />,
              },
              {
                title: "Evidence-Gated Answers",
                desc: "Checks claims against logs, documents, and deterministic math; escalates or abstains on gaps.",
                icon: <Shield className="w-5 h-5 text-emerald-600" />,
              },
              {
                title: "Quality-Budget Controller",
                desc: "Optimizes cost and latency within hard limits, backed by Route Replay & Proof.",
                icon: <Brain className="w-5 h-5 text-zinc-800" />,
              },
            ].map((feature, i) => (
              <div
                key={i}
                className="rounded-2xl border border-zinc-200 bg-white p-5 shadow-2xs"
              >
                <div className="w-10 h-10 rounded-xl bg-zinc-100 border border-zinc-200 flex items-center justify-center mb-3">
                  {feature.icon}
                </div>
                <h4 className="font-semibold text-sm text-zinc-950 mb-1.5">{feature.title}</h4>
                <p className="text-xs text-zinc-600 leading-relaxed">{feature.desc}</p>
              </div>
            ))}
          </div>
        </section>
      </main>
    </div>
  );
}
