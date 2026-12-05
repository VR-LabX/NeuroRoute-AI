"use client";

import { useState, useCallback, useEffect } from "react";
import { useRouter } from "next/navigation";
import {
  Zap,
  Layout,
  Brain,
  Shield,
  ShieldCheck,
  Paperclip,
  SlidersHorizontal,
  X,
  ChevronDown,
  ChevronUp,
  ChevronRight,
  Compass,
  ArrowRight,
  History,
  Sparkles,
  CheckCircle2,
  Database,
  Trash2,
  Upload,
  Wrench,
  Calculator,
  Search,
  RefreshCw,
  Image as ImageIcon,
  Gauge,
  FileText,
  Terminal,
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
    description:
      "Retrieve relevant logs and documentation, synthesize findings, and verify the result when required.",
    query:
      "Analyze this production error: ConnectionTimeoutError after 5000ms on db.pool, identify root cause, and recommend a fix using our documentation.",
    mode: "balanced",
    expectedRoute: ["vector-retrieval", "vector-retrieval", "mock-model", "verifier"],
    category: "Diagnostics",
    icon: "Wrench",
  },
  {
    id: "arithmetic",
    title: "Instant Math",
    description: "Route supported arithmetic tasks to a deterministic calculator.",
    query: "What is (144 / 12) * 7 + 25?",
    mode: "fast",
    expectedRoute: ["calculator"],
    category: "Arithmetic",
    icon: "Calculator",
  },
  {
    id: "document",
    title: "Document Q&A",
    description:
      "Retrieve relevant document passages and generate answers with source attribution.",
    query: "What does the document say about neurons and synapses?",
    mode: "balanced",
    expectedRoute: ["vector-retrieval", "mock-model"],
    category: "Document QA",
    icon: "Search",
  },
  {
    id: "high-risk",
    title: "High-Risk Query",
    description: "Apply configured risk policies and verification requirements.",
    query: "What is the dosage of this medication?",
    mode: "fast",
    expectedRoute: ["mock-model-stronger", "verifier"],
    category: "High Risk",
    icon: "Shield",
  },
  {
    id: "controlled-recovery",
    title: "Controlled Recovery",
    description:
      "Demonstrate a real verification failure, escalation, retry, or recovery path when supported.",
    query: "[trigger-recovery] Verify NeuroRoute bounded escalation",
    mode: "balanced",
    expectedRoute: ["mock-model", "mock-model-stronger", "verifier"],
    category: "Recovery",
    icon: "Refresh",
  },
  {
    id: "multimodal",
    title: "Multimodal Analysis",
    description:
      "Process supported image or document inputs using the available multimodal components.",
    query: "Describe the latency chart in this uploaded image",
    mode: "balanced",
    expectedRoute: ["multimodal-processor", "mock-model"],
    category: "Multimodal",
    icon: "Image",
  },
];

function ScenarioIcon({ icon }: { icon: string }) {
  const cls = "w-4 h-4 text-zinc-800 group-hover:text-zinc-950 transition-colors";
  switch (icon) {
    case "Wrench":
      return <Wrench className={cls} />;
    case "Calculator":
      return <Calculator className={cls} />;
    case "Search":
      return <Search className={cls} />;
    case "Shield":
      return <ShieldCheck className="w-4 h-4 text-emerald-700" />;
    case "Refresh":
      return <RefreshCw className={cls} />;
    case "Image":
      return <ImageIcon className={cls} />;
    default:
      return <Sparkles className={cls} />;
  }
}

function formatAttachmentSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function fileExtBadge(filename: string, mime: string): string {
  const ext = filename.split(".").pop()?.toUpperCase();
  if (ext && ext.length <= 4) return ext;
  if (mime.startsWith("image/")) return "IMG";
  if (mime.startsWith("audio/")) return "AUD";
  if (mime === "application/pdf") return "PDF";
  return "DOC";
}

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
    { value: "fast", label: "Fast", desc: "Lowest latency & cost.", badge: "Low Cost" },
    { value: "balanced", label: "Balanced", desc: "Speed, cost & quality.", badge: "Default" },
    {
      value: "high_assurance",
      label: "High Assurance",
      desc: "Strict verification policies.",
      badge: "Strict Policy",
    },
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

  const activeConstraintsCount =
    (maxCost ? 1 : 0) +
    (latencyTarget ? 1 : 0) +
    (maxModelCalls ? 1 : 0) +
    (allowedTools.length > 0 ? 1 : 0);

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
              "inline-flex items-center gap-1.5 text-[11px] font-medium px-3 py-1.5 rounded-full border transition-all duration-150",
              healthStatus.state === "online"
                ? "bg-emerald-50/90 text-emerald-700 border-emerald-200 hover:bg-emerald-100/80"
                : healthStatus.state === "offline"
                ? "bg-rose-50/90 text-rose-700 border-rose-200 hover:bg-rose-100/80"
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
            <span className="hidden sm:inline nr-tabular">
              {healthStatus.state === "online"
                ? `${healthStatus.executionMode === "live_provider" ? "Live Configured" : "Local Simulation"} · ${healthStatus.adapters}`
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

      {/* Main Centered Engineering Workspace Container */}
      <main className="max-w-5xl mx-auto px-4 sm:px-6 pt-5 pb-12 space-y-6">
        {/* Compact, High-Authority Hero */}
        <section className="text-center space-y-2.5">
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-white border border-zinc-200 text-[11px] font-semibold uppercase tracking-[0.08em] text-zinc-800 shadow-2xs">
            <span className="w-1.5 h-1.5 rounded-full bg-emerald-500" aria-hidden="true" />
            Agentic Inference Engine · Adaptive DAG Routing
          </div>
          <h1 className="text-3xl sm:text-[2.45rem] font-extrabold text-zinc-950 tracking-[-0.03em] leading-[1.1]">
            Route every task to the{" "}
            <span className="text-emerald-700">right intelligence.</span>
          </h1>
          <p className="text-sm sm:text-[15px] text-zinc-700 max-w-2xl mx-auto leading-snug">
            NeuroRoute decomposes complex prompts into a bounded execution graph—orchestrating
            deterministic tools, retrieval, tiered models, and verification under strict budget caps.
          </p>
        </section>

        {/* Prompt Engineering Console */}
        <section aria-label="Task console">
          <form
            onSubmit={handleSubmit}
            className="nr-console-surface rounded-2xl border border-zinc-200 bg-white p-4 sm:p-5 space-y-3.5 transition-all"
          >
            {/* Top console meta strip */}
            <div className="flex flex-wrap items-center justify-between gap-2 pb-1 border-b border-zinc-100">
              <div className="flex items-center gap-2">
                <span className="inline-flex h-5 w-5 items-center justify-center rounded-md bg-zinc-950 text-white">
                  <Terminal className="w-3 h-3" />
                </span>
                <label
                  htmlFor="nr-task-input"
                  className="text-[11px] font-bold text-zinc-800 uppercase tracking-[0.08em]"
                >
                  Task Composer
                </label>
                {selectedDemo && (
                  <span className="text-[10px] font-medium px-2 py-0.5 rounded-full bg-emerald-50 text-emerald-700 border border-emerald-200">
                    Scenario loaded
                  </span>
                )}
              </div>
              <div className="flex items-center gap-3 text-[11px] text-zinc-500 nr-tabular">
                <span className="hidden sm:inline text-zinc-400">
                  <kbd className="font-mono px-1.5 py-0.5 rounded border border-zinc-200 bg-zinc-50 text-zinc-600 text-[10px]">
                    ⌘/Ctrl
                  </kbd>{" "}
                  +{" "}
                  <kbd className="font-mono px-1.5 py-0.5 rounded border border-zinc-200 bg-zinc-50 text-zinc-600 text-[10px]">
                    ↵
                  </kbd>{" "}
                  to run
                </span>
                <span className="font-mono">{query.length} / 4000</span>
              </div>
            </div>

            <div className="flex flex-col lg:flex-row gap-4 items-stretch">
              {/* Left: Unified Prompt Editor + Integrated Attachment Bar */}
              <div className="flex-1 flex flex-col min-w-0">
                <div className="flex-1 flex flex-col rounded-2xl border border-zinc-200 bg-zinc-50 focus-within:bg-white focus-within:border-zinc-950 focus-within:ring-4 focus-within:ring-zinc-950/[0.06] transition-all duration-150 overflow-hidden">
                  <textarea
                    id="nr-task-input"
                    value={query}
                    maxLength={4000}
                    onChange={(e) => {
                      setQuery(e.target.value);
                      setPreview(null);
                    }}
                    onKeyDown={(e) => {
                      if (
                        (e.metaKey || e.ctrlKey) &&
                        e.key === "Enter" &&
                        query.trim() &&
                        !loading &&
                        !previewLoading &&
                        preview?.feasible !== false
                      ) {
                        e.preventDefault();
                        e.currentTarget.form?.requestSubmit();
                      }
                    }}
                    placeholder="Ask a question, paste an error log, calculate an expression, or attach documents/media…"
                    className="w-full min-h-[124px] flex-1 bg-transparent px-4 pt-3 pb-2 text-sm text-zinc-950 placeholder:text-zinc-400 outline-none resize-none leading-relaxed"
                    rows={4}
                  />

                  {/* Integrated attachment toolbar */}
                  <div className="px-3 py-2.5 border-t border-zinc-200 bg-white flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-2">
                      <label className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg border border-zinc-200 bg-white hover:bg-zinc-100 hover:border-zinc-300 text-xs font-medium text-zinc-700 cursor-pointer transition-all active:scale-[0.99] motion-reduce:active:scale-100">
                        <Paperclip className="w-3.5 h-3.5 text-zinc-700" />
                        <span>Attach document, image, or audio</span>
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
                          className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg border border-emerald-200 bg-emerald-50 hover:bg-emerald-100 text-xs font-medium text-emerald-800 disabled:opacity-50 transition-all"
                        >
                          <Upload className="w-3.5 h-3.5" />
                          <span>{kbIngesting ? "Indexing…" : "Index in Knowledge Base"}</span>
                        </button>
                      )}
                    </div>
                    {files.length > 0 && (
                      <span className="text-[11px] font-mono text-zinc-500 nr-tabular">
                        {files.length}/5 attached
                      </span>
                    )}
                  </div>

                  {files.length > 0 && (
                    <div className="px-3 pb-2.5 pt-1 bg-white flex flex-wrap gap-1.5 border-t border-zinc-100">
                      {files.map((f, idx) => (
                        <span
                          key={`${f.filename}-${idx}`}
                          className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-white border border-zinc-200 text-xs text-zinc-800 shadow-2xs"
                        >
                          <span className="px-1 py-0.5 rounded bg-zinc-100 text-[9px] font-mono font-bold text-zinc-600">
                            {fileExtBadge(f.filename, f.mime_type)}
                          </span>
                          <span className="truncate max-w-[150px] font-medium">{f.filename}</span>
                          <span className="text-[10px] font-mono text-zinc-400">
                            {formatAttachmentSize(f.size)}
                          </span>
                          <button
                            type="button"
                            onClick={() => setFiles((prev) => prev.filter((_, i) => i !== idx))}
                            aria-label={`Remove ${f.filename}`}
                            className="text-zinc-400 hover:text-zinc-950 transition-colors"
                          >
                            <X className="w-3 h-3" />
                          </button>
                        </span>
                      ))}
                    </div>
                  )}
                </div>

                {healthStatus.state === "offline" && (
                  <p className="mt-2.5 text-xs font-medium text-amber-800 bg-amber-50 border border-amber-200 rounded-xl px-3.5 py-2">
                    Backend engine unreachable right now — click &ldquo;Offline (Retry)&rdquo; in the top bar or verify the API server is running before executing.
                  </p>
                )}
                {error && (
                  <p className="mt-2.5 text-xs font-medium text-rose-700 bg-rose-50 border border-rose-200 rounded-xl px-3.5 py-2">
                    {error}
                  </p>
                )}
              </div>

              {/* Right: Mode Selection + Action Stack */}
              <div className="flex flex-col justify-between gap-2.5 w-full lg:w-[276px] shrink-0">
                <div className="space-y-1.5">
                  <div className="flex items-center justify-between">
                    <span className="text-[11px] font-bold text-zinc-700 uppercase tracking-[0.08em]">
                      Response Mode
                    </span>
                    <span className="text-[10px] font-mono text-zinc-400">Policy</span>
                  </div>
                  <div className="grid grid-cols-1 sm:grid-cols-3 lg:grid-cols-1 gap-1.5">
                    {modes.map((m) => {
                      const isSelected = mode === m.value;
                      const ModeIcon =
                        m.value === "fast" ? Zap : m.value === "high_assurance" ? ShieldCheck : Gauge;
                      return (
                        <button
                          key={m.value}
                          type="button"
                          onClick={() => {
                            setMode(m.value);
                            setPreview(null);
                          }}
                          className={cn(
                            "group relative px-3 py-2 text-left rounded-xl border transition-all duration-150 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-zinc-950",
                            isSelected
                              ? "bg-zinc-950 text-white border-zinc-950 shadow-sm"
                              : "bg-zinc-50 text-zinc-800 border-zinc-200 hover:bg-white hover:border-zinc-400"
                          )}
                        >
                          <div className="flex items-center justify-between gap-2">
                            <span className="inline-flex items-center gap-1.5 text-xs font-semibold">
                              <ModeIcon
                                className={cn(
                                  "w-3.5 h-3.5 shrink-0 transition-colors",
                                  isSelected ? "text-emerald-400" : "text-zinc-600 group-hover:text-zinc-950"
                                )}
                              />
                              {m.label}
                            </span>
                            <span
                              className={cn(
                                "text-[10px] px-1.5 py-0.5 rounded-md font-medium",
                                isSelected
                                  ? "bg-zinc-800 text-zinc-200 border border-zinc-700"
                                  : "bg-zinc-200/70 text-zinc-600"
                              )}
                            >
                              {m.badge}
                            </span>
                          </div>
                          <div
                            className={cn(
                              "text-[11px] mt-0.5 leading-tight",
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
                    className="px-3.5 py-2.5 rounded-xl text-xs font-semibold border border-zinc-200 bg-white text-zinc-800 hover:bg-zinc-100 hover:border-zinc-300 disabled:opacity-40 flex items-center justify-center gap-1.5 transition-all duration-150 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-zinc-950 active:scale-[0.98] motion-reduce:active:scale-100"
                    title="Preview proposed execution plan without running inference"
                  >
                    <Compass className="w-3.5 h-3.5 text-zinc-700" />
                    {previewLoading ? "Previewing…" : "Preview Route"}
                  </button>
                  <button
                    type="submit"
                    disabled={loading || previewLoading || !query.trim() || preview?.feasible === false}
                    className={cn(
                      "flex-1 py-2.5 px-4 rounded-xl text-sm font-semibold transition-all duration-150 flex items-center justify-center gap-2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-zinc-950 focus-visible:ring-offset-2",
                      loading || previewLoading || !query.trim() || preview?.feasible === false
                        ? "bg-zinc-200 text-zinc-400 cursor-not-allowed"
                        : "bg-zinc-950 text-white hover:bg-zinc-800 shadow-[0_6px_18px_-6px_rgba(9,9,11,0.45)] active:scale-[0.99] motion-reduce:active:scale-100"
                    )}
                  >
                    <span
                      className={cn(
                        "w-1.5 h-1.5 rounded-full transition-colors",
                        loading
                          ? "bg-emerald-400 animate-pulse motion-reduce:animate-none"
                          : !query.trim() || preview?.feasible === false
                          ? "bg-zinc-300"
                          : "bg-emerald-400"
                      )}
                      aria-hidden="true"
                    />
                    <Zap className="w-3.5 h-3.5" />
                    {loading ? "Running…" : "Run"}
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
                    ? "border-zinc-200 bg-zinc-50"
                    : "border-rose-300 bg-rose-50"
                )}
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <Compass className="w-4 h-4 text-zinc-900" />
                    <span className="text-xs font-bold text-zinc-900 uppercase tracking-wider">
                      Proposed Execution Plan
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
                        ? "Preview only (not executed)"
                        : "Blocked by policy constraints"}
                    </span>
                  </div>
                  <span className="text-xs font-mono nr-tabular text-emerald-700 bg-emerald-50 border border-emerald-200 px-2.5 py-0.5 rounded-full">
                    Est. ${preview.estimated_cost_usd.toFixed(4)} • ~{preview.estimated_latency_ms} ms
                  </span>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5 text-xs">
                  <div className="rounded-xl bg-white border border-zinc-200/90 p-3">
                    <div className="text-[10px] text-zinc-500 uppercase font-semibold tracking-wider">
                      Task Complexity
                    </div>
                    <div className="font-semibold text-zinc-950 capitalize mt-1">
                      {preview.complexity} · {taskTypeLabel(preview.task_type)}
                    </div>
                  </div>
                  <div className="rounded-xl bg-white border border-zinc-200/90 p-3">
                    <div className="text-[10px] text-zinc-500 uppercase font-semibold tracking-wider">
                      Evidence Required
                    </div>
                    <div className="font-semibold text-zinc-950 capitalize mt-1">
                      {preview.evidence_required}
                    </div>
                  </div>
                  <div className="rounded-xl bg-white border border-zinc-200/90 p-3">
                    <div className="text-[10px] text-zinc-500 uppercase font-semibold tracking-wider">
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
                      <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-xl bg-zinc-950 border border-zinc-950 text-xs font-mono font-medium text-white shadow-2xs">
                        <span className="w-1.5 h-1.5 rounded-full bg-emerald-400" aria-hidden="true" />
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
            <div className="pt-3 border-t border-zinc-100">
              <button
                type="button"
                onClick={() => setShowAdvanced((v) => !v)}
                aria-expanded={showAdvanced}
                className="flex items-center gap-2 text-xs font-medium text-zinc-600 hover:text-zinc-950 transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-zinc-900 rounded-lg px-1 py-0.5"
              >
                <SlidersHorizontal className="w-3.5 h-3.5 text-zinc-800" />
                <span>Budget &amp; execution policies</span>
                {activeConstraintsCount > 0 && (
                  <span className="px-1.5 py-0.5 rounded-full bg-zinc-950 text-white text-[10px] font-mono nr-tabular">
                    {activeConstraintsCount} active
                  </span>
                )}
                {showAdvanced ? (
                  <ChevronUp className="w-3.5 h-3.5" />
                ) : (
                  <ChevronDown className="w-3.5 h-3.5" />
                )}
              </button>

              {showAdvanced && (
                <div className="nr-fade-slide-in mt-3.5 grid grid-cols-1 md:grid-cols-4 gap-4 pt-4 border-t border-zinc-100">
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
                      className="w-full rounded-xl border border-zinc-200 bg-zinc-50 px-3 py-2 text-xs font-mono text-zinc-950 outline-none focus:ring-2 focus:ring-zinc-900/15 focus:border-zinc-900 focus:bg-white transition-all"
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
                      className="w-full rounded-xl border border-zinc-200 bg-zinc-50 px-3 py-2 text-xs font-mono text-zinc-950 outline-none focus:ring-2 focus:ring-zinc-900/15 focus:border-zinc-900 focus:bg-white transition-all"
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
                      className="w-full rounded-xl border border-zinc-200 bg-zinc-50 px-3 py-2 text-xs font-mono text-zinc-950 outline-none focus:ring-2 focus:ring-zinc-900/15 focus:border-zinc-900 focus:bg-white transition-all"
                    />
                  </div>
                  <div>
                    <label className="block text-[11px] font-medium text-zinc-600 mb-1.5">
                      Allowed Components (empty = all)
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
                              "inline-flex items-center gap-1 px-2.5 py-1 rounded-lg text-[10px] font-medium border transition-all",
                              active
                                ? "bg-zinc-950 border-zinc-950 text-white shadow-2xs"
                                : "bg-zinc-50 border-zinc-200 text-zinc-600 hover:text-zinc-950 hover:border-zinc-300"
                            )}
                          >
                            {active && <span className="w-1 h-1 rounded-full bg-emerald-400" />}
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
        <section>
          <div className="nr-card-surface rounded-2xl border border-zinc-200 bg-white px-5 py-3.5 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <button
                type="button"
                onClick={() => setKbOpen((v) => !v)}
                aria-expanded={kbOpen}
                className="flex items-center gap-3 text-left group"
              >
                <span className="w-8 h-8 rounded-xl border border-zinc-200 bg-zinc-50 flex items-center justify-center shrink-0 group-hover:bg-zinc-100 transition-colors">
                  <Database className="w-4 h-4 text-zinc-800" />
                </span>
                <div>
                  <div className="flex items-center gap-2 text-xs font-bold text-zinc-900 uppercase tracking-wider">
                    <span>Document Knowledge Base</span>
                    {!kbError && kbStats && (
                      <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-emerald-50 border border-emerald-200 text-[10px] font-mono font-semibold text-emerald-700 normal-case tracking-normal nr-tabular">
                        <span className="w-1.5 h-1.5 rounded-full bg-emerald-500" />
                        {kbStats.document_count} docs · {kbStats.vector_count} chunks
                      </span>
                    )}
                  </div>
                  <div className="text-[11px] text-zinc-500 mt-0.5">
                    {kbError
                      ? "Index unavailable — see details below."
                      : kbStats
                      ? `Indexed ChromaDB store (${kbStats.embedding_model}) for retrieval-grounded answers.`
                      : "Checking vector document index…"}
                  </div>
                </div>
                {kbOpen ? (
                  <ChevronUp className="w-4 h-4 text-zinc-400 group-hover:text-zinc-700" />
                ) : (
                  <ChevronDown className="w-4 h-4 text-zinc-400 group-hover:text-zinc-700" />
                )}
              </button>
              <div className="flex items-center gap-2">
                <label className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl border border-zinc-200 bg-zinc-50 hover:bg-zinc-100 hover:border-zinc-300 text-xs font-medium text-zinc-800 cursor-pointer transition-all">
                  <Upload className="w-3.5 h-3.5" />
                  <span>{kbIngesting ? "Indexing…" : "Upload Document"}</span>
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
                  className="px-3 py-1.5 rounded-xl border border-zinc-200 bg-white hover:bg-zinc-100 text-xs font-medium text-zinc-700 disabled:opacity-50 transition-colors"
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
              <div className="rounded-xl border border-emerald-200 bg-emerald-50/80 px-3.5 py-2.5 text-xs text-emerald-950 space-y-1">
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
              <div className="nr-fade-slide-in pt-3 border-t border-zinc-100 space-y-2">
                {kbDocs.length === 0 ? (
                  <p className="text-xs text-zinc-500">No indexed documents available yet.</p>
                ) : (
                  <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2">
                    {kbDocs.map((doc) => (
                      <div
                        key={doc.document_id}
                        className="rounded-xl border border-zinc-200 bg-zinc-50 hover:bg-white px-3 py-2 flex items-center justify-between gap-2 text-xs transition-colors"
                      >
                        <div className="flex items-center gap-2 min-w-0">
                          <FileText className="w-3.5 h-3.5 text-zinc-500 shrink-0" />
                          <div className="min-w-0">
                            <div className="font-semibold text-zinc-900 truncate">{doc.filename}</div>
                            <div className="text-[10px] font-mono text-zinc-500 truncate">
                              {doc.chunk_count} chunks{doc.page_count ? ` · ${doc.page_count}p` : ""}
                            </div>
                          </div>
                        </div>
                        <button
                          type="button"
                          onClick={() => handleDeleteKbDoc(doc.document_id)}
                          aria-label={`Delete ${doc.filename}`}
                          className="p-1.5 rounded-lg text-zinc-400 hover:text-rose-700 hover:bg-rose-50 transition-colors shrink-0"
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

        {/* Example Tasks */}
        <section className="space-y-3.5">
          <div className="flex items-center justify-between">
            <h2 className="text-xs font-bold text-zinc-500 uppercase tracking-[0.08em]">
              Example Tasks — Populate &amp; Preview Route
            </h2>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3.5">
            {DEMO_SCENARIOS.map((scenario) => {
              const isSelected = selectedDemo === scenario.id;
              return (
                <button
                  key={scenario.id}
                  type="button"
                  onClick={() => handleSelectDemo(scenario)}
                  className={cn(
                    "group nr-card-surface bg-white p-4 rounded-2xl border text-left transition-all duration-150 flex flex-col justify-between gap-3 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-zinc-950",
                    isSelected
                      ? "border-zinc-950 ring-1 ring-zinc-950 shadow-sm"
                      : "border-zinc-200 hover:border-zinc-400 hover:-translate-y-0.5 motion-reduce:hover:translate-y-0"
                  )}
                >
                  <div>
                    <div className="flex items-center justify-between mb-2.5">
                      <span className="w-8 h-8 rounded-xl bg-zinc-100 border border-zinc-200/90 flex items-center justify-center group-hover:bg-zinc-200/70 transition-colors">
                        <ScenarioIcon icon={scenario.icon} />
                      </span>
                      <span className="text-[10px] font-semibold text-emerald-700 bg-emerald-50 border border-emerald-200 px-2 py-0.5 rounded-full">
                        {scenario.category}
                      </span>
                    </div>
                    <div className="font-semibold text-sm text-zinc-950 flex items-center justify-between gap-1.5">
                      <span>{scenario.title}</span>
                      {isSelected && <CheckCircle2 className="w-4 h-4 text-emerald-600 shrink-0" />}
                    </div>
                    <p className="text-xs text-zinc-600 mt-1 leading-relaxed">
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
              <h2 className="text-xs font-bold text-zinc-500 uppercase tracking-[0.08em]">
                Recent Executions — Inspect Graph &amp; Trace
              </h2>
            </div>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
              {recentRuns.map((r) => (
                <button
                  key={r.run_id}
                  type="button"
                  onClick={() => router.push(`/run/${r.run_id}`)}
                  className="group nr-card-surface bg-white rounded-2xl border border-zinc-200 hover:border-zinc-400 p-4 text-left transition-all duration-150 flex items-center justify-between gap-4 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-zinc-950"
                >
                  <div className="min-w-0 flex-1">
                    <div className="text-xs font-semibold text-zinc-950 truncate group-hover:text-zinc-900">
                      {r.query || r.run_id}
                    </div>
                    <div className="text-[11px] text-zinc-500 mt-1 font-mono truncate">
                      {r.route.map(componentLabel).join(" → ")}
                    </div>
                  </div>
                  <div className="flex items-center gap-2.5 shrink-0">
                    <div className="text-right nr-tabular">
                      <div className="text-xs font-mono font-semibold text-emerald-700">
                        {formatCost(r.cost_usd)}
                      </div>
                      <div className="text-[10px] font-mono text-zinc-500 mt-0.5">
                        {formatMs(r.elapsed_ms)}
                      </div>
                    </div>
                    <ChevronRight className="w-4 h-4 text-zinc-400 group-hover:text-zinc-900 group-hover:translate-x-0.5 transition-all motion-reduce:group-hover:translate-x-0" />
                  </div>
                </button>
              ))}
            </div>
          </section>
        )}

        {/* Feature Summaries */}
        <section className="pt-6 border-t border-zinc-200/80">
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3.5">
            {[
              {
                title: "Adaptive Execution Graph",
                desc: "Selects and coordinates components according to task requirements and dependencies.",
                icon: <Layout className="w-4 h-4 text-zinc-900" />,
              },
              {
                title: "Retrieval-Grounded Answers",
                desc: "Uses relevant indexed evidence to support document-based responses.",
                icon: <Database className="w-4 h-4 text-zinc-900" />,
              },
              {
                title: "Evidence-Aware Verification",
                desc: "Applies available checks and verification policies before returning results.",
                icon: <Shield className="w-4 h-4 text-emerald-600" />,
              },
              {
                title: "Cost & Latency Control",
                desc: "Tracks execution budgets and performance, distinguishing measured values from estimates.",
                icon: <Brain className="w-4 h-4 text-zinc-800" />,
              },
            ].map((feature, i) => (
              <div
                key={i}
                className="nr-card-surface bg-white rounded-2xl border border-zinc-200 p-4"
              >
                <div className="flex items-center gap-2.5 mb-1.5">
                  <span className="w-7 h-7 rounded-lg bg-zinc-100 border border-zinc-200 flex items-center justify-center shrink-0">
                    {feature.icon}
                  </span>
                  <h3 className="font-semibold text-xs text-zinc-950">{feature.title}</h3>
                </div>
                <p className="text-[11px] text-zinc-600 leading-relaxed">{feature.desc}</p>
              </div>
            ))}
          </div>
        </section>
      </main>
    </div>
  );
}
