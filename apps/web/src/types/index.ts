export type RunMode = "fast" | "balanced" | "high_assurance";

export type NodeStatus = "pending" | "running" | "completed" | "failed" | "skipped" | "retrying" | "cancelled";

export interface UploadedFilePayload {
  filename: string;
  mime_type: string;
  size: number;
  content?: string;
  base64_content?: string;
}

export interface RunRequest {
  query: string;
  mode?: RunMode;
  max_cost_usd?: number;
  latency_target_ms?: number;
  max_model_calls?: number;
  max_tokens?: number;
  allowed_tools?: string[];
  files?: UploadedFilePayload[];
}

export interface RunResponse {
  run_id: string;
  status: string;
  route: string[];
}

export interface RunSummary {
  run_id: string;
  status: string;
  mode: RunMode;
  query: string;
  task_type: string;
  route: string[];
  cost_usd: number | null;
  elapsed_ms: number | null;
  validation_status: string | null;
  created_at: string;
}

export interface PlanPreview {
  preview_only: boolean;
  active_policy_id?: string;
  task_type: string;
  complexity: string;
  evidence_required: string;
  risk: string;
  modalities: string[];
  freshness_needed: boolean;
  ambiguity: string;
  clarification_needed: boolean;
  suggested_mode: RunMode;
  required_capabilities?: string[];
  budget_summary?: {
    max_cost_usd?: number | null;
    latency_target_ms?: number | null;
    max_model_calls?: number | null;
    max_tokens?: number | null;
    estimated_cost_usd?: number;
    estimated_latency_ms?: number;
  };
  provider_fallback?: string | null;
  components: string[];
  estimated_cost_usd: number;
  estimated_latency_ms: number;
  quality_threshold: number;
  constraints_applied: string[];
  feasible: boolean;
  rationale: string;
}

export interface Run {
  run_id: string;
  status: string;
  mode: RunMode;
  created_at: string;
  updated_at: string;
  plan: Plan | null;
  results: Record<string, NodeResult>;
  receipt: Receipt | null;
  error: string | null;
}

export interface VerificationEvidenceCheckItem {
  check?: string;
  passed?: boolean;
  status?: string;
  method?: string;
  reason?: string;
}

export interface VerificationRecord {
  node_id: string;
  task_type: string;
  passed: boolean;
  checks: string[];
  evidence: VerificationEvidenceCheckItem[];
  decision?: string;
  failed_checks?: string[];
  supported_claims?: string[];
}

export interface AnalysisSummary {
  task_type?: string;
  complexity?: string;
  evidence_required?: string;
  risk?: string;
  ambiguity?: string;
  clarification_needed?: boolean;
  required_capabilities?: string[];
  [key: string]: unknown;
}

export interface Plan {
  plan_id: string;
  run_id: string;
  nodes: NodePlan[];
  dependencies: {
    query?: string;
    analysis?: AnalysisSummary;
    active_policy_id?: string;
    task_type?: string;
    mode?: RunMode;
    escalation_decision?: {
      superseded_node_ids?: unknown[];
      reason?: string;
      [key: string]: unknown;
    };
    [key: string]: unknown;
  };
  max_depth: number;
  max_nodes: number;
  timeout_ms: number;
  max_retries: number;
  route: string[];
}

export interface NodePlan {
  node_id: string;
  component_type: string;
  component: string;
  agent_role?: string;
  input: Record<string, unknown>;
  depends_on: string[];
  timeout_ms: number;
  max_retries: number;
  validators: string[];
}

export interface NodeResult {
  node_id: string;
  status: NodeStatus;
  output: Record<string, unknown> | string | number | boolean | null;
  error: string | null;
  duration_ms: number | null;
  provider: string | null;
  usage: Record<string, unknown> | null;
  cost_basis: string;
  cost_usd: number | null;
}

export interface Citation {
  source_id: string;
  title: string;
  filename?: string | null;
  url?: string | null;
  timestamp?: string;
  page_numbers?: number[];
  chunk_ids?: string[];
}

export interface Receipt {
  run_id: string;
  route: string[];
  executed_components?: string[];
  models_used?: string[];
  execution_mode?: string;
  elapsed_ms: number;
  cost_usd: number | null;
  cost_basis: string;
  model_calls?: number;
  live_model_calls?: number;
  simulated_model_calls?: number;
  tool_executions?: number;
  retry_count?: number;
  validation_status: string;
  verification_outcome?: string;
  stop_reason: string;
  answer: string | null;
  citations?: Citation[];
  limitations?: string[];
  usage_summary?: {
    prompt_tokens?: number;
    completion_tokens?: number;
    total_tokens?: number;
    provider_reported_tokens?: number;
    token_usage_basis?: "provider_reported" | "estimated" | "simulated" | "mixed" | string;
    latency_basis?: "measured_live_provider" | "measured_local_deterministic" | "simulated_mock" | "mixed" | string;
    retrieval_queries?: number;
    retrieved_source_ids?: string[];
  };
  budget_consumption?: {
    cost_used_usd?: number;
    max_cost_usd?: number;
    remaining_cost_usd?: number;
    model_calls_used?: number;
    max_model_calls?: number;
    remaining_model_calls?: number;
    tokens_used?: number;
    max_tokens?: number | null;
    remaining_tokens?: number | null;
    token_usage_basis?: string;
    elapsed_ms?: number;
    timeout_ms?: number;
    remaining_ms?: number;
  };
  escalation_history?: Array<{
    round: number;
    trigger?: string;
    triggering_failure?: string;
    selected_action?: string;
    reason: string;
    observed_result?: string;
    resolved?: boolean;
    added_components: string[];
    added_nodes: string[];
  }>;
  evidence: Array<{
    confidence_level: string;
    confidence_score: number;
    confidence_evidence: string[];
    escalation_action: string;
    escalation_reason: string;
    escalation_rounds: number;
    task_outcome?: string;
    verification: VerificationRecord[];
  }>;
  node_results: Record<string, NodeResult>;
}

export interface RunEvent {
  event_id: string;
  run_id: string;
  timestamp: string;
  node_id: string | null;
  event_type: string;
  status: string;
  payload: Record<string, unknown> | null;
}

export interface ReplayProofResponse {
  run_id: string;
  query: string;
  task_type: string;
  recorded_run: {
    source: string;
    route: string[];
    elapsed_ms: number;
    cost_usd: number | null;
    cost_basis: string;
    validation_status: string;
    stop_reason: string;
    citations_count: number;
    escalation_rounds: number;
    answer: string | null;
    events: RunEvent[];
  };
  counterfactuals: {
    fixed_baseline: {
      source: string;
      label: string;
      route: string[];
      elapsed_ms: number;
      cost_usd: number | null;
      cost_basis: string;
      evidence_support: string | null;
      output: string | null;
    };
    fast_only: {
      source: string;
      label: string;
      route?: string[];
      elapsed_ms?: number;
      cost_usd?: number | null;
      cost_basis?: string;
      output?: string | null;
    };
  };
  deltas: {
    cost_saved_vs_baseline_usd: number | null;
    latency_delta_vs_baseline_ms: number;
  };
  proof_questions: Array<{ question: string; answer: string }>;
}

export interface DemoScenario {
  id: string;
  title: string;
  description: string;
  query: string;
  mode: RunMode;
  expectedRoute: string[];
  category: string;
  icon: string;
}

export interface BenchmarkBucketSummary {
  count?: number;
  accuracy?: number | null;
  mean_latency_ms?: number | null;
  metered_mean_cost_usd?: number | null;
  estimated_mean_cost_usd?: number | null;
}

export interface BenchmarkMetricsSummary {
  total_cases?: number;
  correct_count?: number;
  incorrect_count?: number;
  missing_correctness_count?: number;
  accuracy?: number | null;
  non_simulated_accuracy?: number | null;
  simulated_plumbing_count?: number;
  arithmetic_strict_accuracy?: number | null;
  arithmetic_semantic_accuracy?: number | null;
  abstention_rate?: number | null;
  escalation_rate?: number | null;
  failure_rate?: number | null;
  verification_pass_rate?: number | null;
  p50_latency_ms?: number | null;
  p95_latency_ms?: number | null;
  p95_sample_adequate?: boolean;
  mean_latency_ms?: number | null;
  mean_cost_usd?: number | null;
  total_cost_usd?: number | null;
  mean_model_calls?: number | null;
  total_tool_executions?: number | null;
  mean_tool_executions?: number | null;
  cost_basis_distribution?: Record<string, number>;
  evidence_support_rate?: number | null;
  relevant_source_hit_rate?: number | null;
  total_prompt_tokens?: number;
  total_completion_tokens?: number;
  total_tokens?: number;
  provider_reported_tokens?: number;
  mean_tokens?: number | null;
  timeout_rate?: number | null;
  budget_violation_count?: number | null;
  mock_case_count?: number;
  live_case_count?: number;
  deterministic_case_count?: number;
  mean_confidence_correct?: number | null;
  mean_confidence_incorrect?: number | null;
  live_summary?: BenchmarkBucketSummary;
  mock_summary?: BenchmarkBucketSummary;
  deterministic_summary?: BenchmarkBucketSummary;
}

export interface BenchmarkCaseSide {
  correctness?: string | null;
  correctness_method?: string;
  cost_usd?: number | null;
  cost_basis?: string;
  elapsed_ms?: number | null;
  model_calls?: number | null;
  tool_executions?: number | null;
  escalated?: boolean;
  abstained?: boolean;
  components_used?: string[];
  execution_mode?: string;
}

export interface BenchmarkCaseComparison {
  case_id: string;
  category: string;
  query: string;
  baseline?: BenchmarkCaseSide;
  adaptive?: BenchmarkCaseSide;
}

export interface BenchmarkCategoryBreakdown {
  count: number;
  baseline_accuracy?: number | null;
  adaptive_accuracy?: number | null;
  baseline_mean_cost_usd?: number | null;
  adaptive_mean_cost_usd?: number | null;
}

export interface BenchmarkWorseCase {
  case_id: string;
  category?: string;
  reason: string;
  baseline_correctness?: string | null;
  adaptive_correctness?: string | null;
  baseline_ms?: number | null;
  adaptive_ms?: number | null;
  baseline_cost_usd?: number | null;
  adaptive_cost_usd?: number | null;
}

export interface BenchmarkReportData {
  available?: boolean;
  report_id?: string;
  benchmark_mode?: "live" | "mock" | "auto" | string;
  dataset_version?: string;
  dataset_case_count?: number;
  selected_cases?: number;
  attempted_cases?: number;
  completed_cases?: number;
  skipped_cases?: number;
  stopped_reason?: string;
  is_incomplete_run?: boolean;
  incomplete_run_warning?: string | null;
  case_reconciliation?: {
    reconciles?: boolean;
    selected_cases?: number;
    diagnostics?: string[];
    baseline?: Record<string, unknown>;
    adaptive?: Record<string, unknown>;
    controlled_baseline?: Record<string, unknown>;
  };
  seed?: number;
  policy_version?: string;
  evaluator_version?: string;
  budget_policy?: {
    benchmark_max_cost_usd?: number | null;
    per_run_default_max_cost_usd?: number | null;
    per_run_default_max_model_calls?: number | null;
    per_case_timeout_s?: number | null;
  };
  live_comparison_status?:
    | "executed"
    | "partial_or_interrupted"
    | "failed_provider_unavailable"
    | "pending_unavailable_credentials"
    | string;
  cost_calculation_method?: string;
  fairness_disclosure?: {
    baseline?: Record<string, unknown>;
    adaptive?: Record<string, unknown>;
    audit_notes?: string;
  };
  total_cases?: number;
  evaluation_methodology?: string;
  baseline?: BenchmarkMetricsSummary;
  adaptive?: BenchmarkMetricsSummary;
  baseline_summary?: BenchmarkMetricsSummary;
  adaptive_summary?: BenchmarkMetricsSummary;
  category_breakdown?: Record<string, BenchmarkCategoryBreakdown>;
  adaptive_worse_cases?: BenchmarkWorseCase[];
  comparison?: {
    accuracy_delta?: number | null;
    cost_delta_usd?: number | null;
    latency_delta_ms?: number | null;
    model_calls_delta?: number | null;
    evaluated_pairs?: number;
    sample_size?: number;
    missing_or_failed_pairs?: number;
    adaptive_wins?: number;
    ties?: number;
    losses?: number;
    disagreements?: number;
    statistically_significant?: boolean;
    small_sample?: boolean;
    sample_size_note?: string;
    accuracy_delta_ci95?: number[] | null;
    accuracy_delta_bootstrap_ci95?: number[] | null;
    mcnemar_p_value?: number | null;
    cost_delta_ci95?: number[] | null;
  };
  execution_mode_summary?: {
    live_cases?: number;
    mock_cases?: number;
    deterministic_cases?: number;
    live_inference_available?: boolean;
    small_sample?: boolean;
    sample_size_warning?: string | null;
    limitation_note?: string;
  };
  cases?: BenchmarkCaseComparison[];
}

export interface ComponentInfo {
  component_id: string;
  component_type: string;
  provider?: string | null;
  model?: string | null;
  is_mock?: boolean;
  capabilities?: string[];
  timeout_ms: number;
}

export interface PolicyEvalResponse {
  available?: boolean;
  active_policy_id?: string;
  active_policy_after?: string;
  previous_policy_id?: string | null;
  heldout_case_count?: number;
  promoted?: boolean;
  rolled_back?: boolean;
  promotion_gates?: {
    passed?: boolean;
    checks?: Record<string, boolean>;
    deltas?: {
      accuracy_delta?: number | null;
      cost_delta_usd?: number | null;
      utility_delta?: number | null;
    };
  };
}

export interface HealthResponse {
  status: string;
  execution_mode?: string;
  adapters?: Record<string, unknown>;
}

export interface VectorStoreStats {
  backend: string;
  collection_name: string;
  vector_count: number;
  document_count: number;
  embedding_model: string;
  embedding_dim?: number | null;
  ingestion_version?: string;
}

export interface StoredDocumentItem {
  document_id: string;
  filename: string;
  title: string;
  url?: string | null;
  mime_type?: string;
  collection?: string;
  scope?: string;
  chunk_count: number;
  page_count?: number;
  embedding_model?: string;
  embedding_dim?: number | null;
  updated_at?: string;
}

export interface DocumentListResponse {
  stats: VectorStoreStats;
  documents: StoredDocumentItem[];
}

export interface DocumentIngestItem {
  status: "ingested" | "duplicate" | "replaced" | string;
  document_id: string;
  filename: string;
  title: string;
  chunk_count: number;
  page_count?: number;
  embedding_model?: string;
  deduplicated?: boolean;
  replaced?: boolean;
}

export interface DocumentIngestResponse {
  status: string;
  ingested: DocumentIngestItem[];
  stats: VectorStoreStats;
}
