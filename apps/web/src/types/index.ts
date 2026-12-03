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

export interface Plan {
  plan_id: string;
  run_id: string;
  nodes: NodePlan[];
  dependencies: Record<string, any>;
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
  input: Record<string, any>;
  depends_on: string[];
  timeout_ms: number;
  max_retries: number;
  validators: string[];
}

export interface NodeResult {
  node_id: string;
  status: NodeStatus;
  output: any;
  error: string | null;
  duration_ms: number | null;
  provider: string | null;
  usage: any;
  cost_basis: string;
  cost_usd: number | null;
}

export interface Citation {
  source_id: string;
  title: string;
  url?: string | null;
  timestamp?: string;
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
  };
  budget_consumption?: {
    cost_used_usd?: number;
    max_cost_usd?: number;
    model_calls_used?: number;
    max_model_calls?: number;
    tokens_used?: number;
    max_tokens?: number | null;
    elapsed_ms?: number;
    timeout_ms?: number;
  };
  escalation_history?: Array<{
    round: number;
    reason: string;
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
    verification: Array<{
      node_id: string;
      task_type: string;
      passed: boolean;
      checks: string[];
      evidence: any[];
      decision?: string;
      failed_checks?: string[];
      supported_claims?: string[];
    }>;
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
  payload: any;
}

export interface ReplayProofResponse {
  run_id: string;
  query: string;
  task_type: string;
  recorded_run: {
    source: string;
    route: string[];
    elapsed_ms: number;
    cost_usd: number;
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
      cost_usd: number;
      cost_basis: string;
      evidence_support: string | null;
      output: string;
    };
    fast_only: {
      source: string;
      label: string;
      route?: string[];
      elapsed_ms?: number;
      cost_usd?: number;
      cost_basis?: string;
      output?: string;
    };
  };
  deltas: {
    cost_saved_vs_baseline_usd: number;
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
