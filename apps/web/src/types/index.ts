export type RunMode = "fast" | "balanced" | "high_assurance";

export type NodeStatus = "pending" | "running" | "completed" | "failed" | "skipped" | "retrying";

export interface RunRequest {
  query: string;
  mode?: RunMode;
  max_cost_usd?: number;
  latency_target_ms?: number;
  allowed_tools?: string[];
  files?: Array<{ filename: string; mime_type: string; size: number }>;
}

export interface RunResponse {
  run_id: string;
  status: string;
  route: string[];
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

export interface Receipt {
  run_id: string;
  route: string[];
  elapsed_ms: number;
  cost_usd: number | null;
  cost_basis: string;
  validation_status: string;
  stop_reason: string;
  answer: string | null;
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

export interface AnalysisData {
  task_type: string;
  complexity: string;
  risk: string;
  modalities: string[];
  freshness_needed: boolean;
  ambiguity: string;
  suggested_mode: RunMode;
}

export interface EscalationData {
  action: string;
  reason: string;
  stop_reason: string;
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
