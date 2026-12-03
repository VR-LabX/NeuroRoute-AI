import type {
  NodePlan,
  NodeResult,
  Receipt,
  Run,
  RunEvent,
} from "@/types";
import type {
  DerivedExecutionState,
  DerivedEscalation,
  ExtendedNodeStatus,
} from "@/lib/executionState";
import { componentLabel, modeLabel, taskTypeLabel } from "@/lib/utils";

export const LIFECYCLE_IDS = {
  analyzer: "__analyzer__",
  planner: "__planner__",
  gate: "__verification_gate__",
  termination: "__termination__",
} as const;

export type GraphNodeKind = "lifecycle" | "execution";

export interface PositionedGraphNode {
  id: string;
  component: string;
  label: string;
  sublabel: string;
  componentType: string;
  agentRole: string;
  kind: GraphNodeKind;
  isSyntheticLifecycle: boolean;
  isPlannedOnly: boolean;
  isEscalated: boolean;
  isSuperseded: boolean;
  escalationRound: number | null;
  status: ExtendedNodeStatus;
  retries: number;
  durationMs: number | null;
  costUsd: number | null;
  costBasis: string | null;
  provider: string | null;
  model: string | null;
  error: string | null;
  dependsOn: string[];
  depth: number;
  row: number;
  width: number;
  height: number;
  position: { x: number; y: number };
}

export interface PositionedGraphEdge {
  id: string;
  source: string;
  target: string;
  status: "pending" | "active" | "completed" | "failed" | "cancelled";
  isRecoveryEdge: boolean;
  isLifecycleTransition: boolean;
}

export interface GraphLayoutResult {
  nodes: PositionedGraphNode[];
  edges: PositionedGraphEdge[];
  totalWidth: number;
  totalHeight: number;
  maxColumns: number;
  maxRowsPerColumn: number;
  executionNodeCount: number;
  lifecycleNodeCount: number;
}

export interface NodeRecoveryInfo {
  addedInRound: number | null;
  trigger: string | null;
  reason: string | null;
  feedbackItems: string[];
  supersededByRecovery: boolean;
}

export interface NodeInspectionDetails {
  id: string;
  title: string;
  component: string;
  componentType: string;
  agentRole: string;
  isSyntheticLifecycle: boolean;
  isPlannedOnly: boolean;
  isEscalated: boolean;
  isSuperseded: boolean;
  escalationRound: number | null;
  status: ExtendedNodeStatus;
  retries: number;
  provider: string | null;
  model: string | null;
  durationMs: number | null;
  durationNote: string | null;
  costUsd: number | null;
  costBasis: string | null;
  dependencies: Array<{ id: string; label: string }>;
  dependents: Array<{ id: string; label: string }>;
  verification: {
    passed: boolean | null;
    checks: string[];
    decision: string | null;
    failedChecks: string[];
    supportedClaims: string[];
  } | null;
  recoveryInfo: NodeRecoveryInfo | null;
  inputSummary: string | null;
  outputSummary: string | null;
  explanation: string;
  nextStepNote: string | null;
  recordedEvents: RunEvent[];
  sanitizedInput: Record<string, unknown> | null;
  outputPreview: unknown;
  error: string | null;
}

const LIFECYCLE_WIDTH = 192;
const LIFECYCLE_HEIGHT = 90;
const EXEC_WIDTH = 228;
const EXEC_HEIGHT = 110;
const COL_GAP = 48;
const ROW_GAP = 24;
const ROW_SLOT_HEIGHT = EXEC_HEIGHT;
const PAD_X = 24;
const PAD_Y = 24;

function isRecord(val: unknown): val is Record<string, unknown> {
  return Boolean(val) && typeof val === "object" && !Array.isArray(val);
}

function escalationRoundForNode(
  nodeId: string,
  escalations: DerivedEscalation[]
): number | null {
  for (const esc of escalations) {
    if (esc.addedNodes.includes(nodeId)) {
      return esc.round;
    }
  }
  return null;
}

function deriveTerminationStatus(
  runStatus: string,
  isTerminal: boolean
): ExtendedNodeStatus {
  if (runStatus === "completed") return "completed";
  if (runStatus === "cancelled") return "cancelled";
  if (runStatus === "failed" || runStatus === "rejected") return "failed";
  if (runStatus === "abstained") return "skipped";
  return isTerminal ? "completed" : "pending";
}

function deriveEdgeStatus(
  srcStatus: ExtendedNodeStatus,
  tgtStatus: ExtendedNodeStatus
): PositionedGraphEdge["status"] {
  if (
    srcStatus === "running" ||
    srcStatus === "retrying" ||
    tgtStatus === "running" ||
    tgtStatus === "retrying"
  ) {
    return "active";
  }
  if (srcStatus === "cancelled" || tgtStatus === "cancelled") {
    return "cancelled";
  }
  if (srcStatus === "failed" || tgtStatus === "failed") {
    return "failed";
  }
  if (
    (srcStatus === "completed" || srcStatus === "unsupported") &&
    (tgtStatus === "completed" || tgtStatus === "unsupported")
  ) {
    return "completed";
  }
  return "pending";
}

/**
 * Compute depth-grouped, vertically centered DAG positions from derived run state
 * without mutating backend dependencies or counting lifecycle markers as executions.
 */
export function buildExecutionGraphLayout(
  run: Run,
  state: DerivedExecutionState
): GraphLayoutResult {
  const receipt = run.receipt;
  const planNodes: NodePlan[] = run.plan?.nodes ?? [];
  const nodeResults: Record<string, NodeResult> = {
    ...(run.results ?? {}),
    ...(receipt?.node_results ?? {}),
  };

  interface DraftNode {
    id: string;
    component: string;
    label: string;
    sublabel: string;
    componentType: string;
    agentRole: string;
    kind: GraphNodeKind;
    isSyntheticLifecycle: boolean;
    isPlannedOnly: boolean;
    isEscalated: boolean;
    isSuperseded: boolean;
    escalationRound: number | null;
    status: ExtendedNodeStatus;
    retries: number;
    durationMs: number | null;
    costUsd: number | null;
    costBasis: string | null;
    provider: string | null;
    model: string | null;
    error: string | null;
    dependsOn: string[];
    order: number;
  }

  const drafts: DraftNode[] = [];
  let orderCounter = 0;

  const analyzerSub = state.taskType
    ? `${taskTypeLabel(state.taskType)} · ${state.risk ?? "low"} risk`
    : "Deterministic triage";

  drafts.push({
    id: LIFECYCLE_IDS.analyzer,
    component: "request-analyzer",
    label: componentLabel("request-analyzer"),
    sublabel: analyzerSub,
    componentType: "lifecycle",
    agentRole: "triage",
    kind: "lifecycle",
    isSyntheticLifecycle: true,
    isPlannedOnly: false,
    isEscalated: false,
    isSuperseded: false,
    escalationRound: null,
    status: state.analyzerStatus,
    retries: 0,
    durationMs: null,
    costUsd: null,
    costBasis: null,
    provider: "system",
    model: null,
    error: null,
    dependsOn: [],
    order: orderCounter++,
  });

  const modeSub = `${modeLabel(run.mode)} policy`;
  drafts.push({
    id: LIFECYCLE_IDS.planner,
    component: "routing-planner",
    label: componentLabel("routing-planner"),
    sublabel: modeSub,
    componentType: "lifecycle",
    agentRole: "planner",
    kind: "lifecycle",
    isSyntheticLifecycle: true,
    isPlannedOnly: false,
    isEscalated: false,
    isSuperseded: false,
    escalationRound: null,
    status: state.plannerStatus,
    retries: 0,
    durationMs: null,
    costUsd: null,
    costBasis: null,
    provider: "system",
    model: null,
    error: null,
    dependsOn: [LIFECYCLE_IDS.analyzer],
    order: orderCounter++,
  });

  const execIds = new Set(state.nodes.map((n) => n.nodeId));
  for (const n of state.nodes) {
    const res = nodeResults[n.nodeId];
    const out = isRecord(res?.output) ? res.output : null;
    const planMeta = planNodes.find((p) => p.node_id === n.nodeId);
    const labelOverride =
      isRecord(planMeta?.input) && typeof planMeta.input.label === "string"
        ? planMeta.input.label
        : null;
    const round = escalationRoundForNode(n.nodeId, state.escalations);
    const isEscalated = Boolean(n.isEscalated || round !== null);
    const validDeps = n.dependsOn.filter((dep) => execIds.has(dep));
    const attachedDeps =
      validDeps.length > 0 ? validDeps : [LIFECYCLE_IDS.planner];
    const finalStatus = n.status !== "pending" ? n.status : (res?.status ?? n.status);
    const isPlannedOnly =
      !res && (finalStatus === "pending" || finalStatus === "skipped" || finalStatus === "cancelled");

    drafts.push({
      id: n.nodeId,
      component: n.component,
      label: componentLabel(n.component),
      sublabel: labelOverride || n.componentType.replace(/_/g, " "),
      componentType: n.componentType,
      agentRole: n.agentRole || planMeta?.agent_role || n.componentType,
      kind: "execution",
      isSyntheticLifecycle: false,
      isPlannedOnly,
      isEscalated,
      isSuperseded: Boolean(n.isSuperseded),
      escalationRound: round ?? (isEscalated ? 1 : null),
      status: finalStatus,
      retries: n.retries,
      durationMs: res?.duration_ms ?? n.durationMs,
      costUsd: res?.cost_usd ?? n.costUsd,
      costBasis: res?.cost_basis ?? null,
      provider: res?.provider ?? n.provider,
      model: typeof out?.model === "string" ? out.model : null,
      error: res?.error ?? n.error,
      dependsOn: attachedDeps,
      order: orderCounter++,
    });
  }

  // Leaf execution nodes feed the verification gate; empty route connects planner -> gate
  const referencedAsDep = new Set<string>();
  for (const d of drafts) {
    if (!d.isSyntheticLifecycle) {
      for (const dep of d.dependsOn) {
        if (execIds.has(dep)) referencedAsDep.add(dep);
      }
    }
  }
  const leafExecIds = state.nodes
    .filter((n) => !referencedAsDep.has(n.nodeId))
    .map((n) => n.nodeId);

  const gateDeps =
    leafExecIds.length > 0 ? leafExecIds : [LIFECYCLE_IDS.planner];

  const gateSub = receipt?.verification_outcome
    ? receipt.verification_outcome.replace(/_/g, " ")
    : "Evidence & policy gate";

  drafts.push({
    id: LIFECYCLE_IDS.gate,
    component: "verification-gate",
    label: componentLabel("verification-gate"),
    sublabel: gateSub,
    componentType: "lifecycle",
    agentRole: "verifier",
    kind: "lifecycle",
    isSyntheticLifecycle: true,
    isPlannedOnly: false,
    isEscalated: false,
    isSuperseded: false,
    escalationRound: null,
    status: state.verifierStatus,
    retries: 0,
    durationMs: null,
    costUsd: null,
    costBasis: null,
    provider: "system",
    model: null,
    error: null,
    dependsOn: gateDeps,
    order: orderCounter++,
  });

  const termStatus = deriveTerminationStatus(state.runStatus, state.isTerminal);
  const termSub = receipt?.stop_reason
    ? receipt.stop_reason.replace(/_/g, " ")
    : state.runStatus;

  drafts.push({
    id: LIFECYCLE_IDS.termination,
    component: "termination-node",
    label: componentLabel("termination-node"),
    sublabel: termSub,
    componentType: "lifecycle",
    agentRole: "termination",
    kind: "lifecycle",
    isSyntheticLifecycle: true,
    isPlannedOnly: false,
    isEscalated: false,
    isSuperseded: false,
    escalationRound: null,
    status: termStatus,
    retries: 0,
    durationMs: receipt?.elapsed_ms ?? null,
    costUsd: null,
    costBasis: null,
    provider: "system",
    model: null,
    error: null,
    dependsOn: [LIFECYCLE_IDS.gate],
    order: orderCounter++,
  });

  // Topological depth assignment
  const draftMap = new Map(drafts.map((d) => [d.id, d]));
  const depthMemo = new Map<string, number>();

  function getDepth(id: string, stack = new Set<string>()): number {
    if (depthMemo.has(id)) return depthMemo.get(id)!;
    if (stack.has(id)) return 0;
    stack.add(id);
    const node = draftMap.get(id);
    if (!node || node.dependsOn.length === 0) {
      depthMemo.set(id, 0);
      return 0;
    }
    const maxParent = Math.max(
      ...node.dependsOn.map((dep) =>
        draftMap.has(dep) ? getDepth(dep, new Set(stack)) : 0
      )
    );
    const depth = maxParent + 1;
    depthMemo.set(id, depth);
    return depth;
  }

  for (const d of drafts) {
    getDepth(d.id);
  }

  // Group by depth column; keep initial nodes above escalated recovery nodes
  const byDepth = new Map<number, DraftNode[]>();
  for (const d of drafts) {
    const depth = depthMemo.get(d.id) ?? 0;
    const list = byDepth.get(depth) ?? [];
    list.push(d);
    byDepth.set(depth, list);
  }

  const sortedDepths = Array.from(byDepth.keys()).sort((a, b) => a - b);
  let maxRows = 1;
  for (const depth of sortedDepths) {
    const col = byDepth.get(depth)!;
    col.sort((a, b) => {
      if (a.isEscalated !== b.isEscalated) return a.isEscalated ? 1 : -1;
      return a.order - b.order;
    });
    if (col.length > maxRows) maxRows = col.length;
  }

  const maxStackHeight =
    maxRows * ROW_SLOT_HEIGHT + Math.max(0, maxRows - 1) * ROW_GAP;

  // Compute column x positions based on widest node in each column
  const colX = new Map<number, number>();
  let cursorX = PAD_X;
  for (const depth of sortedDepths) {
    const col = byDepth.get(depth)!;
    const colWidth = col.some((d) => !d.isSyntheticLifecycle)
      ? EXEC_WIDTH
      : LIFECYCLE_WIDTH;
    colX.set(depth, cursorX);
    cursorX += colWidth + COL_GAP;
  }
  const totalWidth = Math.max(
    420,
    cursorX - COL_GAP + PAD_X
  );
  const totalHeight = Math.max(210, PAD_Y * 2 + maxStackHeight);

  const positionedNodes: PositionedGraphNode[] = [];
  for (const depth of sortedDepths) {
    const col = byDepth.get(depth)!;
    const colStackHeight =
      col.length * ROW_SLOT_HEIGHT + Math.max(0, col.length - 1) * ROW_GAP;
    const startY = PAD_Y + Math.round((maxStackHeight - colStackHeight) / 2);
    const xBase = colX.get(depth) ?? PAD_X;
    const colWidth = col.some((d) => !d.isSyntheticLifecycle)
      ? EXEC_WIDTH
      : LIFECYCLE_WIDTH;

    col.forEach((d, rowIdx) => {
      const width = d.isSyntheticLifecycle ? LIFECYCLE_WIDTH : EXEC_WIDTH;
      const height = d.isSyntheticLifecycle ? LIFECYCLE_HEIGHT : EXEC_HEIGHT;
      const x = xBase + Math.round((colWidth - width) / 2);
      const y =
        startY +
        rowIdx * (ROW_SLOT_HEIGHT + ROW_GAP) +
        Math.round((ROW_SLOT_HEIGHT - height) / 2);

      positionedNodes.push({
        id: d.id,
        component: d.component,
        label: d.label,
        sublabel: d.sublabel,
        componentType: d.componentType,
        agentRole: d.agentRole,
        kind: d.kind,
        isSyntheticLifecycle: d.isSyntheticLifecycle,
        isPlannedOnly: d.isPlannedOnly,
        isEscalated: d.isEscalated,
        isSuperseded: d.isSuperseded,
        escalationRound: d.escalationRound,
        status: d.status,
        retries: d.retries,
        durationMs: d.durationMs,
        costUsd: d.costUsd,
        costBasis: d.costBasis,
        provider: d.provider,
        model: d.model,
        error: d.error,
        dependsOn: d.dependsOn,
        depth,
        row: rowIdx,
        width,
        height,
        position: { x, y },
      });
    });
  }

  const nodeById = new Map(positionedNodes.map((n) => [n.id, n]));
  const edges: PositionedGraphEdge[] = [];
  for (const node of positionedNodes) {
    for (const dep of node.dependsOn) {
      const src = nodeById.get(dep);
      if (!src) continue;
      edges.push({
        id: `e-${dep}-${node.id}`,
        source: dep,
        target: node.id,
        status: deriveEdgeStatus(src.status, node.status),
        isRecoveryEdge: node.isEscalated || src.isEscalated,
        isLifecycleTransition: src.isSyntheticLifecycle || node.isSyntheticLifecycle,
      });
    }
  }

  return {
    nodes: positionedNodes,
    edges,
    totalWidth,
    totalHeight,
    maxColumns: sortedDepths.length,
    maxRowsPerColumn: maxRows,
    executionNodeCount: state.nodes.length,
    lifecycleNodeCount: positionedNodes.length - state.nodes.length,
  };
}

function truncateSummaryText(text: string, maxLen = 220): string {
  const cleaned = text.replace(/\s+/g, " ").trim();
  if (cleaned.length <= maxLen) return cleaned;
  return `${cleaned.slice(0, maxLen).trimEnd()}…`;
}

function summarizeInputForInspector(input: Record<string, unknown> | undefined): string | null {
  if (!input) return null;
  const parts: string[] = [];
  const rawPrompt =
    typeof input.prompt === "string"
      ? input.prompt
      : typeof input.query === "string"
      ? input.query
      : typeof input.expression === "string"
      ? `expr=${input.expression}`
      : null;
  if (rawPrompt) parts.push(truncateSummaryText(rawPrompt, 140));
  if (Array.isArray(input.passages) && input.passages.length > 0) {
    parts.push(`${input.passages.length} retrieved passage(s)`);
  }
  if (Array.isArray(input.uploaded_docs) && input.uploaded_docs.length > 0) {
    parts.push(`${input.uploaded_docs.length} uploaded document(s)`);
  }
  if (typeof input.research_coverage === "string") {
    parts.push(`evidence=${input.research_coverage}`);
  }
  return parts.length > 0 ? truncateSummaryText(parts.join(" · "), 220) : null;
}

function summarizeOutputForInspector(res: NodeResult | undefined): string | null {
  if (!res) return null;
  if (res.error) return truncateSummaryText(`Error: ${res.error}`, 220);
  const out = res.output;
  if (typeof out === "string") return truncateSummaryText(out, 220);
  if (isRecord(out)) {
    if (out.result !== undefined) return truncateSummaryText(`Result: ${String(out.result)}`, 220);
    if (typeof out.text === "string" && out.text.trim()) {
      return truncateSummaryText(out.text, 220);
    }
    if (typeof out.passages_retrieved === "number") {
      return `Retrieved ${out.passages_retrieved} passage(s) (coverage: ${String(out.research_coverage ?? (out.passages_retrieved > 0 ? "partial" : "empty"))})`;
    }
    if (typeof out.decision === "string") {
      return `Verifier decision: ${out.decision}${out.verified === false ? " (checks flagged issues)" : ""}`;
    }
    if (isRecord(out.multimodal_context) && typeof out.multimodal_context.summary === "string") {
      return truncateSummaryText(out.multimodal_context.summary, 220);
    }
  }
  return null;
}

function redactInputObject(input: Record<string, unknown>): Record<string, unknown> {
  const copy: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(input || {})) {
    if (k === "uploaded_docs" && Array.isArray(v)) {
      copy[k] = `[${v.length} uploaded document(s)]`;
    } else if (k === "passages" && Array.isArray(v)) {
      copy[k] = `[${v.length} retrieved passage(s)]`;
    } else if (k === "media_attachments" && Array.isArray(v)) {
      copy[k] = `[${v.length} attached media item(s)]`;
    } else if (k === "files" && Array.isArray(v)) {
      copy[k] = v.map((f) =>
        isRecord(f)
          ? { filename: f.filename, mime_type: f.mime_type, size: f.size }
          : f
      );
    } else {
      copy[k] = v;
    }
  }
  return copy;
}

/**
 * Assemble grounded inspector details for either a real execution node or
 * a synthetic orchestration lifecycle marker without inventing telemetry.
 */
export function buildNodeInspection(
  nodeId: string,
  run: Run,
  state: DerivedExecutionState,
  layout: GraphLayoutResult,
  events: RunEvent[]
): NodeInspectionDetails | null {
  const gNode = layout.nodes.find((n) => n.id === nodeId);
  if (!gNode) return null;

  const nodeById = new Map(layout.nodes.map((n) => [n.id, n]));
  const dependencies = gNode.dependsOn
    .map((id) => nodeById.get(id))
    .filter((n): n is PositionedGraphNode => Boolean(n))
    .map((n) => ({ id: n.id, label: n.label }));

  const dependents = layout.edges
    .filter((e) => e.source === nodeId)
    .map((e) => nodeById.get(e.target))
    .filter((n): n is PositionedGraphNode => Boolean(n))
    .map((n) => ({ id: n.id, label: n.label }));

  const deps = run.plan?.dependencies ?? {};
  const analysis = isRecord(deps.analysis) ? deps.analysis : null;
  const nodeReasons = isRecord(deps.node_reasons) ? deps.node_reasons : {};
  const nextStepReasons = isRecord(deps.next_step_reasons) ? deps.next_step_reasons : {};
  const receipt = run.receipt;
  const verificationList = receipt?.evidence?.[0]?.verification ?? [];

  if (gNode.isSyntheticLifecycle) {
    let explanation = "Pipeline coordination stage.";
    let recordedEvents: RunEvent[] = [];
    let outputPreview: unknown = null;
    let verification: NodeInspectionDetails["verification"] = null;
    let durationNote: string | null = "Not billed as an execution component";

    if (nodeId === LIFECYCLE_IDS.analyzer) {
      recordedEvents = events.filter((e) => e.event_type === "run.created");
      explanation = analysis
        ? `Classified as ${taskTypeLabel(String(analysis.task_type || "general"))} (complexity=${analysis.complexity ?? "unknown"}, risk=${analysis.risk ?? "unknown"}). Risk is evaluated separately from complexity.`
        : "Triage classifier analyzing task type, modalities, complexity, and risk before planning.";
      outputPreview = analysis;
    } else if (nodeId === LIFECYCLE_IDS.planner) {
      recordedEvents = events.filter((e) => e.event_type === "plan.created");
      explanation =
        (analysis && typeof analysis.rationale === "string" && analysis.rationale) ||
        (run.plan?.route?.length
          ? `Selected bounded DAG route (${run.plan.route.map(componentLabel).join(" -> ")}) within hard validator bounds.`
          : "Selecting minimum sufficient components from allowlisted registry.");
      outputPreview = run.plan
        ? {
            route: run.plan.route,
            max_nodes: run.plan.max_nodes,
            max_depth: run.plan.max_depth,
            timeout_ms: run.plan.timeout_ms,
            constraints_applied: analysis?.constraints_applied ?? [],
          }
        : null;
    } else if (nodeId === LIFECYCLE_IDS.gate) {
      recordedEvents = events.filter(
        (e) =>
          e.event_type === "validation.completed" ||
          e.event_type === "escalation.triggered"
      );
      const passedCount = verificationList.filter((v) => v.passed).length;
      const failedChecks = verificationList.flatMap((v) => v.failed_checks || []);
      const allChecks = Array.from(
        new Set(verificationList.flatMap((v) => v.checks || []))
      );
      explanation = receipt
        ? `Outcome "${receipt.verification_outcome || receipt.validation_status}" across ${verificationList.length} checked node(s) (${passedCount} passed).${
            receipt.evidence?.[0]?.escalation_rounds
              ? ` Escalation triggered ${receipt.evidence[0].escalation_rounds} round(s).`
              : ""
          }`
        : state.isTerminal
        ? "Verification gate evaluated finished nodes."
        : "Waiting for upstream nodes to finish before running task verification and confidence gates.";
      if (verificationList.length > 0) {
        verification = {
          passed: receipt?.validation_status === "passed",
          checks: allChecks,
          decision: receipt?.evidence?.[0]?.escalation_action ?? null,
          failedChecks,
          supportedClaims: verificationList.flatMap(
            (v) => v.supported_claims || []
          ),
        };
      }
      outputPreview = {
        verification: verificationList,
        confidence: deps.confidence ?? null,
      };
    } else if (nodeId === LIFECYCLE_IDS.termination) {
      recordedEvents = events.filter(
        (e) =>
          e.event_type === "run.completed" ||
          e.event_type === "run.abstained" ||
          e.event_type === "run.cancelled"
      );
      durationNote =
        gNode.durationMs !== null
          ? "Measured end-to-end run latency"
          : "Waiting for terminal receipt";
      explanation = receipt
        ? `Run terminated with stop_reason "${receipt.stop_reason}" (validation: ${receipt.validation_status}, mode: ${receipt.execution_mode || "demo_mock"}).`
        : `Run is currently ${state.runStatus}.`;
      outputPreview = receipt
        ? {
            stop_reason: receipt.stop_reason,
            validation_status: receipt.validation_status,
            verification_outcome: receipt.verification_outcome,
            budget_consumption: receipt.budget_consumption,
          }
        : { status: state.runStatus };
    }

    return {
      id: gNode.id,
      title: gNode.label,
      component: gNode.component,
      componentType: gNode.componentType,
      agentRole: gNode.agentRole,
      isSyntheticLifecycle: true,
      isPlannedOnly: false,
      isEscalated: false,
      isSuperseded: false,
      escalationRound: null,
      status: gNode.status,
      retries: 0,
      provider: "System lifecycle marker",
      model: null,
      durationMs: gNode.durationMs,
      durationNote,
      costUsd: null,
      costBasis: null,
      dependencies,
      dependents,
      verification,
      recoveryInfo:
        nodeId === LIFECYCLE_IDS.gate && state.escalations.length > 0
          ? {
              addedInRound: state.escalations[0]?.round ?? 1,
              trigger: "verification_or_confidence_gate",
              reason: state.escalations[0]?.reason ?? null,
              feedbackItems: [],
              supersededByRecovery: false,
            }
          : null,
      inputSummary:
        nodeId === LIFECYCLE_IDS.analyzer && typeof deps.query === "string"
          ? truncateSummaryText(deps.query, 180)
          : null,
      outputSummary: truncateSummaryText(explanation, 200),
      explanation,
      nextStepNote: null,
      recordedEvents,
      sanitizedInput: null,
      outputPreview,
      error: null,
    };
  }

  // Real execution node details
  const planNode = run.plan?.nodes.find((n) => n.node_id === nodeId);
  const res =
    run.results?.[nodeId] ?? receipt?.node_results?.[nodeId] ?? undefined;
  const nodeVerif = verificationList.find((v) => v.node_id === nodeId) ?? null;
  const matchingEvents = events.filter((e) => e.node_id === nodeId);

  const reasonFromPlan =
    typeof nodeReasons[nodeId] === "string" ? nodeReasons[nodeId] : null;
  const escalationMatch = state.escalations.find((esc) =>
    esc.addedNodes.includes(nodeId)
  );
  const lastFailedEvent = [...matchingEvents]
    .reverse()
    .find((e) => e.event_type === "node.failed");
  const recoveryFb =
    planNode?.input && isRecord(planNode.input.recovery_feedback)
      ? planNode.input.recovery_feedback
      : null;

  let explanation =
    reasonFromPlan ||
    (escalationMatch
      ? `Added during recovery round ${escalationMatch.round}: ${escalationMatch.reason}`
      : `Selected for ${gNode.agentRole} (${gNode.componentType}) execution within ${modeLabel(run.mode)} policy.`);

  if (gNode.isSuperseded) {
    explanation += " Superseded in the final answer after bounded recovery.";
  }
  if (gNode.retries > 0) {
    explanation += ` Recorded ${gNode.retries} retry attempt(s).`;
  }
  if (lastFailedEvent && gNode.error) {
    explanation += ` Error: ${gNode.error}`;
  }

  const fbItems: string[] = [];
  if (recoveryFb) {
    if (Array.isArray(recoveryFb.failed_checks)) {
      fbItems.push(...recoveryFb.failed_checks.map(String));
    }
    if (Array.isArray(recoveryFb.unresolved_uncertainty)) {
      fbItems.push(...recoveryFb.unresolved_uncertainty.map(String));
    }
  }
  const hasRecoveryContext = Boolean(escalationMatch || gNode.isEscalated || gNode.isSuperseded || recoveryFb);

  return {
    id: gNode.id,
    title: gNode.label,
    component: gNode.component,
    componentType: gNode.componentType,
    agentRole: gNode.agentRole,
    isSyntheticLifecycle: false,
    isPlannedOnly: gNode.isPlannedOnly,
    isEscalated: gNode.isEscalated,
    isSuperseded: gNode.isSuperseded,
    escalationRound: gNode.escalationRound,
    status: gNode.status,
    retries: gNode.retries,
    provider: gNode.provider,
    model: gNode.model,
    durationMs: gNode.durationMs,
    durationNote:
      gNode.durationMs !== null
        ? "Measured node execution"
        : gNode.isPlannedOnly
        ? "Planned step (did not execute)"
        : null,
    costUsd: gNode.costUsd,
    costBasis: gNode.costBasis,
    dependencies,
    dependents,
    verification: nodeVerif
      ? {
          passed: Boolean(nodeVerif.passed),
          checks: nodeVerif.checks || [],
          decision: nodeVerif.decision ?? null,
          failedChecks: nodeVerif.failed_checks || [],
          supportedClaims: nodeVerif.supported_claims || [],
        }
      : null,
    recoveryInfo: hasRecoveryContext
      ? {
          addedInRound: escalationMatch?.round ?? gNode.escalationRound,
          trigger: typeof recoveryFb?.trigger === "string" ? recoveryFb.trigger : null,
          reason: escalationMatch?.reason ?? null,
          feedbackItems: fbItems,
          supersededByRecovery: gNode.isSuperseded,
        }
      : null,
    inputSummary: summarizeInputForInspector(planNode?.input),
    outputSummary: summarizeOutputForInspector(res),
    explanation,
    nextStepNote:
      typeof nextStepReasons[nodeId] === "string"
        ? nextStepReasons[nodeId]
        : null,
    recordedEvents: matchingEvents,
    sanitizedInput: planNode ? redactInputObject(planNode.input) : null,
    outputPreview: res?.error
      ? { error: res.error }
      : res
      ? { output: res.output, usage: res.usage }
      : null,
    error: gNode.error,
  };
}
