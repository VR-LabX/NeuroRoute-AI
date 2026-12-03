import type { NodeResult, NodeStatus, Plan, Receipt, Run, RunEvent } from "@/types";
import { componentLabel } from "@/lib/utils";

export type ExtendedNodeStatus = NodeStatus | "unsupported";

export interface DerivedNodeState {
  nodeId: string;
  component: string;
  componentType: string;
  agentRole?: string | null;
  dependsOn: string[];
  status: ExtendedNodeStatus;
  retries: number;
  isEscalated: boolean;
  isSuperseded?: boolean;
  durationMs: number | null;
  costUsd: number | null;
  error: string | null;
  provider: string | null;
}

function defaultRoleForComponentType(componentType: string): string {
  switch (componentType) {
    case "retrieval":
      return "research";
    case "model":
      return "solver";
    case "verifier":
      return "verifier";
    case "multimodal":
      return "multimodal";
    case "calculator":
      return "calculator";
    default:
      return componentType || "execution";
  }
}

export interface DerivedEdgeState {
  id: string;
  source: string;
  target: string;
  status: "pending" | "active" | "completed" | "failed" | "cancelled";
}

export interface DerivedEscalation {
  round: number;
  reason: string;
  addedNodes: string[];
  addedComponents: string[];
}

export interface DerivedExecutionState {
  runStatus: string;
  isTerminal: boolean;
  analyzerStatus: ExtendedNodeStatus;
  plannerStatus: ExtendedNodeStatus;
  verifierStatus: ExtendedNodeStatus;
  planReady: boolean;
  nodes: DerivedNodeState[];
  edges: DerivedEdgeState[];
  currentStepLabel: string;
  elapsedMs: number;
  totalRetries: number;
  escalations: DerivedEscalation[];
  verificationOutcome: string | null;
  rationale: string | null;
  taskType: string | null;
  complexity: string | null;
  risk: string | null;
}

/**
 * Deduplicate events by event_id and sort strictly chronologically so
 * out-of-order arrivals and SSE reconnect replays converge cleanly.
 */
export function mergeEvents(existing: RunEvent[], incoming: RunEvent[]): RunEvent[] {
  if (incoming.length === 0) return existing;
  const byId = new Map<string, { event: RunEvent; seq: number }>();
  let seq = 0;
  for (const ev of existing) {
    byId.set(ev.event_id, { event: ev, seq: seq++ });
  }
  for (const ev of incoming) {
    if (!byId.has(ev.event_id)) {
      byId.set(ev.event_id, { event: ev, seq: seq++ });
    }
  }
  return Array.from(byId.values())
    .sort((a, b) => {
      const ta = Date.parse(a.event.timestamp || "") || 0;
      const tb = Date.parse(b.event.timestamp || "") || 0;
      if (ta !== tb) return ta - tb;
      return a.seq - b.seq;
    })
    .map((entry) => entry.event);
}

function isTerminalRunStatus(status: string): boolean {
  return (
    status === "completed" ||
    status === "failed" ||
    status === "abstained" ||
    status === "cancelled" ||
    status === "rejected"
  );
}

function nodeResultHasUnsupported(res?: NodeResult | null): boolean {
  if (!res || !res.output || typeof res.output !== "object") return false;
  const out = res.output as Record<string, unknown>;
  const mm = (out.multimodal_context || out) as Record<string, unknown>;
  return mm.semantic_vision_audio_supported === false;
}

function describeActiveComponent(component: string, componentType: string, retrying: boolean): string {
  const label = componentLabel(component);
  if (retrying) {
    return `Retrying ${label} after a transient failure.`;
  }
  if (componentType === "calculator" || component === "calculator") {
    return "Evaluating arithmetic expression deterministically.";
  }
  if (componentType === "retrieval" || component.includes("retrieval")) {
    return "Checking whether document retrieval supports the answer.";
  }
  if (componentType === "multimodal" || component.includes("multimodal")) {
    return "Checking modality support and media metadata.";
  }
  if (componentType === "verifier" || component === "verifier") {
    return "Verifying claims and constraints before finalizing.";
  }
  if (component.includes("strong") || component === "gemini-model" || component === "hf-model") {
    return `Generating synthesized answer with ${label}.`;
  }
  if (componentType === "model") {
    return `Running lightweight inference with ${label}.`;
  }
  return `Executing ${label}.`;
}

function statusPrecedence(s: ExtendedNodeStatus): number {
  switch (s) {
    case "pending":
      return 0;
    case "running":
      return 1;
    case "retrying":
      return 2;
    case "unsupported":
    case "skipped":
    case "cancelled":
    case "failed":
    case "completed":
      return 3;
    default:
      return 0;
  }
}

function maxStatus(current: ExtendedNodeStatus, next: ExtendedNodeStatus): ExtendedNodeStatus {
  // Retrying -> running -> completed transitions happen chronologically during replay
  if (current === "retrying" && (next === "running" || next === "completed" || next === "failed")) {
    return next;
  }
  return statusPrecedence(next) >= statusPrecedence(current) ? next : current;
}

export function deriveExecutionState(
  run: Run | null,
  rawEvents: RunEvent[],
  options: { isSubmitting?: boolean; submitError?: string | null; nowMs?: number } = {}
): DerivedExecutionState {
  const events = mergeEvents([], rawEvents);
  const { isSubmitting = false, submitError = null, nowMs = Date.now() } = options;

  let runStatus = run?.status || (isSubmitting ? "submitting" : "idle");
  if (submitError && !run) {
    runStatus = "failed";
  }

  const plan: Plan | null = run?.plan || null;
  const receipt: Receipt | null = run?.receipt || null;
  const results: Record<string, NodeResult> = run?.results || {};

  // Extract plan metadata from run.plan or fallback to plan.created event
  const planEvent = events.find((e) => e.event_type === "plan.created");
  const planPayloadDeps = Array.isArray(planEvent?.payload?.dependencies)
    ? (planEvent!.payload.dependencies as Array<Record<string, unknown>>)
    : [];
  const eventAnalysis =
    planEvent?.payload?.analysis && typeof planEvent.payload.analysis === "object"
      ? (planEvent.payload.analysis as Record<string, unknown>)
      : {};
  const planAnalysis =
    plan?.dependencies?.analysis && typeof plan.dependencies.analysis === "object"
      ? (plan.dependencies.analysis as Record<string, unknown>)
      : {};
  const analysis = Object.keys(planAnalysis).length > 0 ? planAnalysis : eventAnalysis;

  const taskType = typeof analysis.task_type === "string" ? analysis.task_type : null;
  const complexity = typeof analysis.complexity === "string" ? analysis.complexity : null;
  const risk = typeof analysis.risk === "string" ? analysis.risk : null;
  const rationale = typeof analysis.rationale === "string" ? analysis.rationale : null;

  const planReady = Boolean(plan || planEvent);

  // Build initial node map strictly from actual plan (or plan.created event + escalations)
  const nodeMap = new Map<string, DerivedNodeState>();

  if (plan?.nodes) {
    for (const n of plan.nodes) {
      nodeMap.set(n.node_id, {
        nodeId: n.node_id,
        component: n.component,
        componentType: n.component_type,
        agentRole: n.agent_role || defaultRoleForComponentType(n.component_type),
        dependsOn: Array.isArray(n.depends_on) ? n.depends_on : [],
        status: "pending",
        retries: 0,
        isEscalated: false,
        isSuperseded: false,
        durationMs: null,
        costUsd: null,
        error: null,
        provider: null,
      });
    }
  } else if (planPayloadDeps.length > 0) {
    for (const d of planPayloadDeps) {
      const nodeId = String(d.node_id || "");
      if (!nodeId) continue;
      const compType = String(d.component_type || "unknown");
      nodeMap.set(nodeId, {
        nodeId,
        component: String(d.component || nodeId),
        componentType: compType,
        agentRole:
          typeof d.agent_role === "string" && d.agent_role
            ? d.agent_role
            : defaultRoleForComponentType(compType),
        dependsOn: Array.isArray(d.depends_on) ? d.depends_on.map(String) : [],
        status: "pending",
        retries: 0,
        isEscalated: false,
        isSuperseded: false,
        durationMs: null,
        costUsd: null,
        error: null,
        provider: null,
      });
    }
  }

  // Track escalations & replay ordered events strictly
  const escalations: DerivedEscalation[] = [];
  const escalatedNodeIds = new Set<string>();
  const supersededNodeIds = new Set<string>(
    Array.isArray(plan?.dependencies?.escalation_decision?.superseded_node_ids)
      ? plan!.dependencies.escalation_decision.superseded_node_ids.map(String)
      : []
  );
  let validationCompleted = false;
  let validationFailed = false;
  let abstainedReason: string | null = null;

  for (const ev of events) {
    if (ev.event_type === "run.completed") {
      runStatus = ev.status === "failed" ? "failed" : run?.status || "completed";
    } else if (ev.event_type === "run.cancelled") {
      runStatus = "cancelled";
    } else if (ev.event_type === "run.abstained") {
      runStatus = "abstained";
      if (typeof ev.payload?.reason === "string") {
        abstainedReason = ev.payload.reason;
      }
    } else if (ev.event_type === "escalation.triggered") {
      const addedNodes: string[] = Array.isArray(ev.payload?.added_nodes)
        ? ev.payload.added_nodes.map(String)
        : [];
      const addedComponents: string[] = Array.isArray(ev.payload?.added_components)
        ? ev.payload.added_components.map(String)
        : [];
      if (Array.isArray(ev.payload?.superseded_nodes)) {
        for (const sid of ev.payload.superseded_nodes) {
          supersededNodeIds.add(String(sid));
        }
      }
      const round = Number(ev.payload?.round || escalations.length + 1);
      const reason = String(ev.payload?.reason || "Verification triggered escalation");
      escalations.push({ round, reason, addedNodes, addedComponents });

      addedNodes.forEach((nid: string, i: number) => {
        escalatedNodeIds.add(nid);
        const existing = nodeMap.get(nid);
        if (existing) {
          existing.isEscalated = true;
        } else {
          const inferredType = (addedComponents[i] || "").includes("verifier")
            ? "verifier"
            : (addedComponents[i] || "").includes("retrieval")
            ? "retrieval"
            : "model";
          nodeMap.set(nid, {
            nodeId: nid,
            component: addedComponents[i] || nid,
            componentType: inferredType,
            agentRole: defaultRoleForComponentType(inferredType),
            dependsOn: [],
            status: "pending",
            retries: 0,
            isEscalated: true,
            isSuperseded: false,
            durationMs: null,
            costUsd: null,
            error: null,
            provider: null,
          });
        }
      });
    } else if (ev.event_type === "validation.completed") {
      validationCompleted = true;
      if (ev.status === "failed" || ev.payload?.all_passed === false) {
        validationFailed = true;
      }
    } else if (ev.node_id) {
      const node = nodeMap.get(ev.node_id);
      if (!node) continue;
      if (typeof ev.payload?.agent_role === "string" && ev.payload.agent_role) {
        node.agentRole = ev.payload.agent_role;
      }
      if (ev.event_type === "node.started") {
        node.status = maxStatus(node.status, "running");
      } else if (ev.event_type === "node.completed") {
        node.status = maxStatus(node.status, "completed");
        if (typeof ev.payload?.duration_ms === "number") node.durationMs = ev.payload.duration_ms;
        if (typeof ev.payload?.cost_usd === "number") node.costUsd = ev.payload.cost_usd;
        if (typeof ev.payload?.provider === "string") node.provider = ev.payload.provider;
      } else if (ev.event_type === "node.failed") {
        if (ev.status === "retrying") {
          node.retries += 1;
          node.status = "retrying";
        } else if (ev.status === "skipped") {
          node.status = maxStatus(node.status, "skipped");
        } else {
          node.status = maxStatus(node.status, "failed");
        }
        if (typeof ev.payload?.error === "string") node.error = ev.payload.error;
        if (typeof ev.payload?.reason === "string" && !node.error) node.error = ev.payload.reason;
      }
    }
  }

  // Merge escalation history from receipt if SSE missed earlier history
  if (receipt?.escalation_history && escalations.length === 0) {
    for (const item of receipt.escalation_history) {
      escalations.push({
        round: item.round,
        reason: item.reason,
        addedNodes: item.added_nodes || [],
        addedComponents: item.added_components || [],
      });
      for (const nid of item.added_nodes || []) {
        escalatedNodeIds.add(nid);
      }
    }
  }

  // Reconcile persisted NodeResult snapshot
  for (const [nodeId, res] of Object.entries(results)) {
    const node = nodeMap.get(nodeId);
    if (!node) continue;
    if (escalatedNodeIds.has(nodeId)) node.isEscalated = true;

    let mappedStatus: ExtendedNodeStatus = res.status;
    if (res.status === "completed" && nodeResultHasUnsupported(res)) {
      mappedStatus = "unsupported";
    }
    node.status = maxStatus(node.status, mappedStatus);
    if (res.duration_ms !== null && res.duration_ms !== undefined) {
      node.durationMs = res.duration_ms;
    }
    if (res.cost_usd !== null && res.cost_usd !== undefined) {
      node.costUsd = res.cost_usd;
    }
    if (res.error) node.error = res.error;
    if (res.provider) node.provider = res.provider;
  }

  const verificationOutcome =
    receipt?.verification_outcome ||
    (receipt?.validation_status && receipt.validation_status !== "completed"
      ? receipt.validation_status
      : null);

  if (verificationOutcome === "unsupported") {
    for (const node of nodeMap.values()) {
      if (node.componentType === "multimodal" && node.status === "completed") {
        node.status = "unsupported";
      }
    }
  }

  for (const node of nodeMap.values()) {
    if (supersededNodeIds.has(node.nodeId)) {
      node.isSuperseded = true;
    }
    if (escalatedNodeIds.has(node.nodeId)) {
      node.isEscalated = true;
    }
  }

  const nodes = Array.from(nodeMap.values());
  const isTerminal = isTerminalRunStatus(runStatus);

  // If cancelled/abstained/failed while some nodes stayed pending, mark remaining pending nodes cleanly
  if (runStatus === "cancelled") {
    for (const node of nodes) {
      if (node.status === "pending" || node.status === "running" || node.status === "retrying") {
        node.status = "cancelled";
      }
    }
  }

  // Stage statuses
  const analyzerStatus: ExtendedNodeStatus =
    runStatus === "failed" && !planReady
      ? "failed"
      : planReady
      ? "completed"
      : isSubmitting || events.length > 0 || Boolean(run)
      ? "running"
      : "pending";

  const plannerStatus: ExtendedNodeStatus =
    runStatus === "failed" && !planReady
      ? "failed"
      : planReady
      ? "completed"
      : analyzerStatus === "running"
      ? "running"
      : "pending";

  const allNodesDone =
    nodes.length > 0 &&
    nodes.every(
      (n) =>
        n.status === "completed" ||
        n.status === "skipped" ||
        n.status === "unsupported"
    );
  const anyNodeFailed = nodes.some((n) => n.status === "failed");

  let verifierStatus: ExtendedNodeStatus = "pending";
  if (runStatus === "cancelled") {
    verifierStatus = "cancelled";
  } else if (verificationOutcome === "unsupported") {
    verifierStatus = "unsupported";
  } else if (receipt) {
    verifierStatus =
      verificationOutcome === "failed" || runStatus === "failed" ? "failed" : "completed";
  } else if (validationCompleted) {
    verifierStatus = validationFailed ? "failed" : "completed";
  } else if (allNodesDone && !isTerminal) {
    verifierStatus = "running";
  } else if (anyNodeFailed && isTerminal) {
    verifierStatus = "failed";
  }

  // Dependency edges strictly from plan + stage pipeline
  const edges: DerivedEdgeState[] = [];
  if (analyzerStatus !== "pending") {
    edges.push({
      id: "e-analyzer-planner",
      source: "__analyzer__",
      target: "__planner__",
      status:
        plannerStatus === "completed"
          ? "completed"
          : analyzerStatus === "running"
          ? "active"
          : analyzerStatus === "failed"
          ? "failed"
          : "pending",
    });
  }

  if (planReady) {
    for (const node of nodes) {
      const validDeps = node.dependsOn.filter((dep) => nodeMap.has(dep));
      if (validDeps.length === 0) {
        edges.push({
          id: `e-planner-${node.nodeId}`,
          source: "__planner__",
          target: node.nodeId,
          status:
            node.status === "completed"
              ? "completed"
              : node.status === "running" || node.status === "retrying"
              ? "active"
              : node.status === "failed"
              ? "failed"
              : node.status === "cancelled"
              ? "cancelled"
              : "pending",
        });
      } else {
        for (const dep of validDeps) {
          edges.push({
            id: `e-${dep}-${node.nodeId}`,
            source: dep,
            target: node.nodeId,
            status:
              node.status === "completed"
                ? "completed"
                : node.status === "running" || node.status === "retrying"
                ? "active"
                : node.status === "failed"
                ? "failed"
                : node.status === "cancelled"
                ? "cancelled"
                : "pending",
          });
        }
      }
    }

    if (nodes.length > 0) {
      const leafNodes = nodes.filter(
        (n) => !nodes.some((other) => other.dependsOn.includes(n.nodeId))
      );
      for (const leaf of leafNodes) {
        edges.push({
          id: `e-${leaf.nodeId}-verifier`,
          source: leaf.nodeId,
          target: "__verifier__",
          status:
            verifierStatus === "completed" || verifierStatus === "unsupported"
              ? "completed"
              : verifierStatus === "running"
              ? "active"
              : verifierStatus === "failed"
              ? "failed"
              : verifierStatus === "cancelled"
              ? "cancelled"
              : "pending",
        });
      }
    }
  }

  // Real measured elapsed time
  let elapsedMs = 0;
  if (receipt && typeof receipt.elapsed_ms === "number") {
    elapsedMs = receipt.elapsed_ms;
  } else {
    const startTs = events[0]?.timestamp || run?.created_at;
    const endTs = isTerminal ? events[events.length - 1]?.timestamp || run?.updated_at : null;
    const startMs = startTs ? Date.parse(startTs) : NaN;
    if (!Number.isNaN(startMs)) {
      const finishMs = endTs ? Date.parse(endTs) || nowMs : nowMs;
      elapsedMs = Math.max(0, finishMs - startMs);
    }
  }

  const totalRetries =
    receipt?.retry_count !== undefined
      ? receipt.retry_count
      : nodes.reduce((acc, n) => acc + n.retries, 0);

  // Plain-language current step
  let currentStepLabel = "Ready.";
  const runningNode = nodes.find((n) => n.status === "retrying" || n.status === "running");

  if (submitError && !run) {
    currentStepLabel = submitError;
  } else if (runStatus === "cancelled") {
    currentStepLabel = "Run cancelled before completion.";
  } else if (runStatus === "failed") {
    currentStepLabel = run?.error || "Request failed during execution.";
  } else if (runStatus === "abstained") {
    currentStepLabel =
      receipt?.stop_reason || abstainedReason || "Abstained because requirements were not met.";
  } else if (isTerminal && receipt) {
    if (verificationOutcome === "verified") {
      currentStepLabel = "Verified and complete.";
    } else if (verificationOutcome === "partially_verified") {
      currentStepLabel = "Completed with partial verification.";
    } else if (verificationOutcome === "unsupported") {
      currentStepLabel = "Unsupported vision or audio semantic request disclosed.";
    } else if (verificationOutcome === "failed") {
      currentStepLabel = receipt.stop_reason || "Verification checks failed.";
    } else if (verificationOutcome === "demo") {
      currentStepLabel = "Completed with simulated local fallback.";
    } else {
      currentStepLabel = receipt.stop_reason || "Execution complete.";
    }
  } else if (escalations.length > 0 && verifierStatus !== "completed") {
    currentStepLabel = "Verification triggered bounded escalation to stronger synthesis.";
  } else if (runningNode) {
    currentStepLabel = describeActiveComponent(
      runningNode.component,
      runningNode.componentType,
      runningNode.status === "retrying"
    );
  } else if (verifierStatus === "running" || (allNodesDone && !isTerminal)) {
    currentStepLabel = "Checking whether verification checks and evidence thresholds pass.";
  } else if (planReady) {
    currentStepLabel =
      nodes.length === 0
        ? "Evaluating route options."
        : `Checking whether ${nodes.map((n) => componentLabel(n.component)).join(", ")} is needed.`;
  } else if (isSubmitting || events.length > 0 || run) {
    currentStepLabel = "Checking request complexity and whether retrieval is needed.";
  }

  return {
    runStatus,
    isTerminal,
    analyzerStatus,
    plannerStatus,
    verifierStatus,
    planReady,
    nodes,
    edges,
    currentStepLabel,
    elapsedMs,
    totalRetries,
    escalations,
    verificationOutcome,
    rationale,
    taskType,
    complexity,
    risk,
  };
}
