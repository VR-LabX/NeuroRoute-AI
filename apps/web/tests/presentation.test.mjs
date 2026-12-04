import test from "node:test";
import assert from "node:assert/strict";
import Module from "node:module";
import path from "node:path";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";

const OUT_DIR = "/tmp/neuroroute_web_test";
const WEB_NODE_MODULES = path.resolve(process.cwd(), "node_modules");
const origResolve = Module._resolveFilename;
Module._resolveFilename = function (request, parent, isMain, options) {
  if (request.startsWith("@/")) {
    return origResolve.call(
      this,
      path.join(OUT_DIR, "src", request.slice(2)),
      parent,
      isMain,
      options
    );
  }
  try {
    return origResolve.call(this, request, parent, isMain, options);
  } catch {
    return origResolve.call(
      this,
      path.join(WEB_NODE_MODULES, request),
      parent,
      isMain,
      options
    );
  }
};

const presentationMod = await import(path.join(OUT_DIR, "src/lib/presentation.js"));
const presentation = presentationMod.default ?? presentationMod;
const execStateMod = await import(path.join(OUT_DIR, "src/lib/executionState.js"));
const execState = execStateMod.default ?? execStateMod;
const graphLayoutMod = await import(path.join(OUT_DIR, "src/lib/graphLayout.js"));
const graphLayout = graphLayoutMod.default ?? graphLayoutMod;
const resultPanelMod = await import(path.join(OUT_DIR, "src/components/ResultPanel.js"));
const ResultPanel = resultPanelMod.default?.default ?? resultPanelMod.default;
const receiptCardMod = await import(path.join(OUT_DIR, "src/components/ReceiptCard.js"));
const ReceiptCard = receiptCardMod.default?.default ?? receiptCardMod.default;

const {
  deriveExecutionState,
  mergeEvents,
} = execState;

const {
  LIFECYCLE_IDS,
  buildExecutionGraphLayout,
  buildNodeInspection,
} = graphLayout;

const {
  buildRouteExplanation,
  extractDecisionTrail,
  copyTextToClipboard,
  sanitizeExternalUrl,
  formatVerificationSummary,
  extractEvidenceSummary,
  formatPerformanceSummary,
  buildBenchmarkComparisonSummary,
} = presentation;

function makeSampleRun(overrides = {}) {
  return {
    run_id: "run_test123",
    status: "completed",
    mode: "balanced",
    created_at: "2026-12-02T10:00:00Z",
    updated_at: "2026-12-02T10:00:01Z",
    plan: {
      plan_id: "plan_1",
      run_id: "run_test123",
      nodes: [
        {
          node_id: "node_ret",
          component_type: "retrieval",
          component: "mock-retrieval",
          input: {},
          depends_on: [],
          timeout_ms: 8000,
          max_retries: 1,
          validators: [],
        },
        {
          node_id: "node_gen",
          component_type: "model",
          component: "gemini-model",
          input: {},
          depends_on: ["node_ret"],
          timeout_ms: 15000,
          max_retries: 1,
          validators: [],
        },
      ],
      dependencies: {
        task_type: "document_qa",
        constraints_applied: ["max_cost_usd <= 0.05"],
        analysis: {
          task_type: "document_qa",
          complexity: "moderate",
          risk: "low",
          evidence_required: "high",
          modalities: ["text"],
          rationale: "Selected retrieval plus Gemini synthesis to ground the document question.",
        },
      },
      max_depth: 3,
      max_nodes: 6,
      timeout_ms: 20000,
      max_retries: 2,
      route: ["mock-retrieval", "gemini-model"],
    },
    results: {
      node_ret: {
        node_id: "node_ret",
        status: "completed",
        output: {
          passages: [
            {
              source_id: "doc_arch",
              source_title: "NeuroRoute Spec",
              source_url: "https://example.com/spec",
              snippet: "Bounded escalation triggers when confidence drops below threshold.",
            },
          ],
        },
        error: null,
        duration_ms: 8,
        provider: "mock",
        usage: {},
        cost_basis: "estimated",
        cost_usd: 0.0015,
      },
    },
    receipt: null,
    error: null,
    ...overrides,
  };
}

function makeSampleReceipt(overrides = {}) {
  return {
    run_id: "run_test123",
    route: ["mock-retrieval", "gemini-model"],
    executed_components: ["mock-retrieval", "gemini-model"],
    models_used: ["gemini-3.1-flash-lite"],
    execution_mode: "live_gemini",
    elapsed_ms: 412,
    cost_usd: 0.0021,
    cost_basis: "estimated",
    model_calls: 1,
    live_model_calls: 1,
    simulated_model_calls: 0,
    tool_executions: 1,
    retry_count: 0,
    validation_status: "passed",
    verification_outcome: "verified",
    stop_reason: "completed_verified",
    answer: "Verification checks pass when retrieved evidence supports claims.\n\n```ts\nconst x = 42;\n```",
    citations: [
      {
        source_id: "doc_arch",
        title: "NeuroRoute Architecture Docs",
        url: "https://example.com/spec",
        timestamp: "2026-12-02T00:00:00Z",
      },
      {
        source_id: "bad_link",
        title: "Unsafe Scheme",
        url: "javascript:alert(1)",
      },
    ],
    limitations: [],
    usage_summary: { prompt_tokens: 120, completion_tokens: 34, total_tokens: 154 },
    evidence: [
      {
        confidence_level: "high",
        confidence_score: 0.88,
        confidence_evidence: ["citation_support"],
        escalation_action: "terminate",
        escalation_reason: "",
        escalation_rounds: 0,
        verification: [
          {
            node_id: "node_gen",
            task_type: "document_qa",
            passed: true,
            checks: ["citation_check", "non_empty"],
            evidence: [],
            supported_claims: ["Verification checks pass when retrieved evidence supports claims."],
          },
        ],
      },
    ],
    node_results: {},
    ...overrides,
  };
}

test("ResultPanel renders sections in required judge order with formatted code, copy button, and safe links", () => {
  const run = makeSampleRun();
  const receipt = makeSampleReceipt();
  const html = renderToStaticMarkup(
    React.createElement(ResultPanel, { run, receipt, events: [] })
  );

  const idxAnswer = html.indexOf("1. Answer");
  const idxWhy = html.indexOf("2. Why This Route?");
  const idxEvidence = html.indexOf("3. Evidence");
  const idxVerify = html.indexOf("4. Verification");
  const idxPerf = html.indexOf("5. Performance");
  const idxAdv = html.indexOf("Advanced Trace");

  assert.ok(idxAnswer >= 0, "1. Answer should render");
  assert.ok(idxWhy > idxAnswer, "2. Why This Route? must follow Answer");
  assert.ok(idxEvidence > idxWhy, "3. Evidence must follow Why This Route?");
  assert.ok(idxVerify > idxEvidence, "4. Verification must follow Evidence");
  assert.ok(idxPerf > idxVerify, "5. Performance must follow Verification");
  assert.ok(idxAdv > idxPerf, "Advanced Trace must follow Performance");

  assert.match(html, /aria-label="Copy answer"/);
  assert.match(html, /<pre[\s\S]*const x = 42;/);
  assert.match(html, /Selected retrieval plus Gemini synthesis/);
  assert.match(html, /href="https:\/\/example\.com\/spec"/);
  assert.ok(!html.includes("javascript:alert"), "unsafe javascript URL must not render as href");
  assert.match(html, /Verified/);
  assert.match(html, /412 ms/);
});

test("Verification labels never call mock/demo or unverified answers Verified", () => {
  const demoReceipt = makeSampleReceipt({
    verification_outcome: "demo",
    simulated_model_calls: 1,
    live_model_calls: 0,
    execution_mode: "demo_mock",
  });
  const demoSummary = formatVerificationSummary(demoReceipt, "completed");
  assert.equal(demoSummary.label, "Unverified");
  assert.match(demoSummary.explanation, /Simulated local fallback/i);

  assert.equal(
    formatVerificationSummary(makeSampleReceipt({ verification_outcome: "partially_verified" }), "completed").label,
    "Partially verified"
  );
  assert.equal(
    formatVerificationSummary(makeSampleReceipt({ verification_outcome: "failed" }), "completed").label,
    "Failed"
  );
  assert.equal(
    formatVerificationSummary(makeSampleReceipt({ verification_outcome: "unsupported" }), "completed").label,
    "Unsupported"
  );

  // Inconclusive/unsupported checks must never claim full Verified or list unsupported checks as passed
  const withInconcAndUnsup = makeSampleReceipt({
    verification_outcome: "verified",
    evidence: [
      {
        confidence_level: "medium",
        confidence_score: 0.72,
        confidence_evidence: [],
        escalation_action: "terminate",
        escalation_reason: "",
        escalation_rounds: 0,
        verification: [
          {
            node_id: "node_gen",
            task_type: "general",
            passed: true,
            checks: ["schema", "consistency", "semantic_safety_classifier"],
            evidence: [
              { check: "schema", passed: true, status: "passed", method: "deterministic" },
              { check: "consistency", passed: true, status: "inconclusive", method: "heuristic" },
              { check: "semantic_safety_classifier", passed: true, status: "unsupported", method: "provider" },
            ],
          },
        ],
      },
    ],
  });
  const guarded = formatVerificationSummary(withInconcAndUnsup, "completed");
  assert.equal(guarded.label, "Partially verified");
  assert.doesNotMatch(guarded.explanation, /Checked and passed:.*semantic_safety_classifier/);
  assert.match(guarded.explanation, /Inconclusive: consistency/);
  assert.match(guarded.explanation, /Unsupported: semantic_safety_classifier/);
});

test("Evidence summary does not claim grounding when retrieval returned zero sources or failed checks", () => {
  const run = makeSampleRun();
  const emptyRetrievalReceipt = makeSampleReceipt({ citations: [], verification_outcome: "unverified" });
  const evEmpty = extractEvidenceSummary(run, emptyRetrievalReceipt);
  assert.equal(evEmpty.retrievalExecuted, true);
  assert.equal(evEmpty.sources.length, 0);
  assert.equal(evEmpty.groundedByVerification, false);
  assert.match(evEmpty.statusNote, /ungrounded/i);

  assert.equal(sanitizeExternalUrl("https://docs.python.org"), "https://docs.python.org");
  assert.equal(sanitizeExternalUrl("javascript:alert(1)"), null);
});

test("Performance summary distinguishes metered vs estimated vs unavailable cost and mock notes", () => {
  const metered = formatPerformanceSummary(
    makeSampleReceipt({ cost_basis: "metered", cost_usd: 0.0012 })
  );
  assert.equal(metered.costBasisLabel, "Actual (provider metered)");
  assert.equal(metered.costDisplay, "$0.0012");
  assert.equal(metered.mockNote, null);

  const unavailable = formatPerformanceSummary(
    makeSampleReceipt({ cost_basis: "unavailable", cost_usd: null })
  );
  assert.equal(unavailable.costBasisLabel, "Unavailable");
  assert.equal(unavailable.costDisplay, "Unavailable");

  const mocked = formatPerformanceSummary(
    makeSampleReceipt({ simulated_model_calls: 1, live_model_calls: 0, execution_mode: "demo_mock" })
  );
  assert.equal(mocked.isMockExecution, true);
  assert.match(mocked.mockNote, /simulated local adapter/i);

  const mmLive = formatPerformanceSummary(
    makeSampleReceipt({ execution_mode: "live_gemini_multimodal", live_model_calls: 1, simulated_model_calls: 0 })
  );
  assert.equal(mmLive.executionModeLabel, "Live provider (multimodal inlineData)");
  assert.equal(mmLive.isMockExecution, false);
});

test("copyTextToClipboard copies text cleanly and handles errors", async () => {
  let copiedValue = "";
  const okRes = await copyTextToClipboard("Exact result 42", {
    writeText: async (txt) => {
      copiedValue = txt;
    },
  });
  assert.deepEqual(okRes, { ok: true });
  assert.equal(copiedValue, "Exact result 42");

  const failRes = await copyTextToClipboard("x", {
    writeText: async () => {
      throw new Error("Permission denied");
    },
  });
  assert.equal(failRes.ok, false);
  assert.equal(failRes.error, "Permission denied");
});

test("Benchmark comparison binds real report fields, separates live vs mock, and guards CI significance", () => {
  const empty = buildBenchmarkComparisonSummary(null);
  assert.equal(empty.hasData, false);
  assert.equal(empty.adaptiveAccuracyPct, "—");

  const mockReport = {
    dataset_version: "2.1.0",
    policy_version: "v1_incumbent",
    total_cases: 20,
    baseline_summary: {
      accuracy: 0.5,
      p50_latency_ms: 25.0,
      mean_cost_usd: 0.01,
      failure_rate: 0.1,
    },
    adaptive_summary: {
      accuracy: 0.85,
      p50_latency_ms: 12.0,
      mean_cost_usd: 0.003,
      failure_rate: 0.0,
      live_case_count: 5,
      mock_case_count: 15,
    },
    comparison: {
      adaptive_wins: 9,
      ties: 10,
      losses: 1,
      accuracy_delta_ci95: [0.12, 0.58],
    },
  };
  const bound = buildBenchmarkComparisonSummary(mockReport);
  assert.equal(bound.hasData, true);
  assert.equal(bound.adaptiveAccuracyPct, "85.0%");
  assert.equal(bound.baselineAccuracyPct, "50.0%");
  assert.equal(bound.executionProvenance, "mixed");
  assert.equal(bound.liveCases, 5);
  assert.equal(bound.mockCases, 15);
  assert.equal(bound.statisticallySignificant, true);
  assert.equal(bound.ci95Display, "[12.0%, 58.0%]");
  assert.match(bound.plainLanguageSummary, /5 cases used live inference and 15 used mock/);

  const overlappingCiReport = {
    ...mockReport,
    comparison: {
      adaptive_wins: 3,
      ties: 15,
      losses: 2,
      accuracy_delta_ci95: [-0.05, 0.15],
    },
  };
  const inconclusive = buildBenchmarkComparisonSummary(overlappingCiReport);
  assert.equal(inconclusive.statisticallySignificant, false);
  assert.match(inconclusive.significanceNote, /spans zero/i);
});

test("deriveExecutionState tracks out-of-order SSE events, retries, and plain-language steps", () => {
  const run = makeSampleRun({
    status: "running",
    results: {},
    receipt: null,
  });

  const evLater = {
    event_id: "ev_3",
    run_id: "run_test123",
    timestamp: "2026-12-02T10:00:02.000Z",
    node_id: "node_gen",
    event_type: "node.started",
    status: "running",
    payload: { component: "gemini-model", component_type: "model" },
  };
  const evRetry = {
    event_id: "ev_2",
    run_id: "run_test123",
    timestamp: "2026-12-02T10:00:01.000Z",
    node_id: "node_ret",
    event_type: "node.failed",
    status: "retrying",
    payload: { error: "Transient read timeout" },
  };
  const evRetDone = {
    event_id: "ev_2b",
    run_id: "run_test123",
    timestamp: "2026-12-02T10:00:01.500Z",
    node_id: "node_ret",
    event_type: "node.completed",
    status: "completed",
    payload: { duration_ms: 14, cost_usd: 0.0015, provider: "mock" },
  };

  // Arrive out of order + duplicate
  const merged = mergeEvents([], [evLater, evRetDone, evRetry, evLater]);
  assert.equal(merged.length, 3);
  assert.equal(merged[0].event_id, "ev_2");

  const derived = deriveExecutionState(run, merged, {
    nowMs: Date.parse("2026-12-02T10:00:02.500Z"),
  });

  assert.equal(derived.analyzerStatus, "completed");
  assert.equal(derived.plannerStatus, "completed");
  assert.equal(derived.totalRetries, 1);
  const retNode = derived.nodes.find((n) => n.nodeId === "node_ret");
  const genNode = derived.nodes.find((n) => n.nodeId === "node_gen");
  assert.equal(retNode?.status, "completed");
  assert.equal(retNode?.retries, 1);
  assert.equal(genNode?.status, "running");
  assert.match(derived.currentStepLabel, /Gemini Strong/);
  assert.ok(derived.elapsedMs >= 1500);
});

test("buildExecutionGraphLayout groups by depth, vertically centers parallel branches, and distinguishes recovery & lifecycle stages", () => {
  const parallelRun = makeSampleRun({
    plan: {
      plan_id: "plan_parallel",
      run_id: "run_test123",
      nodes: [
        {
          node_id: "logs_1",
          component_type: "retrieval",
          component: "mock-retrieval",
          input: { label: "Retrieve application logs" },
          depends_on: [],
          timeout_ms: 8000,
          max_retries: 1,
          validators: [],
        },
        {
          node_id: "docs_1",
          component_type: "retrieval",
          component: "mock-retrieval",
          input: { label: "Search technical docs" },
          depends_on: [],
          timeout_ms: 8000,
          max_retries: 1,
          validators: [],
        },
        {
          node_id: "model_1",
          component_type: "model",
          component: "gemini-model-light",
          input: {},
          depends_on: ["logs_1", "docs_1"],
          timeout_ms: 10000,
          max_retries: 1,
          validators: [],
        },
        {
          node_id: "model-stronger-esc-1",
          component_type: "model",
          component: "gemini-model",
          input: {},
          depends_on: ["logs_1", "docs_1"],
          timeout_ms: 10000,
          max_retries: 1,
          validators: [],
        },
      ],
      dependencies: {
        task_type: "technical_diagnosis",
        analysis: { task_type: "technical_diagnosis", complexity: "moderate", risk: "moderate" },
      },
      max_depth: 5,
      max_nodes: 10,
      timeout_ms: 20000,
      max_retries: 2,
      route: ["mock-retrieval", "mock-retrieval", "gemini-model-light", "gemini-model"],
    },
    results: {
      logs_1: { node_id: "logs_1", status: "completed", output: { passages: [] }, error: null, duration_ms: 6, provider: "mock", usage: {}, cost_basis: "estimated", cost_usd: 0.0015 },
      docs_1: { node_id: "docs_1", status: "completed", output: { passages: [] }, error: null, duration_ms: 7, provider: "mock", usage: {}, cost_basis: "estimated", cost_usd: 0.0015 },
      model_1: { node_id: "model_1", status: "completed", output: { text: "Draft", model: "gemini-3.5-flash-lite" }, error: null, duration_ms: 180, provider: "gemini", usage: {}, cost_basis: "metered", cost_usd: 0.0004 },
      "model-stronger-esc-1": { node_id: "model-stronger-esc-1", status: "completed", output: { text: "Verified fix", model: "gemini-3.1-flash-lite" }, error: null, duration_ms: 320, provider: "gemini", usage: {}, cost_basis: "metered", cost_usd: 0.0012 },
    },
    receipt: makeSampleReceipt({
      escalation_history: [
        {
          round: 1,
          reason: "Escalated after draft verification issue",
          added_components: ["gemini-model"],
          added_nodes: ["model-stronger-esc-1"],
        },
      ],
    }),
  });

  const derived = deriveExecutionState(parallelRun, []);
  const layout = buildExecutionGraphLayout(parallelRun, derived);

  // Lifecycle stages must NOT be counted as execution nodes
  assert.equal(layout.executionNodeCount, 4);
  assert.equal(layout.lifecycleNodeCount, 4);

  const analyzer = layout.nodes.find((n) => n.id === LIFECYCLE_IDS.analyzer);
  const planner = layout.nodes.find((n) => n.id === LIFECYCLE_IDS.planner);
  const logs = layout.nodes.find((n) => n.id === "logs_1");
  const docs = layout.nodes.find((n) => n.id === "docs_1");
  const initModel = layout.nodes.find((n) => n.id === "model_1");
  const escModel = layout.nodes.find((n) => n.id === "model-stronger-esc-1");

  assert.equal(analyzer?.isSyntheticLifecycle, true);
  assert.equal(analyzer?.durationMs, null);
  assert.equal(analyzer?.costUsd, null);
  assert.equal(planner?.depth, 1);
  assert.equal(logs?.depth, 2);
  assert.equal(docs?.depth, 2);
  assert.equal(initModel?.depth, 3);
  assert.equal(escModel?.depth, 3);
  assert.equal(escModel?.isEscalated, true);
  assert.equal(initModel?.isEscalated, false);

  // Initial path sorts above recovery node in shared depth column
  assert.ok((initModel?.position.y ?? 0) < (escModel?.position.y ?? 0));
  // Single-node column (analyzer) sits vertically centered between the 2-row parallel branches
  assert.ok((analyzer?.position.y ?? 0) > (logs?.position.y ?? 0));
  assert.ok((analyzer?.position.y ?? 0) < (docs?.position.y ?? 0));

  const escEdge = layout.edges.find((e) => e.target === "model-stronger-esc-1");
  const primaryEdge = layout.edges.find((e) => e.target === "model_1");
  assert.equal(escEdge?.isRecoveryEdge, true);
  assert.equal(primaryEdge?.isRecoveryEdge, false);
});

test("buildNodeInspection separates lifecycle markers from real executions without fabricating data", () => {
  const run = makeSampleRun({
    receipt: makeSampleReceipt({
      node_results: {
        node_gen: {
          node_id: "node_gen",
          status: "completed",
          output: { text: "Grounded answer", model: "gemini-3.1-flash-lite" },
          error: null,
          duration_ms: 410,
          provider: "gemini",
          usage: {},
          cost_basis: "metered",
          cost_usd: 0.0009,
        },
      },
    }),
  });
  const derived = deriveExecutionState(run, []);
  const layout = buildExecutionGraphLayout(run, derived);

  const plannerDetails = buildNodeInspection(LIFECYCLE_IDS.planner, run, derived, layout, []);
  assert.equal(plannerDetails?.isSyntheticLifecycle, true);
  assert.equal(plannerDetails?.costUsd, null);
  assert.equal(plannerDetails?.durationMs, null);

  const modelDetails = buildNodeInspection("node_gen", run, derived, layout, []);
  assert.equal(modelDetails?.isSyntheticLifecycle, false);
  assert.equal(modelDetails?.provider, "gemini");
  assert.equal(modelDetails?.model, "gemini-3.1-flash-lite");
  assert.equal(modelDetails?.costUsd, 0.0009);
  assert.equal(modelDetails?.durationMs, 410);
  assert.equal(modelDetails?.verification?.passed, true);
  assert.equal(modelDetails?.dependencies[0]?.id, "node_ret");
  assert.equal(modelDetails?.dependents[0]?.id, LIFECYCLE_IDS.gate);
});

test("ReceiptCard renders focused budget guardrails & rubric without duplicating answer/verification tables", () => {
  const receipt = makeSampleReceipt({
    budget_consumption: {
      cost_used_usd: 0.0021,
      max_cost_usd: 0.5,
      model_calls_used: 1,
      max_model_calls: 5,
      elapsed_ms: 412,
      timeout_ms: 20000,
    },
  });
  const html = renderToStaticMarkup(
    React.createElement(ReceiptCard, { receipt })
  );
  assert.match(html, /Guardrails/);
  assert.match(html, /External Budget Caps/);
  assert.match(html, /Evidence Rubric/);
  assert.doesNotMatch(html, /1\. Answer/);
});

test("Phase C graph layout marks lifecycle transitions, roles, planned-only nodes, recovery feedback, and unavailable costs", () => {
  const run = makeSampleRun({
    status: "completed",
    plan: {
      plan_id: "plan-phasec",
      run_id: "run-phasec",
      nodes: [
        {
          node_id: "ret_1",
          component_type: "retrieval",
          component: "mock-retrieval",
          agent_role: "research",
          input: { query: "Inspect timeout error logs" },
          depends_on: [],
          timeout_ms: 8000,
          max_retries: 1,
          validators: [],
        },
        {
          node_id: "sol_1",
          component_type: "model",
          component: "gemini-model-light",
          agent_role: "solver",
          input: { prompt: "Initial diagnosis draft" },
          depends_on: ["ret_1"],
          timeout_ms: 10000,
          max_retries: 1,
          validators: [],
        },
        {
          node_id: "sol_rec_1",
          component_type: "model",
          component: "gemini-model",
          agent_role: "solver",
          input: {
            prompt: "Recovered grounded diagnosis",
            recovery_feedback: {
              round: 1,
              trigger: "verification_failed",
              failed_checks: ["source_grounding: missing citation"],
              unresolved_uncertainty: [],
              prior_node_ids: ["sol_1"],
            },
          },
          depends_on: ["ret_1"],
          timeout_ms: 10000,
          max_retries: 1,
          validators: [],
        },
        {
          node_id: "ver_unrun",
          component_type: "verifier",
          component: "verifier",
          agent_role: "verifier",
          input: { query: "Pending verification step" },
          depends_on: ["sol_rec_1"],
          timeout_ms: 6000,
          max_retries: 1,
          validators: [],
        },
      ],
      dependencies: {
        query: "Inspect timeout error logs",
        escalation_decision: {
          superseded_node_ids: ["sol_1"],
        },
      },
      max_depth: 5,
      max_nodes: 10,
      timeout_ms: 20000,
      max_retries: 2,
      route: ["mock-retrieval", "gemini-model-light", "gemini-model", "verifier"],
    },
    results: {
      ret_1: {
        node_id: "ret_1",
        status: "completed",
        output: { passages_retrieved: 2, research_coverage: "partial" },
        error: null,
        duration_ms: 8,
        provider: "mock",
        usage: {},
        cost_basis: "estimated",
        cost_usd: 0.0015,
      },
      sol_1: {
        node_id: "sol_1",
        status: "completed",
        output: { text: "Draft answer without citation", model: "gemini-3.5-flash-lite" },
        error: null,
        duration_ms: 140,
        provider: "gemini",
        usage: {},
        cost_basis: "unavailable",
        cost_usd: null,
      },
      sol_rec_1: {
        node_id: "sol_rec_1",
        status: "completed",
        output: { text: "Verified timeout root cause", model: "gemini-3.1-flash-lite" },
        error: null,
        duration_ms: 290,
        provider: "gemini",
        usage: {},
        cost_basis: "metered",
        cost_usd: 0.0011,
      },
    },
    receipt: makeSampleReceipt({
      cost_usd: null,
      cost_basis: "unavailable",
      escalation_history: [
        {
          round: 1,
          reason: "Source grounding check failed on draft solver",
          added_components: ["gemini-model"],
          added_nodes: ["sol_rec_1"],
        },
      ],
      budget_consumption: {
        cost_used_usd: 0,
        max_cost_usd: 1.0,
        model_calls_used: 2,
        max_model_calls: 5,
        elapsed_ms: 438,
        timeout_ms: 20000,
      },
    }),
  });

  const derived = deriveExecutionState(run, []);
  const layout = buildExecutionGraphLayout(run, derived);

  const retNode = layout.nodes.find((n) => n.id === "ret_1");
  const solNode = layout.nodes.find((n) => n.id === "sol_1");
  const recNode = layout.nodes.find((n) => n.id === "sol_rec_1");
  const pendingVer = layout.nodes.find((n) => n.id === "ver_unrun");

  assert.equal(retNode?.agentRole, "research");
  assert.equal(solNode?.isSuperseded, true);
  assert.equal(solNode?.costUsd, null);
  assert.equal(recNode?.isEscalated, true);
  assert.equal(pendingVer?.isPlannedOnly, true);

  // Lifecycle edges vs actual DAG dependency edges
  const dagEdge = layout.edges.find((e) => e.source === "ret_1" && e.target === "sol_1");
  const lifecycleEdge = layout.edges.find(
    (e) => e.source === LIFECYCLE_IDS.planner && e.target === "ret_1"
  );
  assert.equal(dagEdge?.isLifecycleTransition, false);
  assert.equal(lifecycleEdge?.isLifecycleTransition, true);

  // Inspector surfaces recovery info and truncated summaries
  const recDetails = buildNodeInspection("sol_rec_1", run, derived, layout, []);
  assert.equal(recDetails?.agentRole, "solver");
  assert.equal(recDetails?.recoveryInfo?.addedInRound, 1);
  assert.ok(
    recDetails?.recoveryInfo?.feedbackItems.some((f) => f.includes("source_grounding"))
  );
  assert.match(recDetails?.inputSummary ?? "", /Recovered grounded diagnosis/);
  assert.match(recDetails?.outputSummary ?? "", /Verified timeout root cause/);

  const supDetails = buildNodeInspection("sol_1", run, derived, layout, []);
  assert.equal(supDetails?.recoveryInfo?.supersededByRecovery, true);

  // ReceiptCard must never disguise unavailable cost as $0.0000
  const html = renderToStaticMarkup(
    React.createElement(ReceiptCard, { receipt: run.receipt, run })
  );
  assert.match(html, /Unavailable \/ \$1\.00/);
  assert.match(html, /Cost Basis/);
  assert.match(html, /Tool Steps/);
});

test("Phase D buildRouteExplanation & extractDecisionTrail match executed route, recovery, and budget stops", () => {
  const staleCalcPlan = {
    plan_id: "p1",
    run_id: "r1",
    nodes: [],
    dependencies: {
      analysis: {
        task_type: "arithmetic",
        complexity: "low",
        risk: "low",
        rationale: "Exact arithmetic detected; selected deterministic calculator to avoid an LLM call.",
      },
    },
    max_depth: 5,
    max_nodes: 10,
    timeout_ms: 10000,
    max_retries: 2,
    route: ["mock-model"],
  };
  const budgetStopReceipt = makeSampleReceipt({
    route: ["mock-model"],
    executed_components: ["mock-model"],
    verification_outcome: "failed",
    stop_reason: "budget_exhausted",
    escalation_history: [
      {
        round: 1,
        reason: "Verification failed",
        added_components: ["mock-model-stronger"],
        added_nodes: ["esc-1"],
      },
    ],
  });

  const explanation = buildRouteExplanation(staleCalcPlan, budgetStopReceipt, []);
  // Must not repeat contradictory calculator claim when mock-model actually executed
  assert.doesNotMatch(explanation, /selected deterministic calculator/i);
  assert.match(explanation, /recovery was attempted within the configured budget/i);
  assert.match(explanation, /remaining budget was insufficient/i);

  const trail = extractDecisionTrail(staleCalcPlan, budgetStopReceipt, []);
  assert.ok(trail.some((item) => item.label === "Observable actions"));
  assert.ok(trail.some((item) => item.label === "Verification" && item.detail.includes("budget_exhausted")));
});

test("Phase E benchmark summary preserves missing metrics as N/A, distinguishes det/mock/live, and warns on n<10", () => {
  const missingReport = {
    report_id: "eval_missing",
    dataset_version: "mini-1.0",
    policy_version: "v1_incumbent",
    total_cases: 3,
    execution_mode_summary: {
      live_cases: 0,
      mock_cases: 2,
      deterministic_cases: 1,
      small_sample: true,
      sample_size_warning: "Small sample size (n=3): insufficient for strong statistical conclusions.",
      limitation_note: "Mock/local evaluation only: estimated mock costs do not represent actual provider billing.",
    },
    baseline_summary: {
      total_cases: 3,
      accuracy: null,
      p50_latency_ms: null,
      mean_cost_usd: null,
      failure_rate: 0.333,
      live_case_count: 0,
      mock_case_count: 3,
    },
    adaptive_summary: {
      total_cases: 3,
      accuracy: 1.0,
      p50_latency_ms: 8.5,
      mean_cost_usd: 0.001,
      failure_rate: 0.0,
      live_case_count: 0,
      deterministic_case_count: 1,
      mock_case_count: 2,
    },
    comparison: {
      sample_size: 3,
      evaluated_pairs: 2,
      missing_or_failed_pairs: 1,
      adaptive_wins: 2,
      ties: 0,
      losses: 0,
      small_sample: true,
      statistically_significant: false,
      accuracy_delta_ci95: null,
    },
  };

  const summary = buildBenchmarkComparisonSummary(missingReport);
  assert.equal(summary.baselineAccuracyPct, "N/A");
  assert.equal(summary.baselineLatencyDisplay, "N/A");
  assert.equal(summary.baselineCostDisplay, "N/A");
  assert.equal(summary.adaptiveAccuracyPct, "100.0%");
  assert.equal(summary.deterministicCases, 1);
  assert.equal(summary.mockCases, 2);
  assert.equal(summary.missingOrFailedPairs, 1);
  assert.equal(summary.smallSample, true);
  assert.equal(summary.statisticallySignificant, false);
  assert.match(summary.sampleSizeWarning ?? "", /Small sample size/i);
  assert.match(summary.provenanceLimitationNote, /not represent actual provider billing/i);
});

test("Test O: UI presentation strictly mirrors backend failed/partial outcomes, recovery rounds, and stop reasons", () => {
  const failedRun = {
    run_id: "r_ui_fail",
    status: "abstained",
    mode: "high_assurance",
    created_at: "2026-12-03T10:00:00Z",
    updated_at: "2026-12-03T10:00:02Z",
    plan: {
      plan_id: "p_ui",
      run_id: "r_ui_fail",
      nodes: [
        {
          node_id: "ret_1",
          component_type: "retrieval",
          component: "mock-retrieval",
          input: {},
          depends_on: [],
          timeout_ms: 8000,
          max_retries: 1,
          validators: [],
        },
        {
          node_id: "ver_1",
          component_type: "verifier",
          component: "verifier",
          input: {},
          depends_on: ["ret_1"],
          timeout_ms: 6000,
          max_retries: 1,
          validators: [],
        },
      ],
      dependencies: {
        task_type: "general",
        planned_route: ["mock-retrieval", "verifier"],
        analysis: { task_type: "general", complexity: "moderate", risk: "low", evidence_required: "moderate" },
      },
      max_depth: 5,
      max_nodes: 10,
      timeout_ms: 20000,
      max_retries: 2,
      route: ["mock-retrieval", "verifier"],
    },
    results: {
      ret_1: { node_id: "ret_1", status: "completed", output: { passages: [] }, error: null, duration_ms: 10, provider: "mock", usage: null, cost_basis: "estimated", cost_usd: 0.0015 },
      ver_1: { node_id: "ver_1", status: "completed", output: { verified: false }, error: null, duration_ms: 5, provider: "verifier", usage: null, cost_basis: "estimated", cost_usd: 0.002 },
    },
    receipt: {
      run_id: "r_ui_fail",
      route: ["mock-retrieval", "verifier"],
      executed_components: ["mock-retrieval", "verifier"],
      execution_mode: "demo_mock",
      elapsed_ms: 42,
      cost_usd: 0.0035,
      cost_basis: "estimated",
      validation_status: "abstained",
      verification_outcome: "failed",
      stop_reason: "escalation_incomplete",
      answer: null,
      citations: [],
      escalation_history: [
        {
          round: 1,
          trigger: "verification_failed",
          triggering_failure: "retrieval_irrelevant",
          selected_action: "targeted_retrieval_recovery",
          reason: "irrelevant sources rejected",
          observed_result: "unresolved (evidence_relevance)",
          resolved: false,
          added_components: ["mock-retrieval", "verifier"],
          added_nodes: ["retrieval-rewrite-esc-1", "verifier-esc-1"],
        },
      ],
      evidence: [
        {
          confidence_level: "low",
          confidence_score: 0.3,
          confidence_evidence: ["evidence_relevance failed"],
          escalation_action: "abstain",
          escalation_reason: "no relevant evidence",
          escalation_rounds: 1,
          task_outcome: "verification_failed",
          verification: [
            { node_id: "ver_1", task_type: "general", passed: false, checks: ["evidence_relevance"], evidence: [{ check: "evidence_relevance", status: "failed", passed: false }] },
          ],
        },
      ],
      node_results: {},
    },
    error: null,
  };

  const ver = formatVerificationSummary(failedRun.receipt, failedRun.status);
  assert.equal(ver.label, "Failed");
  assert.equal(ver.tone, "failed");
  assert.match(ver.explanation, /evidence_relevance/);

  const explanation = presentation.buildRouteExplanation(failedRun.plan, failedRun.receipt, []);
  assert.match(explanation, /1 recovery round|abstained|escalation_incomplete/i);
});

test("Test P: UI presentation never reports Verified for partial_success demo or live partial runs", () => {
  const partialDemoReceipt = {
    run_id: "r_partial_demo",
    route: ["mock-retrieval", "mock-model", "verifier"],
    executed_components: ["mock-retrieval", "mock-model", "verifier"],
    execution_mode: "demo_mock",
    elapsed_ms: 45,
    cost_usd: 0.0143,
    cost_basis: "estimated",
    simulated_model_calls: 1,
    validation_status: "passed",
    verification_outcome: "demo",
    stop_reason: "completed",
    answer: "According to [aws_partial.txt]: AWS Lambda bills per millisecond.",
    citations: [{ source_id: "upload_0", title: "aws_partial.txt" }],
    evidence: [
      {
        confidence_level: "medium",
        confidence_score: 0.78,
        task_outcome: "partial_success",
        verification: [
          {
            node_id: "m1",
            task_type: "document_qa",
            passed: true,
            checks: ["document_grounding", "factual_support"],
            evidence: [
              { check: "document_grounding", status: "passed", passed: true },
              { check: "factual_support", status: "passed", passed: true },
            ],
          },
        ],
      },
    ],
    node_results: {},
  };

  const demoVerif = formatVerificationSummary(partialDemoReceipt, "completed");
  assert.notEqual(demoVerif.label, "Verified");
  assert.match(demoVerif.explanation, /partial evidence/i);

  const partialLiveReceipt = {
    ...partialDemoReceipt,
    execution_mode: "live_gemini",
    simulated_model_calls: 0,
    live_model_calls: 1,
    verification_outcome: "partially_verified",
  };
  const liveVerif = formatVerificationSummary(partialLiveReceipt, "completed");
  assert.equal(liveVerif.label, "Partially verified");
  assert.equal(liveVerif.tone, "partial");
  assert.match(liveVerif.explanation, /partially supported/i);
});

test("Test Q: UI presentation surfaces vector-retrieval page numbers, chunk IDs, and cosine similarity", () => {
  const vectorRun = {
    run_id: "r_vec_q",
    status: "completed",
    mode: "balanced",
    created_at: "2026-12-04T00:00:00Z",
    updated_at: "2026-12-04T00:00:01Z",
    plan: {
      plan_id: "p_vec",
      run_id: "r_vec_q",
      nodes: [
        {
          node_id: "vr1",
          component_type: "retrieval",
          component: "vector-retrieval",
          input: { query: "serverless idle fees" },
          depends_on: [],
          timeout_ms: 8000,
          max_retries: 1,
          validators: ["source_provenance"],
        },
        {
          node_id: "m1",
          component_type: "model",
          component: "gemini-model-light",
          input: {},
          depends_on: ["vr1"],
          timeout_ms: 10000,
          max_retries: 1,
          validators: ["schema_check"],
        },
      ],
      dependencies: {},
      max_depth: 5,
      max_nodes: 10,
      timeout_ms: 30000,
      max_retries: 2,
      route: ["vector-retrieval", "gemini-model-light"],
    },
    results: {
      vr1: {
        node_id: "vr1",
        status: "completed",
        provider: "chromadb",
        output: {
          passages_retrieved: 1,
          passages: [
            {
              chunk_id: "doc_serverless-chunk-1",
              source_id: "doc_serverless",
              source_title: "Serverless Guide",
              filename: "serverless.pdf",
              page_number: 2,
              snippet: "Functions incur zero idle billing when inactive.",
              similarity_score: 0.812,
              similarity_metric: "cosine_similarity",
              score_is_calibrated_probability: false,
            },
          ],
        },
        error: null,
        duration_ms: 42,
        usage: { passages_retrieved: 1 },
        cost_basis: "estimated",
        cost_usd: 0.0005,
      },
    },
    receipt: {
      run_id: "r_vec_q",
      route: ["vector-retrieval", "gemini-model-light"],
      executed_components: ["vector-retrieval", "gemini-model-light"],
      elapsed_ms: 120,
      cost_usd: 0.0015,
      cost_basis: "estimated",
      validation_status: "passed",
      verification_outcome: "verified",
      stop_reason: "completed",
      answer: "Functions incur zero idle billing.",
      citations: [
        {
          source_id: "doc_serverless",
          title: "Serverless Guide",
          filename: "serverless.pdf",
          page_numbers: [2],
          chunk_ids: ["doc_serverless-chunk-1"],
        },
      ],
      evidence: [
        {
          confidence_level: "high",
          confidence_score: 0.9,
          confidence_evidence: [],
          escalation_action: "terminate",
          escalation_reason: "verified",
          escalation_rounds: 0,
          verification: [],
        },
      ],
      node_results: {},
    },
    error: null,
  };

  const ev = extractEvidenceSummary(vectorRun, vectorRun.receipt);
  assert.equal(ev.retrievalExecuted, true);
  assert.equal(ev.sources.length, 1);
  assert.deepEqual(ev.sources[0].pageNumbers, [2]);
  assert.deepEqual(ev.sources[0].chunkIds, ["doc_serverless-chunk-1"]);
  assert.equal(ev.sources[0].similarityScore, 0.812);
});

test("Test R: formatPerformanceSummary distinguishes simulated vs provider-reported token and latency bases", () => {
  const simPerf = formatPerformanceSummary({
    run_id: "r-sim",
    route: ["mock-model"],
    elapsed_ms: 14,
    cost_usd: 0.0,
    cost_basis: "estimated",
    execution_mode: "mock_fallback",
    model_calls: 1,
    live_model_calls: 0,
    simulated_model_calls: 1,
    tool_executions: 0,
    retry_count: 0,
    usage_summary: {
      prompt_tokens: 40,
      completion_tokens: 20,
      total_tokens: 60,
      token_usage_basis: "simulated",
      latency_basis: "simulated_mock",
      retrieval_queries: 0,
      retrieved_source_ids: [],
    },
    validation_status: "passed",
    verification_outcome: "unverified",
    stop_reason: "completed",
    answer: "Mock output.",
    evidence: [],
    node_results: {},
  });

  assert.equal(simPerf.tokenUsageBasisLabel, "Simulated");
  assert.equal(simPerf.latencyBasisLabel, "Simulated local execution");
  assert.equal(simPerf.retrievalQueries, 0);
  assert.equal(simPerf.retrievedSourcesCount, 0);

  const livePerf = formatPerformanceSummary({
    run_id: "r-live",
    route: ["vector-retrieval", "gemini-model-light"],
    elapsed_ms: 612,
    cost_usd: 0.0004,
    cost_basis: "metered",
    execution_mode: "live_gemini",
    model_calls: 1,
    live_model_calls: 1,
    simulated_model_calls: 0,
    tool_executions: 1,
    retry_count: 0,
    usage_summary: {
      prompt_tokens: 180,
      completion_tokens: 95,
      total_tokens: 275,
      provider_reported_tokens: 275,
      token_usage_basis: "provider_reported",
      latency_basis: "measured_live_provider",
      retrieval_queries: 2,
      retrieved_source_ids: ["doc_aws_lambda", "doc_ec2"],
    },
    validation_status: "passed",
    verification_outcome: "verified",
    stop_reason: "completed",
    answer: "Live output.",
    evidence: [],
    node_results: {},
  });

  assert.equal(livePerf.costBasisLabel, "Actual (provider metered)");
  assert.equal(livePerf.tokenUsageBasisLabel, "Provider-reported");
  assert.equal(livePerf.latencyBasisLabel, "Live provider timing");
  assert.equal(livePerf.retrievalQueries, 2);
  assert.equal(livePerf.retrievedSourcesCount, 2);
});

test("Test S: extractEvidenceSummary and ResultPanel distinguish supported passages, unsupported questions, and vector DB failures", () => {
  const groundedRun = {
    run_id: "r-doc-ok",
    status: "completed",
    mode: "balanced",
    created_at: "2026-12-04T09:00:00Z",
    updated_at: "2026-12-04T09:00:01Z",
    plan: {
      run_id: "r-doc-ok",
      route: ["vector-retrieval", "gemini-model-light"],
      nodes: [
        {
          node_id: "ret_1",
          component_type: "retrieval",
          component: "vector-retrieval",
          input: {},
          depends_on: [],
          timeout_ms: 5000,
          max_retries: 0,
          validators: [],
        },
      ],
    },
    results: {
      ret_1: {
        node_id: "ret_1",
        status: "completed",
        output: {
          passages: [
            {
              source_id: "doc_sla",
              chunk_id: "doc_sla-c1",
              filename: "sla.txt",
              source_title: "SLA Guide",
              page_number: 1,
              similarity_score: 0.89,
              snippet: "Production latency target is 400ms p95.",
            },
          ],
        },
        error: null,
        duration_ms: 25,
        provider: "chromadb",
        usage: null,
        cost_basis: "estimated",
        cost_usd: 0,
      },
    },
    receipt: {
      run_id: "r-doc-ok",
      route: ["vector-retrieval", "gemini-model-light"],
      executed_components: ["vector-retrieval", "gemini-model-light"],
      elapsed_ms: 220,
      cost_usd: 0.0005,
      cost_basis: "estimated",
      validation_status: "passed",
      verification_outcome: "verified",
      stop_reason: "completed",
      answer: "The latency target in the SLA guide is 400ms p95.",
      citations: [{ source_id: "doc_sla", title: "SLA Guide", filename: "sla.txt", page_numbers: [1], chunk_ids: ["doc_sla-c1"] }],
      evidence: [
        {
          confidence_level: "high",
          confidence_score: 0.92,
          confidence_evidence: [],
          escalation_action: "terminate",
          escalation_reason: "verified",
          escalation_rounds: 0,
          verification: [
            {
              node_id: "ver_1",
              task_type: "document_qa",
              checks: ["document_grounding"],
              passed: true,
              supported_claims: ["latency target is 400ms p95"],
            },
          ],
        },
      ],
      node_results: {},
    },
    error: null,
  };

  const evOk = extractEvidenceSummary(groundedRun, groundedRun.receipt);
  assert.equal(evOk.groundedByVerification, true);
  assert.equal(evOk.retrievalError, null);
  assert.equal(evOk.unsupportedByDocuments, false);
  assert.equal(evOk.sources[0].supportsAnswer, "supported");
  const okHtml = renderToStaticMarkup(
    React.createElement(ResultPanel, { run: groundedRun, receipt: groundedRun.receipt, events: [] })
  );
  assert.match(okHtml, /Supports Answer/);

  const vecFailRun = {
    ...groundedRun,
    run_id: "r-doc-vfail",
    status: "failed",
    results: {
      ret_1: {
        node_id: "ret_1",
        status: "failed",
        output: null,
        error: "chromadb persistent index unavailable",
        duration_ms: 10,
        provider: "chromadb",
        usage: null,
        cost_basis: "unavailable",
        cost_usd: null,
      },
    },
    receipt: {
      ...groundedRun.receipt,
      run_id: "r-doc-vfail",
      validation_status: "failed",
      verification_outcome: "failed",
      stop_reason: "node_failure",
      citations: [],
    },
  };
  const evFail = extractEvidenceSummary(vecFailRun, vecFailRun.receipt);
  assert.equal(evFail.retrievalError, "chromadb persistent index unavailable");
  assert.equal(evFail.groundedByVerification, false);
  const failHtml = renderToStaticMarkup(
    React.createElement(ResultPanel, { run: vecFailRun, receipt: vecFailRun.receipt, events: [] })
  );
  assert.match(failHtml, /Vector Retrieval Error/);
  assert.match(failHtml, /chromadb persistent index unavailable/);

  const unsupportedRun = {
    ...groundedRun,
    run_id: "r-doc-unsup",
    status: "abstained",
    receipt: {
      ...groundedRun.receipt,
      run_id: "r-doc-unsup",
      validation_status: "abstained",
      verification_outcome: "abstained",
      stop_reason: "abstained_insufficient_evidence",
      answer: "Insufficient document evidence.",
      evidence: [
        {
          confidence_level: "insufficient",
          confidence_score: 0.2,
          confidence_evidence: [],
          escalation_action: "abstain",
          escalation_reason: "unsupported",
          escalation_rounds: 1,
          verification: [
            {
              node_id: "ver_1",
              task_type: "document_qa",
              checks: ["document_grounding"],
              passed: false,
              evidence: [{ check: "document_grounding", status: "unsupported", passed: false }],
            },
          ],
        },
      ],
    },
  };
  const evUnsup = extractEvidenceSummary(unsupportedRun, unsupportedRun.receipt);
  assert.equal(evUnsup.unsupportedByDocuments, true);
  assert.equal(evUnsup.sources[0].supportsAnswer, "unsupported");
  const unsupHtml = renderToStaticMarkup(
    React.createElement(ResultPanel, { run: unsupportedRun, receipt: unsupportedRun.receipt, events: [] })
  );
  assert.match(unsupHtml, /Unsupported by Documents/);
});
