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
  } catch (err) {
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
const resultPanelMod = await import(path.join(OUT_DIR, "src/components/ResultPanel.js"));
const ResultPanel = resultPanelMod.default?.default ?? resultPanelMod.default;

const {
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
