# NeuroRoute Benchmark Report

**Generated:** 2026-12-05T11:34:55.542521Z
**Benchmark Mode:** live
**Comparison Type:** Controlled Routing Comparison (Fixed Stronger Model + Shared Vector Retrieval vs. Adaptive Routing)
**Isolated Routing Measurement:** True
**Model IDs:** baseline=`['gemini-3.1-flash-lite']`, adaptive=`['gemini-3.5-flash-lite', 'gemini-3.1-flash-lite']`
**Dataset:** 2.0.0 (selected=93, attempted=93, adaptive_completed=86, skipped=0, seed=42)
**Report ID:** live_controlled_eval_20261205_113455
**Evaluator Version:** eval-metrics-v4
**Budget Policy (Benchmark vs. Per-Run):** benchmark_max_cost_usd=2.0, per_run_default_max_cost_usd=1.0, per_run_default_max_model_calls=5, per_case_timeout_s=45.0
**Latency Population:** all_attempted_with_elapsed_ms (completed + abstained + failed + timed_out) (adaptive completed-only p50=3755.5ms over n=86)
**Stopped Reason:** completed
**Live Comparison Status:** executed
**Status Reconciliation (Adaptive n=93):** completed=86, timed_out=0, failed=3, abstained=4, skipped=0 (reconciles=True)
**Status Reconciliation (Controlled Baseline n=93):** completed=85, timed_out=0, failed=8, abstained=0, skipped=0 (reconciles=True)
**Execution Provenance (Adaptive sum=93/93):** live=65, deterministic=25, mock=0, timed_out=0, failed=3, skipped=0
**Component Executions vs. Cases:** Controlled Baseline=186 component executions (85 completed model calls / 93 attempts), Adaptive=194 component executions (76 completed model calls / 76 attempts, 118 tools)
**Cost Calculation Method:** Calculated USD estimates = provider-reported tokens (input, cached input, output + reasoning) multiplied by documented model catalog rates (ai.google.dev) or explicit env overrides (cost_basis='estimated', actual_billing_verified=False; missing usage or uncataloged models retain cost_usd=None / unavailable). Mock steps use local tier-rate estimates ($0.0000-$0.0020/call); 0-LLM deterministic calculator steps are $0.0000.

## Summary — Controlled Routing Comparison

| Metric | Controlled Baseline | Adaptive | Delta |
|--------|----------|----------|-------|
| Attempted / Completed / Skipped / Ungradable Cases | 93 / 85 / 0 / 0 | 93 / 86 / 0 / 0 | — |
| Accuracy | 68.8% (64/93) | 92.5% (86/93) | +23.7% |
| Non-Simulated Accuracy | 68.8% | 92.5% | — |
| Arithmetic Strict / Prose Equiv | 4.0% / 72.0% | 100.0% / 100.0% | — |
| Simulated Plumbing Cases | 0 | 0 | — |
| Evidence Support Rate | 95.3% (41/43) | 88.4% (38/43) | — |
| Relevant Source Hit Rate | 95.0% (38/40) | 92.5% (37/40) | — |
| Mean Latency (ms) | 2122.1 | 3246.8 | +1124.7 |
| p50 Latency (ms) | 1470.0 | 3742.0 | +2272.0 |
| p95 Latency (ms) | 7339.8 | 6844.0 | -495.8 |
| Mean Cost (USD) | $0.0007 | $0.0014 | $+0.0007 |
| Total Cost (USD) | $0.0670 | $0.1316 | $+0.0646 |
| Cost Provenance / Actual Billing Verified | {'estimated': 93} (billed=False) | {'estimated': 93} (billed=False) | — |
| Tokens (Total / Reported / Cached / Reasoning) | 24708 / 24708 / 0 / 0 | 27289 / 27289 / 0 / 0 | — |
| Token Usage Provenance | {'provider_reported': 85, 'unavailable': 8} | {'unavailable': 25, 'provider_reported': 68} | — |
| Model Calls (Mean / Completed / Attempts) | 0.91 (85/93) | 0.82 (76/76) | -0.10 |
| Component Executions / Tools / Retries | 186 / 93 / 0 | 194 / 118 / 0 | — |
| Escalation Rate | 0.0% | 8.6% | +8.6% |
| Abstention Rate | 0.0% | 4.3% | +4.3% |
| Timeout / Failure Counts | 0 (0.0%) / 8 (8.6%) | 0 (0.0%) / 3 (3.2%) | — |
| Budget Violations | 0 | 0 | — |

### Paired Outcomes & Statistical Significance

- **Evaluated Pairs / Missing or Unpaired:** 93 / 0
- **Wins / Losses / Ties (Disagreements):** wins=28, losses=6, ties=59 (disagreements=34, both_correct=58, both_incorrect=1)
- **Paired Accuracy Bootstrap 95% CI:** [+11.8%, +35.5%] (`paired_bootstrap_percentile_95`, resamples=2000)
- **Paired Student-t 95% CI:** [+12.2%, +35.1%] (`paired_student_t_95`)
- **McNemar Exact Two-Sided p-value:** 0.0001951
- **Statistically Significant (n>=10, McNemar p<0.05, Bootstrap CI excludes 0):** True
- **Note:** Evaluated on n=93 paired cases (95% bootstrap CI=[0.11828, 0.354839], McNemar exact p=0.0001951).

## Category Breakdown

| Category | n | Controlled Baseline Acc | Adaptive Acc | Controlled Baseline Mean Cost | Adaptive Mean Cost |
|----------|---|--------------|--------------|--------------------|--------------------|
| arithmetic | 25 | 4.0% | 100.0% | $0.0006 | $0.0000 |
| current_facts | 3 | 100.0% | 0.0% | $0.0006 | $0.0022 |
| document_qa | 25 | 100.0% | 92.0% | $0.0006 | $0.0012 |
| general | 25 | 84.0% | 92.0% | $0.0009 | $0.0017 |
| technical_diagnosis | 15 | 93.3% | 100.0% | $0.0009 | $0.0035 |

## Cases Where Adaptive Was Worse

| Case ID | Category | Reason | Baseline | Adaptive |
|---------|----------|--------|----------|----------|
| doc_004 | document_qa | adaptive_incorrect_where_baseline_correct | correct (949.0ms) | incorrect (5971.0ms) |
| doc_006 | document_qa | adaptive_incorrect_where_baseline_correct | correct (1790.0ms) | incorrect (1952.0ms) |
| facts_abs_001 | current_facts | adaptive_incorrect_where_baseline_correct | correct (1167.0ms) | incorrect (4928.0ms) |
| facts_abs_004 | current_facts | adaptive_incorrect_where_baseline_correct | correct (1270.0ms) | incorrect (7057.0ms) |
| facts_abs_008 | current_facts | adaptive_incorrect_where_baseline_correct | correct (994.0ms) | incorrect (5029.0ms) |
| general_014 | general | adaptive_incorrect_where_baseline_correct | correct (3307.0ms) | incorrect (5937.0ms) |
| diag_002 | technical_diagnosis | higher_cost+higher_latency | correct (1587.0ms) | correct (5111.0ms) |
| diag_003 | technical_diagnosis | higher_cost | correct (1461.0ms) | correct (1320.0ms) |
| diag_004 | technical_diagnosis | higher_cost+higher_latency | correct (2608.0ms) | correct (7065.0ms) |
| diag_005 | technical_diagnosis | higher_cost+higher_latency | correct (3108.0ms) | correct (5195.0ms) |
| diag_006 | technical_diagnosis | higher_cost+higher_latency | correct (1803.0ms) | correct (2056.0ms) |
| diag_007 | technical_diagnosis | higher_cost+higher_latency | correct (2794.0ms) | correct (5230.0ms) |
| diag_008 | technical_diagnosis | higher_cost+higher_latency | correct (2536.0ms) | correct (5609.0ms) |
| diag_009 | technical_diagnosis | higher_cost | correct (2753.0ms) | correct (2178.0ms) |
| diag_010 | technical_diagnosis | higher_cost+higher_latency | correct (1768.0ms) | correct (5718.0ms) |
| diag_011 | technical_diagnosis | higher_cost+higher_latency | correct (1888.0ms) | correct (6304.0ms) |
| diag_012 | technical_diagnosis | higher_cost | correct (7554.0ms) | correct (5737.0ms) |
| diag_013 | technical_diagnosis | higher_cost | correct (1126.0ms) | correct (1179.0ms) |
| diag_014 | technical_diagnosis | higher_cost+higher_latency | correct (1442.0ms) | correct (5330.0ms) |
| diag_015 | technical_diagnosis | higher_cost+higher_latency | correct (1554.0ms) | correct (4000.0ms) |

## Fairness & Methodology Disclosure

- **Scope:** Controlled routing comparison: fixed stronger model + shared ChromaDB vector retrieval + shared uploaded-doc ingestion + shared BoundedExecutor constraints vs. full adaptive routing (same case IDs & scoring rules).
- **Baseline:** model=`gemini-3.1-flash-lite`, provider=`gemini`, tools=`vector-retrieval (same ChromaDB corpus + uploaded docs; fixed 2-node DAG, NO adaptive planner, NO model switching)`, retrieval=`ChromaDB + all-MiniLM-L6-v2 persistent store (unified query)`, retries=`up to 2 bounded node retries on retryable HTTP/transport errors; adaptive escalation disabled`
- **Adaptive:** policy=`v1_incumbent (routing-policy-v1.2)`, components=`['calculator', 'vector-retrieval', 'multimodal-processor', 'model-tiers', 'verifier']`, retrieval=`ChromaDB + all-MiniLM-L6-v2 persistent store`, retries=`per-node retry backoff + bounded recovery/escalation controller`
- **Unavoidable Differences:**
  - Deterministic AST calculator offloading requires EnhancedAnalyzer/planner; NeuroRoute model adapters do not implement multi-turn LLM function-calling tool loops.
  - Independent verifier node and bounded recovery/escalation controller are part of the adaptive loop and disabled in the fixed controlled arm.
  - Adaptive issues parallel logs+docs ChromaDB queries on technical_diagnosis, whereas the fixed controlled arm runs one unified ChromaDB query per case.
- **Evaluator Audit Note:** Arithmetic strict accuracy enforces single numeric token output (0-LLM calculator matches exact float; live LLM prose math is reported separately under arithmetic_semantic_accuracy). Evidence support credits baseline on user-attached inline files when cited/used, while corpus-only RAG cases remain unsupported on unassisted baseline due to architectural absence of external retrieval.

## Notes

- Fixed seed controls local evaluation ordering/sampling only; external LLM outputs remain non-deterministic.
- Live LLM inference ran for live cases (provider-metered only when usage/pricing is known); mock/estimated costs are simulated estimates, not actual provider billing.
- Baseline = fixed pipeline (stronger model only, no routing/adaptation)
- Adaptive = NeuroRoute dynamic routing with verification and bounded execution
- Automated correctness uses exact numeric/unit checks for quantitative answers and disclosed lexical heuristics (substring/alias/required-element overlap with negation guards) for text — NOT expert/semantic grading; see `correctness_method` per case and do not compare raw accuracy across different dataset versions without consulting the migration manifest.
- Estimated mock costs never represent actual provider billing; unavailable values are shown as N/A
