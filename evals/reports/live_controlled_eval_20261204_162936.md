# NeuroRoute Benchmark Report

**Generated:** 2026-12-04T16:29:36.786012Z
**Benchmark Mode:** live
**Comparison Type:** Controlled Routing Comparison (Fixed Stronger Model + Shared Vector Retrieval vs. Adaptive Routing)
**Isolated Routing Measurement:** True
**Model IDs:** baseline=`['gemini-3.1-flash-lite']`, adaptive=`['gemini-3.1-flash-lite', 'gemini-3.5-flash-lite']`
**Dataset:** 1.0.0 (selected=104, attempted=104, adaptive_completed=73, skipped=0, seed=42)
**Report ID:** live_controlled_eval_20261204_162936
**Stopped Reason:** completed
**Live Comparison Status:** executed
**Status Reconciliation (Adaptive n=104):** completed=73, timed_out=18, failed=0, abstained=5, skipped=0 (reconciles=True)
**Status Reconciliation (Controlled Baseline n=104):** completed=58, timed_out=34, failed=0, abstained=0, skipped=0 (reconciles=True)
**Execution Provenance (Adaptive sum=104/104):** live=53, deterministic=25, mock=0, timed_out=18, failed=8, skipped=0
**Component Executions vs. Cases:** Controlled Baseline=226 component executions (58 completed model calls / 112 attempts), Adaptive=219 component executions (66 completed model calls / 97 attempts, 116 tools)
**Cost Calculation Method:** Calculated USD estimates = provider-reported tokens (input, cached input, output + reasoning) multiplied by documented model catalog rates (ai.google.dev) or explicit env overrides (cost_basis='estimated', actual_billing_verified=False; missing usage or uncataloged models retain cost_usd=None / unavailable). Mock steps use local tier-rate estimates ($0.0000-$0.0020/call); 0-LLM deterministic calculator steps are $0.0000.

## Summary — Controlled Routing Comparison

| Metric | Controlled Baseline | Adaptive | Delta |
|--------|----------|----------|-------|
| Attempted / Completed / Skipped Cases | 104 / 58 / 0 | 104 / 73 / 0 | — |
| Accuracy | 38.5% (40/104) | 61.5% (64/104) | +23.1% |
| Non-Simulated Accuracy | 38.5% | 61.5% | — |
| Arithmetic Strict / Prose Equiv | 0.0% / 40.0% | 100.0% / 100.0% | — |
| Simulated Plumbing Cases | 0 | 0 | — |
| Evidence Support Rate | 68.9% (31/45) | 55.6% (25/45) | — |
| Relevant Source Hit Rate | 55.6% (10/18) | 66.7% (12/18) | — |
| Mean Latency (ms) | 9801.5 | 7657.2 | -2144.3 |
| p50 Latency (ms) | 8467.0 | 5404.5 | -3062.5 |
| p95 Latency (ms) | 20006.9 | 20011.4 | +4.5 |
| Mean Cost (USD) | $0.0007 | N/A (100/104 priced: $0.0012) | — |
| Total Cost (USD) | $0.0676 | N/A (100/104 priced: $0.1154) | — |
| Cost Provenance / Actual Billing Verified | {'estimated': 104} (billed=False) | {'estimated': 100, 'unavailable': 4} (billed=False) | — |
| Tokens (Total / Reported / Cached / Reasoning) | 18292 / 18292 / 0 / 0 | 24326 / 24326 / 0 / 0 | — |
| Token Usage Provenance | {'provider_reported': 58, 'unavailable': 46} | {'unavailable': 43, 'provider_reported': 61} | — |
| Model Calls (Mean / Completed / Attempts) | 0.56 (58/112) | 0.63 (66/97) | +0.08 |
| Component Executions / Tools / Retries | 226 / 104 / 52 | 219 / 116 / 37 | — |
| Escalation Rate | 0.0% | 16.3% | +16.3% |
| Abstention Rate | 0.0% | 4.8% | +4.8% |
| Timeout / Failure Counts | 34 (32.7%) / 12 (11.5%) | 18 (17.3%) / 8 (7.7%) | — |
| Budget Violations | 0 | 3 | — |

### Paired Outcomes & Statistical Significance

- **Evaluated Pairs / Missing or Unpaired:** 104 / 0
- **Wins / Losses / Ties (Disagreements):** wins=41, losses=17, ties=46 (disagreements=58, both_correct=23, both_incorrect=23)
- **Paired Accuracy Bootstrap 95% CI:** [+9.6%, +36.5%] (`paired_bootstrap_percentile_95`, resamples=2000)
- **Paired Student-t 95% CI:** [+9.2%, +36.9%] (`paired_student_t_95`)
- **McNemar Exact Two-Sided p-value:** 0.002233
- **Statistically Significant (n>=10, McNemar p<0.05, Bootstrap CI excludes 0):** True
- **Note:** Evaluated on n=104 paired cases (95% bootstrap CI=[0.096154, 0.365385], McNemar exact p=0.002233).

## Category Breakdown

| Category | n | Controlled Baseline Acc | Adaptive Acc | Controlled Baseline Mean Cost | Adaptive Mean Cost |
|----------|---|--------------|--------------|--------------------|--------------------|
| arithmetic | 25 | 0.0% | 100.0% | $0.0005 | $0.0000 |
| current_facts | 12 | 83.3% | 50.0% | $0.0007 | $0.0011 |
| document_qa | 18 | 61.1% | 72.2% | $0.0006 | $0.0010 |
| general | 34 | 26.5% | 38.2% | $0.0007 | N/A |
| technical_diagnosis | 15 | 66.7% | 46.7% | $0.0008 | $0.0026 |

## Cases Where Adaptive Was Worse

| Case ID | Category | Reason | Baseline | Adaptive |
|---------|----------|--------|----------|----------|
| diag_001 | technical_diagnosis | adaptive_incorrect_where_baseline_correct | correct (2129.0ms) | incorrect (19392.0ms) |
| diag_002 | technical_diagnosis | adaptive_incorrect_where_baseline_correct | correct (11981.0ms) | incorrect (20007.0ms) |
| diag_005 | technical_diagnosis | adaptive_incorrect_where_baseline_correct | correct (2987.0ms) | incorrect (20005.0ms) |
| diag_008 | technical_diagnosis | adaptive_incorrect_where_baseline_correct | correct (1636.0ms) | incorrect (20008.0ms) |
| diag_012 | technical_diagnosis | adaptive_incorrect_where_baseline_correct | correct (7394.0ms) | incorrect (20012.0ms) |
| doc_009 | document_qa | adaptive_incorrect_where_baseline_correct | correct (3264.0ms) | incorrect (10008.0ms) |
| doc_013 | document_qa | adaptive_incorrect_where_baseline_correct | correct (4979.0ms) | incorrect (10007.0ms) |
| doc_014 | document_qa | adaptive_incorrect_where_baseline_correct | correct (10908.0ms) | incorrect (4515.0ms) |
| doc_003 | document_qa | adaptive_incorrect_where_baseline_correct | correct (1362.0ms) | incorrect (20006.0ms) |
| facts_001 | current_facts | adaptive_incorrect_where_baseline_correct | correct (2515.0ms) | incorrect (11638.0ms) |
| facts_002 | current_facts | adaptive_incorrect_where_baseline_correct | correct (15575.0ms) | incorrect (20008.0ms) |
| facts_004 | current_facts | adaptive_incorrect_where_baseline_correct | correct (6858.0ms) | incorrect (20006.0ms) |
| facts_009 | current_facts | adaptive_incorrect_where_baseline_correct | correct (9054.0ms) | incorrect (20007.0ms) |
| facts_011 | current_facts | adaptive_incorrect_where_baseline_correct | correct (3844.0ms) | incorrect (10005.0ms) |
| general_002 | general | adaptive_incorrect_where_baseline_correct | correct (8313.0ms) | incorrect (1454.0ms) |
| general_003 | general | adaptive_incorrect_where_baseline_correct | correct (6656.0ms) | incorrect (20005.0ms) |
| general_009 | general | adaptive_incorrect_where_baseline_correct | correct (5754.0ms) | incorrect (20006.0ms) |
| diag_006 | technical_diagnosis | higher_cost | correct (11669.0ms) | correct (9112.0ms) |
| diag_007 | technical_diagnosis | higher_cost | correct (6391.0ms) | correct (3463.0ms) |
| diag_009 | technical_diagnosis | higher_cost+higher_latency | correct (16867.0ms) | correct (24119.0ms) |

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
- Automated correctness uses exact numeric checks for arithmetic and heuristic normalized-substring / token-overlap checks with negation guards for text; see `correctness_method` per case for limitations.
- Estimated mock costs never represent actual provider billing; unavailable values are shown as N/A
