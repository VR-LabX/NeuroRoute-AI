# NeuroRoute-AI Architecture

## Overview

NeuroRoute is a self-optimizing AI inference engine that replaces fixed single-model pipelines (`Input → Model → Output`) with a **bounded, task-specific computational graph** built dynamically for every request.

```
Input + Optional Files + Mode/Budgets
  │
  ▼
1. Input Gateway (api/app/gateway.py)
  │  Validates file count/size/MIME types & extracts safe text
  ▼
2. Request Analyzer & Constrained Optimizer (api/app/analyzer.py, router_enhanced.py)
  │  Classifies task type, complexity vs. risk (independent), modalities, freshness
  │  Selects minimum sufficient components subject to max_cost_usd, latency_target_ms, allowed_tools
  ▼
3. Graph Planner & Pre-Execution Validator (api/app/planner.py, validator.py)
  │  Builds bounded DAG (max depth, max nodes, timeouts, retries)
  │  Validates allowlist, permissions, acyclic DAG, and hard caps outside the LLM
  ▼
4. Bounded DAG Executor + SSE Stream (api/app/executor.py, events.py, db.py)
  │  Runs independent heads concurrently; propagates upstream passages/context
  │  Emits real-time SSE events and persists sanitized node telemetry to SQLite
  ▼
5. Task-Specific Verification & Evidence Confidence (api/app/verification.py, confidence.py)
  │  Re-computes math deterministically, checks schema/source support/grounding/consistency
  ▼
6. Recovery / Escalation Controller & Receipt (api/app/escalation.py)
     Triggers bounded repair (stronger tier + verifier) if budget remains, or abstains transparently
```

## Registered Components (`api/app/adapters/` & `api/app/tools/`)

| Component | Type | Purpose | Cost Basis |
|---|---|---|---|
| `calculator` | Deterministic tool | Restricted AST arithmetic evaluation (`0` LLM calls; rejects booleans, builtins, and unsafe exponents) | Estimated (`$0.0000`) |
| `vector-retrieval` | Retrieval | Persistent ChromaDB + `all-MiniLM-L6-v2` (384-d cosine) semantic retrieval over SQLite-tracked corpus & uploaded PDF/text chunks | Estimated (`$0.0005`) |
| `multimodal-processor` | Multimodal | Structural image/audio inspection + live multimodal attachment preparation (`inlineData`); marks semantic vision/audio unsupported when no vision LLM is active | Estimated (`$0.0010`) |
| `mock-model` | Lightweight LLM (dev/test mock) | Simulated lightweight reasoning & passage-grounded synthesis | Estimated (`$0.0008`) |
| `mock-model-stronger` | Stronger LLM (dev/test mock) | Simulated stronger reasoning, high-risk, and escalated synthesis | Estimated (`$0.0100`) |
| `verifier` | Independent Verifier | Deterministic schema, citation/grounding, negation, arithmetic re-computation, and consistency checks | Estimated (`$0.0020`) |
| `hf-model` / `hf-model-light` | Optional HF Provider | Swappable Hugging Face Inference Providers (`HF_TOKEN` backend-only) | Provider-metered tokens when reported; cost requires configured pricing |
| `gemini-model` / `gemini-model-light` | Optional Gemini Provider | Swappable Google Gemini REST API adapters with `inlineData` multimodal support (`GEMINI_API_KEY` backend-only) | Provider-metered tokens when reported; cost requires configured pricing |

## Component Registry & Self-Optimization Workflow

- **Typed Component Introspection (`GET /api/components`)**: Exposes every registered tool, retrieval engine, multimodal processor, verifier, and LLM adapter via `ComponentSpec` (capabilities, schemas, timeout, retry budget, and cost/latency estimates).
- **Offline Policy Optimization (`POST /api/optimizer/evaluate`)**: `api/app/optimizer.py` (`PolicyOptimizer`) aggregates historical execution telemetry by `(task_type, route)`, scores versioned candidate policies (`v1_incumbent`, `v2_cost_quality_balanced`) on the stratified held-out dataset (`evals/datasets/heldout_v1.jsonl`), checks deterministic promotion gates (`no_accuracy_regression`, `no_failure_regression`, `improved_cost_or_p95_latency`, `utility_non_regression`), and persists reports under `evals/policies/policy_eval_<timestamp>.json`. Live routing is not mutated unless promotion gates pass and `promote=true` is explicitly requested.
