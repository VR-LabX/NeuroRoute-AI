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
| `calculator` | Deterministic tool | AST-whitelisted arithmetic evaluation (`0` LLM calls) | Estimated (`$0.0000`) |
| `mock-retrieval` | Retrieval | Chunked TF-IDF retrieval over knowledge base + uploaded docs | Estimated (`$0.0015`) |
| `multimodal-processor` | Multimodal | Vision/audio attachment & modality pre-processing | Estimated (`$0.0010`) |
| `mock-model` | Lightweight LLM | Fast reasoning & passage-grounded synthesis | Estimated (`$0.0008`) |
| `mock-model-stronger` | Stronger LLM | High-risk, complex, and escalated synthesis | Estimated (`$0.0100`) |
| `verifier` | Independent Verifier | Grounding, safety policy, and consistency gate | Estimated (`$0.0020`) |
| `hf-model` | Optional HF Provider | Swappable Hugging Face Inference adapter (`HF_TOKEN` backend-only) | Unavailable until metered |
