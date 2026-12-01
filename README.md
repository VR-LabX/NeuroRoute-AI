# NeuroRoute-AI

An Adaptive, Self-Optimizing Agentic AI Inference Engine

## Status

Milestone **M4** complete — schemas, mock + stronger model adapters, retrieval adapter, Hugging Face optional adapter, adapter registry, bounded graph executor, confidence check, verification layer, bounded escalation/abstention, SSE event stream, SQLite persistence, and FastAPI API. Runs with **zero API keys**.

## Repository layout

```
api/                # FastAPI backend
  app/
    main.py         # FastAPI app + /health (with adapter status)
    routers/runs.py # POST /api/runs, GET /api/runs/{id}, SSE /events, GET /trace
    planner.py      # request analyzer + graph planner + validator integration
    executor.py     # bounded DAG executor + confidence check + escalation
    events.py       # in-memory event bus for SSE
    db.py           # SQLite run/event/result store
    adapters/
      base.py       # ModelAdapter ABC + AdapterRegistry
      mock.py       # lightweight mock model adapter (no keys)
      stronger.py   # stronger mock model tier
      retrieval.py  # retrieval adapter wrapping keyword retriever
      hf.py         # optional Hugging Face adapter (degrades gracefully)
    retrieval/
      chunker.py    # deterministic text chunking with source provenance
      keyword.py    # keyword/BM25-style retrieval over in-memory index
    analyzer.py     # request analyzer: task type, complexity, risk, modalities
    validator.py    # graph validator: allowlist, bounds, cycles pre-execution
    confidence.py   # evidence-based confidence checker (per-mode thresholds)
    escalation.py   # bounded escalation/termination controller
    verification.py # task-specific verification layer
    tools/calculator.py # safe deterministic arithmetic (AST whitelist)
packages/shared_schemas/  # Pydantic request/plan/node/event/receipt models
evals/datasets/   # versioned benchmark cases (JSONL)
evals/reports/    # generated benchmark outputs
docs/             # architecture & decision records
tests/            # pytest suite
.env.example      # placeholder env vars (no secrets)
```

## Quick start

```bash
# 1. Create a virtual environment
python -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the API
uvicorn api.app.main:app --reload --port 8000

# 4. Check health (shows registered adapters)
curl http://localhost:8000/health

# 5. Submit a run (arithmetic routes to the calculator)
curl -X POST http://localhost:8000/api/runs \
  -H "Content-Type: application/json" \
  -d '{"query": "2 + 2 * 3", "mode": "balanced"}'

# 6. Poll for the result / receipt
curl http://localhost:8000/api/runs/{run_id}

# 7. Stream execution events (SSE)
curl -N http://localhost:8000/api/runs/{run_id}/events

# 8. Get the sanitized trace
curl http://localhost:8000/api/runs/{run_id}/trace
```

## Test

```bash
pytest -q
```

## Pipeline stages (per request)

| Stage | Component | Description |
|-------|-----------|-------------|
| 1. Input | API gateway | Validates query/mode/budgets, creates run_id |
| 2. Complexity Estimator | Request analyzer | Task type, complexity, risk (separate), modalities, freshness |
| 3. Graph Generation | Planner | Builds bounded DAG from allowlisted components |
| 3. Graph Validation | Graph validator | Schema, allowlist, permissions, budget — pre-execution |
| 4. Execution | Bounded DAG executor | Concurrent, dependency-ordered, timeouts, retries |
| 5a. Verification | Verifier | Task-specific evidence checks: arithmetic re-computation, schema, source support, document grounding, consistency |
| 5b. Confidence Check | Confidence checker | Evidence-based, per-mode thresholds |
| 6. Escalation/Termination | Escalation controller | Targeted repair or transparent abstention |

## Route examples

| Query | Mode | Route | Components |
|-------|------|-------|------------|
| "2 + 2 * 3" | balanced | `["calculator"]` | calculator |
| "What does the document say?" | balanced | `["mock-retrieval", "mock-model"]` | retrieval + model |
| "What is the latest news?" | balanced | `["mock-retrieval", "mock-model"]` | retrieval + model |
| "Explain AI inference" | high_assurance | `["mock-model-stronger"]` | stronger model |

## M4 acceptance criteria (verifiable)

- Verification layer runs task-specific checks: arithmetic re-computation, schema validation, source support, document grounding, consistency
- Failed verification triggers bounded escalation (stronger model, added retrieval, verification) or transparent abstention
- Arithmetic failures that cannot be recovered by a model result in transparent abstention (no silent conversion of tool failures into confident answers)
- Budget exhaustion and max-escalation-limit both trigger clean abstention
- Failed node dependents are skipped, not executed
- All 4 pipeline stages verified: input → complexity estimation → graph generation → execution → verification → confidence → escalation/termination

## M3 acceptance criteria (verifiable)

- `POST /api/runs` returns a `run_id` with route and executes via SSE stream
- At least 4 computational components: calculator, mock-model, mock-model-stronger, mock-retrieval
- At least 4 distinct routes: arithmetic, document_qa, current_facts, general
- Confidence estimation with per-mode thresholds (fast/balanced/high_assurance)
- Cost/latency tracking: cost_usd, cost_basis (estimated/unavailable), elapsed_ms
- Bounded escalation: failed validation → targeted repair or transparent abstention
- Hugging Face adapter optional: degrades gracefully without HF_TOKEN/HF_MODEL
- No LLM-generated arbitrary code execution; calculator uses AST whitelist
- All bounds enforced: max nodes, max depth, per-node timeout, max retries, global timeout
- Runs with zero API keys (mock adapters are default)
- HF token never appears in adapter output or metadata

## Project rules

See `skills.md` for the full engineering working rules. Key constraints:
- No LLM-generated arbitrary code execution
- Planner only selects registered, allowlisted components
- Hard budgets/permissions enforced outside the model
- UI graph reflects actual backend events (not hardcoded progress)
- Never expose hidden chain-of-thought
- Mock adapters; product runs without API keys
