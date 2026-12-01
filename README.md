# NeuroRoute-AI

An Adaptive, Self-Optimizing Agentic AI Inference Engine

## Status

Milestone **M1** complete — schemas, mock model adapter, deterministic calculator, bounded graph executor, SSE event stream, SQLite persistence, and FastAPI API. Runs with **zero API keys**.

## Repository layout

```
api/                # FastAPI backend (app + routers)
  app/
    main.py         # FastAPI app + /health
    routers/runs.py # POST /api/runs, GET /api/runs/{id}, SSE /events, GET /trace
    planner.py      # deterministic request -> graph planner
    executor.py     # bounded DAG executor (timeouts, retries, bounds)
    events.py       # in-memory event bus for SSE
    db.py           # SQLite run/event/result store
    adapters/mock.py # no-key mock model adapter
    tools/calculator.py # safe deterministic arithmetic (AST whitelist)
packages/shared-schemas/  # Pydantic request/plan/node/event/receipt models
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

# 4. Submit a run (arithmetic routes to the calculator)
curl -X POST http://localhost:8000/api/runs \
  -H "Content-Type: application/json" \
  -d '{"query": "2 + 2 * 3", "mode": "balanced"}'

# 5. Poll for the result / receipt
curl http://localhost:8000/api/runs/{run_id}

# 6. Stream execution events (SSE)
curl -N http://localhost:8000/api/runs/{run_id}/events

# 7. Get the sanitized trace
curl http://localhost:8000/api/runs/{run_id}/trace
```

## Test

```bash
pytest -q
```

## M1 acceptance criteria (verifiable)

- `POST /api/runs` with an arithmetic query returns a `run_id` and route `["calculator"]`
- SSE emits real `run.created → plan.created → node.started → node.completed → run.completed` events
- `GET /api/runs/{id}` returns the answer plus a receipt (route, elapsed time, cost labeled estimate, validation status, stop reason)
- Non-arithmetic input returns a qualified / abstained response (no hallucinated answer)
- Calculator rejects arbitrary code (`__import__`, `open`, names, calls)
- All bounds enforced: max nodes, max depth, per-node timeout, max retries, global timeout
- Runs with zero API keys (mock adapter is default)

## Project rules

See `skills.md` for the full engineering working rules. Key constraints:
- No LLM-generated arbitrary code execution
- Planner only selects registered, allowlisted components
- Hard budgets/permissions enforced outside the model
- UI graph reflects actual backend events (not hardcoded progress)
- Never expose hidden chain-of-thought
- Mock adapters; product runs without API keys
