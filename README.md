# NeuroRoute-AI

**The right intelligence. The right evidence. The right amount of compute.**

NeuroRoute is a bounded, self-optimizing adaptive AI inference engine for `SNH-AI-02`. Instead of sending every request through a fixed single-model pipeline (`Input → Model → Output`), NeuroRoute analyzes task complexity, evidence needs, and risk separately, builds a validated execution DAG across deterministic tools, local keyword retrieval, binary media inspection, multiple model tiers, and independent verification, then compares adaptive performance against a fixed stronger-model baseline.

---

## Quick Start

### 1. Backend (`FastAPI` + `uvicorn`)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# Optional live providers (keep secrets in .env only):
#   USE_LIVE_HF=true + HF_TOKEN=...
#   USE_LIVE_GEMINI=true + GEMINI_API_KEY=...
uvicorn api.app.main:app --reload --port 8000
```

### 2. Frontend (`Next.js 16` + `React Flow` + `Tailwind v4`)

```bash
cd apps/web
npm install
npm run dev
```

Open `http://localhost:3000` (Workspace), `http://localhost:3000/run/<runId>` (Live Execution Graph & Receipt), and `http://localhost:3000/benchmark` (Benchmark Proof & Held-Out Policy Gates).

---

## Architecture Pipeline

```text
Input + Optional Files + Mode / Constraints
  │
  ▼
1. Input Gateway (api/app/gateway.py)
   Enforces file count (<=5), size (<=5MB), MIME allowlist, and text/PDF extraction
  │
  ▼
2. Request Analyzer & Constrained Optimizer (analyzer.py, router_enhanced.py, optimizer.py)
   Separates task_type, complexity, evidence_required, modalities, ambiguity, and risk
   Applies promoted policy guidance + max_cost_usd / latency_target_ms / allowed_tools
  │
  ▼
3. Graph Planner & Pre-Execution Validator (planner.py, validator.py)
   Builds acyclic DAG from allowlisted components; enforces max_nodes/depth/timeout/cost
  │
  ▼
4. Bounded DAG Executor + Budget Controller (executor.py, budget.py, events.py, db.py)
   Runs parallel heads, propagates upstream evidence, enforces caps, streams SSE events
  │
  ▼
5. Task-Specific Verification & Evidence Confidence (verification.py, confidence.py)
   Deterministic AST math re-check, source support, grounding, consistency, verifier gate
  │
  ▼
6. Escalation Controller & Execution Receipt (escalation.py)
   Triggers bounded escalation/repair if budget allows, or abstains transparently
```

See [docs/architecture.md](docs/architecture.md) and [docs/decisions.md](docs/decisions.md) for architecture details and design decisions.

---

## Response Modes

- **Fast**: Minimizes latency and cost; skips optional verifier nodes while keeping deterministic math and high-risk safety checks.
- **Balanced** *(default)*: Balances quality, latency, and cost; invokes retrieval, multimodal inspection, or verification when justified.
- **High Assurance**: Uses stronger model tier, independent `verifier` node, and stricter confidence gates.

---

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `GET /health` | GET | Backend health (`?probe=true` optionally verifies live HF auth/credits) |
| `GET /api/components` | GET | Typed `ComponentSpec` metadata for all registered tools, retrieval, multimodal, and model adapters |
| `GET /api/runs` | GET | List recent runs for workspace history |
| `POST /api/plan/preview` | POST | Dry-run route preview without executing |
| `POST /api/runs` | POST | Create and start a bounded execution run |
| `GET /api/runs/{run_id}` | GET | Current run status, node results, plan, and execution receipt |
| `GET /api/runs/{run_id}/events` | GET | SSE stream of live execution events |
| `GET /api/runs/{run_id}/trace` | GET | Sanitized event trace and execution receipt |
| `POST /api/runs/{run_id}/cancel` | POST | Cooperatively cancel an in-flight run |
| `POST /api/runs/{run_id}/replay` | POST | Route Replay & Proof vs. counterfactual baselines |
| `GET /api/evals/latest` | GET | Load latest persisted benchmark report |
| `POST /api/evals/run` | POST | Run paired baseline vs. adaptive benchmark (104 cases) |
| `GET /api/optimizer/latest` | GET | Load latest persisted policy evaluation & active policy version |
| `POST /api/optimizer/evaluate` | POST | Evaluate candidate routing policies on `heldout_v1.jsonl` with promotion gates |

---

## Deployment & Concurrency Notes

- **Environment Variables:** Configure `CORS_ORIGINS` (backend), `NEXT_PUBLIC_API_BASE` (browser client), and optionally `INTERNAL_API_BASE` (Next.js SSR fetch target inside containers). Keep `HF_TOKEN` and `GEMINI_API_KEY` backend-only.
- **Alternative Live Provider (Google Gemini):** Set `USE_LIVE_GEMINI=true`, `GEMINI_API_KEY`, and optionally `GEMINI_LIGHTWEIGHT_MODEL` (`gemini-3.5-flash-lite`), `GEMINI_STRONGER_MODEL` (`gemini-3.1-flash-lite`), `GEMINI_TIMEOUT_S`, and `LIVE_PROVIDER=gemini` if both HF and Gemini are enabled.
- **Token Cost Estimation:** When `HF_*_COST_PER_1M_TOKENS` or `GEMINI_*_COST_PER_1M_TOKENS` are configured alongside provider token usage, adapters report `cost_basis="estimated"`; otherwise spend reports `unavailable`.
- **Single-Worker Assumption:** `RunStore` uses SQLite WAL mode (`PRAGMA journal_mode=WAL`) guarded by `threading.RLock`, while `EventBus` uses an in-memory per-process `asyncio.Queue`. Run the backend as a **single uvicorn worker process** unless backed by a shared broker (e.g., Redis) and Postgres.

---

## Tests & Benchmark Reproduction

```bash
# Backend test suite (run with or without live keys)
pytest -q

# Opt-in live Gemini integration test (when GEMINI_API_KEY is exported)
RUN_LIVE_PROVIDER_TESTS=1 GEMINI_API_KEY=<your-key> pytest -q tests/test_gemini_adapter.py -k test_gemini_opt_in_live_inference

# Frontend TypeScript & production build
cd apps/web
./node_modules/.bin/tsc --noEmit
./node_modules/.bin/next build
```

Run the 104-case benchmark (`evals/datasets/benchmark_v1.jsonl`) from `/benchmark` or via Python:

```bash
python3 -c "from api.app.evals.runner import run_benchmark_sync; import json; print(json.dumps(run_benchmark_sync(), indent=2))"
```

Reports persist under `evals/reports/`. Candidate routing policies evaluate against the 14-case held-out set (`evals/datasets/heldout_v1.jsonl`) via `POST /api/optimizer/evaluate`, saving versioned artifacts under `evals/policies/` without mutating live routing unless all promotion gates pass and `promote=true`.

---

## Limitations

- Built-in model adapters default to deterministic/mock execution unless `USE_LIVE_GEMINI=true` (`GEMINI_API_KEY`) or `USE_LIVE_HF=true` (`HF_TOKEN` + active Inference Providers credits) is configured; mock costs are labeled `estimated`.
- `multimodal-processor` parses real structural binary metadata for PNG, JPEG, GIF, SVG, and WAV uploads, while semantic image captioning / speech-to-text reports an explicit unsupported-modality limitation when no vision/audio LLM is configured.
- Deterministic arithmetic execution uses an AST operator whitelist in `api/app/tools/calculator.py`; arbitrary code execution is disabled.
