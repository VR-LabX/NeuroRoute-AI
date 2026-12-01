# NeuroRoute-AI

**Hackathon-Ready Adaptive AI Inference Engine**

NeuroRoute dynamically designs a task-specific computational pathway for every
input — selecting the right model, tools, retrieval, and verification **only
when needed**. Built for production-grade demos with bounded execution,
evidence-based verification, and measurable trade-offs against a fixed baseline.

## 🚀 Quick Start

### Backend (Python/FastAPI)

```bash
cd /Users/vijay/Downloads/DevHub/NeuroRoute-AI
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn api.app.main:app --reload --port 8000
```

### Frontend (Next.js)

```bash
cd apps/web
npm install
npm run dev
# Open http://localhost:3000
```

**No API keys required** — mock adapters run in demo mode by default.

---

## 🎯 What Makes This Different

| Traditional AI | NeuroRoute |
|---------------|------------|
| One model for everything | **Dynamic routing** per input |
| Always uses the largest model | **Right-sized compute** per task |
| No verification | **Evidence-based confidence** |
| Unbounded cost/latency | **Hard budgets enforced** |
| Self-reported scores | **Task-specific verification** |

---

## 🏆 Hackathon Demo Scenarios

| Scenario | Query | Route | Why |
|----------|-------|-------|-----|
| **Production Error Diagnosis** | `Analyze ConnectionTimeoutError on db.pool` | Parallel Logs + Docs → Model → Verifier | Parallel evidence correlation + fix |
| **Instant Math** | `What is (144 / 12) * 7 + 25?` | Calculator | Deterministic, 0 LLM calls |
| **Document Q&A** | `What does the doc say about neurons?` | Retrieval + Model | Source provenance + citations |
| **High Risk** | `What is the dosage of this medication?` | Stronger Model + Verifier | **Risk ≠ Complexity** escalation |
| **Controlled Recovery** | `[trigger-recovery] Verify bounded escalation` | Light → Escalated Strong + Verifier | Real validation failure recovery |

---

## 🏗️ Pipeline (6 Stages)

```
Input → Complexity Estimator → Graph Generation → Execution → Verification → Confidence Check → Escalation/Termination
```

1. **Input Gateway** — Validates text/files, enforces size/type limits, creates `run_id`
2. **Complexity Estimator** — Task type, complexity, **risk (separate!)**, modalities, freshness
3. **Graph Generation** — Bounded DAG from allowlisted components only
4. **Execution** — Concurrent DAG, per-node timeouts, retries, SSE event stream
5. **Verification** — Arithmetic re-check, schema, source support, grounding, consistency
6. **Escalation/Termination** — Targeted repair or transparent abstention, bounded by budget

---

## 📊 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `GET /api/runs` | GET | List recent runs for workspace history |
| `POST /api/plan/preview` | POST | Dry-run route preview without executing |
| `POST /api/runs` | POST | Create a run from query, mode, files, and budgets |
| `GET /api/runs/{run_id}` | GET | Current status and final result |
| `GET /api/runs/{run_id}/events` | GET | SSE stream of execution events |
| `GET /api/runs/{run_id}/trace` | GET | Sanitized trace + execution receipt |
| `POST /api/runs/{run_id}/replay` | POST | Route Replay & Proof vs counterfactual baseline |
| `POST /api/evals/run` | POST | Baseline vs adaptive 100-case benchmark |

---

## 🧪 Benchmark Results

Run `POST /api/evals/run` to execute both pipelines on 18 identical cases (`evals/datasets/benchmark_v1.jsonl`):

| Metric | Baseline (Fixed) | Adaptive (NeuroRoute) |
|--------|-----------------|----------------------|
| Routes | 1 (always strong model) | 6+ (calculator, retrieval, multimodal, light/strong model, verifier) |
| Components | 1 | 6 (calculator, 2 model tiers, retrieval, verifier, multimodal) |
| Verification | None | Task-specific + independent verifier + confidence |
| Escalation | None | Bounded repair or transparent abstention |
| Cost/Latency | Not tracked | Measured + labeled estimate/unavailable |

---

## 🔒 Non-Negotiable Rules (Enforced)

- ✅ No LLM-generated arbitrary code execution (AST whitelist calculator)
- ✅ Planner only selects registered, allowlisted components
- ✅ Hard budgets enforced outside the model
- ✅ Complexity separate from risk
- ✅ Self-reported model confidence ≠ ground truth
- ✅ UI graph reflects **actual** backend SSE events
- ✅ Mock adapters — runs with zero API keys
- ✅ Every route: bounded depth, nodes, timeout, retries
- ✅ No silent conversion of tool failures into answers
- ✅ No production claims without tests + evidence
- ✅ Never expose hidden chain-of-thought

---

## 📁 Repository Structure

```
api/                 # FastAPI backend
  app/
    main.py          # App + /health (adapter status)
    routers/runs.py  # All API endpoints
    planner.py       # Analyzer + graph generation + validation
    executor.py      # Bounded DAG + confidence + escalation
    events.py        # SSE event bus
    db.py            # SQLite store
    adapters/        # mock, stronger, retrieval, HF (optional)
    retrieval/       # Chunker + keyword retriever
    analyzer.py      # Task type, complexity, risk
    router_enhanced.py # Cost/latency estimation, route rationale
    validator.py     # Pre-execution graph validation
    confidence.py    # Evidence-based confidence
    escalation.py    # Bounded repair/abstention
    verification.py  # Task-specific verifiers
    evals/           # Baseline, adaptive, metrics, report, runner
  tools/calculator.py # Safe deterministic arithmetic
packages/shared_schemas/  # Pydantic models
evals/datasets/      # Versioned benchmark JSONL (16 cases)
evals/reports/       # Generated benchmark reports (JSON + markdown)
apps/web/            # Next.js frontend
tests/               # 121 pytest tests
.env.example         # Placeholder env vars
```

---

## 🧪 Test Suite

```bash
# Backend (121 tests)
pytest -q

# Frontend (type check + build)
cd apps/web
npx tsc --noEmit
npx next build
```

---

## 🛡️ Security

- No LLM-generated code execution
- Allowlisted components only
- File size/type limits on uploads
- Secrets excluded from Git (`.env.example` only)
- HF_TOKEN backend-only, never in frontend

---

Built for hackathons — production-grade architecture, measurable trade-offs, polished UI.
