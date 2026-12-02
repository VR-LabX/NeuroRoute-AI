# NeuroRoute Deployment Guide

## Recommended Topology

Deploy **frontend** and **backend** separately:

- **Frontend (`apps/web`) → Vercel (Hobby / Pro)**: Next.js 16 SSR + static assets. Set Root Directory to `apps/web`.
- **Backend (`api/app`) → Render Web Service (Docker, single worker + Persistent Disk)**: FastAPI runs background `asyncio` DAG execution, streams live SSE events via in-memory `EventBus`, and persists SQLite WAL databases + evaluation reports. Serverless platforms (e.g., Vercel Functions) terminate background tasks and lack persistent local disk, so a long-lived single-worker container with a `/var/data` disk mount is required.

> **Scaling note:** Keep `--workers 1` while `EventBus` uses per-process `asyncio.Queue` and `RunStore` uses SQLite WAL. Scaling horizontally across multiple instances would require migrating `RunStore` to PostgreSQL and `EventBus` to Redis pub/sub.

---

## Environment Variables

### Backend (Render / Docker Secrets — NEVER expose to frontend)

| Variable | Dev Default | Production Requirement | Purpose |
|---|---|---|---|
| `APP_ENV` | `development` | `production` | Controls strict validation, CORS, `.env` loading, and mock fallback lock |
| `CORS_ORIGINS` | `http://localhost:3000` | Exact HTTPS frontend origin(s), no `*` | Browser CORS allowlist |
| `USE_LIVE_GEMINI` | `false` | `true` (if using Gemini) | Enables `gemini-model` and `gemini-model-light` |
| `GEMINI_API_KEY` | empty | Secret key | Google Gemini Developer API credential |
| `USE_LIVE_HF` | `false` | Optional `true` | Enables `hf-model` and `hf-model-light` |
| `HF_TOKEN` | empty | Secret token (if HF enabled) | Hugging Face Inference Providers token |
| `ALLOW_MOCK_IN_PRODUCTION` | `false` | Keep `false` | Blocks silent mock fallback in production |
| `NEUROROUTE_DATA_DIR` | `.` | `/var/data` | Directory for `neuroroute.db` & `neuroroute_eval.db` |
| `NEUROROUTE_EVAL_DIR` | `evals` | `/var/data/evals` | Writable dir for benchmark & policy reports |
| `RATE_LIMIT_PER_MINUTE` | `0` (disabled) | `60` | Per-IP 60s window limit on `POST` compute routes |
| `MAX_REQUEST_BYTES` | `6000000` | `6000000` | Payload limit returning `413` on oversized requests |

### Frontend (`apps/web` / Vercel)

| Variable | Example | Purpose |
|---|---|---|
| `NEXT_PUBLIC_API_BASE` | `https://neuroroute-api.onrender.com` | Public HTTPS URL of FastAPI backend |
| `INTERNAL_API_BASE` | Optional | Server-side SSR fetch override inside private networks |

---

## Build, Start & Health Check Commands

### Backend
- **Build Docker image:** `docker build -t neuroroute-api .`
- **Run local container:** `docker run -p 8000:8000 -v $(pwd)/data:/var/data --env-file .env.production neuroroute-api`
- **Direct start (virtualenv):** `uvicorn api.app.main:app --host 0.0.0.0 --port 8000 --workers 1`
- **Liveness probe:** `GET /health` → HTTP `200` (`{"status": "ok", ...}`)
- **Readiness probe:** `GET /ready` → HTTP `200` (`{"status": "ready", ...}`) or HTTP `503` if config validation fails, SQLite is unreachable, or `/var/data` is unwritable.

### Frontend (`apps/web`)
- **Install:** `npm ci`
- **Typecheck & Tests:** `npx tsc --noEmit && npm test`
- **Build:** `npm run build`
- **Start:** `npm run start`

---

## Rollback Steps

1. **Frontend (Vercel):** Open **Deployments** → select the last known healthy deployment → click **Promote to Production** (takes effect immediately).
2. **Backend (Render):** Open **Events / Deploys** → click **Rollback to this deploy** on the previous green build, or re-deploy the prior pinned Docker digest (`docker pull <registry>/neuroroute-api:<previous-sha>`).
3. **Policy Rollback:** Inspect `GET /api/optimizer/latest`; if a candidate policy was promoted unexpectedly, reset `$NEUROROUTE_EVAL_DIR/policies/active_policy.json` to `"active_policy_id": "v1_incumbent"`.
