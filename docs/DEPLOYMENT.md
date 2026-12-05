# NeuroRoute Deployment Guide

## Recommended Topology

Deploy both services via **Render Blueprint (`render.yaml`)** — or deploy `apps/web` on Vercel + `api/app` on Render:

- **Backend (`neuroroute-api`) → Render Web Service (Docker, single worker + Persistent Disk)**: FastAPI runs background `asyncio` DAG execution, streams live SSE events via in-memory `EventBus`, and persists SQLite WAL databases, ChromaDB vectors, and evaluation reports under `/var/data`. Serverless platforms terminate background tasks and lack persistent local disk, so a long-lived single-worker container with a `/var/data` disk mount is required.
- **Frontend (`neuroroute-web`) → Render Web Service (Node, `rootDir: apps/web`) or Vercel**: Next.js 16 SSR + static assets.

### Deploying Both Services on Render Free Tier (Blueprint Step-by-Step)

1. Push your latest commits to GitHub (never commit `.env` or real `GEMINI_API_KEY` values to git — GitHub/Google will revoke leaked keys).
2. In **Render Dashboard → New → Blueprint**, connect this repository; Render detects [`render.yaml`](../render.yaml) (`neuroroute-api` + `neuroroute-web`, both on `plan: free`).
   - **512 MB Free RAM optimization:** [`Dockerfile`](../Dockerfile) installs `requirements-render.txt` using ChromaDB's lightweight 384-d `ONNXMiniLM_L6_V2` embedder (`EMBEDDING_PROVIDER=onnx`) without multi-GB PyTorch/CUDA wheels, and stores runtime SQLite/Chroma files under `/tmp/neuroroute_data`.
   - **Pre-loaded Benchmark page:** The Phase 6 controlled live report is bundled in the image and served automatically by `/api/evals/latest` when ephemeral `/tmp/neuroroute_data` is fresh.
3. During Blueprint setup, provide initial values for the `sync: false` env vars:
   - `GEMINI_API_KEY`: paste your Google Gemini API key privately in Render Environment Variables (on `neuroroute-api`).
   - `CORS_ORIGINS`: temporary origin (e.g. `https://neuroroute-web.onrender.com`) so `APP_ENV=production` passes startup validation.
   - `NEXT_PUBLIC_API_BASE`: your backend URL (e.g. `https://neuroroute-api.onrender.com`) on `neuroroute-web`.
4. After both services finish their first deploy and you see their exact `*.onrender.com` URLs:
   - Ensure `neuroroute-api` → `CORS_ORIGINS` matches the exact HTTPS frontend URL (`https://<frontend>.onrender.com`, **no trailing slash**).
   - Ensure `neuroroute-web` → `NEXT_PUBLIC_API_BASE` matches the exact HTTPS backend URL (`https://<backend>.onrender.com`, **no trailing slash**), then click **Manual Deploy → Clear build cache & deploy** on `neuroroute-web` (Next.js inlines `NEXT_PUBLIC_*` at build time).
5. **Keeping the site fast & awake through evaluation day (Dec 14):**
   - Render Free services sleep after 15 minutes of inactivity (~30–50s cold start) and share **750 free instance hours/month** per Render workspace.
   - Two services running 24/7 for 9 days (Dec 5 → Dec 14) use ~432 hours (within the 750h monthly allowance). You can configure a free HTTP monitor (e.g., UptimeRobot every 10 minutes hitting `/health` and `/`) during the evaluation window so judges never hit a cold start.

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
