"""NeuroRoute FastAPI application entry point.

Registers all model, retrieval, multimodal, and verification adapters via
lifespan startup, validates deployment settings, enforces request-size limits,
configures CORS, and exposes /health and /ready endpoints.
"""

from contextlib import asynccontextmanager
import os

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.app.config import (
    get_settings,
    load_local_dotenv,
    redact_secrets,
    validate_settings,
)

load_local_dotenv()

from api.app.adapters.base import registry as adapter_registry
from api.app.adapters.gemini import GeminiAdapter
from api.app.adapters.hf import HuggingFaceAdapter
from api.app.adapters.mock import MockModelAdapter
from api.app.adapters.multimodal import MultimodalAdapter
from api.app.adapters.retrieval import RetrievalAdapter
from api.app.adapters.stronger import StrongerMockModelAdapter
from api.app.adapters.verifier import VerifierAdapter
from api.app.routers import documents, runs


def register_default_adapters() -> list[str]:
    """Instantiate default adapters into the global registry."""
    MockModelAdapter()
    StrongerMockModelAdapter()
    RetrievalAdapter()
    VerifierAdapter()
    MultimodalAdapter()
    try:
        HuggingFaceAdapter(name="hf-model-light", tier="lightweight")
        HuggingFaceAdapter(name="hf-model", tier="stronger")
    except Exception:
        pass
    try:
        GeminiAdapter(name="gemini-model-light", tier="lightweight")
        GeminiAdapter(name="gemini-model", tier="stronger")
    except Exception:
        pass
    return adapter_registry.list()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = get_settings()
    errors = validate_settings(settings)
    if errors:
        joined = redact_secrets("; ".join(errors))
        if settings.app_env == "production":
            raise RuntimeError(f"Invalid production configuration: {joined}")
        print(f"[NeuroRoute] Configuration warning ({settings.app_env}): {joined}")
    registered = register_default_adapters()
    print(f"[NeuroRoute] Env={settings.app_env} Registered adapters: {registered}")
    yield


# Ensure adapters are also registered when imported directly by TestClient
register_default_adapters()

_settings = get_settings()
app = FastAPI(title="NeuroRoute", version="0.3.0", lifespan=lifespan)


@app.middleware("http")
async def limit_request_size(request: Request, call_next):
    """Reject oversized payloads cleanly with HTTP 413 before parsing JSON bodies."""
    max_bytes = get_settings().max_request_bytes
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            if int(content_length) > max_bytes:
                return JSONResponse(
                    status_code=413,
                    content={"detail": f"Request payload too large (max {max_bytes} bytes)."},
                )
        except ValueError:
            return JSONResponse(status_code=400, content={"detail": "Invalid Content-Length header."})
    return await call_next(request)


_cors_origins = _settings.cors_origins or (
    ["http://localhost:3000", "http://127.0.0.1:3000"]
    if _settings.app_env != "production"
    else []
)
_has_wildcard = "*" in _cors_origins

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=not _has_wildcard,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "Accept"],
)

app.include_router(runs.router)
app.include_router(documents.router)


@app.get("/health")
async def health(probe: bool = False):
    """Liveness endpoint including adapter availability and execution mode."""
    cfg = get_settings()
    adapters = {}
    live_configured = False
    use_live_hf = cfg.use_live_hf
    use_live_gemini = cfg.use_live_gemini
    for name in adapter_registry.list():
        adapter = adapter_registry.get(name)
        if adapter is not None:
            available = adapter.health_check()
            is_hf = name.startswith("hf-model")
            is_gemini = name.startswith("gemini-model")
            is_live = available and ((is_hf and use_live_hf) or (is_gemini and use_live_gemini))
            if is_live:
                mode_label = "live"
            elif "mock" in name:
                mode_label = "demo_mock"
            elif is_hf:
                mode_label = "hf_standby"
            elif is_gemini:
                mode_label = "gemini_standby"
            else:
                mode_label = "deterministic"
            entry: dict = {
                "tier": adapter.tier,
                "available": available,
                "mode": mode_label,
            }
            if probe and (is_hf or is_gemini) and hasattr(adapter, "probe_provider"):
                probe_res = await adapter.probe_provider()
                entry["probe"] = probe_res
                is_live = is_live and bool(probe_res.get("ok"))
                if not probe_res.get("ok") and entry["mode"] == "live":
                    entry["mode"] = "provider_error"
            if is_live:
                live_configured = True
            adapters[name] = entry
    return {
        "status": "ok",
        "service": "neuroroute",
        "version": "0.3.0",
        "environment": cfg.app_env,
        "execution_mode": "live_provider" if live_configured else "demo_mock",
        "adapters": adapters,
    }


@app.get("/ready")
async def readiness():
    """Readiness probe verifying configuration, SQLite persistence, and artifact storage."""
    cfg = get_settings()
    config_errors = [redact_secrets(e) for e in validate_settings(cfg)]

    db_ok = False
    db_error = None
    try:
        db_ok = runs.get_store().ping()
    except Exception as exc:  # noqa: BLE001
        db_error = redact_secrets(str(exc))

    storage_ok = False
    storage_error = None
    try:
        from api.app.optimizer import DEFAULT_REPORTS_DIR

        os.makedirs(DEFAULT_REPORTS_DIR, exist_ok=True)
        storage_ok = os.access(DEFAULT_REPORTS_DIR, os.W_OK)
        if not storage_ok:
            storage_error = f"Reports directory '{DEFAULT_REPORTS_DIR}' is not writable."
    except Exception as exc:  # noqa: BLE001
        storage_error = redact_secrets(str(exc))

    ready = (len(config_errors) == 0) and db_ok and storage_ok
    payload = {
        "status": "ready" if ready else "unready",
        "environment": cfg.app_env,
        "checks": {
            "config": "ok" if not config_errors else "failed",
            "database": "ok" if db_ok else "failed",
            "storage": "ok" if storage_ok else "failed",
        },
        "errors": config_errors
        + ([f"database: {db_error}"] if db_error else [])
        + ([f"storage: {storage_error}"] if storage_error else []),
    }
    if not ready:
        return JSONResponse(status_code=503, content=payload)
    return payload
