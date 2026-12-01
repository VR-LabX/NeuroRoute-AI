"""NeuroRoute FastAPI application entry point.

Registers all model, retrieval, multimodal, and verification adapters via
lifespan startup and configures CORS for the Next.js frontend.
"""

from contextlib import asynccontextmanager
import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.app.adapters.base import registry as adapter_registry
from api.app.adapters.hf import HuggingFaceAdapter
from api.app.adapters.mock import MockModelAdapter
from api.app.adapters.multimodal import MultimodalAdapter
from api.app.adapters.retrieval import RetrievalAdapter
from api.app.adapters.stronger import StrongerMockModelAdapter
from api.app.adapters.verifier import VerifierAdapter
from api.app.routers import runs


def register_default_adapters() -> list[str]:
    """Instantiate default adapters into the global registry."""
    MockModelAdapter()
    StrongerMockModelAdapter()
    RetrievalAdapter()
    VerifierAdapter()
    MultimodalAdapter()
    try:
        HuggingFaceAdapter()
    except Exception:
        pass
    return adapter_registry.list()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    registered = register_default_adapters()
    print(f"[NeuroRoute] Registered adapters: {registered}")
    yield


# Ensure adapters are also registered when imported directly by TestClient
register_default_adapters()

app = FastAPI(title="NeuroRoute", version="0.3.0", lifespan=lifespan)

cors_origins_env = os.environ.get("CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000")
cors_origins = [o.strip() for o in cors_origins_env.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(runs.router)


@app.get("/health")
async def health():
    """Health endpoint including adapter availability."""
    adapters = {}
    for name in adapter_registry.list():
        adapter = adapter_registry.get(name)
        if adapter is not None:
            adapters[name] = {
                "tier": adapter.tier,
                "available": adapter.health_check(),
            }
    return {
        "status": "ok",
        "service": "neuroroute",
        "version": "0.3.0",
        "adapters": adapters,
    }
