"""NeuroRoute FastAPI application entry point.

Registers all model adapters at startup. Adapters self-register into the
global AdapterRegistry on import. Hugging Face is optional — if not
configured, it degrades gracefully and mock adapters handle the load.
"""

from fastapi import FastAPI

from api.app.adapters import hf, mock, retrieval, stronger  # noqa: F401 — self-register
from api.app.adapters.base import AdapterResult, ModelAdapter, registry as adapter_registry
from api.app.adapters.mock import MockModelAdapter
from api.app.adapters.stronger import StrongerMockModelAdapter
from api.app.adapters.retrieval import RetrievalAdapter
from api.app.routers import runs

app = FastAPI(title="NeuroRoute", version="0.2.0-m3")

app.include_router(runs.router)


@app.on_event("startup")
async def _startup():
    """Instantiate adapters to trigger self-registration into the registry.

    Mock adapters are always available. Hugging Face is optional — it
    registers but reports unhealthy unless HF_TOKEN/HF_MODEL are configured.
    """
    MockModelAdapter()                    # lightweight model tier
    StrongerMockModelAdapter()            # stronger model tier
    RetrievalAdapter()                    # retrieval component
    try:
        HuggingFaceAdapter()              # optional HF provider
    except Exception:
        pass  # HF is optional; degrades gracefully

    registered = adapter_registry.list()
    print(f"[NeuroRoute] Registered adapters: {registered}")


@app.get("/health")
async def health():
    """Health endpoint including adapter availability."""
    adapters = {}
    for name in adapter_registry.list():
        adapter = adapter_registry.get(name)
        adapters[name] = {
            "tier": adapter.tier,
            "available": adapter.health_check(),
        }
    return {
        "status": "ok",
        "service": "neuroroute",
        "version": "0.2.0-m3",
        "adapters": adapters,
    }
