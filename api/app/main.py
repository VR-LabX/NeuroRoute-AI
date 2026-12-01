"""NeuroRoute FastAPI application entry point."""

from fastapi import FastAPI

from api.app.routers import runs

app = FastAPI(title="NeuroRoute", version="0.1.0-m1")

app.include_router(runs.router)


@app.get("/health")
async def health():
    return {"status": "ok", "service": "neuroroute", "version": "0.1.0-m1"}
