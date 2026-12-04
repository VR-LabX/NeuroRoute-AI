"""Phase 7 security, input-validation, bounds, and hygiene regression tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.app.config import Settings, validate_settings
from api.app.gateway import GatewayError, extract_media_payloads, validate_and_process_files
from api.app.main import app
from api.app.retrieval.vector_store import VectorDocumentStore
from api.app.tools.calculator import CalculatorError, evaluate


def test_calculator_blocks_booleans_unsafe_asts_and_dos_exponents():
    """Calculator rejects booleans, arbitrary builtins, long strings, and huge exponentiation."""
    with pytest.raises(CalculatorError):
        evaluate("True + 1")
    with pytest.raises(CalculatorError):
        evaluate("__import__('os').system('echo pwned')")
    with pytest.raises(CalculatorError):
        evaluate("10_000_000 ** 200")
    with pytest.raises(CalculatorError):
        evaluate("1 + " * 300 + "1")
    assert evaluate("(18 + 22) * 3") == 120


def test_gateway_rejects_path_traversal_and_oversized_uploads():
    """Both document and media gateway validators reject traversal and oversize/unsupported inputs."""
    with pytest.raises(GatewayError):
        validate_and_process_files(
            [{"filename": "../../etc/passwd.txt", "mime_type": "text/plain", "size": 10, "content": "x"}]
        )
    with pytest.raises(GatewayError):
        extract_media_payloads(
            [{"filename": "..\\..\\secret.png", "mime_type": "image/png", "size": 10}]
        )
    with pytest.raises(GatewayError):
        validate_and_process_files(
            [{"filename": "payload.exe", "mime_type": "application/x-msdownload", "size": 10}]
        )
    with pytest.raises(GatewayError):
        validate_and_process_files(
            [{"filename": "huge.txt", "mime_type": "text/plain", "size": 6 * 1024 * 1024, "content": "x"}]
        )


def test_vector_store_clamps_excessive_top_k(tmp_path):
    """VectorDocumentStore.retrieve clamps top_k <= 20 to bound memory/latency."""

    class _DummyEmbedder:
        model_name = "dummy-p7"
        dimension = 4

        def health_check(self) -> bool:
            return True

        def embed_documents(self, texts):
            return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

        def embed_query(self, query):
            return [1.0, 0.0, 0.0, 0.0]

    store = VectorDocumentStore(
        persist_dir=str(tmp_path),
        embedding_provider=_DummyEmbedder(),
        collection_name="p7_bound_test",
        seed_default_kb=False,
    )
    try:
        for idx in range(25):
            store.ingest_document(
                document_id=f"d_{idx}",
                title=f"Doc {idx}",
                filename=f"doc_{idx}.txt",
                content=f"Unique document section {idx} describing bounded vector retrieval.",
            )
        res = store.retrieve("bounded vector retrieval", top_k=500)
        assert len(res["passages"]) <= 20
    finally:
        store.close()


def test_production_config_rejects_wildcard_cors_and_debug():
    """Production configuration validator enforces non-wildcard CORS, debug=False, and live provider unless explicitly allowed."""
    bad_prod = Settings(
        app_env="production",
        debug=True,
        api_host="0.0.0.0",
        api_port=8000,
        cors_origins=["*"],
        data_dir=".",
        db_path="neuroroute.db",
        eval_db_path="neuroroute_eval.db",
        use_live_gemini=False,
        use_live_hf=False,
        gemini_api_key_configured=False,
        hf_token_configured=False,
        allow_mock_in_production=False,
        max_cost_usd=1.0,
        max_latency_ms=30000,
        max_request_bytes=6_000_000,
        rate_limit_per_minute=60,
        vector_db_backend="chromadb",
        vector_db_dir=".neuroroute_chroma",
        vector_collection_name="neuroroute_documents",
        embedding_model_name="all-MiniLM-L6-v2",
        embedding_device="cpu",
        rag_chunk_size=500,
        rag_chunk_overlap=50,
        rag_top_k=4,
        rag_min_similarity=0.19,
        allow_lexical_retrieval_fallback=False,
    )
    errs = validate_settings(bad_prod)
    assert any("DEBUG" in e for e in errs)
    assert any("wildcard" in e.lower() for e in errs)
    assert any("live provider" in e.lower() for e in errs)


def test_gitignore_and_dockerignore_exclude_sensitive_and_generated_artifacts():
    """Verify .gitignore and .dockerignore exclude secrets, local DBs, vector store, and Next.js build output."""
    root = Path(__file__).resolve().parent.parent
    gitignore = (root / ".gitignore").read_text(encoding="utf-8")
    dockerignore = (root / ".dockerignore").read_text(encoding="utf-8")

    for pattern in (".env", "*.db", ".neuroroute_chroma", ".venv", "apps/web/.next/"):
        assert pattern in gitignore
    for pattern in (".env", "*.db", ".neuroroute_chroma", "apps/web/.next"):
        assert pattern in dockerignore


def test_api_rejects_oversized_content_length(monkeypatch):
    """Middleware enforces max_request_bytes cleanly with HTTP 413."""
    monkeypatch.setenv("MAX_REQUEST_BYTES", "1024")
    with TestClient(app) as tc:
        resp = tc.post(
            "/api/runs",
            content=b'{"query":"' + (b"a" * 2000) + b'","mode":"fast"}',
            headers={"Content-Type": "application/json"},
        )
    assert resp.status_code == 413
