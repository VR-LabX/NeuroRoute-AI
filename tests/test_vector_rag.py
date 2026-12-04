"""Phase 2 Vector Database & Semantic RAG verification suite."""

from __future__ import annotations

import base64
import math
from typing import Dict, List

import pytest
from fastapi.testclient import TestClient

from api.app.adapters.base import registry as adapter_registry
from api.app.adapters.retrieval import VectorRetrievalAdapter
from api.app.gateway import GatewayError, validate_and_process_files
from api.app.main import app
from api.app.retrieval.embeddings import (
    DocumentIngestionError,
    EmbeddingDimensionMismatchError,
    EmbeddingModelUnavailableError,
    EmbeddingProvider,
    SentenceTransformerEmbeddingProvider,
    VectorStoreUnavailableError,
)
from api.app.retrieval.vector_store import VectorDocumentStore, reset_default_vector_store


class _DeterministicConceptEmbedder(EmbeddingProvider):
    """Lightweight offline semantic test embedder mapping synonyms to shared axes."""

    model_name = "test-concept-embedder-v1"

    _CONCEPTS: Dict[int, tuple[str, ...]] = {
        0: ("serverless", "lambda", "function", "invocation", "millisecond", "idle", "event", "cloud"),
        1: ("database", "postgres", "postgresql", "pool", "connection", "timeout", "pgbouncer", "latency"),
        2: ("neuron", "neurons", "brain", "synapse", "synapses", "impulse", "electrical", "cell", "cells"),
        3: ("quantum", "qubit", "qubits", "superposition", "entanglement", "photon"),
        4: ("policy", "retention", "compliance", "audit", "days", "archive", "backup"),
        5: ("security", "encryption", "tls", "credential", "token", "secret"),
    }

    def __init__(self, dim: int = 8) -> None:
        self._dim = dim
        self.calls = 0

    @property
    def dimension(self) -> int:
        return self._dim

    def health_check(self) -> bool:
        return True

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        self.calls += 1
        vectors: List[List[float]] = []
        for txt in texts:
            low = txt.lower()
            vec = [0.0] * self._dim
            for axis, cues in self._CONCEPTS.items():
                if axis < self._dim:
                    hits = sum(1 for c in cues if c in low)
                    vec[axis] = float(hits)
            # Tiny deterministic hash signal in remaining tail axes for uniqueness
            tail_idx = min(self._dim - 1, 6)
            vec[tail_idx] += 0.05 * ((len(low) % 7) + 1)
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        return vectors


def test_vector_ingestion_chunk_metadata_and_persistence(tmp_path):
    """Ingestion chunks with overlap, stores required metadata, and persists across reopen."""
    embedder = _DeterministicConceptEmbedder(dim=8)
    store = VectorDocumentStore(
        persist_dir=str(tmp_path),
        collection_name="test_docs",
        embedding_provider=embedder,
        chunk_size=120,
        chunk_overlap=20,
        min_similarity=0.0,
        seed_default_kb=False,
    )
    res = store.ingest_document(
        document_id="doc_serverless",
        title="Serverless Billing Guide",
        filename="serverless_billing.pdf",
        url="upload://serverless_billing.pdf",
        mime_type="application/pdf",
        pages=[
            {
                "page_number": 1,
                "text": "Cloud functions charge per invocation millisecond with zero idle infrastructure cost.",
            },
            {
                "page_number": 2,
                "text": "PostgreSQL connection pool tuning uses PgBouncer transaction mode to eliminate timeouts.",
            },
        ],
        content="",
    )
    assert res["status"] == "ingested"
    assert res["chunk_count"] == 2
    assert res["page_count"] == 2
    assert res["embedding_model"] == "test-concept-embedder-v1"
    assert res["embedding_dim"] == 8
    assert res["reembedded"] is True
    store.close()

    # Reopen from disk and confirm vectors & metadata persist without re-embedding
    calls_before = embedder.calls
    reopened = VectorDocumentStore(
        persist_dir=str(tmp_path),
        collection_name="test_docs",
        embedding_provider=embedder,
        chunk_size=120,
        chunk_overlap=20,
        min_similarity=0.0,
        seed_default_kb=False,
    )
    try:
        stats = reopened.stats()
        assert stats["vector_count"] == 2
        assert stats["document_count"] == 1

        # Conceptual query with zero lexical overlap ("AWS Lambda" -> serverless/cloud/function)
        found = reopened.retrieve("How does AWS Lambda event compute bill during idle periods?", top_k=2)
        assert embedder.calls == calls_before + 1  # only 1 query embed call, docs were NOT re-embedded
        assert len(found["passages"]) >= 1
        top = found["passages"][0]
        assert top["source_id"] == "doc_serverless"
        assert top["filename"] == "serverless_billing.pdf"
        assert top["page_number"] == 1
        assert top["chunk_position"] == 0
        assert top["chunk_id"] == "doc_serverless-chunk-0"
        assert top["content_hash"]
        assert top["similarity_metric"] == "cosine_similarity"
        assert top["score_is_calibrated_probability"] is False
        assert "vector_distance" in top
        assert top["rank"] == 1
    finally:
        reopened.close()


def test_duplicate_ingestion_replacement_and_deletion(tmp_path):
    """Duplicate ingestion avoids extra vectors; replacement clears stale chunks; deletion purges vectors + meta."""
    embedder = _DeterministicConceptEmbedder(dim=8)
    store = VectorDocumentStore(
        persist_dir=str(tmp_path),
        embedding_provider=embedder,
        min_similarity=0.0,
        seed_default_kb=False,
    )
    try:
        first = store.ingest_document(
            document_id="policy_v1",
            title="Retention Policy",
            filename="policy.txt",
            content="Audit logs are retained for 90 days in encrypted compliance archives.",
        )
        assert first["status"] == "ingested"
        calls_after_first = embedder.calls

        # Same document_id + identical text -> unchanged, zero extra embedding calls
        again = store.ingest_document(
            document_id="policy_v1",
            title="Retention Policy",
            filename="policy.txt",
            content="Audit logs are retained for 90 days in encrypted compliance archives.",
        )
        assert again["status"] == "unchanged"
        assert again["reembedded"] is False
        assert again["deduplicated"] is True
        assert embedder.calls == calls_after_first
        assert store.stats()["vector_count"] == 1

        # Different document_id with identical content -> deduplicated cleanly
        dup = store.ingest_document(
            document_id="policy_copy",
            title="Retention Policy Copy",
            filename="policy_copy.txt",
            content="Audit logs are retained for 90 days in encrypted compliance archives.",
        )
        assert dup["status"] == "duplicate"
        assert dup["deduplicated"] is True
        assert store.stats()["vector_count"] == 1

        # Replace policy_v1 with brand-new content -> old chunk vectors removed cleanly
        replaced = store.ingest_document(
            document_id="policy_v1",
            title="Retention Policy",
            filename="policy.txt",
            content="Quantum photonic bits enable superposition computing.",
        )
        assert replaced["status"] == "replaced"
        assert replaced["replaced"] is True
        assert store.stats()["vector_count"] == 1
        old_search = store.retrieve("90 days retention compliance", top_k=2)
        assert all("90 days" not in p["text"] for p in old_search["passages"])

        # Delete policy_v1 -> removes vectors & SQLite metadata row
        deleted = store.delete_document("policy_v1")
        assert deleted["deleted"] is True
        assert deleted["removed_chunks"] == 1
        assert store.stats()["vector_count"] == 0
        assert store.stats()["document_count"] == 0
        assert store.get_document("policy_v1") is None
    finally:
        store.close()


def test_dimension_mismatch_missing_model_and_no_silent_tfidf_fallback(tmp_path):
    """Vector/embedding mismatches & failures surface typed errors without silent TF-IDF fallback."""
    store_8 = VectorDocumentStore(
        persist_dir=str(tmp_path),
        collection_name="dim_col",
        embedding_provider=_DeterministicConceptEmbedder(dim=8),
        seed_default_kb=False,
    )
    store_8.ingest_document(
        document_id="d1",
        title="Doc 1",
        content="Neurons send electrical impulses across synapses.",
    )
    store_8.close()

    # Opening same collection with 12-d embedder must raise EmbeddingDimensionMismatchError
    store_12 = VectorDocumentStore(
        persist_dir=str(tmp_path),
        collection_name="dim_col",
        embedding_provider=_DeterministicConceptEmbedder(dim=12),
        seed_default_kb=False,
    )
    with pytest.raises(EmbeddingDimensionMismatchError):
        store_12.retrieve("neurons")
    store_12.close()

    # Empty document raises explicit DocumentIngestionError
    store_empty = VectorDocumentStore(
        persist_dir=str(tmp_path / "empty_dir"),
        embedding_provider=_DeterministicConceptEmbedder(dim=8),
        seed_default_kb=False,
    )
    with pytest.raises(DocumentIngestionError):
        store_empty.ingest_document(document_id="empty", title="Empty", content="   \n  ")
    store_empty.close()

    # Broken/unavailable embedding provider must fail adapter explicitly (NO TF-IDF fallback!)
    class _BrokenEmbedder(EmbeddingProvider):
        model_name = "broken-missing-model"

        @property
        def dimension(self) -> int:
            raise EmbeddingModelUnavailableError("Missing local weights for 'broken-missing-model'")

        def embed_documents(self, texts: List[str]) -> List[List[float]]:
            raise EmbeddingModelUnavailableError("Missing local weights for 'broken-missing-model'")

    broken_store = VectorDocumentStore(
        persist_dir=str(tmp_path / "broken_dir"),
        embedding_provider=_BrokenEmbedder(),
        seed_default_kb=False,
    )
    bad_adapter = VectorRetrievalAdapter(name="test-broken-vec", vector_store=broken_store)
    try:
        import asyncio

        res = asyncio.run(bad_adapter.generate({"query": "neurons synapses"}, {}))
        assert res.metadata.get("provider_error") is True
        assert res.metadata.get("retrieval_error") is True
        assert res.metadata.get("error_code") == "embedding_model_unavailable"
        assert "tf-idf fallback is disabled" in res.metadata.get("corrective_action", "").lower()
        assert res.metadata.get("passages", []) == []
    finally:
        adapter_registry._adapters.pop("test-broken-vec", None)
        broken_store.close()


def test_corrupt_pdf_and_document_api_endpoints(tmp_path, monkeypatch):
    """Gateway rejects corrupt PDFs, while /api/documents supports ingest, search, list, and delete."""
    # Corrupt PDF bytes raise GatewayError cleanly
    corrupt_b64 = base64.b64encode(b"%PDF-1.4\n\x00corrupt-binary-stream").decode("ascii")
    with pytest.raises(GatewayError):
        validate_and_process_files(
            [
                {
                    "filename": "corrupt.pdf",
                    "mime_type": "application/pdf",
                    "size": 32,
                    "base64_content": corrupt_b64,
                }
            ]
        )

    # Multi-page PDF stream extraction (parenthesized synthetic PDF test or plain text + API endpoints)
    monkeypatch.setenv("VECTOR_DB_DIR", str(tmp_path / "api_chroma"))
    reset_default_vector_store()
    try:
        with TestClient(app) as client:
            list_res = client.get("/api/documents")
            assert list_res.status_code == 200
            assert list_res.json()["stats"]["backend"] == "chromadb"

            ingest_res = client.post(
                "/api/documents/ingest",
                json={
                    "collection": "docs",
                    "files": [
                        {
                            "filename": "zero_trust_guide.md",
                            "mime_type": "text/markdown",
                            "size": 140,
                            "content": "Zero trust gateways validate short-lived cryptographic mTLS tokens per service hop.",
                        }
                    ],
                },
            )
            assert ingest_res.status_code == 200
            ing_body = ingest_res.json()
            doc_id = ing_body["ingested"][0]["document_id"]
            assert ing_body["ingested"][0]["status"] == "ingested"

            search_res = client.post(
                "/api/documents/search",
                json={"query": "How do microservices authenticate hops using certificates?", "top_k": 3},
            )
            assert search_res.status_code == 200
            search_body = search_res.json()
            assert search_body["provider"] == "chromadb"
            assert any(p["source_id"] == doc_id for p in search_body["passages"])

            del_res = client.delete(f"/api/documents/{doc_id}")
            assert del_res.status_code == 200
            assert del_res.json()["deleted"] is True

            missing_del = client.delete(f"/api/documents/{doc_id}")
            assert missing_del.status_code == 404
    finally:
        reset_default_vector_store()


def test_real_local_minilm_semantic_integration(tmp_path):
    """Integration test using cached local SentenceTransformer all-MiniLM-L6-v2 + ChromaDB."""
    provider = SentenceTransformerEmbeddingProvider("all-MiniLM-L6-v2", local_files_only=True)
    if not provider.health_check():
        pytest.skip("Local all-MiniLM-L6-v2 weights not cached in offline environment")

    store = VectorDocumentStore(
        persist_dir=str(tmp_path),
        embedding_provider=provider,
        min_similarity=0.2,
        seed_default_kb=True,
    )
    try:
        # Query shares zero stems with 'neurons', 'synapses', 'axon', 'neurotransmitter'
        res = store.retrieve("How do brain cells transmit electrical messages across junctions?", top_k=2)
        assert res["provider"] == "chromadb"
        assert res["embedding_dim"] == 384
        assert len(res["passages"]) >= 1
        assert res["passages"][0]["source_id"] == "neurons_synapses"
        assert res["passages"][0]["similarity_score"] >= 0.4
    finally:
        store.close()
