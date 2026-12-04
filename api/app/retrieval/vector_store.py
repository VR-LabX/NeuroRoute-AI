"""Persistent ChromaDB vector store and SQLite document/chunk metadata registry."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any, Dict, List, Optional

from api.app.config import get_settings
from api.app.retrieval.chunker import (
    chunk_document,
    compute_content_hash,
    normalize_document_text,
)
from api.app.retrieval.embeddings import (
    DocumentIngestionError,
    EmbeddingDimensionMismatchError,
    EmbeddingProvider,
    RetrievalError,
    SentenceTransformerEmbeddingProvider,
    VectorStoreUnavailableError,
)

INGESTION_VERSION = "vector-v1"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


_DEFAULT_KB_DOCS: List[Dict[str, str]] = [
    {
        "document_id": "neuroscience_intro",
        "title": "Introduction to Neuroscience",
        "filename": "neuroscience_intro.md",
        "url": "https://example.org/neuroscience-intro",
        "collection": "docs",
        "content": (
            "Neuroscience is the scientific study of the nervous system. "
            "It combines biology, chemistry, and physics to understand "
            "how neurons communicate and how the brain produces behavior. "
            "The field encompasses molecular, cellular, developmental, "
            "functional, and computational approaches to understanding "
            "the brain and nervous system."
        ),
    },
    {
        "document_id": "neurons_synapses",
        "title": "Neurons and Synapses",
        "filename": "neurons_synapses.md",
        "url": "https://example.org/neurons-synapses",
        "collection": "docs",
        "content": (
            "Neurons transmit signals via electrical impulses called "
            "action potentials. Communication between neurons occurs "
            "at synapses through neurotransmitter release. A typical "
            "neuron has dendrites that receive signals, a cell body, "
            "and an axon that transmits signals to other neurons."
        ),
    },
    {
        "document_id": "ai_inference",
        "title": "AI Inference Basics",
        "filename": "ai_inference.md",
        "url": "https://example.org/ai-inference",
        "collection": "docs",
        "content": (
            "AI inference is the process of running a trained model "
            "to make predictions on new data. Adaptive inference routes "
            "different inputs to different computational paths based on "
            "complexity, risk, and budget constraints."
        ),
    },
    {
        "document_id": "quantum_computing",
        "title": "Quantum Computing Overview",
        "filename": "quantum_computing.md",
        "url": "https://example.org/quantum-computing",
        "collection": "docs",
        "content": (
            "Quantum computing uses quantum-mechanical phenomena such as "
            "superposition and entanglement to perform computation. "
            "Unlike classical bits that hold 0 or 1, qubits exist in "
            "coherent superpositions enabling specialized quantum algorithms."
        ),
    },
    {
        "document_id": "neuroroute_architecture",
        "title": "NeuroRoute Adaptive Inference Architecture",
        "filename": "neuroroute_architecture.md",
        "url": "https://example.org/neuroroute-architecture",
        "collection": "docs",
        "content": (
            "NeuroRoute is a self-optimizing AI inference architecture that "
            "estimates complexity and risk separately, generates a bounded DAG "
            "of tools, retrieval, multimodal processors, and model tiers, "
            "verifies evidence, and performs bounded recovery or abstention."
        ),
    },
    {
        "document_id": "prod_error_logs",
        "title": "Application Error Logs (Production)",
        "filename": "prod_error_logs.log",
        "url": "https://logs.internal/api-gateway/2026-12-01",
        "collection": "logs",
        "content": (
            "2026-12-01T10:14:22Z ERROR db.pool: ConnectionTimeoutError after 5000ms "
            "acquiring PostgreSQL connection from pool (active=50/50, waiting=19). "
            "Upstream request /api/orders failed with HTTP 503."
        ),
    },
    {
        "document_id": "db_connection_docs",
        "title": "PostgreSQL Connection Pool Runbook",
        "filename": "db_connection_docs.md",
        "url": "https://docs.internal/runbooks/db-pool-exhaustion",
        "collection": "docs",
        "content": (
            "Root cause for ConnectionTimeoutError with active=50/50 is connection pool exhaustion "
            "under burst traffic or unclosed transactions. Recommended fix: verify idle_in_transaction "
            "timeout, enable PgBouncer transaction pooling, and increase max_pool_size safely."
        ),
    },
]


class VectorDocumentStore:
    """Persistent ChromaDB vector database paired with SQLite document metadata."""

    def __init__(
        self,
        *,
        persist_dir: Optional[str] = None,
        collection_name: Optional[str] = None,
        embedding_provider: Optional[EmbeddingProvider] = None,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        default_top_k: Optional[int] = None,
        min_similarity: Optional[float] = None,
        enforce_model_compatibility: bool = True,
        seed_default_kb: bool = False,
    ) -> None:
        cfg = get_settings()
        self.persist_dir = str(persist_dir or cfg.vector_db_dir)
        self.collection_name = str(collection_name or cfg.vector_collection_name)
        self.chunk_size = int(chunk_size or cfg.rag_chunk_size)
        self.chunk_overlap = int(chunk_overlap if chunk_overlap is not None else cfg.rag_chunk_overlap)
        self.default_top_k = int(default_top_k or cfg.rag_top_k)
        self.min_similarity = float(min_similarity if min_similarity is not None else cfg.rag_min_similarity)
        self.enforce_model_compatibility = enforce_model_compatibility
        self.ingestion_version = INGESTION_VERSION

        self.embedding_provider: EmbeddingProvider = (
            embedding_provider
            if embedding_provider is not None
            else SentenceTransformerEmbeddingProvider(
                model_name=cfg.embedding_model_name,
                device=cfg.embedding_device,
            )
        )

        self._lock = threading.RLock()
        self._client: Any = None
        self._collection: Any = None
        self._meta_conn: Optional[sqlite3.Connection] = None
        self._seeded = False
        self._seed_on_init = seed_default_kb

    def _ensure_meta_db(self) -> sqlite3.Connection:
        if self._meta_conn is not None:
            return self._meta_conn
        try:
            Path(self.persist_dir).mkdir(parents=True, exist_ok=True)
            db_file = Path(self.persist_dir) / "document_registry.sqlite"
            conn = sqlite3.connect(str(db_file), timeout=30.0, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.executescript(
                """
                PRAGMA journal_mode=WAL;
                PRAGMA busy_timeout=5000;
                CREATE TABLE IF NOT EXISTS vector_documents (
                    document_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    title TEXT NOT NULL,
                    url TEXT,
                    mime_type TEXT,
                    collection_tag TEXT NOT NULL,
                    scope TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    embedding_model TEXT NOT NULL,
                    embedding_dim INTEGER NOT NULL,
                    ingestion_version TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    page_count INTEGER NOT NULL,
                    chunk_ids_json TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS vector_collection_info (
                    collection_name TEXT PRIMARY KEY,
                    embedding_model TEXT NOT NULL,
                    embedding_dim INTEGER NOT NULL,
                    ingestion_version TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_vdocs_hash ON vector_documents(content_hash, scope);
                CREATE INDEX IF NOT EXISTS idx_vdocs_scope ON vector_documents(scope, collection_tag);
                """
            )
            conn.commit()
            self._meta_conn = conn
            return conn
        except Exception as exc:
            raise VectorStoreUnavailableError(
                f"Failed to open document metadata store in '{self.persist_dir}': {type(exc).__name__}"
            ) from exc

    def _ensure_chroma_collection(self) -> Any:
        if self._collection is not None:
            return self._collection
        try:
            import chromadb  # type: ignore
        except Exception as exc:
            raise VectorStoreUnavailableError(
                "chromadb package is not available in the current environment."
            ) from exc

        try:
            Path(self.persist_dir).mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=self.persist_dir)
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={
                    "hnsw:space": "cosine",
                    "ingestion_version": self.ingestion_version,
                },
            )
            return self._collection
        except Exception as exc:
            raise VectorStoreUnavailableError(
                f"Failed to initialize ChromaDB collection '{self.collection_name}': {type(exc).__name__}"
            ) from exc

    def _validate_compatibility(self, *, require_embedder: bool = True) -> tuple[int, str]:
        """Validate active embedding dimension and model compatibility with stored collection."""
        conn = self._ensure_meta_db()
        collection = self._ensure_chroma_collection()

        active_model = self.embedding_provider.model_name
        active_dim = 0
        if require_embedder:
            active_dim = self.embedding_provider.dimension
            if active_dim <= 0:
                raise EmbeddingDimensionMismatchError(
                    f"Embedding provider '{active_model}' reported invalid dimension {active_dim}."
                )

        row = conn.execute(
            "SELECT embedding_model, embedding_dim FROM vector_collection_info WHERE collection_name = ?",
            (self.collection_name,),
        ).fetchone()

        stored_count = int(collection.count())
        if row is not None and stored_count > 0:
            stored_dim = int(row["embedding_dim"])
            stored_model = str(row["embedding_model"])
            if require_embedder and stored_dim != active_dim:
                raise EmbeddingDimensionMismatchError(
                    f"Vector dimension mismatch for collection '{self.collection_name}': "
                    f"collection expects {stored_dim}-d vectors ({stored_model}), "
                    f"but active embedder '{active_model}' produces {active_dim}-d."
                )
            if (
                self.enforce_model_compatibility
                and require_embedder
                and stored_model != active_model
            ):
                raise EmbeddingDimensionMismatchError(
                    f"Embedding model incompatibility for collection '{self.collection_name}': "
                    f"collection was indexed with '{stored_model}', active model is '{active_model}'."
                )

        if require_embedder and (row is None or stored_count == 0):
            conn.execute(
                """
                INSERT INTO vector_collection_info
                    (collection_name, embedding_model, embedding_dim, ingestion_version, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(collection_name) DO UPDATE SET
                    embedding_model = excluded.embedding_model,
                    embedding_dim = excluded.embedding_dim,
                    ingestion_version = excluded.ingestion_version,
                    updated_at = excluded.updated_at
                """,
                (self.collection_name, active_model, active_dim, self.ingestion_version, _now_iso()),
            )
            conn.commit()
        return active_dim, active_model

    def ensure_default_kb_seeded(self) -> None:
        """Seed default NeuroRoute corpus idempotently once per store instance."""
        with self._lock:
            if self._seeded:
                return
            self._validate_compatibility(require_embedder=True)
            for doc in _DEFAULT_KB_DOCS:
                self.ingest_document(
                    document_id=doc["document_id"],
                    title=doc["title"],
                    filename=doc["filename"],
                    content=doc["content"],
                    url=doc["url"],
                    collection=doc["collection"],
                    scope="corpus",
                    deduplicate_by_hash=True,
                )
            self._seeded = True

    def _chunks_exist(self, collection: Any, chunk_ids: List[str]) -> bool:
        if not chunk_ids:
            return False
        try:
            got = collection.get(ids=chunk_ids, include=[])
            return len(got.get("ids") or []) == len(chunk_ids)
        except Exception:
            return False

    def ingest_document(
        self,
        *,
        document_id: str,
        title: str,
        content: str,
        filename: Optional[str] = None,
        url: Optional[str] = None,
        mime_type: str = "text/plain",
        timestamp: Optional[str] = None,
        collection: str = "docs",
        scope: str = "corpus",
        pages: Optional[List[Dict[str, Any]]] = None,
        deduplicate_by_hash: bool = True,
    ) -> Dict[str, Any]:
        """Extract/normalize, chunk, embed, and persistently store a document."""
        if not document_id or not str(document_id).strip():
            raise DocumentIngestionError("document_id is required for ingestion.")
        clean_doc_id = str(document_id).strip()
        display_filename = filename or title or clean_doc_id
        doc_title = title or display_filename
        doc_timestamp = timestamp or _now_iso()

        normalized = normalize_document_text(content or "")
        if not normalized and not (pages and any(normalize_document_text(str(p.get("text") or "")) for p in pages)):
            raise DocumentIngestionError(
                f"Document '{display_filename}' contains no extractable non-empty text."
            )
        if not normalized and pages:
            normalized = "\n\n".join(
                normalize_document_text(str(p.get("text") or ""))
                for p in pages
                if normalize_document_text(str(p.get("text") or ""))
            )

        content_hash = compute_content_hash(normalized)

        with self._lock:
            active_dim, active_model = self._validate_compatibility(require_embedder=True)
            conn = self._ensure_meta_db()
            chroma_col = self._ensure_chroma_collection()

            existing_row = conn.execute(
                "SELECT * FROM vector_documents WHERE document_id = ?",
                (clean_doc_id,),
            ).fetchone()

            replaced = False
            if existing_row is not None:
                old_hash = str(existing_row["content_hash"])
                old_model = str(existing_row["embedding_model"])
                old_dim = int(existing_row["embedding_dim"])
                old_scope = str(existing_row["scope"])
                old_chunk_ids = json.loads(existing_row["chunk_ids_json"] or "[]")
                if (
                    old_hash == content_hash
                    and old_model == active_model
                    and old_dim == active_dim
                    and old_scope == scope
                    and self._chunks_exist(chroma_col, old_chunk_ids)
                ):
                    return {
                        "status": "unchanged",
                        "document_id": clean_doc_id,
                        "filename": str(existing_row["filename"]),
                        "title": str(existing_row["title"]),
                        "content_hash": content_hash,
                        "chunk_count": int(existing_row["chunk_count"]),
                        "page_count": int(existing_row["page_count"]),
                        "embedding_model": active_model,
                        "embedding_dim": active_dim,
                        "ingestion_version": self.ingestion_version,
                        "deduplicated": True,
                        "reembedded": False,
                        "replaced": False,
                        "chunk_ids": old_chunk_ids,
                    }

                # Replacement: purge old vectors before upserting new chunks so zero stale vectors remain
                try:
                    if old_chunk_ids:
                        chroma_col.delete(ids=old_chunk_ids)
                    chroma_col.delete(where={"document_id": clean_doc_id})
                except Exception as exc:
                    raise VectorStoreUnavailableError(
                        f"Failed to remove stale vectors while replacing '{clean_doc_id}': {type(exc).__name__}"
                    ) from exc
                replaced = True
            elif deduplicate_by_hash:
                dup_row = conn.execute(
                    """
                    SELECT * FROM vector_documents
                    WHERE content_hash = ? AND scope = ? AND embedding_model = ? AND embedding_dim = ?
                    LIMIT 1
                    """,
                    (content_hash, scope, active_model, active_dim),
                ).fetchone()
                if dup_row is not None:
                    dup_chunk_ids = json.loads(dup_row["chunk_ids_json"] or "[]")
                    if self._chunks_exist(chroma_col, dup_chunk_ids):
                        return {
                            "status": "duplicate",
                            "document_id": str(dup_row["document_id"]),
                            "requested_document_id": clean_doc_id,
                            "filename": str(dup_row["filename"]),
                            "title": str(dup_row["title"]),
                            "content_hash": content_hash,
                            "chunk_count": int(dup_row["chunk_count"]),
                            "page_count": int(dup_row["page_count"]),
                            "embedding_model": active_model,
                            "embedding_dim": active_dim,
                            "ingestion_version": self.ingestion_version,
                            "deduplicated": True,
                            "reembedded": False,
                            "replaced": False,
                            "chunk_ids": dup_chunk_ids,
                        }

            chunks = chunk_document(
                document_id=clean_doc_id,
                title=doc_title,
                content=normalized,
                url=url,
                chunk_size=self.chunk_size,
                overlap=self.chunk_overlap,
                filename=display_filename,
                pages=pages,
            )
            if not chunks:
                raise DocumentIngestionError(
                    f"Chunking produced 0 chunks for '{display_filename}'."
                )

            texts = [c["text"] for c in chunks]
            vectors = self.embedding_provider.embed_documents(texts)
            if len(vectors) != len(chunks):
                raise EmbeddingModelUnavailableError(
                    f"Embedding count mismatch: expected {len(chunks)}, got {len(vectors)}."
                )
            for vec in vectors:
                if len(vec) != active_dim:
                    raise EmbeddingDimensionMismatchError(
                        f"Expected {active_dim}-d embedding vector, received {len(vec)}-d."
                    )

            chunk_ids = [str(c["chunk_id"]) for c in chunks]
            metadatas: List[Dict[str, Any]] = []
            for c in chunks:
                page_val = c.get("page_number")
                metadatas.append(
                    {
                        "document_id": clean_doc_id,
                        "chunk_id": str(c["chunk_id"]),
                        "filename": str(c.get("filename") or display_filename),
                        "source_title": str(c.get("source_title") or doc_title),
                        "source_url": str(url or ""),
                        "mime_type": str(mime_type or "text/plain"),
                        "collection_tag": str(collection or "docs"),
                        "scope": str(scope or "corpus"),
                        "page_number": int(page_val) if page_val is not None else -1,
                        "chunk_position": int(c.get("chunk_position", 0)),
                        "start_char": int(c.get("start_char", 0)),
                        "end_char": int(c.get("end_char", 0)),
                        "content_hash": str(c.get("content_hash") or content_hash),
                        "embedding_model": active_model,
                        "embedding_dim": active_dim,
                        "ingestion_version": self.ingestion_version,
                        "timestamp": doc_timestamp,
                    }
                )

            try:
                chroma_col.upsert(
                    ids=chunk_ids,
                    embeddings=vectors,
                    documents=texts,
                    metadatas=metadatas,
                )
            except Exception as exc:
                raise VectorStoreUnavailableError(
                    f"ChromaDB upsert failed for '{clean_doc_id}': {type(exc).__name__}"
                ) from exc

            now_ts = _now_iso()
            created_at = str(existing_row["created_at"]) if existing_row is not None else now_ts
            page_count = len(pages) if pages else 0
            conn.execute(
                """
                INSERT INTO vector_documents (
                    document_id, filename, title, url, mime_type, collection_tag, scope,
                    content_hash, embedding_model, embedding_dim, ingestion_version,
                    chunk_count, page_count, chunk_ids_json, timestamp, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(document_id) DO UPDATE SET
                    filename = excluded.filename,
                    title = excluded.title,
                    url = excluded.url,
                    mime_type = excluded.mime_type,
                    collection_tag = excluded.collection_tag,
                    scope = excluded.scope,
                    content_hash = excluded.content_hash,
                    embedding_model = excluded.embedding_model,
                    embedding_dim = excluded.embedding_dim,
                    ingestion_version = excluded.ingestion_version,
                    chunk_count = excluded.chunk_count,
                    page_count = excluded.page_count,
                    chunk_ids_json = excluded.chunk_ids_json,
                    timestamp = excluded.timestamp,
                    updated_at = excluded.updated_at
                """,
                (
                    clean_doc_id,
                    display_filename,
                    doc_title,
                    url,
                    mime_type,
                    str(collection or "docs"),
                    str(scope or "corpus"),
                    content_hash,
                    active_model,
                    active_dim,
                    self.ingestion_version,
                    len(chunks),
                    page_count,
                    json.dumps(chunk_ids),
                    doc_timestamp,
                    created_at,
                    now_ts,
                ),
            )
            conn.commit()

            return {
                "status": "replaced" if replaced else "ingested",
                "document_id": clean_doc_id,
                "filename": display_filename,
                "title": doc_title,
                "content_hash": content_hash,
                "chunk_count": len(chunks),
                "page_count": page_count,
                "embedding_model": active_model,
                "embedding_dim": active_dim,
                "ingestion_version": self.ingestion_version,
                "deduplicated": False,
                "reembedded": True,
                "replaced": replaced,
                "chunk_ids": chunk_ids,
            }

    def delete_document(self, document_id: str) -> Dict[str, Any]:
        """Delete a document's vectors from ChromaDB and metadata from SQLite."""
        clean_id = str(document_id or "").strip()
        if not clean_id:
            return {"deleted": False, "document_id": clean_id, "removed_chunks": 0}

        with self._lock:
            conn = self._ensure_meta_db()
            chroma_col = self._ensure_chroma_collection()

            existing = conn.execute(
                "SELECT chunk_ids_json FROM vector_documents WHERE document_id = ?",
                (clean_id,),
            ).fetchone()
            chunk_ids = json.loads(existing["chunk_ids_json"] or "[]") if existing else []

            try:
                got = chroma_col.get(where={"document_id": clean_id}, include=[])
                found_ids = list(got.get("ids") or [])
                to_delete = list(dict.fromkeys([*chunk_ids, *found_ids]))
                if to_delete:
                    chroma_col.delete(ids=to_delete)
            except Exception as exc:
                raise VectorStoreUnavailableError(
                    f"Failed to delete vectors for '{clean_id}': {type(exc).__name__}"
                ) from exc

            cur = conn.execute(
                "DELETE FROM vector_documents WHERE document_id = ?",
                (clean_id,),
            )
            conn.commit()
            deleted = bool(cur.rowcount > 0 or found_ids)
            return {
                "deleted": deleted,
                "document_id": clean_id,
                "removed_chunks": len(to_delete) if existing or found_ids else 0,
            }

    def list_documents(self, *, scope: Optional[str] = None) -> List[Dict[str, Any]]:
        """List persisted document metadata records."""
        with self._lock:
            conn = self._ensure_meta_db()
            if scope:
                rows = conn.execute(
                    "SELECT * FROM vector_documents WHERE scope = ? ORDER BY updated_at DESC",
                    (scope,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM vector_documents ORDER BY updated_at DESC"
                ).fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                out.append(
                    {
                        "document_id": r["document_id"],
                        "filename": r["filename"],
                        "title": r["title"],
                        "url": r["url"],
                        "mime_type": r["mime_type"],
                        "collection": r["collection_tag"],
                        "scope": r["scope"],
                        "content_hash": r["content_hash"],
                        "embedding_model": r["embedding_model"],
                        "embedding_dim": r["embedding_dim"],
                        "ingestion_version": r["ingestion_version"],
                        "chunk_count": r["chunk_count"],
                        "page_count": r["page_count"],
                        "timestamp": r["timestamp"],
                        "created_at": r["created_at"],
                        "updated_at": r["updated_at"],
                    }
                )
            return out

    def get_document(self, document_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            conn = self._ensure_meta_db()
            r = conn.execute(
                "SELECT * FROM vector_documents WHERE document_id = ?",
                (document_id,),
            ).fetchone()
            if r is None:
                return None
            return {
                "document_id": r["document_id"],
                "filename": r["filename"],
                "title": r["title"],
                "url": r["url"],
                "mime_type": r["mime_type"],
                "collection": r["collection_tag"],
                "scope": r["scope"],
                "content_hash": r["content_hash"],
                "embedding_model": r["embedding_model"],
                "embedding_dim": r["embedding_dim"],
                "ingestion_version": r["ingestion_version"],
                "chunk_count": r["chunk_count"],
                "page_count": r["page_count"],
                "chunk_ids": json.loads(r["chunk_ids_json"] or "[]"),
                "timestamp": r["timestamp"],
                "created_at": r["created_at"],
                "updated_at": r["updated_at"],
            }

    def stats(self) -> Dict[str, Any]:
        """Inspect current ChromaDB vector count and document metadata summary."""
        with self._lock:
            conn = self._ensure_meta_db()
            chroma_col = self._ensure_chroma_collection()
            doc_count = conn.execute("SELECT COUNT(*) FROM vector_documents").fetchone()[0]
            col_row = conn.execute(
                "SELECT * FROM vector_collection_info WHERE collection_name = ?",
                (self.collection_name,),
            ).fetchone()
            return {
                "backend": "chromadb",
                "persist_dir": self.persist_dir,
                "collection_name": self.collection_name,
                "vector_count": int(chroma_col.count()),
                "document_count": int(doc_count),
                "embedding_model": (
                    str(col_row["embedding_model"])
                    if col_row is not None
                    else self.embedding_provider.model_name
                ),
                "embedding_dim": int(col_row["embedding_dim"]) if col_row is not None else None,
                "ingestion_version": self.ingestion_version,
            }

    def retrieve(
        self,
        query: str,
        *,
        top_k: Optional[int] = None,
        min_similarity: Optional[float] = None,
        collection: Optional[str] = None,
        scope: Optional[str] = None,
        document_ids: Optional[List[str]] = None,
        metadata_filter: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Semantic vector similarity search backed by ChromaDB."""
        start = time.monotonic()
        if not query or not query.strip():
            return {
                "passages": [],
                "sources": [],
                "usage": {"passages_retrieved": 0},
                "provider": "chromadb",
                "model": f"chromadb/{self.embedding_provider.model_name}",
                "duration_ms": int((time.monotonic() - start) * 1000),
                "cost_basis": "estimated",
                "cost_usd": 0.0,
                "empty_query": True,
            }

        k = min(20, max(1, int(top_k or self.default_top_k)))
        with self._lock:
            if self._seed_on_init and not self._seeded:
                self.ensure_default_kb_seeded()
            active_dim, active_model = self._validate_compatibility(require_embedder=True)
            chroma_col = self._ensure_chroma_collection()

            clauses: List[Dict[str, Any]] = []
            if collection in ("logs", "docs"):
                clauses.append({"collection_tag": collection})
            if scope:
                clauses.append({"scope": scope})
            if document_ids:
                clean_ids = [str(d) for d in document_ids if d]
                if len(clean_ids) == 1:
                    clauses.append({"document_id": clean_ids[0]})
                elif len(clean_ids) > 1:
                    clauses.append({"document_id": {"$in": clean_ids}})
            if metadata_filter:
                for mk, mv in metadata_filter.items():
                    if mv is not None:
                        clauses.append({mk: mv})

            where_filter: Optional[Dict[str, Any]] = None
            if len(clauses) == 1:
                where_filter = clauses[0]
            elif len(clauses) > 1:
                where_filter = {"$and": clauses}

            total_count = int(chroma_col.count())
            if total_count == 0:
                return {
                    "passages": [],
                    "sources": [],
                    "usage": {"passages_retrieved": 0},
                    "provider": "chromadb",
                    "model": f"chromadb/{active_model}",
                    "duration_ms": int((time.monotonic() - start) * 1000),
                    "cost_basis": "estimated",
                    "cost_usd": 0.0,
                }

            if where_filter is not None:
                try:
                    matching = chroma_col.get(where=where_filter, include=[])
                    match_count = len(matching.get("ids") or [])
                except Exception as exc:
                    raise VectorStoreUnavailableError(
                        f"Vector metadata filter query failed: {type(exc).__name__}"
                    ) from exc
                if match_count == 0:
                    return {
                        "passages": [],
                        "sources": [],
                        "usage": {"passages_retrieved": 0},
                        "provider": "chromadb",
                        "model": f"chromadb/{active_model}",
                        "duration_ms": int((time.monotonic() - start) * 1000),
                        "cost_basis": "estimated",
                        "cost_usd": 0.0,
                    }
                n_results = min(k, match_count)
            else:
                n_results = min(k, total_count)

            q_vec = self.embedding_provider.embed_query(query)
            if len(q_vec) != active_dim:
                raise EmbeddingDimensionMismatchError(
                    f"Query embedding dimension {len(q_vec)} does not match collection dimension {active_dim}."
                )

            try:
                res = chroma_col.query(
                    query_embeddings=[q_vec],
                    n_results=n_results,
                    where=where_filter,
                    include=["documents", "metadatas", "distances"],
                )
            except Exception as exc:
                raise VectorStoreUnavailableError(
                    f"ChromaDB similarity query failed: {type(exc).__name__}"
                ) from exc

            ids_list = (res.get("ids") or [[]])[0]
            docs_list = (res.get("documents") or [[]])[0]
            metas_list = (res.get("metadatas") or [[]])[0]
            dists_list = (res.get("distances") or [[]])[0]

            # Guard against HNSW low-selectivity filtered recall drops when a small filtered subset
            # (e.g. scope="corpus" or isolated run docs) lives inside a larger Chroma collection.
            if (
                where_filter is not None
                and match_count > 0
                and (
                    len(ids_list) < n_results
                    or (match_count <= 250 and total_count > max(match_count * 4, 50))
                )
            ):
                exact_rows = chroma_col.get(
                    where=where_filter,
                    include=["documents", "metadatas", "embeddings"],
                )
                ex_ids = exact_rows.get("ids") or []
                ex_docs = exact_rows.get("documents") or []
                ex_metas = exact_rows.get("metadatas") or []
                ex_embs = exact_rows.get("embeddings")
                if ex_embs is None:
                    ex_embs = []
                q_norm = math.sqrt(sum(float(x) * float(x) for x in q_vec)) or 1.0
                scored: List[tuple[float, str, str, Dict[str, Any]]] = []
                for idx_e, eid in enumerate(ex_ids):
                    emb = ex_embs[idx_e] if idx_e < len(ex_embs) else None
                    if emb is None or len(emb) != len(q_vec):
                        continue
                    v_norm = math.sqrt(sum(float(x) * float(x) for x in emb)) or 1.0
                    dot = sum(float(a) * float(b) for a, b in zip(q_vec, emb))
                    cos_dist = 1.0 - (dot / (q_norm * v_norm))
                    doc_s = str(ex_docs[idx_e] or "") if idx_e < len(ex_docs) else ""
                    meta_s = dict(ex_metas[idx_e] or {}) if idx_e < len(ex_metas) else {}
                    scored.append((cos_dist, str(eid), doc_s, meta_s))
                if scored:
                    scored.sort(key=lambda item: item[0])
                    top_exact = scored[:n_results]
                    ids_list = [item[1] for item in top_exact]
                    docs_list = [item[2] for item in top_exact]
                    metas_list = [item[3] for item in top_exact]
                    dists_list = [item[0] for item in top_exact]

        effective_min_sim = (
            float(min_similarity)
            if min_similarity is not None
            else (0.0 if document_ids else self.min_similarity)
        )

        passages: List[Dict[str, Any]] = []
        sources_by_id: Dict[str, Dict[str, Any]] = {}

        for rank_idx, chunk_id in enumerate(ids_list, start=1):
            doc_text = str(docs_list[rank_idx - 1] or "") if rank_idx - 1 < len(docs_list) else ""
            meta = dict(metas_list[rank_idx - 1] or {}) if rank_idx - 1 < len(metas_list) else {}
            distance = (
                float(dists_list[rank_idx - 1])
                if rank_idx - 1 < len(dists_list) and dists_list[rank_idx - 1] is not None
                else 1.0
            )
            cosine_similarity = round(max(0.0, min(1.0, 1.0 - distance)), 4)
            if cosine_similarity < effective_min_sim:
                continue

            source_id = str(meta.get("document_id") or chunk_id)
            title = str(meta.get("source_title") or source_id)
            filename = str(meta.get("filename") or title)
            url_val = str(meta.get("source_url") or "") or None
            raw_page = meta.get("page_number")
            page_number = int(raw_page) if isinstance(raw_page, (int, float)) and int(raw_page) > 0 else None
            chunk_pos = int(meta.get("chunk_position") or 0)
            timestamp = str(meta.get("timestamp") or _now_iso())

            passages.append(
                {
                    "chunk_id": str(meta.get("chunk_id") or chunk_id),
                    "source_id": source_id,
                    "source_title": title,
                    "filename": filename,
                    "source_url": url_val,
                    "page_number": page_number,
                    "chunk_position": chunk_pos,
                    "content_hash": meta.get("content_hash"),
                    "embedding_model": meta.get("embedding_model") or active_model,
                    "snippet": doc_text[:600],
                    "text": doc_text,
                    "vector_distance": round(distance, 4),
                    "similarity_score": cosine_similarity,
                    # Preserved alias for downstream sorting; explicitly flagged as uncalibrated
                    "relevance_score": cosine_similarity,
                    "similarity_metric": "cosine_similarity",
                    "score_is_calibrated_probability": False,
                    "rank": rank_idx,
                }
            )

            src_entry = sources_by_id.get(source_id)
            if src_entry is None:
                sources_by_id[source_id] = {
                    "source_id": source_id,
                    "title": title,
                    "filename": filename,
                    "url": url_val,
                    "timestamp": timestamp,
                    "page_numbers": [page_number] if page_number is not None else [],
                    "chunk_ids": [str(meta.get("chunk_id") or chunk_id)],
                }
            else:
                if page_number is not None and page_number not in src_entry["page_numbers"]:
                    src_entry["page_numbers"].append(page_number)
                cid = str(meta.get("chunk_id") or chunk_id)
                if cid not in src_entry["chunk_ids"]:
                    src_entry["chunk_ids"].append(cid)

        duration_ms = int((time.monotonic() - start) * 1000)
        return {
            "passages": passages,
            "sources": list(sources_by_id.values()),
            "usage": {"passages_retrieved": len(passages)},
            "provider": "chromadb",
            "model": f"chromadb/{active_model}",
            "embedding_dim": active_dim,
            "collection_name": self.collection_name,
            "duration_ms": duration_ms,
            "cost_basis": "estimated",
            "cost_usd": 0.0,
        }

    def close(self) -> None:
        with self._lock:
            if self._meta_conn is not None:
                self._meta_conn.close()
                self._meta_conn = None
            self._collection = None
            self._client = None


_DEFAULT_STORE_LOCK = threading.RLock()
_DEFAULT_VECTOR_STORE: Optional[VectorDocumentStore] = None


def get_default_vector_store(*, seed_kb: bool = True) -> VectorDocumentStore:
    """Return process-wide configured persistent ChromaDB document store."""
    global _DEFAULT_VECTOR_STORE
    with _DEFAULT_STORE_LOCK:
        cfg = get_settings()
        if (
            _DEFAULT_VECTOR_STORE is None
            or _DEFAULT_VECTOR_STORE.persist_dir != cfg.vector_db_dir
            or _DEFAULT_VECTOR_STORE.collection_name != cfg.vector_collection_name
            or _DEFAULT_VECTOR_STORE.embedding_provider.model_name != cfg.embedding_model_name
        ):
            if _DEFAULT_VECTOR_STORE is not None:
                _DEFAULT_VECTOR_STORE.close()
            _DEFAULT_VECTOR_STORE = VectorDocumentStore(
                persist_dir=cfg.vector_db_dir,
                collection_name=cfg.vector_collection_name,
                chunk_size=cfg.rag_chunk_size,
                chunk_overlap=cfg.rag_chunk_overlap,
                default_top_k=cfg.rag_top_k,
                seed_default_kb=seed_kb,
            )
        if seed_kb:
            _DEFAULT_VECTOR_STORE.ensure_default_kb_seeded()
        return _DEFAULT_VECTOR_STORE


def reset_default_vector_store() -> None:
    """Close and reset the singleton default store (primarily for tests)."""
    global _DEFAULT_VECTOR_STORE
    with _DEFAULT_STORE_LOCK:
        if _DEFAULT_VECTOR_STORE is not None:
            _DEFAULT_VECTOR_STORE.close()
            _DEFAULT_VECTOR_STORE = None
