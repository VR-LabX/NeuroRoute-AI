"""Document ingestion, semantic vector search, listing, and deletion endpoints."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

from api.app.config import redact_secrets
from api.app.gateway import GatewayError, validate_and_process_files
from api.app.retrieval.embeddings import RetrievalError
from api.app.retrieval.vector_store import get_default_vector_store

router = APIRouter(prefix="/api/documents", tags=["documents"])


class DocumentIngestRequest(BaseModel):
    files: List[Dict[str, Any]] = Field(default_factory=list, min_length=1)
    collection: str = Field(default="docs", pattern="^(docs|logs)$")
    deduplicate_by_hash: bool = True


class DocumentSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000)
    top_k: int = Field(default=4, ge=1, le=20)
    collection: Optional[str] = Field(default=None, pattern="^(docs|logs)$")
    document_ids: Optional[List[str]] = None


def _stable_corpus_doc_id(filename: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_]+", "_", filename).strip("_").lower()
    return f"doc_{slug or 'uploaded'}"


@router.get("", response_model=Dict[str, Any])
async def list_documents() -> Dict[str, Any]:
    """List persistently stored corpus documents and ChromaDB collection statistics."""
    try:
        store = get_default_vector_store(seed_kb=True)
        return {
            "stats": store.stats(),
            "documents": store.list_documents(scope="corpus"),
        }
    except RetrievalError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"{exc.code}: {redact_secrets(str(exc))}",
        ) from exc


@router.post("/ingest", response_model=Dict[str, Any])
async def ingest_documents(req: DocumentIngestRequest) -> Dict[str, Any]:
    """Validate uploaded documents, extract/normalize text, embed chunks, and persist in ChromaDB."""
    try:
        sanitized_meta, extracted_docs = validate_and_process_files(req.files)
    except GatewayError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=redact_secrets(str(exc)),
        ) from exc

    if not extracted_docs:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Uploaded files contained no extractable non-empty text for vector ingestion.",
        )

    try:
        store = get_default_vector_store(seed_kb=True)
        results: List[Dict[str, Any]] = []
        for doc in extracted_docs:
            filename = str(doc.get("filename") or doc.get("title") or "document")
            stable_id = _stable_corpus_doc_id(filename)
            ingested = store.ingest_document(
                document_id=stable_id,
                title=str(doc.get("title") or filename),
                filename=filename,
                content=str(doc.get("content") or ""),
                url=doc.get("url"),
                mime_type=str(doc.get("mime_type") or "text/plain"),
                collection=req.collection,
                scope="corpus",
                pages=doc.get("pages") if isinstance(doc.get("pages"), list) else None,
                deduplicate_by_hash=req.deduplicate_by_hash,
            )
            results.append(ingested)
        return {
            "status": "ok",
            "files": sanitized_meta,
            "ingested": results,
            "stats": store.stats(),
        }
    except RetrievalError as exc:
        http_code = (
            status.HTTP_422_UNPROCESSABLE_ENTITY
            if exc.code == "document_ingestion_error"
            else status.HTTP_503_SERVICE_UNAVAILABLE
        )
        raise HTTPException(
            status_code=http_code,
            detail=f"{exc.code}: {redact_secrets(str(exc))}",
        ) from exc


@router.post("/search", response_model=Dict[str, Any])
async def search_documents(req: DocumentSearchRequest) -> Dict[str, Any]:
    """Run semantic similarity search against the persistent ChromaDB vector index."""
    try:
        store = get_default_vector_store(seed_kb=True)
        return store.retrieve(
            req.query,
            top_k=req.top_k,
            collection=req.collection,
            scope="corpus",
            document_ids=req.document_ids,
        )
    except RetrievalError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"{exc.code}: {redact_secrets(str(exc))}",
        ) from exc


@router.delete("/{document_id}", response_model=Dict[str, Any])
async def delete_document(document_id: str) -> Dict[str, Any]:
    """Delete a persisted document's vectors from ChromaDB and its metadata row."""
    try:
        store = get_default_vector_store(seed_kb=False)
        res = store.delete_document(document_id)
        if not res.get("deleted"):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Document '{document_id}' was not found in the vector store.",
            )
        return {**res, "stats": store.stats()}
    except HTTPException:
        raise
    except RetrievalError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"{exc.code}: {redact_secrets(str(exc))}",
        ) from exc
