"""Semantic vector retrieval adapter backed by persistent ChromaDB + dense embeddings."""

from __future__ import annotations

import asyncio
import time
from typing import Any, Dict, List, Optional

from api.app.adapters.base import (
    AdapterResult,
    ComponentSpec,
    ModelAdapter,
    registry as _registry,
)
from api.app.config import get_settings, redact_secrets
from api.app.retrieval.embeddings import RetrievalError
from api.app.retrieval.evidence_gate import assess_evidence_quality
from api.app.retrieval.vector_store import VectorDocumentStore, get_default_vector_store
from packages.shared_schemas.schemas import NodeResult, ResearchEvidenceContract


class VectorRetrievalAdapter(ModelAdapter):
    """Semantic retrieval adapter backed by ChromaDB and dense sentence embeddings."""

    def __init__(
        self,
        name: str = "vector-retrieval",
        *,
        vector_store: Optional[VectorDocumentStore] = None,
    ) -> None:
        super().__init__(name=name, tier="lightweight")
        self._vector_store = vector_store
        _registry.register(name, self)

    def _resolve_store(self, *, seed_kb: bool = True) -> VectorDocumentStore:
        if self._vector_store is not None:
            return self._vector_store
        return get_default_vector_store(seed_kb=seed_kb)

    def health_check(self) -> bool:
        try:
            store = self._resolve_store(seed_kb=False)
            return store.embedding_provider.health_check()
        except Exception:
            return False

    def describe(self) -> ComponentSpec:
        cfg = get_settings()
        return ComponentSpec(
            component_id=self.name,
            component_type="retrieval",
            capabilities=[
                "semantic_vector_retrieval",
                "chromadb_persistent_store",
                "uploaded_doc_search",
                "source_provenance",
            ],
            input_schema={
                "query": "str",
                "collection": "optional[logs|docs]",
                "top_k": "optional[int]",
                "document_ids": "optional[list[str]]",
                "uploaded_docs": "list[dict]",
            },
            output_schema={
                "text": "str",
                "passages": "list[dict]",
                "sources": "list[dict]",
                "similarity_metric": "str",
            },
            provider="chromadb",
            model=f"chromadb/{cfg.embedding_model_name}",
            tier=self.tier,
            available=True,
            is_mock=False,
            timeout_ms=8000,
            max_retries=1,
            estimated_cost_usd=0.0005,
            estimated_latency_ms=120,
        )

    async def generate(
        self, request: Dict[str, Any], model_config: Dict[str, Any]
    ) -> AdapterResult:
        """Execute semantic vector search over persistent corpus or scoped uploaded docs."""
        start = time.monotonic()
        await asyncio.sleep(0.001)
        cfg = get_settings()

        query = str(request.get("query") or request.get("prompt") or "")
        top_k = int(request.get("top_k") or cfg.rag_top_k)
        collection = request.get("collection")
        document_ids = request.get("document_ids")
        uploaded_docs = request.get("uploaded_docs") or []
        run_id = str(request.get("run_id") or "")

        try:
            if uploaded_docs:
                # Ingest uploaded documents into persistent ChromaDB under an isolated run scope
                # (unless a test explicitly injected a dedicated vector store without run_id isolation).
                store = self._resolve_store(seed_kb=False)
                upload_scope = f"run:{run_id}" if run_id else "upload_ephemeral"
                scoped_doc_ids: List[str] = []
                for doc in uploaded_docs:
                    if not isinstance(doc, dict):
                        continue
                    content = str(doc.get("content") or "")
                    pages = doc.get("pages") if isinstance(doc.get("pages"), list) else None
                    if not content.strip() and not pages:
                        continue
                    raw_id = str(doc.get("document_id") or "uploaded_doc")
                    scoped_id = f"{upload_scope}:{raw_id}"
                    store.ingest_document(
                        document_id=scoped_id,
                        title=str(doc.get("title") or raw_id),
                        filename=str(doc.get("filename") or doc.get("title") or raw_id),
                        content=content,
                        url=doc.get("url"),
                        mime_type=str(doc.get("mime_type") or "text/plain"),
                        timestamp=doc.get("timestamp"),
                        collection=collection or "docs",
                        scope=upload_scope,
                        pages=pages,
                        deduplicate_by_hash=False,
                    )
                    scoped_doc_ids.append(scoped_id)

                result = store.retrieve(
                    query,
                    top_k=top_k,
                    collection=collection,
                    scope=upload_scope,
                    document_ids=scoped_doc_ids or None,
                )
                # Normalize scoped document IDs back to caller document_ids for upstream evidence_gate
                passages = []
                prefix = f"{upload_scope}:"
                for p in result.get("passages", []):
                    pc = dict(p)
                    if str(pc.get("source_id", "")).startswith(prefix):
                        pc["source_id"] = str(pc["source_id"])[len(prefix) :]
                    passages.append(pc)
                sources = []
                for s in result.get("sources", []):
                    sc = dict(s)
                    if str(sc.get("source_id", "")).startswith(prefix):
                        sc["source_id"] = str(sc["source_id"])[len(prefix) :]
                    sources.append(sc)
            else:
                store = self._resolve_store(seed_kb=True)
                result = store.retrieve(
                    query,
                    top_k=top_k,
                    collection=collection,
                    scope=request.get("scope") or ("corpus" if self._vector_store is None else None),
                    document_ids=document_ids,
                )
                passages = list(result.get("passages", []))
                sources = list(result.get("sources", []))
        except RetrievalError as exc:
            # Explicit failure per Phase 2 policy: NEVER silently fall back to TF-IDF!
            duration_ms = int((time.monotonic() - start) * 1000)
            safe_msg = redact_secrets(str(exc))
            return AdapterResult(
                output=f"Vector retrieval failed ({exc.code}): {safe_msg}",
                provider="chromadb",
                model=f"chromadb/{cfg.embedding_model_name}",
                tier=self.tier,
                usage={"passages_retrieved": 0},
                cost_usd=None,
                cost_basis="unavailable",
                duration_ms=duration_ms,
                metadata={
                    "provider_error": True,
                    "retrieval_error": True,
                    "error_code": exc.code,
                    "retryable": exc.retryable,
                    "corrective_action": (
                        "Verify configured embedding model and persistent ChromaDB storage directory; "
                        "silent TF-IDF fallback is disabled."
                    ),
                },
            )

        raw_passages = list(passages)
        raw_sources = list(sources)
        assessment = assess_evidence_quality(
            query=query,
            passages=raw_passages,
            sources=raw_sources,
            target_entities=request.get("target_entities"),
            required_dimensions=request.get("required_dimensions"),
            freshness_needed=bool(request.get("freshness_needed", False)),
            uploaded_docs=uploaded_docs,
        )
        quality = assessment["quality"]
        passages = list(assessment["relevant_passages"])
        sources = list(assessment["relevant_sources"])

        if passages:
            parts = []
            for p in passages:
                page_str = f" p.{p['page_number']}" if p.get("page_number") else ""
                chunk_str = f" {p['chunk_id']}" if p.get("chunk_id") else ""
                parts.append(f"[{p['source_title']}{page_str}{chunk_str}] {p['snippet']}")
            if assessment["conflicts"]:
                parts.append(
                    "CONFLICTING EVIDENCE DETECTED: "
                    + "; ".join(c["detail"] for c in assessment["conflicts"])
                )
            if assessment["missing_dimensions"]:
                parts.append(
                    "MISSING DIMENSIONS IN RETRIEVED EVIDENCE: "
                    + ", ".join(assessment["missing_dimensions"])
                )
            output = "\n\n".join(parts)
        elif quality == "irrelevant":
            output = (
                "Retrieved passages were rejected because they are irrelevant to the target entities "
                f"({', '.join(assessment['missing_entities'][:5])}); no supporting evidence found."
            )
        else:
            output = "No relevant passages found."

        contract_coverage = (
            "sufficient"
            if quality == "sufficient"
            else ("empty" if quality in ("empty", "irrelevant") else "partial")
        )
        findings = ResearchEvidenceContract(
            passages=passages,
            sources=sources,
            coverage=contract_coverage,  # type: ignore[arg-type]
            live_web_search_executed=False,
            collection=collection,
        )

        duration_ms = max(result.get("duration_ms", 0), int((time.monotonic() - start) * 1000))
        return AdapterResult(
            output=output,
            provider=result.get("provider", "chromadb"),
            model=result.get("model", f"chromadb/{cfg.embedding_model_name}"),
            tier=self.tier,
            usage={"passages_retrieved": len(passages)},
            cost_usd=0.0005,
            cost_basis="estimated",
            duration_ms=duration_ms,
            metadata={
                "role": "research",
                "passages": passages,
                "sources": sources,
                "passages_retrieved": len(passages),
                "research_coverage": quality,
                "evidence_quality": quality,
                "similarity_metric": "cosine_similarity",
                "score_is_calibrated_probability": False,
                "collection_name": result.get("collection_name"),
                "embedding_dim": result.get("embedding_dim"),
                "evidence_assessment": {
                    "quality": quality,
                    "matched_entities": assessment["matched_entities"],
                    "missing_entities": assessment["missing_entities"],
                    "covered_dimensions": assessment["covered_dimensions"],
                    "missing_dimensions": assessment["missing_dimensions"],
                    "conflicts": assessment["conflicts"],
                    "freshness_stale": assessment["freshness_stale"],
                    "freshness_notes": assessment["freshness_notes"],
                    "rejected_source_ids": [
                        s.get("source_id") for s in assessment["rejected_sources"] if isinstance(s, dict)
                    ],
                },
                "live_web_search_executed": False,
                "research_findings": findings.model_dump(),
            },
        )


# Preserve public class name alias for existing imports
RetrievalAdapter = VectorRetrievalAdapter


def node_result_from_retrieval(node_id: str, result: AdapterResult) -> NodeResult:
    return result.to_node_result(node_id)
