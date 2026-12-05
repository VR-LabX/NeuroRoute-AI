"""Embedding providers and typed retrieval errors for vector RAG."""

from __future__ import annotations

import logging
import math
import os
import threading
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


class RetrievalError(RuntimeError):
    """Typed base error for document ingestion, embedding, and vector retrieval."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "retrieval_error",
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.retryable = retryable


class EmbeddingModelUnavailableError(RetrievalError):
    """Raised when the configured embedding model cannot be loaded or invoked."""

    def __init__(self, message: str) -> None:
        super().__init__(
            message,
            code="embedding_model_unavailable",
            retryable=False,
        )


class EmbeddingDimensionMismatchError(RetrievalError):
    """Raised when collection embedding dimensions do not match the active model."""

    def __init__(self, message: str) -> None:
        super().__init__(
            message,
            code="embedding_dimension_mismatch",
            retryable=False,
        )


class VectorStoreUnavailableError(RetrievalError):
    """Raised when the persistent vector database cannot be opened or queried."""

    def __init__(self, message: str, *, retryable: bool = True) -> None:
        super().__init__(
            message,
            code="vector_store_unavailable",
            retryable=retryable,
        )


class DocumentIngestionError(RetrievalError):
    """Raised when document extraction, chunking, or persistence fails."""

    def __init__(self, message: str) -> None:
        super().__init__(
            message,
            code="document_ingestion_error",
            retryable=False,
        )


def l2_normalize(vector: List[float]) -> List[float]:
    """L2-normalize a dense vector cleanly for cosine similarity."""
    norm = math.sqrt(sum(float(v) * float(v) for v in vector))
    if norm <= 0.0:
        return [0.0 for _ in vector]
    return [float(v) / norm for v in vector]


class EmbeddingProvider:
    """Abstract interface for dense text embedding generation."""

    model_name: str = "unknown"

    @property
    def dimension(self) -> int:
        raise NotImplementedError

    def health_check(self) -> bool:
        return False

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        raise NotImplementedError

    def embed_query(self, query: str) -> List[float]:
        if not query or not query.strip():
            raise RetrievalError("Cannot embed an empty query.", code="empty_query")
        vectors = self.embed_documents([query])
        if not vectors or not vectors[0]:
            raise EmbeddingModelUnavailableError(
                f"Embedding model '{self.model_name}' returned an empty query vector."
            )
        return vectors[0]


class OnnxMiniLMEmbeddingProvider(EmbeddingProvider):
    """Lightweight ONNX `all-MiniLM-L6-v2` provider via ChromaDB (no PyTorch; fits 512MB containers)."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._dimension: Optional[int] = None
        self._ef: Optional[object] = None

    def _get_ef(self):
        with _MODEL_LOCK:
            if self._ef is not None:
                return self._ef
            cached = _MODEL_CACHE.get(("onnx", self.model_name, True))
            if cached is not None:
                self._ef = cached
                return cached
            try:
                from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2  # type: ignore

                ef = ONNXMiniLM_L6_V2()
            except Exception as exc:
                raise EmbeddingModelUnavailableError(
                    f"Failed to initialize ONNXMiniLM_L6_V2 embedder: {type(exc).__name__}"
                ) from exc
            _MODEL_CACHE[("onnx", self.model_name, True)] = ef
            self._ef = ef
            return ef

    @property
    def dimension(self) -> int:
        if self._dimension is not None:
            return self._dimension
        probe = self.embed_documents(["dimension check"])
        dim = len(probe[0]) if probe and probe[0] else 0
        if dim <= 0:
            raise EmbeddingModelUnavailableError(
                f"ONNX embedding model '{self.model_name}' returned invalid dimension."
            )
        self._dimension = dim
        return dim

    def health_check(self) -> bool:
        try:
            return self.dimension > 0
        except RetrievalError:
            return False

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        ef = self._get_ef()
        try:
            raw = ef(texts)
        except Exception as exc:
            raise EmbeddingModelUnavailableError(
                f"ONNX embedding generation failed for '{self.model_name}': {type(exc).__name__}"
            ) from exc
        vectors: List[List[float]] = []
        for row in raw:
            vec = row.tolist() if hasattr(row, "tolist") else list(row)
            float_vec = l2_normalize([float(x) for x in vec])
            if not float_vec:
                raise EmbeddingModelUnavailableError(
                    f"ONNX embedding model '{self.model_name}' produced an empty vector."
                )
            if self._dimension is None:
                self._dimension = len(float_vec)
            vectors.append(float_vec)
        return vectors


def get_default_embedding_provider(
    model_name: str = "all-MiniLM-L6-v2",
    *,
    device: str = "cpu",
) -> EmbeddingProvider:
    """Select SentenceTransformer when explicitly active/available, else lightweight ONNX MiniLM."""
    backend = os.environ.get("EMBEDDING_PROVIDER", "auto").strip().lower()
    if backend == "onnx":
        return OnnxMiniLMEmbeddingProvider(model_name=model_name)
    if backend == "sentence_transformers":
        return SentenceTransformerEmbeddingProvider(model_name=model_name, device=device)
    try:
        import sentence_transformers  # noqa: F401
        return SentenceTransformerEmbeddingProvider(model_name=model_name, device=device)
    except Exception:
        return OnnxMiniLMEmbeddingProvider(model_name=model_name)


_MODEL_LOCK = threading.RLock()
_MODEL_CACHE: Dict[Tuple[str, str, bool], object] = {}


def clear_embedding_model_cache() -> None:
    """Clear process-local SentenceTransformer model cache (primarily for tests)."""
    with _MODEL_LOCK:
        _MODEL_CACHE.clear()


class SentenceTransformerEmbeddingProvider(EmbeddingProvider):
    """Dense embedding provider backed by `sentence-transformers`."""

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        *,
        device: str = "cpu",
        local_files_only: bool = False,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.local_files_only = local_files_only
        self._dimension: Optional[int] = None

    def _get_model(self):
        cache_key = (self.model_name, self.device, self.local_files_only)
        with _MODEL_LOCK:
            cached = _MODEL_CACHE.get(cache_key)
            if cached is not None:
                return cached
            try:
                from sentence_transformers import SentenceTransformer  # type: ignore
            except Exception as exc:
                raise EmbeddingModelUnavailableError(
                    "sentence-transformers package is not available in the current environment."
                ) from exc

            try:
                if self.local_files_only:
                    model = SentenceTransformer(
                        self.model_name,
                        device=self.device,
                        local_files_only=True,
                    )
                else:
                    try:
                        model = SentenceTransformer(
                            self.model_name,
                            device=self.device,
                            local_files_only=True,
                        )
                    except Exception:
                        model = SentenceTransformer(
                            self.model_name,
                            device=self.device,
                            local_files_only=False,
                        )
            except Exception as exc:
                raise EmbeddingModelUnavailableError(
                    f"Failed to load embedding model '{self.model_name}': {type(exc).__name__}"
                ) from exc

            _MODEL_CACHE[cache_key] = model
            return model

    @property
    def dimension(self) -> int:
        if self._dimension is not None:
            return self._dimension
        model = self._get_model()
        dim_getter = getattr(model, "get_embedding_dimension", None) or getattr(
            model, "get_sentence_embedding_dimension", None
        )
        dim = int(dim_getter()) if callable(dim_getter) else 0
        if dim <= 0:
            probe = self.embed_documents(["dimension check"])
            dim = len(probe[0]) if probe and probe[0] else 0
        if dim <= 0:
            raise EmbeddingModelUnavailableError(
                f"Embedding model '{self.model_name}' did not report a positive dimension."
            )
        self._dimension = dim
        return dim

    def health_check(self) -> bool:
        try:
            return self.dimension > 0
        except RetrievalError:
            return False

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        model = self._get_model()
        try:
            raw = model.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        except Exception as exc:
            raise EmbeddingModelUnavailableError(
                f"Embedding generation failed for '{self.model_name}': {type(exc).__name__}"
            ) from exc

        vectors: List[List[float]] = []
        for row in raw:
            vec = row.tolist() if hasattr(row, "tolist") else list(row)
            float_vec = [float(x) for x in vec]
            if not float_vec:
                raise EmbeddingModelUnavailableError(
                    f"Embedding model '{self.model_name}' produced an empty vector."
                )
            if self._dimension is None:
                self._dimension = len(float_vec)
            elif len(float_vec) != self._dimension:
                raise EmbeddingDimensionMismatchError(
                    f"Expected {self._dimension}-d embedding, got {len(float_vec)}-d from '{self.model_name}'."
                )
            vectors.append(float_vec)
        return vectors
