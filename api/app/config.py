"""Centralized environment configuration, startup validation, and secret redaction."""

from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional

VALID_ENVS = ("development", "test", "production")

_API_KEY_PATTERNS = [
    re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
    re.compile(r"hf_[0-9A-Za-z]{16,}"),
    re.compile(r"AQ\.[0-9A-Za-z\-_]{20,}"),
    re.compile(r"(Bearer\s+)[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE),
    re.compile(r"([?&]key=)[^&\s\"']+", re.IGNORECASE),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----", re.MULTILINE),
    re.compile(r"\b((?:api[_-]?key|password|secret|access[_-]?token|gemini_api_key|hf_token)\s*[:=]\s*)([^\s,;\"']+)", re.IGNORECASE),
]


def _parse_bool(val: Optional[str], default: bool = False) -> bool:
    if val is None or val.strip() == "":
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


def _parse_int(val: Optional[str], default: int, *, minimum: int = 0) -> int:
    if val is None or val.strip() == "":
        return default
    try:
        parsed = int(val.strip())
        return max(minimum, parsed)
    except ValueError:
        return default


def _parse_float(val: Optional[str], default: float, *, minimum: float = 0.0) -> float:
    if val is None or val.strip() == "":
        return default
    try:
        parsed = float(val.strip())
        return max(minimum, parsed)
    except ValueError:
        return default


def detect_environment() -> str:
    """Resolve current environment ('development' | 'test' | 'production')."""
    explicit = os.environ.get("APP_ENV", "").strip().lower()
    if explicit in VALID_ENVS:
        return explicit
    if "pytest" in sys.modules or os.environ.get("PYTEST_CURRENT_TEST"):
        return "test"
    return "development"


def load_local_dotenv() -> None:
    """Load local .env ONLY in development mode (never in pytest, test, or production)."""
    if "pytest" in sys.modules or os.environ.get("PYTEST_CURRENT_TEST"):
        return
    if detect_environment() != "development":
        return
    env_path = Path(".env")
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())


def redact_secrets(text: str) -> str:
    """Scrub known credential environment values and common token formats from text."""
    if not text:
        return text
    cleaned = str(text)
    for env_key in ("GEMINI_API_KEY", "HF_TOKEN", "API_KEY"):
        secret = os.environ.get(env_key, "").strip()
        if secret and len(secret) >= 6:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    for pat in _API_KEY_PATTERNS:
        if pat.groups >= 1:
            cleaned = pat.sub(r"\1[REDACTED]", cleaned)
        else:
            cleaned = pat.sub("[REDACTED]", cleaned)
    return cleaned


def sanitize_trace_data(obj: Any, *, max_str_len: int = 1200) -> Any:
    """Recursively redact secrets, raw media bytes, and sensitive prompt/doc dumps from trace payloads."""
    if isinstance(obj, str):
        cleaned = redact_secrets(obj)
        if len(cleaned) > max_str_len:
            return cleaned[:max_str_len] + "… [truncated]"
        return cleaned
    if isinstance(obj, list):
        return [sanitize_trace_data(item, max_str_len=max_str_len) for item in obj]
    if isinstance(obj, dict):
        sanitized: dict[str, Any] = {}
        for k, v in obj.items():
            key_lower = str(k).lower()
            if key_lower in ("base64_content", "media_attachments"):
                sanitized[k] = "[OMITTED_MEDIA_BYTES]"
            elif key_lower in ("api_key", "token", "hf_token", "gemini_api_key", "password"):
                sanitized[k] = "[REDACTED]"
            elif key_lower == "uploaded_docs" and isinstance(v, list):
                sanitized[k] = [
                    {
                        "document_id": d.get("document_id"),
                        "title": d.get("title"),
                        "mime_type": d.get("mime_type"),
                        "content_chars": len(str(d.get("content") or "")),
                    }
                    if isinstance(d, dict)
                    else "[doc]"
                    for d in v
                ]
            else:
                sanitized[k] = sanitize_trace_data(v, max_str_len=max_str_len)
        return sanitized
    return obj


@dataclass(frozen=True)
class Settings:
    """Runtime settings parsed from backend environment variables."""

    app_env: str
    debug: bool
    api_host: str
    api_port: int
    cors_origins: List[str]
    data_dir: str
    db_path: str
    eval_db_path: str
    use_live_gemini: bool
    use_live_hf: bool
    gemini_api_key_configured: bool
    hf_token_configured: bool
    allow_mock_in_production: bool
    max_cost_usd: float
    max_latency_ms: int
    max_request_bytes: int
    rate_limit_per_minute: int
    vector_db_backend: str
    vector_db_dir: str
    vector_collection_name: str
    embedding_model_name: str
    embedding_device: str
    rag_chunk_size: int
    rag_chunk_overlap: int
    rag_top_k: int
    rag_min_similarity: float
    allow_lexical_retrieval_fallback: bool


def get_settings() -> Settings:
    """Construct immutable Settings from current os.environ."""
    load_local_dotenv()
    app_env = detect_environment()
    data_dir = os.environ.get("NEUROROUTE_DATA_DIR", "").strip()
    default_db = os.path.join(data_dir, "neuroroute.db") if data_dir else "neuroroute.db"
    default_eval_db = (
        os.path.join(data_dir, "neuroroute_eval.db") if data_dir else "neuroroute_eval.db"
    )
    default_vector_dir = (
        os.path.join(data_dir, "chroma_db") if data_dir else ".neuroroute_chroma"
    )

    raw_cors = os.environ.get("CORS_ORIGINS", "")
    if not raw_cors.strip():
        cors_origins = (
            []
            if app_env == "production"
            else ["http://localhost:3000", "http://127.0.0.1:3000"]
        )
    else:
        cors_origins = [o.strip() for o in raw_cors.split(",") if o.strip()]

    return Settings(
        app_env=app_env,
        debug=_parse_bool(os.environ.get("DEBUG"), default=False),
        api_host=os.environ.get("API_HOST", "0.0.0.0").strip() or "0.0.0.0",
        api_port=_parse_int(os.environ.get("API_PORT"), 8000, minimum=1),
        cors_origins=cors_origins,
        data_dir=data_dir or ".",
        db_path=os.environ.get("NEUROROUTE_DB_PATH", "").strip() or default_db,
        eval_db_path=os.environ.get("NEUROROUTE_EVAL_DB_PATH", "").strip() or default_eval_db,
        use_live_gemini=_parse_bool(os.environ.get("USE_LIVE_GEMINI"), default=False),
        use_live_hf=_parse_bool(os.environ.get("USE_LIVE_HF"), default=False),
        gemini_api_key_configured=bool(os.environ.get("GEMINI_API_KEY", "").strip()),
        hf_token_configured=bool(os.environ.get("HF_TOKEN", "").strip()),
        allow_mock_in_production=_parse_bool(
            os.environ.get("ALLOW_MOCK_IN_PRODUCTION"), default=False
        ),
        max_cost_usd=_parse_float(os.environ.get("MAX_COST_USD"), 1.0, minimum=0.0),
        max_latency_ms=_parse_int(os.environ.get("MAX_LATENCY_MS"), 30000, minimum=100),
        max_request_bytes=_parse_int(
            os.environ.get("MAX_REQUEST_BYTES"), 6_000_000, minimum=1024
        ),
        rate_limit_per_minute=_parse_int(
            os.environ.get("RATE_LIMIT_PER_MINUTE"),
            60 if app_env == "production" else 0,
            minimum=0,
        ),
        vector_db_backend=(
            os.environ.get("VECTOR_DB_BACKEND", "chromadb").strip().lower() or "chromadb"
        ),
        vector_db_dir=(
            os.environ.get("VECTOR_DB_DIR", "").strip() or default_vector_dir
        ),
        vector_collection_name=(
            os.environ.get("VECTOR_COLLECTION_NAME", "neuroroute_documents").strip()
            or "neuroroute_documents"
        ),
        embedding_model_name=(
            os.environ.get("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2").strip()
            or "all-MiniLM-L6-v2"
        ),
        embedding_device=(
            os.environ.get("EMBEDDING_DEVICE", "cpu").strip() or "cpu"
        ),
        rag_chunk_size=_parse_int(
            os.environ.get("RAG_CHUNK_SIZE"), 500, minimum=100
        ),
        rag_chunk_overlap=_parse_int(
            os.environ.get("RAG_CHUNK_OVERLAP"), 50, minimum=0
        ),
        rag_top_k=_parse_int(os.environ.get("RAG_TOP_K"), 4, minimum=1),
        rag_min_similarity=_parse_float(
            os.environ.get("RAG_MIN_SIMILARITY"), 0.19, minimum=0.0
        ),
        allow_lexical_retrieval_fallback=_parse_bool(
            os.environ.get("ALLOW_LEXICAL_RETRIEVAL_FALLBACK"), default=False
        ),
    )


def validate_settings(settings: Optional[Settings] = None) -> List[str]:
    """Validate configuration and return a list of actionable non-secret error messages."""
    cfg = settings or get_settings()
    errors: List[str] = []

    raw_env = os.environ.get("APP_ENV", "").strip().lower()
    if raw_env and raw_env not in VALID_ENVS:
        errors.append(
            f"APP_ENV must be one of {', '.join(VALID_ENVS)}, got '{raw_env}'."
        )

    if cfg.use_live_gemini and not cfg.gemini_api_key_configured:
        errors.append("USE_LIVE_GEMINI=true requires GEMINI_API_KEY to be set.")

    if cfg.use_live_hf and not cfg.hf_token_configured:
        errors.append("USE_LIVE_HF=true requires HF_TOKEN to be set.")

    if cfg.app_env == "production":
        if cfg.debug:
            errors.append("DEBUG must be false when APP_ENV=production.")
        if not cfg.cors_origins:
            errors.append("CORS_ORIGINS must list allowed frontend origins in production.")
        elif "*" in cfg.cors_origins:
            errors.append("CORS_ORIGINS cannot contain wildcard '*' in production.")
        if (
            not cfg.allow_mock_in_production
            and not cfg.use_live_gemini
            and not cfg.use_live_hf
        ):
            errors.append(
                "Production mode requires at least one live provider (USE_LIVE_GEMINI=true or "
                "USE_LIVE_HF=true) unless ALLOW_MOCK_IN_PRODUCTION=true is explicitly set."
            )

    return errors
