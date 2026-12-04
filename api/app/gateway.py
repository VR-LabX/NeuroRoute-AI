"""Input Gateway (Stage 1 of the pipeline).

Validates incoming requests and uploaded file attachments:
- Enforces file count limit (max 5 files)
- Enforces per-file size limit (max 5 MB) and cumulative size limit (max 10 MB)
- Enforces allowed MIME types / extensions and strict base64 validation
- Extracts safe text content from uploaded text/markdown/json/pdf files
  without executing arbitrary code or leaking secrets
- Holds validated binary media attachments in an ephemeral per-run buffer so
  live adapters can transmit `inlineData` without persisting base64 blobs to DB/traces.
"""

from __future__ import annotations

import base64
from collections import OrderedDict
import binascii
import hashlib
import os
import re
from typing import Any, Dict, List, Optional, Tuple

MAX_FILES = 5
MAX_FILE_SIZE_BYTES = 5 * 1024 * 1024  # 5 MB per file
MAX_TOTAL_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB cumulative per request
MAX_EXTRACTED_CHARS = 20000
MAX_EPHEMERAL_MEDIA_RUNS = 64

ALLOWED_EXACT_MIMES = {
    "text/plain",
    "text/markdown",
    "text/csv",
    "application/pdf",
    "application/json",
    "image/png",
    "image/jpeg",
    "image/jpg",
    "image/gif",
    "image/webp",
    "image/svg+xml",
    "audio/wav",
    "audio/x-wav",
    "audio/mpeg",
    "audio/mp3",
    "audio/mp4",
    "audio/m4a",
}

ALLOWED_EXTENSIONS = {
    ".txt",
    ".md",
    ".json",
    ".csv",
    ".pdf",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".svg",
    ".wav",
    ".mp3",
    ".m4a",
}

_EXT_TO_MIME = {
    ".txt": "text/plain",
    ".md": "text/markdown",
    ".csv": "text/csv",
    ".json": "application/json",
    ".pdf": "application/pdf",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".svg": "image/svg+xml",
    ".wav": "audio/wav",
    ".mp3": "audio/mp3",
    ".m4a": "audio/mp4",
}

_CANONICAL_MIME_ALIASES = {
    "image/jpg": "image/jpeg",
    "audio/x-wav": "audio/wav",
    "audio/mp3": "audio/mp3",
    "audio/mpeg": "audio/mp3",
    "audio/m4a": "audio/mp4",
}

_EPHEMERAL_RUN_MEDIA: "OrderedDict[str, List[Dict[str, Any]]]" = OrderedDict()


class GatewayError(ValueError):
    """Raised when an input fails gateway validation."""


def canonical_mime_type(mime_type: str, filename: str = "") -> str:
    """Normalize MIME aliases and octet-stream extension fallbacks safely."""
    norm = (mime_type or "text/plain").lower().split(";")[0].strip()
    if norm == "application/octet-stream" and filename:
        ext = os.path.splitext(filename)[1].lower()
        norm = _EXT_TO_MIME.get(ext, norm)
    return _CANONICAL_MIME_ALIASES.get(norm, norm)


def _decode_base64_field(
    file_obj: Dict[str, Any], filename: str, *, strict_media: bool = False
) -> tuple[Optional[bytes], Optional[str]]:
    """Decode base64_content safely. Returns (raw_bytes, canonical_clean_b64)."""
    b64 = file_obj.get("base64_content")
    if b64 is None:
        return None, None
    if not isinstance(b64, str):
        raise GatewayError(f"Invalid base64_content type for '{filename}'")
    stripped = b64.strip()
    if not stripped:
        return None, None

    if stripped.startswith("data:"):
        if "," not in stripped:
            raise GatewayError(f"Malformed data URI for '{filename}'")
        stripped = stripped.split(",", 1)[1]

    compact = "".join(stripped.split())
    try:
        raw_bytes = base64.b64decode(compact, validate=True)
    except (binascii.Error, ValueError) as exc:
        if strict_media:
            raise GatewayError(f"Invalid base64 media payload for '{filename}'") from exc
        return None, None

    if len(raw_bytes) > MAX_FILE_SIZE_BYTES:
        raise GatewayError(f"Decoded file '{filename}' exceeds size limit ({MAX_FILE_SIZE_BYTES} bytes)")

    clean_b64 = base64.b64encode(raw_bytes).decode("ascii")
    return raw_bytes, clean_b64


def store_run_media(run_id: str, media_payloads: List[Dict[str, Any]]) -> None:
    """Store validated media attachments ephemerally in memory for a run_id."""
    if not run_id:
        return
    if not media_payloads:
        _EPHEMERAL_RUN_MEDIA.pop(run_id, None)
        return
    _EPHEMERAL_RUN_MEDIA[run_id] = [dict(item) for item in media_payloads]
    _EPHEMERAL_RUN_MEDIA.move_to_end(run_id)
    while len(_EPHEMERAL_RUN_MEDIA) > MAX_EPHEMERAL_MEDIA_RUNS:
        _EPHEMERAL_RUN_MEDIA.popitem(last=False)


def get_run_media(run_id: str) -> List[Dict[str, Any]]:
    """Retrieve validated media payloads for an active run without mutating storage."""
    if not run_id:
        return []
    return [dict(item) for item in _EPHEMERAL_RUN_MEDIA.get(run_id, [])]


def clear_run_media(run_id: str) -> None:
    """Remove ephemeral media payloads once run execution finishes."""
    if run_id:
        _EPHEMERAL_RUN_MEDIA.pop(run_id, None)


def _sanitize_upload_filename(file_obj: Dict[str, Any], idx: int) -> str:
    """Normalize upload filenames and reject path traversal segments."""
    raw_name = str(file_obj.get("filename") or f"attachment_{idx + 1}").replace("\x00", "").strip()
    filename = os.path.basename(raw_name)[:255] or f"attachment_{idx + 1}"
    if ".." in raw_name.split("/") or ".." in raw_name.split("\\"):
        raise GatewayError(f"Invalid filename '{filename}'")
    return filename


def extract_media_payloads(files: List[Dict[str, Any]] | None) -> List[Dict[str, Any]]:
    """Validate and extract binary image/audio payloads suitable for multimodal adapters."""
    if not files:
        return []
    media: List[Dict[str, Any]] = []
    for idx, f in enumerate(files):
        if not isinstance(f, dict):
            continue
        filename = _sanitize_upload_filename(f, idx)
        mime_raw = str(f.get("mime_type") or "text/plain").lower().split(";")[0].strip()
        canon_mime = canonical_mime_type(mime_raw, filename)
        if not (canon_mime.startswith("image/") or canon_mime.startswith("audio/")):
            continue
        raw_bytes, clean_b64 = _decode_base64_field(f, filename, strict_media=True)
        size = max(int(f.get("size") or 0), len(raw_bytes) if raw_bytes else 0)
        media.append(
            {
                "filename": filename,
                "mime_type": mime_raw,
                "canonical_mime_type": canon_mime,
                "size": size,
                "has_bytes": bool(raw_bytes and clean_b64),
                **({"base64_content": clean_b64} if clean_b64 else {}),
            }
        )
    return media


def validate_and_process_files(
    files: List[Dict[str, Any]] | None,
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Validate uploaded file dicts and extract indexable document records.

    Returns (sanitized_file_meta, extracted_docs).
    Each extracted doc has: {document_id, title, content, url, mime_type}.
    """
    if not files:
        return [], []

    if len(files) > MAX_FILES:
        raise GatewayError(f"Too many files ({len(files)} > max {MAX_FILES})")

    sanitized_meta: List[Dict[str, Any]] = []
    extracted_docs: List[Dict[str, Any]] = []
    cumulative_bytes = 0

    for idx, f in enumerate(files):
        if not isinstance(f, dict):
            raise GatewayError("Invalid file metadata entry")

        filename = _sanitize_upload_filename(f, idx)

        mime_type = str(f.get("mime_type") or "text/plain").lower().split(";")[0].strip()
        size = int(f.get("size") or 0)

        if size < 0 or size > MAX_FILE_SIZE_BYTES:
            raise GatewayError(
                f"File '{filename}' size ({size} bytes) exceeds limit ({MAX_FILE_SIZE_BYTES} bytes)"
            )

        ext = os.path.splitext(filename)[1].lower()
        mime_ok = mime_type in ALLOWED_EXACT_MIMES or (
            mime_type == "application/octet-stream" and ext in ALLOWED_EXTENSIONS
        )
        if not mime_ok or (ext and ext not in ALLOWED_EXTENSIONS):
            raise GatewayError(f"Unsupported file type '{mime_type}' for '{filename}'")

        canon_mime = canonical_mime_type(mime_type, filename)
        is_media = canon_mime.startswith("image/") or canon_mime.startswith("audio/")

        inline_content = f.get("content")
        if isinstance(inline_content, str) and len(inline_content.encode("utf-8")) > MAX_FILE_SIZE_BYTES:
            raise GatewayError(f"File '{filename}' inline content exceeds size limit")

        raw_bytes, _ = _decode_base64_field(f, filename, strict_media=is_media)
        effective_size = max(size, len(raw_bytes) if raw_bytes is not None else 0)
        if effective_size > MAX_FILE_SIZE_BYTES:
            raise GatewayError(
                f"File '{filename}' size ({effective_size} bytes) exceeds limit ({MAX_FILE_SIZE_BYTES} bytes)"
            )

        cumulative_bytes += effective_size
        if cumulative_bytes > MAX_TOTAL_UPLOAD_BYTES:
            raise GatewayError(
                f"Cumulative upload size exceeds limit ({MAX_TOTAL_UPLOAD_BYTES} bytes)"
            )

        extracted_text, extracted_pages = _extract_text_and_pages(
            f, filename, mime_type, raw_bytes=raw_bytes
        )

        sanitized_meta.append(
            {
                "filename": filename,
                "mime_type": mime_type,
                "size": effective_size,
                "has_text": bool(extracted_text),
                "page_count": len(extracted_pages),
                "has_media_bytes": bool(is_media and raw_bytes),
            }
        )

        if extracted_text:
            normalized_content = extracted_text[:MAX_EXTRACTED_CHARS]
            content_hash = hashlib.sha256(normalized_content.encode("utf-8")).hexdigest()
            doc_id = f"upload_{idx}_{re.sub(r'[^a-zA-Z0-9_]+', '_', filename).lower()}"
            extracted_docs.append(
                {
                    "document_id": doc_id,
                    "title": filename,
                    "filename": filename,
                    "content": normalized_content,
                    "pages": extracted_pages,
                    "page_count": len(extracted_pages),
                    "content_hash": content_hash,
                    "url": f"upload://{filename}",
                    "mime_type": mime_type,
                }
            )

    return sanitized_meta, extracted_docs


def _normalize_extracted_text(text: str) -> str:
    cleaned = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in cleaned.split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def _extract_text(
    file_obj: Dict[str, Any],
    filename: str,
    mime_type: str,
    *,
    raw_bytes: Optional[bytes] = None,
) -> str:
    """Safely extract text from inline `content` or decoded bytes."""
    text, _ = _extract_text_and_pages(file_obj, filename, mime_type, raw_bytes=raw_bytes)
    return text


def _extract_text_and_pages(
    file_obj: Dict[str, Any],
    filename: str,
    mime_type: str,
    *,
    raw_bytes: Optional[bytes] = None,
) -> Tuple[str, List[Dict[str, Any]]]:
    """Safely extract normalized text and optional 1-based page entries."""
    raw_text = file_obj.get("content")
    if isinstance(raw_text, str) and raw_text.strip():
        return _normalize_extracted_text(raw_text), []

    if raw_bytes is None:
        raw_bytes, _ = _decode_base64_field(file_obj, filename, strict_media=False)
    if not raw_bytes:
        return "", []

    if mime_type == "application/pdf" or filename.lower().endswith(".pdf"):
        return _extract_pdf_pages(raw_bytes, filename=filename)

    if mime_type.startswith("text/") or mime_type == "application/json":
        try:
            decoded = raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            decoded = raw_bytes.decode("utf-8", errors="replace")
        return _normalize_extracted_text(decoded), []

    return "", []


def _extract_pdf_pages(
    raw_bytes: bytes, *, filename: str = "document.pdf"
) -> Tuple[str, List[Dict[str, Any]]]:
    """Extract normalized page-level text from PDF bytes using pypdf.

    Raises GatewayError when non-empty PDF payloads are corrupt or unparseable.
    """
    pypdf_error: Optional[Exception] = None
    try:
        import io
        from pypdf import PdfReader  # type: ignore

        reader = PdfReader(io.BytesIO(raw_bytes))
        pages: List[Dict[str, Any]] = []
        for idx, page in enumerate(reader.pages[:50], start=1):
            p_text = _normalize_extracted_text(page.extract_text() or "")
            if p_text:
                pages.append({"page_number": idx, "text": p_text})
        joined = "\n\n".join(p["text"] for p in pages).strip()
        if joined:
            return joined, pages
    except Exception as exc:
        pypdf_error = exc

    # Fallback for simplified test/synthetic PDF streams or UTF-8 text tagged as PDF
    decoded = raw_bytes.decode("latin-1", errors="ignore")
    paren_strings = re.findall(r"\(([^()\\]{3,200})\)", decoded)
    cleaned = _normalize_extracted_text(
        " ".join(s.strip() for s in paren_strings if any(c.isalpha() for c in s))
    )
    if cleaned:
        return cleaned, [{"page_number": 1, "text": cleaned}]

    utf_text = _normalize_extracted_text(raw_bytes.decode("utf-8", errors="ignore"))
    if utf_text and not utf_text.startswith("%PDF"):
        return utf_text, []

    if raw_bytes.startswith(b"%PDF") or pypdf_error is not None:
        raise GatewayError(
            f"Corrupt or unreadable PDF file '{filename}': could not extract text."
        )
    return "", []


def _extract_pdf_text(raw_bytes: bytes) -> str:
    """Backward-compatible helper returning extracted PDF text."""
    text, _ = _extract_pdf_pages(raw_bytes)
    return text
