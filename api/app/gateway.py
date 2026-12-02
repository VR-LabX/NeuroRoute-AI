"""Input Gateway (Stage 1 of the pipeline).

Validates incoming requests and uploaded file attachments:
- Enforces file count limit (max 5 files)
- Enforces per-file size limit (max 5 MB)
- Enforces allowed MIME types / extensions
- Extracts safe text content from uploaded text/markdown/json/pdf files
  without executing arbitrary code or leaking secrets.
"""

from __future__ import annotations

import base64
import os
import re
from typing import Any, Dict, List

MAX_FILES = 5
MAX_FILE_SIZE_BYTES = 5 * 1024 * 1024  # 5 MB per file
MAX_TOTAL_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB cumulative per request
MAX_EXTRACTED_CHARS = 20000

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


class GatewayError(ValueError):
    """Raised when an input fails gateway validation."""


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

        raw_name = str(f.get("filename") or f"attachment_{idx + 1}").replace("\x00", "").strip()
        filename = os.path.basename(raw_name)[:255] or f"attachment_{idx + 1}"
        if ".." in raw_name.split("/") or ".." in raw_name.split("\\"):
            raise GatewayError(f"Invalid filename '{filename}'")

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

        inline_content = f.get("content")
        if isinstance(inline_content, str) and len(inline_content.encode("utf-8")) > MAX_FILE_SIZE_BYTES:
            raise GatewayError(f"File '{filename}' inline content exceeds size limit")

        cumulative_bytes += size
        if cumulative_bytes > MAX_TOTAL_UPLOAD_BYTES:
            raise GatewayError(
                f"Cumulative upload size exceeds limit ({MAX_TOTAL_UPLOAD_BYTES} bytes)"
            )

        text_content = _extract_text(f, filename, mime_type)

        sanitized_meta.append(
            {
                "filename": filename,
                "mime_type": mime_type,
                "size": size,
                "has_text": bool(text_content),
            }
        )

        if text_content:
            doc_id = f"upload_{idx}_{re.sub(r'[^a-zA-Z0-9_]+', '_', filename).lower()}"
            extracted_docs.append(
                {
                    "document_id": doc_id,
                    "title": filename,
                    "content": text_content[:MAX_EXTRACTED_CHARS],
                    "url": f"upload://{filename}",
                    "mime_type": mime_type,
                }
            )

    return sanitized_meta, extracted_docs


def _extract_text(file_obj: Dict[str, Any], filename: str, mime_type: str) -> str:
    """Safely extract text from inline `content` or `base64_content`."""
    raw_text = file_obj.get("content")
    if isinstance(raw_text, str) and raw_text.strip():
        return raw_text.strip()

    b64 = file_obj.get("base64_content")
    if not isinstance(b64, str) or not b64.strip():
        return ""

    # Strip data URL prefix if present
    if "," in b64 and b64.startswith("data:"):
        b64 = b64.split(",", 1)[1]

    try:
        raw_bytes = base64.b64decode(b64, validate=False)
    except Exception:
        return ""

    if len(raw_bytes) > MAX_FILE_SIZE_BYTES:
        raise GatewayError(f"Decoded file '{filename}' exceeds size limit")

    if mime_type == "application/pdf" or filename.lower().endswith(".pdf"):
        return _extract_pdf_text(raw_bytes)

    if mime_type.startswith("text/") or mime_type == "application/json":
        return raw_bytes.decode("utf-8", errors="replace").strip()

    return ""


def _extract_pdf_text(raw_bytes: bytes) -> str:
    """Best-effort PDF text extraction using pypdf if installed, else literal text fallback."""
    try:
        import io
        from pypdf import PdfReader  # type: ignore

        reader = PdfReader(io.BytesIO(raw_bytes))
        pages = [page.extract_text() or "" for page in reader.pages[:20]]
        text = "\n".join(p for p in pages if p.strip()).strip()
        if text:
            return text
    except Exception:
        pass

    # Lightweight pure-Python fallback: extract printable parenthesized PDF strings or UTF-8 text
    decoded = raw_bytes.decode("latin-1", errors="ignore")
    paren_strings = re.findall(r"\(([^()\\]{3,200})\)", decoded)
    cleaned = " ".join(s.strip() for s in paren_strings if any(c.isalpha() for c in s))
    if cleaned.strip():
        return cleaned.strip()

    # Fallback if plain UTF-8 text was uploaded with application/pdf mime
    utf_text = raw_bytes.decode("utf-8", errors="ignore").strip()
    if utf_text and not utf_text.startswith("%PDF"):
        return utf_text
    return ""
