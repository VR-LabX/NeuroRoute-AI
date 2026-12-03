"""Multimodal processor adapter (vision & audio structural inspection).

Parses real binary metadata from uploaded image (PNG, JPEG, GIF, SVG) and
WAV audio buffers without external dependencies, and explicitly reports
unsupported semantic vision/speech understanding when no vision/audio
foundation model is configured.
"""

import asyncio
import base64
import re
import struct
import time
from typing import Any, Dict, List, Optional

from api.app.adapters.base import AdapterResult, ComponentSpec, ModelAdapter, registry as _registry


def _decode_b64(b64: str) -> Optional[bytes]:
    if not isinstance(b64, str) or not b64.strip():
        return None
    if "," in b64 and b64.startswith("data:"):
        b64 = b64.split(",", 1)[1]
    try:
        return base64.b64decode(b64, validate=False)
    except Exception:
        return None


def _inspect_png(raw: bytes) -> Optional[Dict[str, Any]]:
    if len(raw) >= 24 and raw[:8] == b"\x89PNG\r\n\x1a\n" and raw[12:16] == b"IHDR":
        width, height, bit_depth, color_type = struct.unpack(">IIBB", raw[16:26])
        return {"format": "PNG", "width": width, "height": height, "bit_depth": bit_depth, "color_type": color_type}
    return None


def _inspect_gif(raw: bytes) -> Optional[Dict[str, Any]]:
    if len(raw) >= 10 and raw[:6] in (b"GIF87a", b"GIF89a"):
        width, height = struct.unpack("<HH", raw[6:10])
        return {"format": "GIF", "width": width, "height": height}
    return None


def _inspect_jpeg(raw: bytes) -> Optional[Dict[str, Any]]:
    if len(raw) < 4 or raw[:2] != b"\xff\xd8":
        return None
    idx = 2
    while idx + 4 < len(raw):
        if raw[idx] != 0xFF:
            break
        marker = raw[idx + 1]
        if marker in (0xC0, 0xC1, 0xC2):
            if idx + 9 <= len(raw):
                height, width = struct.unpack(">HH", raw[idx + 5 : idx + 9])
                return {"format": "JPEG", "width": width, "height": height}
            break
        if marker in (0xD8, 0xD9) or (0xD0 <= marker <= 0xD7):
            idx += 2
            continue
        seg_len = struct.unpack(">H", raw[idx + 2 : idx + 4])[0]
        if seg_len < 2:
            break
        idx += 2 + seg_len
    return {"format": "JPEG"}


def _inspect_wav(raw: bytes) -> Optional[Dict[str, Any]]:
    if len(raw) < 44 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        return None
    idx = 12
    channels = None
    sample_rate = None
    bits_per_sample = None
    data_bytes = None
    while idx + 8 <= len(raw):
        chunk_id = raw[idx : idx + 4]
        chunk_size = struct.unpack("<I", raw[idx + 4 : idx + 8])[0]
        payload = raw[idx + 8 : idx + 8 + chunk_size]
        if chunk_id == b"fmt " and len(payload) >= 16:
            _fmt, channels, sample_rate, _byte_rate, _block_align, bits_per_sample = struct.unpack(
                "<HHIIHH", payload[:16]
            )
        elif chunk_id == b"data":
            data_bytes = chunk_size
        idx += 8 + chunk_size + (chunk_size % 2)
    info: Dict[str, Any] = {"format": "WAV"}
    if channels is not None:
        info["channels"] = channels
    if sample_rate:
        info["sample_rate_hz"] = sample_rate
    if bits_per_sample:
        info["bits_per_sample"] = bits_per_sample
    if data_bytes and sample_rate and channels and bits_per_sample:
        bytes_per_sec = sample_rate * channels * (bits_per_sample // 8)
        if bytes_per_sec > 0:
            info["duration_sec"] = round(data_bytes / bytes_per_sec, 3)
    return info


def inspect_media_file(f: Dict[str, Any]) -> Dict[str, Any]:
    """Extract structural metadata from a media attachment safely."""
    mime = str(f.get("mime_type") or "").lower()
    name = str(f.get("filename") or "attachment")
    size = int(f.get("size") or 0)
    raw = _decode_b64(f.get("base64_content") or "")

    parsed: Dict[str, Any] = {"filename": name, "mime_type": mime, "size": size}
    if raw:
        info = None
        if mime == "image/png" or name.lower().endswith(".png"):
            info = _inspect_png(raw)
        elif mime in ("image/jpeg", "image/jpg") or name.lower().endswith((".jpg", ".jpeg")):
            info = _inspect_jpeg(raw)
        elif mime == "image/gif" or name.lower().endswith(".gif"):
            info = _inspect_gif(raw)
        elif mime == "image/svg+xml" or name.lower().endswith(".svg"):
            svg_txt = raw.decode("utf-8", errors="ignore")
            labels = re.findall(r">([^<>]{2,80})<", svg_txt)
            info = {"format": "SVG", "extracted_labels": [l.strip() for l in labels if l.strip()][:10]}
        elif mime in ("audio/wav", "audio/x-wav") or name.lower().endswith(".wav"):
            info = _inspect_wav(raw)
        if info:
            parsed.update(info)
            parsed["binary_parsed"] = True
        else:
            parsed["binary_parsed"] = False
    else:
        parsed["binary_parsed"] = False
    return parsed


class MultimodalAdapter(ModelAdapter):
    """Processes image/audio attachments and explicitly flags unsupported semantics."""

    def __init__(self, name: str = "multimodal-processor") -> None:
        super().__init__(name=name, tier="lightweight")
        _registry.register(name, self)

    def describe(self) -> ComponentSpec:
        return ComponentSpec(
            component_id=self.name,
            component_type="multimodal",
            capabilities=["png_jpeg_gif_svg_inspection", "wav_header_inspection"],
            input_schema={"query": "str", "files": "list[dict]", "modalities": "list[str]"},
            output_schema={"text": "str", "multimodal_context": "dict"},
            provider="multimodal",
            model="binary-media-inspector-v1",
            tier=self.tier,
            available=True,
            is_mock=False,
            timeout_ms=6000,
            max_retries=1,
            estimated_cost_usd=0.001,
            estimated_latency_ms=200,
        )

    async def generate(
        self, request: Dict[str, Any], model_config: Dict[str, Any]
    ) -> AdapterResult:
        start = time.monotonic()
        await asyncio.sleep(0.005)

        files: List[Dict[str, Any]] = request.get("media_attachments") or request.get("files") or []
        modalities: List[str] = request.get("modalities") or ["text"]
        query = request.get("query", "") or request.get("prompt", "")

        inspected: List[Dict[str, Any]] = []
        descriptions: List[str] = []
        for f in files:
            mime = str(f.get("mime_type", "")).lower()
            if mime.startswith("image/") or mime.startswith("audio/"):
                meta = inspect_media_file(f)
                inspected.append(meta)
                dims = f", {meta['width']}x{meta['height']}" if "width" in meta and "height" in meta else ""
                dur = f", {meta['duration_sec']}s" if "duration_sec" in meta else ""
                descriptions.append(f"{meta['filename']} ({mime}, {meta['size']}B{dims}{dur})")

        unsupported_semantic = True
        has_svg_text = False
        if not inspected:
            detected = [m for m in modalities if m in ("vision", "audio")]
            summary = f"no media bytes attached for {', '.join(detected) or 'multimodal'} query '{query[:60]}'"
            unsupported_reason: Optional[str] = (
                "Structural file metadata extracted, but semantic vision/speech-to-text model is not configured."
            )
        else:
            summary = "; ".join(descriptions)
            has_svg_text = any(bool(item.get("extracted_labels")) for item in inspected)
            unsupported_reason = (
                "SVG XML text/structure extracted locally; visual rendering and semantic image interpretation are unsupported without a visual renderer/model."
                if has_svg_text
                else "Structural file metadata extracted, but semantic vision/speech-to-text model is not configured."
            )

        multimodal_context = {
            "modalities": modalities,
            "media_count": len(inspected),
            "inspected_files": inspected,
            "summary": summary,
            "svg_text_structure_only": has_svg_text,
            "semantic_vision_audio_supported": not unsupported_semantic,
            "unsupported_reason": unsupported_reason,
        }

        duration_ms = max(1, int((time.monotonic() - start) * 1000))
        return AdapterResult(
            output=f"Media inspection ({summary}).",
            provider="multimodal",
            model="binary-media-inspector-v1",
            tier=self.tier,
            usage={"media_items": len(inspected)},
            cost_usd=0.001,
            cost_basis="estimated",
            duration_ms=duration_ms,
            metadata={"multimodal_context": multimodal_context},
        )
