"""Phase 5 deployment readiness tests: config, secrets, uploads, limits, /ready, and strict prod mode."""

from fastapi.testclient import TestClient

from api.app.config import get_settings, redact_secrets, validate_settings
from api.app.gateway import GatewayError, validate_and_process_files
from api.app.main import app
from api.app.routers.runs import get_rate_limiter


def test_validate_settings_rejects_unsafe_production_config(monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("DEBUG", "true")
    monkeypatch.setenv("CORS_ORIGINS", "*")
    monkeypatch.setenv("USE_LIVE_GEMINI", "true")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("USE_LIVE_HF", "false")
    monkeypatch.setenv("ALLOW_MOCK_IN_PRODUCTION", "false")

    errors = validate_settings(get_settings())
    joined = " | ".join(errors)
    assert "DEBUG must be false" in joined
    assert "wildcard '*'" in joined
    assert "GEMINI_API_KEY" in joined


def test_validate_settings_passes_valid_production_config(monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("DEBUG", "false")
    monkeypatch.setenv("CORS_ORIGINS", "https://neuroroute.vercel.app")
    monkeypatch.setenv("USE_LIVE_GEMINI", "true")
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaDummySecretValueForUnitTestOnly12345")
    monkeypatch.setenv("USE_LIVE_HF", "false")
    monkeypatch.setenv("ALLOW_MOCK_IN_PRODUCTION", "false")

    errors = validate_settings(get_settings())
    assert errors == []


def test_secret_redaction_strips_tokens_and_health_never_leaks(monkeypatch):
    fake_gemini = "AQ.FakeGeminiSecretToken99887766554433"
    fake_hf = "hf_FakeHuggingFaceSecretToken123456"
    monkeypatch.setenv("GEMINI_API_KEY", fake_gemini)
    monkeypatch.setenv("HF_TOKEN", fake_hf)

    scrubbed = redact_secrets(
        f"GET https://example.com?key={fake_gemini} failed Authorization: Bearer {fake_hf}"
    )
    assert fake_gemini not in scrubbed
    assert fake_hf not in scrubbed
    assert "[REDACTED]" in scrubbed

    client = TestClient(app)
    res_health = client.get("/health")
    assert res_health.status_code == 200
    assert fake_gemini not in res_health.text
    assert fake_hf not in res_health.text

    res_ready = client.get("/ready")
    assert res_ready.status_code == 200
    assert fake_gemini not in res_ready.text
    assert fake_hf not in res_ready.text


def test_readiness_returns_503_on_invalid_production_config(monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("CORS_ORIGINS", "*")
    monkeypatch.setenv("USE_LIVE_GEMINI", "false")
    monkeypatch.setenv("USE_LIVE_HF", "false")
    monkeypatch.setenv("ALLOW_MOCK_IN_PRODUCTION", "false")

    client = TestClient(app)
    res = client.get("/ready")
    assert res.status_code == 503
    body = res.json()
    assert body["status"] == "unready"
    assert body["checks"]["config"] == "failed"
    assert len(body["errors"]) >= 1


def test_gateway_upload_security_rejects_traversal_and_unsafe_mimes():
    try:
        validate_and_process_files(
            [
                {
                    "filename": "../../etc/passwd.txt",
                    "mime_type": "text/plain",
                    "size": 12,
                    "content": "hello",
                }
            ]
        )
        assert False, "Expected path traversal rejection"
    except GatewayError as exc:
        assert "Invalid filename" in str(exc)

    try:
        validate_and_process_files(
            [
                {
                    "filename": "payload.html",
                    "mime_type": "text/html",
                    "size": 20,
                    "content": "<script>alert(1)</script>",
                }
            ]
        )
        assert False, "Expected text/html rejection"
    except GatewayError as exc:
        assert "Unsupported file type" in str(exc)


def test_request_size_limit_returns_413(monkeypatch):
    monkeypatch.setenv("MAX_REQUEST_BYTES", "2000")
    client = TestClient(app)
    res = client.post(
        "/api/plan/preview",
        json={"query": "x" * 2500, "mode": "fast"},
    )
    assert res.status_code == 413


def test_rate_limiter_returns_429_and_retry_after(monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "2")
    limiter = get_rate_limiter()
    limiter.reset()
    try:
        client = TestClient(app)
        assert client.post("/api/plan/preview", json={"query": "2 + 2"}).status_code == 200
        assert client.post("/api/plan/preview", json={"query": "3 + 3"}).status_code == 200
        limited = client.post("/api/plan/preview", json={"query": "4 + 4"})
        assert limited.status_code == 429
        assert "Retry-After" in limited.headers
    finally:
        limiter.reset()
        monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "0")


def test_production_mode_blocks_silent_mock_fallback(monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("CORS_ORIGINS", "https://neuroroute.vercel.app")
    monkeypatch.setenv("USE_LIVE_GEMINI", "false")
    monkeypatch.setenv("USE_LIVE_HF", "false")
    monkeypatch.setenv("ALLOW_MOCK_IN_PRODUCTION", "false")
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "0")

    client = TestClient(app)

    # Open-ended LLM request must NOT silently fall back to mock-model in production
    res_llm = client.post(
        "/api/runs",
        json={"query": "Explain attention mechanisms in transformers.", "mode": "balanced"},
    )
    assert res_llm.status_code == 400
    assert "mock model fallback disabled in production" in res_llm.json()["detail"].lower()

    # Deterministic 0-LLM arithmetic remains available
    res_math = client.post(
        "/api/runs",
        json={"query": "What is 2 + 2 * 3?", "mode": "fast"},
    )
    assert res_math.status_code == 200
    assert res_math.json()["route"] == ["calculator"]


def test_api_app_type_hints_resolve():
    """All function and class annotations across api.app must resolve cleanly."""
    import importlib
    import inspect
    import pkgutil
    import typing
    import api.app

    unresolved = []
    for modinfo in pkgutil.walk_packages(api.app.__path__, api.app.__name__ + "."):
        mod = importlib.import_module(modinfo.name)
        for name, obj in inspect.getmembers(mod):
            if getattr(obj, "__module__", None) == mod.__name__ and (
                inspect.isfunction(obj) or inspect.isclass(obj)
            ):
                try:
                    typing.get_type_hints(obj)
                except Exception as exc:
                    unresolved.append(f"{modinfo.name}.{name}: {exc!r}")
    assert unresolved == []
