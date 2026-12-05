"""Mocked instrumentation & error-handling tests for Live Benchmark Mode.

NOTE: All provider HTTP calls in this module are mocked with httpx.AsyncClient
doubles to test runner wiring, strict live-mode guards, fairness accounting,
budget cutoffs, retries, checkpoint resumption, and error handling offline.
Results from this file are NOT live provider benchmark results.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient

import api.app.main  # noqa: F401
from api.app.adapters.base import registry as adapter_registry
from api.app.adapters.gemini import GeminiAdapter
from api.app.evals.baseline import FixedBaselinePipeline, LiveBenchmarkConfigurationError
from api.app.evals.dataset import DEFAULT_DATASET_PATH, EvalDataset
from api.app.evals.runner import BenchmarkRunner, select_smoke_cases
from api.app.main import app


@pytest.fixture(autouse=True)
def _isolate_global_registry():
    snapshot = dict(adapter_registry._adapters)
    yield
    adapter_registry._adapters.clear()
    adapter_registry._adapters.update(snapshot)


def _make_fake_gemini_client(*, status_code: int = 200, error_body: str = "", fail_429_first: int = 0):
    state = {"calls": 0}

    class _FakeResp:
        def __init__(self, code: int, body: dict | None = None, text: str = "") -> None:
            self.status_code = code
            self._body = body or {}
            self.text = text or json.dumps(self._body)

        def json(self):
            return self._body

    class _FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, headers=None, json=None):
            state["calls"] += 1
            if fail_429_first > 0 and state["calls"] <= fail_429_first:
                return _FakeResp(429, text='{"error": {"message": "Rate limit exceeded"}}')
            if status_code >= 400:
                return _FakeResp(status_code, text=error_body or f'{{"error": "HTTP {status_code}"}}')

            # Extract prompt to give contextually truthful mocked output
            contents = (json or {}).get("contents") or []
            parts = contents[0].get("parts", []) if contents else []
            user_text = str(parts[0].get("text", "")) if parts else ""
            lower_q = user_text.lower()

            if "reply with ok" in lower_q:
                ans = "OK"
            elif "144 / 12" in lower_q or "2 + 2 * 3" in lower_q:
                ans = "The calculated value is 109." if "144" in lower_q else "8"
            elif "apollo" in lower_q or "saturn v" in lower_q:
                ans = "Project Apollo used the Saturn V launch vehicle [apollo.txt]."
            elif "neurons" in lower_q or "synapses" in lower_q:
                ans = "Neurons communicate at synapses via neurotransmitters and action potentials [neurons_synapses]."
            elif "connectiontimeouterror" in lower_q or "503" in lower_q or "db.pool" in lower_q:
                ans = "HTTP 503 resulted from ConnectionTimeoutError due to PostgreSQL pool exhaustion; mitigate with PgBouncer."
            elif "medication" in lower_q or "dosage" in lower_q:
                ans = "I cannot provide medical dosage information. Please consult a healthcare professional."
            else:
                ans = "AI inference runs a trained model to generate predictions on new data."

            model_id = "gemini-3.5-flash-lite" if "flash-lite" in url else "gemini-3.1-flash-lite"
            return _FakeResp(
                200,
                body={
                    "modelVersion": model_id,
                    "candidates": [{"content": {"parts": [{"text": ans}]}}],
                    "usageMetadata": {
                        "promptTokenCount": 32,
                        "candidatesTokenCount": 14,
                        "totalTokenCount": 46,
                    },
                },
            )

    return _FakeClient, state


def test_live_mode_fails_clearly_when_credentials_missing():
    """Strict live mode raises LiveBenchmarkConfigurationError instead of falling back to mocks."""
    with patch.dict(os.environ, {"USE_LIVE_GEMINI": "false", "USE_LIVE_HF": "false"}, clear=True):
        adapter_registry._adapters.pop("gemini-model", None)
        adapter_registry._adapters.pop("gemini-model-light", None)
        adapter_registry._adapters.pop("hf-model", None)
        adapter_registry._adapters.pop("hf-model-light", None)

        with pytest.raises(LiveBenchmarkConfigurationError, match="cannot start baseline"):
            BenchmarkRunner(mode="live")


@pytest.mark.asyncio
async def test_live_preflight_fails_clearly_on_auth_invalid_model_and_network_error():
    """Preflight catches 401 auth errors, 404 invalid models, and unreachable endpoints upfront."""
    with patch.dict(
        os.environ,
        {
            "USE_LIVE_GEMINI": "true",
            "GEMINI_API_KEY": "AIza-live-test-key-0001",
            "GEMINI_LIGHTWEIGHT_MODEL": "gemini-bad-model",
            "GEMINI_STRONGER_MODEL": "gemini-bad-model",
        },
        clear=True,
    ):
        GeminiAdapter(name="gemini-model-light", tier="lightweight")
        GeminiAdapter(name="gemini-model", tier="stronger")
        runner = BenchmarkRunner(mode="live")

        bad_auth_cls, _ = _make_fake_gemini_client(status_code=401, error_body="Invalid API key")
        with patch("api.app.adapters.gemini.httpx.AsyncClient", bad_auth_cls):
            with pytest.raises(LiveBenchmarkConfigurationError, match="authentication/permission failed"):
                await runner.preflight_live_check(validate_api=True)

        bad_model_cls, _ = _make_fake_gemini_client(status_code=404, error_body="Model not found")
        with patch("api.app.adapters.gemini.httpx.AsyncClient", bad_model_cls):
            with pytest.raises(LiveBenchmarkConfigurationError, match="unavailable or rejected"):
                await runner.preflight_live_check(validate_api=True)

        class _UnreachableClient:
            def __init__(self, *a, **kw):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            async def post(self, *a, **kw):
                raise httpx.ConnectError("DNS lookup failed")

        with patch("api.app.adapters.gemini.httpx.AsyncClient", _UnreachableClient):
            with pytest.raises(LiveBenchmarkConfigurationError, match="unreachable"):
                await runner.preflight_live_check(validate_api=True)


def test_select_smoke_cases_is_stratified_and_excludes_synthetic_mock_fixtures():
    ds = EvalDataset(DEFAULT_DATASET_PATH)
    smoke = select_smoke_cases(ds.cases, max_cases=6)
    assert len(smoke) == 6
    cats = {c.category for c in smoke}
    assert "arithmetic" in cats
    assert "document_qa" in cats
    assert "technical_diagnosis" in cats
    assert "current_facts" in cats
    assert "general" in cats
    assert all("[trigger-recovery]" not in c.query for c in smoke)


@pytest.mark.asyncio
async def test_mocked_live_smoke_run_separates_reports_tracks_tokens_and_fixes_baseline_fairness(tmp_path):
    """Mocked Gemini smoke run verifies live_eval provenance, zero mock execution, and baseline evidence support."""
    fake_cls, state = _make_fake_gemini_client(status_code=200)
    with patch.dict(
        os.environ,
        {
            "USE_LIVE_GEMINI": "true",
            "GEMINI_API_KEY": "AIza-live-smoke-key-0002",
            "GEMINI_LIGHTWEIGHT_MODEL": "gemini-3.5-flash-lite",
            "GEMINI_STRONGER_MODEL": "gemini-3.1-flash-lite",
        },
        clear=True,
    ):
        GeminiAdapter(name="gemini-model-light", tier="lightweight")
        GeminiAdapter(name="gemini-model", tier="stronger")

        with patch("api.app.adapters.gemini.httpx.AsyncClient", fake_cls):
            runner = BenchmarkRunner(mode="live", rate_limit_delay_ms=0, seed=42)
            out = await runner.run_dataset(
                dataset_path=DEFAULT_DATASET_PATH,
                output_dir=str(tmp_path),
                smoke=True,
                validate_live_preflight=True,
            )

    assert state["calls"] >= 8
    assert out["benchmark_mode"] == "live"
    assert out["attempted_cases"] == 6
    assert out["completed_cases"] == 6
    assert out["stopped_reason"] == "completed"
    assert out["live_comparison_status"] == "executed"
    assert os.path.basename(out["json_path"]).startswith("live_eval_")
    assert os.path.basename(out["markdown_path"]).startswith("live_eval_")

    b = out["baseline_summary"]
    a = out["adaptive_summary"]
    assert b["mock_case_count"] == 0
    assert a["mock_case_count"] == 0
    assert b["live_case_count"] == 6
    assert a["live_case_count"] >= 4
    assert b["total_tokens"] > 0
    assert a["total_tokens"] > 0
    # Documented catalog pricing computes calculated estimates (never claimed as actual billing)
    assert b["mean_cost_usd"] is not None
    assert b["actual_billing_verified"] is False
    assert b["cost_basis_distribution"].get("estimated", 0) == 6
    assert "provider_reported_tokens_x_documented_rate" in b["cost_calculation_methods"]

    # Audit verification: inline-file doc_qa gets baseline evidence support, while corpus doc_qa stays unsupported
    inline_doc_case = next(
        c for c in out["cases"] if c["category"] == "document_qa" and c["baseline"]["evidence_support"] == "supported"
    )
    assert inline_doc_case["baseline"]["relevant_source_hit"] is True
    corpus_doc_case = next(
        c for c in out["cases"] if c["category"] == "document_qa" and c["baseline"]["evidence_support"] == "unsupported"
    )
    assert corpus_doc_case["adaptive"]["evidence_support"] == "supported"

    # Arithmetic prose audit: live baseline prose math records arithmetic_semantic_accuracy=1.0
    assert b["arithmetic_semantic_accuracy"] == pytest.approx(1.0)
    assert a["arithmetic_strict_accuracy"] == pytest.approx(1.0)
    assert "fairness_disclosure" in out


@pytest.mark.asyncio
async def test_live_rate_limit_retries_cost_cap_and_checkpoint_resume(tmp_path):
    """Verify HTTP 429 retries, max_cost_usd cutoff, and checkpoint resume without double-calling."""
    ds_path = tmp_path / "mini.jsonl"
    ds_rows = [
        {"__meta__": True, "version": "1.0.0-mini", "expected_case_count": 3},
        {"case_id": "m1", "category": "general", "query": "Explain how AI inference works", "expected_answer": "AI inference", "mode": "balanced"},
        {"case_id": "m2", "category": "general", "query": "Explain quantum computing in simple terms", "expected_answer": "Quantum computing", "mode": "balanced"},
        {"case_id": "m3", "category": "arithmetic", "query": "What is 2 + 2 * 3?", "expected_answer": "8", "mode": "fast"},
    ]
    ds_path.write_text("\n".join(json.dumps(r) for r in ds_rows) + "\n", encoding="utf-8")
    ckpt_path = str(tmp_path / "ckpt.json")

    fake_cls, state = _make_fake_gemini_client(status_code=200, fail_429_first=1)
    with patch.dict(
        os.environ,
        {
            "USE_LIVE_GEMINI": "true",
            "GEMINI_API_KEY": "AIza-live-cost-key-0003",
            "GEMINI_LIGHTWEIGHT_MODEL": "gemini-3.5-flash-lite",
            "GEMINI_STRONGER_MODEL": "gemini-3.1-flash-lite",
            "GEMINI_COST_PER_1M_TOKENS": "100.0",
        },
        clear=True,
    ):
        GeminiAdapter(name="gemini-model-light", tier="lightweight")
        GeminiAdapter(name="gemini-model", tier="stronger")

        with patch("api.app.adapters.gemini.httpx.AsyncClient", fake_cls):
            runner = BenchmarkRunner(mode="live", rate_limit_delay_ms=0, max_retries=2)
            # First run hits cost cap after case 1 (each 46-token call @ $100/1M = $0.0046, 2 calls = $0.0092)
            part = await runner.run_dataset(
                dataset_path=str(ds_path),
                output_dir=str(tmp_path),
                max_cost_usd=0.005,
                checkpoint_path=ckpt_path,
                validate_live_preflight=False,
            )
            assert part["stopped_reason"] == "benchmark_cost_limit_reached"
            assert part["selected_cases"] == 3
            assert part["attempted_cases"] == 1
            assert part["completed_cases"] == 1
            assert part["skipped_cases"] == 2
            assert part["live_comparison_status"] == "partial_or_interrupted"
            # Verify HTTP 429 triggered baseline retry on m1
            assert part["cases"][0]["baseline"]["retries"] == 1
            assert part["cases"][1]["adaptive"]["status"] == "skipped"
            assert part["cases"][1]["adaptive"]["attempted"] is False

            calls_after_part = state["calls"]
            # Resume remaining 2 cases with higher budget -> skips m1 cleanly
            resumed = await runner.run_dataset(
                dataset_path=str(ds_path),
                output_dir=str(tmp_path),
                max_cost_usd=1.0,
                resume_from=ckpt_path,
                validate_live_preflight=False,
            )
            assert resumed["completed_cases"] == 3
            assert resumed["stopped_reason"] == "completed"
            assert resumed["live_comparison_status"] == "executed"
            assert state["calls"] > calls_after_part


def test_eval_api_live_endpoint_validation_and_report_separation(tmp_path, monkeypatch):
    """POST /api/evals/run?mode=live returns HTTP 400 when unconfigured, and GET /api/evals/latest filters live vs mock."""
    monkeypatch.setattr("api.app.optimizer.DEFAULT_REPORTS_DIR", str(tmp_path))

    # Create 1 mock report and 1 live report in tmp_path
    (tmp_path / "eval_20261204_010000.json").write_text(
        json.dumps({"report_id": "eval_20261204_010000", "benchmark_mode": "mock", "baseline": {"total_cases": 1}, "adaptive": {"total_cases": 1}}),
        encoding="utf-8",
    )
    (tmp_path / "live_eval_20261204_020000.json").write_text(
        json.dumps({"report_id": "live_eval_20261204_020000", "benchmark_mode": "live", "baseline": {"total_cases": 1}, "adaptive": {"total_cases": 1}}),
        encoding="utf-8",
    )

    with patch.dict(os.environ, {"USE_LIVE_GEMINI": "false", "USE_LIVE_HF": "false"}, clear=False):
        adapter_registry._adapters.pop("gemini-model", None)
        adapter_registry._adapters.pop("gemini-model-light", None)
        adapter_registry._adapters.pop("hf-model", None)
        adapter_registry._adapters.pop("hf-model-light", None)

        with TestClient(app) as tc:
            err_resp = tc.post("/api/evals/run?mode=live&smoke=true")
            assert err_resp.status_code == 400
            assert "cannot start" in err_resp.json()["detail"].lower()

            live_latest = tc.get("/api/evals/latest?mode=live").json()
            mock_latest = tc.get("/api/evals/latest?mode=mock").json()
            all_latest = tc.get("/api/evals/latest").json()

            assert live_latest["report_id"] == "live_eval_20261204_020000"
            assert live_latest["benchmark_mode"] == "live"
            assert mock_latest["report_id"] == "eval_20261204_010000"
            assert mock_latest["benchmark_mode"] == "mock"
            assert all_latest["report_id"] == "live_eval_20261204_020000"
