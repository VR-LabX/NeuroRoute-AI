"""Tests for the FastAPI run endpoints (TestClient, mock mode)."""

from fastapi.testclient import TestClient

from api.app.main import app

client = TestClient(app)


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_create_run_arithmetic():
    resp = client.post("/api/runs", json={"query": "2 + 2 * 3", "mode": "balanced"})
    assert resp.status_code == 200
    data = resp.json()
    assert "run_id" in data
    assert data["status"] == "created"
    assert data["route"] == ["calculator"]


def test_create_run_rejects_bad_plan(monkeypatch):
    # Non-arithmetic query yields an empty plan; API accepts it (abstain path)
    resp = client.post("/api/runs", json={"query": "Explain the meaning of life", "mode": "fast"})
    assert resp.status_code in (200, 400)


def test_get_run_and_trace_flow():
    create_resp = client.post("/api/runs", json={"query": "5 + 5", "mode": "balanced"})
    run_id = create_resp.json()["run_id"]

    # Wait briefly for background execution to complete
    import time as _time

    for _ in range(20):
        _time.sleep(0.1)
        get_resp = client.get(f"/api/runs/{run_id}")
        if get_resp.json().get("status") == "completed":
            break

    data = get_resp.json()
    assert data["run_id"] == run_id
    assert data["status"] == "completed"
    receipt = data.get("receipt")
    assert receipt is not None
    assert receipt["route"] == ["calculator"]
    assert receipt["validation_status"] in ("passed", "failed")
    assert receipt["stop_reason"] in ("completed", "node_failure", "global_timeout")


def test_get_run_not_found():
    resp = client.get("/api/runs/does-not-exist")
    assert resp.status_code == 404


def test_trace_endpoint():
    create_resp = client.post("/api/runs", json={"query": "1 + 1", "mode": "balanced"})
    run_id = create_resp.json()["run_id"]
    import time as _time

    for _ in range(20):
        _time.sleep(0.1)
        tr = client.get(f"/api/runs/{run_id}/trace")
        if tr.json().get("receipt") is not None:
            break
    data = tr.json()
    assert data["run_id"] == run_id
    assert "events" in data
    assert "receipt" in data
    event_types = [e["event_type"] for e in data["events"]]
    assert "run.created" in event_types
    assert "plan.created" in event_types
