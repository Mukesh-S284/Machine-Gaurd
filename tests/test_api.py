"""Integration tests for FastAPI REST endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.main import app
from tests.conftest import make_sine_signal, make_wav_bytes


def test_api_end_to_end(isolated_env, trained_test_model) -> None:
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_cats = client.get("/categories")
    assert r_cats.status_code == 200
    assert len(r_cats.json()) == 13

    # Create machine
    payload = {
        "machine_code": "API-FAN-1",
        "name": "API Exhaust Fan",
        "category_slug": "fans_blowers",
        "machine_type": "Exhaust fan",
        "location": "Roof Unit 2",
    }
    r_create = client.post("/machines", json=payload)
    assert r_create.status_code == 201
    mid = r_create.json()["id"]

    # Read / Update
    assert client.get(f"/machines/{mid}").status_code == 200
    r_upd = client.put(f"/machines/{mid}", json={"location": "Roof Unit 3"})
    assert r_upd.status_code == 200
    assert r_upd.json()["location"] == "Roof Unit 3"

    # Reject invalid upload format
    r_bad = client.post(
        "/audio/analyze",
        files={"file": ("clip.mp3", b"fake", "audio/mpeg")},
        data={"category_slug": "fans_blowers", "machine_id": str(mid)},
    )
    assert r_bad.status_code == 400

    # Valid upload triggers model inference and persists detection
    wav_bytes = make_wav_bytes(make_sine_signal(1850.0, 2.0, 16000, noise_std=0.25, seed=5), 16000)
    r_ok = client.post(
        "/audio/analyze",
        files={"file": ("fan_clip.wav", wav_bytes, "audio/wav")},
        data={"category_slug": "fans_blowers", "machine_id": str(mid)},
    )
    assert r_ok.status_code == 200
    data = r_ok.json()
    assert data["model_available"] is True
    assert data["prediction"] in {"Normal", "Abnormal"}
    det_id = data["detection_id"]
    assert det_id is not None

    # Fetch detection + CSV + PDF reports
    assert client.get(f"/detections/{det_id}").status_code == 200
    assert client.get("/detections/export/csv").status_code == 200
    r_pdf = client.get(f"/detections/{det_id}/report/pdf")
    assert r_pdf.status_code == 200 and r_pdf.content.startswith(b"%PDF")

    # Models & sessions & settings
    assert client.get("/models").status_code == 200
    assert client.get("/models/fans_blowers").status_code == 200
    assert client.get("/monitoring/sessions").status_code == 200
    assert client.get("/settings").status_code == 200
    assert client.put("/settings/sample_rate", json={"value": 16000}).status_code == 200
    assert client.put("/settings/sample_rate", json={"value": 100}).status_code == 400

    # Resolve alert if created
    alerts = client.get("/alerts").json()
    if alerts:
        aid = alerts[0]["id"]
        assert client.put(f"/alerts/{aid}/resolve", json={"resolution_notes": "Checked"}).status_code == 200

    # Delete machine
    assert client.delete(f"/machines/{mid}").status_code == 200
    assert client.get(f"/machines/{mid}").status_code == 404
