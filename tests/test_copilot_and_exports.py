"""Tests for AI Maintenance Copilot, Matplotlib PNG charts, Fleet PDF, and Project ZIP exports."""

from __future__ import annotations

import io
import zipfile

from fastapi.testclient import TestClient

from backend.main import app
from src.copilot_engine import run_copilot_query
from src.database import (
    create_alert_record,
    create_detection,
    create_machine,
    get_dashboard_metrics,
    list_alerts,
    list_detections,
    list_machines,
    list_model_evaluations,
)
from src.report_generator import generate_fleet_summary_pdf, generate_project_bundle_zip


def test_fleet_pdf_and_zip_bundle(isolated_env, trained_test_model) -> None:
    m = create_machine(machine_code="FAN-200", name="Bundle Test Fan", category_slug="fans_blowers")
    d = create_detection(
        machine_id=m["id"],
        category_slug="fans_blowers",
        detection_mode="upload",
        prediction="Abnormal",
        confidence=0.84,
        model_name="Test RF",
        model_version="v1",
    )
    create_alert_record(
        machine_id=m["id"],
        category_slug="fans_blowers",
        severity="Warning",
        title="Test warning",
        description="Test desc",
        detection_id=d["id"],
    )

    kwargs = dict(
        metrics=get_dashboard_metrics(),
        machines=list_machines(),
        detections=list_detections(),
        alerts=list_alerts(),
        evaluations=list_model_evaluations(),
    )
    pdf = generate_fleet_summary_pdf(**kwargs)
    assert pdf.startswith(b"%PDF") and len(pdf) > 1000

    zbytes = generate_project_bundle_zip(**kwargs)
    with zipfile.ZipFile(io.BytesIO(zbytes), "r") as zf:
        names = set(zf.namelist())
        assert {
            "bundle_manifest.json",
            "fleet_summary_report.pdf",
            "machines.csv",
            "detections.csv",
            "alerts.csv",
            "model_evaluations.json",
        }.issubset(names)
        assert zf.read("fleet_summary_report.pdf").startswith(b"%PDF")
        assert b"FAN-200" in zf.read("machines.csv")


def test_copilot_slash_commands_and_png_charts(isolated_env, trained_test_model) -> None:
    create_machine(machine_code="PMP-300", name="Copilot Pump", category_slug="pumps")
    for cmd in ("/summary", "/help", "/alerts", "/machines", "/models"):
        resp = run_copilot_query(cmd)
        assert resp.markdown.strip()
        assert resp.used_llm is False
        for ch in resp.charts:
            assert ch.png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
            assert len(ch.png_bytes) > 5000


def test_report_export_api_endpoints(isolated_env, trained_test_model) -> None:
    client = TestClient(app)
    r_pdf = client.get("/reports/fleet/pdf")
    assert r_pdf.status_code == 200 and r_pdf.content.startswith(b"%PDF")
    r_zip = client.get("/reports/bundle/zip")
    assert r_zip.status_code == 200 and r_zip.content[:2] == b"PK"

    r_ask = client.post("/copilot/ask", json={"query": "/summary"})
    assert r_ask.status_code == 200
    body = r_ask.json()
    assert "Fleet Operations Summary" in body["markdown"]
    assert isinstance(body["charts"], list) and len(body["charts"]) >= 1
    assert body["charts"][0]["png_base64"]

    r_models = client.post("/copilot/ask", json={"query": "/models"})
    assert r_models.status_code == 200
    assert "Model Registry Summary" in r_models.json()["markdown"]


def test_floating_assistant_telemetry_payload(isolated_env, trained_test_model) -> None:
    from src.floating_assistant import build_telemetry_payload

    payload = build_telemetry_payload()
    assert payload["metrics"]["totalCategories"] == 13
    assert payload["metrics"]["modelsReady"] >= 1
    assert isinstance(payload["models"], list)
