"""Tests for CSV and PDF report generation from real database records."""

from __future__ import annotations

from src.database import create_detection, create_machine
from src.report_generator import generate_detection_pdf, generate_detections_csv


def test_csv_and_pdf_generation(isolated_env) -> None:
    m = create_machine(machine_code="GEN-001", name="Backup Diesel Gen", category_slug="generators")
    det = create_detection(
        machine_id=m["id"],
        category_slug="generators",
        detection_mode="upload",
        prediction="Abnormal",
        confidence=0.88,
        confidence_is_calibrated=False,
        model_name="Random Forest",
        model_version="v1.0",
        audio_duration_sec=3.5,
        sample_rate=16000,
        analysis_latency_ms=42.5,
        feature_summary={"rms_energy_mean": 0.1234, "spectral_centroid_mean": 1450.2, "_total_features": 120.0},
        suggested_action="Inspect alternator bearings.",
    )
    csv_bytes = generate_detections_csv([det])
    csv_text = csv_bytes.decode("utf-8")
    assert "detection_code" in csv_text
    assert det["detection_code"] in csv_text
    assert "GEN-001" in csv_text

    pdf_bytes = generate_detection_pdf(det)
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 1000
