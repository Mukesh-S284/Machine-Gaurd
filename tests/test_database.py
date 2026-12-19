"""Unit & integration tests for SQLAlchemy database schema, CRUD, seeding, and dashboard metrics."""

from __future__ import annotations

from src.config import MACHINE_CATEGORIES
from src.database import (
    create_alert_record,
    create_detection,
    create_machine,
    delete_machine,
    get_dashboard_metrics,
    get_machine,
    list_alerts,
    list_categories,
    list_detections,
    list_machines,
    resolve_alert,
    update_machine,
    update_setting,
)


def test_seed_contains_all_12_plus_other_categories(isolated_env) -> None:
    cats = list_categories()
    assert len(cats) == len(MACHINE_CATEGORIES) == 13
    slugs = {c["slug"] for c in cats}
    for expected in (
        "electric_motors", "pumps", "fans_blowers", "compressors", "gearboxes",
        "conveyor_systems", "valves", "cnc_machines", "hydraulic_systems",
        "linear_systems", "industrial_robots", "generators", "other",
    ):
        assert expected in slugs


def test_machine_crud_lifecycle(isolated_env) -> None:
    m = create_machine(
        machine_code="PMP-001",
        name="Primary Coolant Pump",
        category_slug="pumps",
        machine_type="Centrifugal pump",
        location="Bay A",
        department="Utilities",
    )
    assert m["id"] > 0
    assert get_machine(m["id"])["machine_code"] == "PMP-001"
    assert len(list_machines(category_slug="pumps")) == 1

    # Duplicate code rejected
    try:
        create_machine(machine_code="PMP-001", name="Dup", category_slug="pumps")
        raise AssertionError("Expected duplicate machine_code error")
    except ValueError:
        pass

    upd = update_machine(m["id"], location="Bay B", operational_status="Maintenance")
    assert upd["location"] == "Bay B"
    assert upd["operational_status"] == "Maintenance"

    assert delete_machine(m["id"]) is True
    assert get_machine(m["id"]) is None


def test_detection_alert_and_metrics(isolated_env) -> None:
    m = create_machine(machine_code="FAN-009", name="Exhaust Fan 9", category_slug="fans_blowers")
    det = create_detection(
        machine_id=m["id"],
        category_slug="fans_blowers",
        detection_mode="upload",
        prediction="Abnormal",
        confidence=0.91,
        confidence_is_calibrated=False,
        model_name="Test RF",
        model_version="v1",
    )
    assert det["detection_code"].startswith("DET-")
    assert get_machine(m["id"])["health_status"] == "Abnormal"

    alert = create_alert_record(
        machine_id=m["id"],
        category_slug="fans_blowers",
        severity="Critical",
        title="High vibration noise",
        description="Test alert",
        detection_id=det["id"],
    )
    assert alert["status"] == "Unresolved"
    resolved = resolve_alert(alert["id"], "Replaced worn bearing")
    assert resolved["status"] == "Resolved"
    assert resolved["resolution_notes"] == "Replaced worn bearing"

    metrics = get_dashboard_metrics()
    assert metrics["total_machines"] == 1
    assert metrics["abnormal_machines"] == 1
    assert metrics["total_detections"] == 1
    assert metrics["total_alerts"] == 1
    assert metrics["unresolved_alerts"] == 0
    assert len(list_detections(search="FAN-009")) == 1
    assert len(list_alerts(status="Resolved")) == 1


def test_settings_validation(isolated_env) -> None:
    ok, _ = update_setting("sample_rate", 16000)
    assert ok is True
    bad, msg = update_setting("sample_rate", 500)
    assert bad is False and "between" in msg
    bad_fft, _ = update_setting("n_fft", 1000)
    assert bad_fft is False
