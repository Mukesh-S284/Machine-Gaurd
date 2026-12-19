"""Isolated, read-only sample demonstration workspace for Try Demo visitors.

STRICT SEPARATION:
- Zero writes or reads to real registered user tables.
- Every record is explicitly tagged as a SAMPLE demonstration record so visitors,
  recruiters, and HR reviewers never confuse sample analytics with live machine data.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from src.config import CATEGORY_BY_SLUG, MACHINE_CATEGORIES
from src.database import list_categories as _db_list_categories


def _ago(*, days: int = 0, hours: int = 0, minutes: int = 0) -> datetime:
    return datetime.now(timezone.utc) - timedelta(days=days, hours=hours, minutes=minutes)


def get_demo_machines() -> list[dict[str, Any]]:
    """Return realistic sample industrial machines purely in memory."""
    raw = [
        (1001, "DEMO-MTR-01", "[SAMPLE] Induction Motor Line A", "electric_motors", "Induction motor", "Siemens", "1LE1003", "Bay 1 - Assembly", "Production", "2023-04-12", "Active", "Normal"),
        (1002, "DEMO-MTR-02", "[SAMPLE] Servo Drive Axis 3", "electric_motors", "Servo motor", "ABB", "M3BP-160", "Bay 2 - Packaging", "Production", "2024-01-20", "Active", "Abnormal"),
        (1003, "DEMO-PMP-01", "[SAMPLE] Coolant Centrifugal Pump", "pumps", "Centrifugal pump", "Grundfos", "CR-15-04", "Utility Room", "Facilities", "2022-09-05", "Active", "Normal"),
        (1004, "DEMO-FAN-01", "[SAMPLE] Exhaust Blower North", "fans_blowers", "Exhaust fan", "Ebm-papst", "R3G280", "Roof Unit B", "HVAC", "2021-11-18", "Active", "Normal"),
        (1005, "DEMO-VLV-01", "[SAMPLE] Pneumatic Control Valve V4", "valves", "Pneumatic valve", "Emerson", "Fisher-EZ", "Process Line C", "Process", "2023-07-02", "Active", "Abnormal"),
        (1006, "DEMO-GRB-01", "[SAMPLE] Main Conveyor Gearbox", "gearboxes", "Industrial gearbox", "SEW-Eurodrive", "KF87", "Bay 3 - Dispatch", "Logistics", "2022-02-14", "Maintenance", "Normal"),
        (1007, "DEMO-CNC-01", "[SAMPLE] 5-Axis Milling Center", "cnc_machines", "Milling machine", "Haas", "UMC-500", "Toolroom", "Machining", "2024-05-08", "Active", "Normal"),
        (1008, "DEMO-ROB-01", "[SAMPLE] Palletizer Robotic Arm", "industrial_robots", "Robotic arm", "FANUC", "M-20iD", "Bay 4 - Endline", "Automation", "2023-10-30", "Active", "Normal"),
    ]
    out: list[dict[str, Any]] = []
    for idx, (mid, code, name, slug, mtype, mfg, model, loc, dept, inst, op, health) in enumerate(raw):
        out.append(
            {
                "id": mid,
                "owner_user_id": None,
                "machine_code": code,
                "name": name,
                "category_slug": slug,
                "category_name": CATEGORY_BY_SLUG[slug].name,
                "machine_type": mtype,
                "manufacturer": mfg,
                "model_number": model,
                "location": loc,
                "department": dept,
                "installation_date": inst,
                "operational_status": op,
                "health_status": health,
                "notes": "Simulated demonstration asset (not a live plant machine).",
                "created_at": _ago(days=30 - idx * 2),
                "updated_at": _ago(hours=idx + 1),
                "is_demo": True,
            }
        )
    return out


def get_demo_detections() -> list[dict[str, Any]]:
    """Return clearly tagged sample detections spanning the last 14 days."""
    machines = {m["id"]: m for m in get_demo_machines()}
    specs = [
        (5001, "DEMO-DET-01", 1002, "upload", "Abnormal", 0.91, True, 0.91, "SVC (RBF)", "v20261219_152119", 10.0, 16000, 1, 84.2, "Unresolved", 0, 2, 15),
        (5002, "DEMO-DET-02", 1005, "upload", "Abnormal", 0.78, True, 0.78, "SVC (RBF)", "v20261219_145152", 10.0, 16000, 1, 79.4, "Unresolved", 0, 5, 40),
        (5003, "DEMO-DET-03", 1001, "upload", "Normal", 0.95, True, 0.05, "SVC (RBF)", "v20261219_152119", 10.0, 16000, 1, 76.1, "None", 1, 3, 0),
        (5004, "DEMO-DET-04", 1003, "upload", "Normal", 0.84, True, 0.16, "RandomForestClassifier", "v20261219_145139", 10.0, 16000, 1, 91.5, "None", 1, 8, 0),
        (5005, "DEMO-DET-05", 1007, "upload", "Normal", 0.82, True, 0.18, "SVC (RBF)", "v20261219_153239", 10.0, 16000, 1, 82.0, "None", 2, 6, 0),
        (5006, "DEMO-DET-06", 1008, "realtime", "Normal", 0.74, False, 0.26, "RandomForestClassifier", "v20261219_153043", 2.0, 16000, 1, 41.3, "None", 3, 4, 0),
        (5007, "DEMO-DET-07", 1006, "upload", "Abnormal", 0.72, True, 0.72, "RandomForestClassifier", "v20261219_145322", 10.0, 16000, 1, 88.7, "Resolved", 4, 11, 0),
        (5008, "DEMO-DET-08", 1004, "upload", "Normal", 0.69, True, 0.31, "SVC (RBF)", "v20261219_151932", 10.0, 16000, 1, 95.2, "None", 5, 2, 0),
        (5009, "DEMO-DET-09", 1001, "upload", "Normal", 0.93, True, 0.07, "SVC (RBF)", "v20261219_152119", 10.0, 16000, 1, 75.8, "None", 7, 1, 0),
        (5010, "DEMO-DET-10", 1002, "upload", "Normal", 0.88, True, 0.12, "SVC (RBF)", "v20261219_152119", 10.0, 16000, 1, 77.6, "None", 9, 5, 0),
    ]
    out: list[dict[str, Any]] = []
    for (did, dcode, mid, mode, pred, conf, cal, ascore, mname, mver, dur, sr, ch, lat, al_stat, d_ago, h_ago, m_ago) in specs:
        m = machines[mid]
        cat = CATEGORY_BY_SLUG[m["category_slug"]]
        out.append(
            {
                "id": did,
                "detection_code": dcode,
                "machine_id": mid,
                "machine_code": m["machine_code"],
                "machine_name": m["name"],
                "category_slug": m["category_slug"],
                "category_name": cat.name,
                "session_id": None,
                "detection_mode": mode,
                "prediction": pred,
                "specific_fault_label": None,
                "confidence": conf,
                "confidence_is_calibrated": cal,
                "anomaly_score": ascore,
                "model_name": mname,
                "model_version": mver,
                "audio_duration_sec": dur,
                "sample_rate": sr,
                "channels": ch,
                "file_size_bytes": int(dur * sr * 2),
                "audio_ref": None,
                "analysis_latency_ms": lat,
                "feature_summary": {
                    "rms_energy_mean": 0.142 if pred == "Abnormal" else 0.068,
                    "rms_energy_std": 0.039 if pred == "Abnormal" else 0.012,
                    "spectral_centroid_mean": 2840.5 if pred == "Abnormal" else 1320.2,
                    "zero_crossing_rate_mean": 0.184 if pred == "Abnormal" else 0.071,
                    "mfcc_1_mean": -142.3 if pred == "Abnormal" else -218.7,
                    "_total_features": 120.0,
                },
                "suggested_action": (
                    "[SAMPLE DEMO RECORD] "
                    + (cat.inspection_abnormal if pred == "Abnormal" else cat.inspection_normal)
                ),
                "alert_status": al_stat,
                "alert_code": f"DEMO-ALT-0{1 if did == 5001 else 2 if did == 5002 else 3}" if al_stat != "None" else None,
                "timestamp": _ago(days=d_ago, hours=h_ago, minutes=m_ago),
                "is_demo": True,
            }
        )
    return out


def get_demo_alerts() -> list[dict[str, Any]]:
    machines = {m["id"]: m for m in get_demo_machines()}
    return [
        {
            "id": 9001,
            "alert_code": "DEMO-ALT-01",
            "machine_id": 1002,
            "machine_code": machines[1002]["machine_code"],
            "machine_name": machines[1002]["name"],
            "detection_id": 5001,
            "detection_code": "DEMO-DET-01",
            "category_slug": "electric_motors",
            "category_name": "Electric Motors",
            "severity": "Critical",
            "title": "[SAMPLE] Abnormal acoustic condition flagged on DEMO-MTR-02",
            "description": "Simulated demonstration alert showing how MachineGuard AI flags elevated acoustic anomalies for inspection. Not a live plant event.",
            "suggested_inspection": CATEGORY_BY_SLUG["electric_motors"].inspection_abnormal,
            "status": "Unresolved",
            "created_at": _ago(hours=2, minutes=15),
            "resolved_at": None,
            "resolution_notes": "",
            "is_demo": True,
        },
        {
            "id": 9002,
            "alert_code": "DEMO-ALT-02",
            "machine_id": 1005,
            "machine_code": machines[1005]["machine_code"],
            "machine_name": machines[1005]["name"],
            "detection_id": 5002,
            "detection_code": "DEMO-DET-02",
            "category_slug": "valves",
            "category_name": "Valves",
            "severity": "Warning",
            "title": "[SAMPLE] Potential pneumatic valve chatter on DEMO-VLV-01",
            "description": "Simulated demonstration alert for recruiter/HR walkthrough. No real industrial valve is connected.",
            "suggested_inspection": CATEGORY_BY_SLUG["valves"].inspection_abnormal,
            "status": "Unresolved",
            "created_at": _ago(hours=5, minutes=40),
            "resolved_at": None,
            "resolution_notes": "",
            "is_demo": True,
        },
        {
            "id": 9003,
            "alert_code": "DEMO-ALT-03",
            "machine_id": 1006,
            "machine_code": machines[1006]["machine_code"],
            "machine_name": machines[1006]["name"],
            "detection_id": 5007,
            "detection_code": "DEMO-DET-07",
            "category_slug": "gearboxes",
            "category_name": "Gearboxes and Gear Drives",
            "severity": "Warning",
            "title": "[SAMPLE] Gearbox noise deviation resolved on DEMO-GRB-01",
            "description": "Simulated resolved alert example demonstrating maintenance closure workflow.",
            "suggested_inspection": CATEGORY_BY_SLUG["gearboxes"].inspection_abnormal,
            "status": "Resolved",
            "created_at": _ago(days=4, hours=11),
            "resolved_at": _ago(days=3, hours=18),
            "resolution_notes": "Sample note: Lubrication schedule completed and re-screened normal.",
            "is_demo": True,
        },
    ]


def get_demo_sessions() -> list[dict[str, Any]]:
    machines = {m["id"]: m for m in get_demo_machines()}
    return [
        {
            "id": 8001,
            "session_code": "DEMO-SES-01",
            "machine_id": 1008,
            "machine_code": machines[1008]["machine_code"],
            "machine_name": machines[1008]["name"],
            "category_slug": "industrial_robots",
            "status": "Stopped",
            "sample_rate": 16000,
            "window_duration_sec": 2.0,
            "hop_duration_sec": 1.0,
            "start_time": _ago(days=3, hours=4, minutes=12),
            "end_time": _ago(days=3, hours=4, minutes=2),
            "total_windows_processed": 120,
            "abnormal_windows": 2,
            "abnormal_events": 0,
            "avg_latency_ms": 42.6,
            "notes": "Sample session log (demonstration data only).",
        }
    ]


def get_demo_categories() -> list[dict[str, Any]]:
    """Pair real platform ML model statuses with sample demo machine/detection counts."""
    cats = _db_list_categories()
    demo_m = get_demo_machines()
    demo_d = get_demo_detections()
    m_counts: dict[str, int] = {}
    d_counts: dict[str, int] = {}
    for m in demo_m:
        m_counts[m["category_slug"]] = m_counts.get(m["category_slug"], 0) + 1
    for d in demo_d:
        d_counts[d["category_slug"]] = d_counts.get(d["category_slug"], 0) + 1
    for c in cats:
        c["machine_count"] = m_counts.get(c["slug"], 0)
        c["detection_count"] = d_counts.get(c["slug"], 0)
    return cats


def get_demo_dashboard_metrics() -> dict[str, Any]:
    machines = get_demo_machines()
    detections = get_demo_detections()
    alerts = get_demo_alerts()
    cats = get_demo_categories()

    cat_dist: dict[str, int] = {}
    for m in machines:
        short = CATEGORY_BY_SLUG[m["category_slug"]].short_name
        cat_dist[short] = cat_dist.get(short, 0) + 1

    pred_dist: dict[str, int] = {}
    daily: dict[str, dict[str, int]] = {}
    for d in detections:
        pred_dist[d["prediction"]] = pred_dist.get(d["prediction"], 0) + 1
        day = d["timestamp"].strftime("%Y-%m-%d")
        bucket = daily.setdefault(day, {"Normal": 0, "Abnormal": 0, "Other": 0})
        if d["prediction"] == "Normal":
            bucket["Normal"] += 1
        elif d["prediction"] == "Abnormal":
            bucket["Abnormal"] += 1
        else:
            bucket["Other"] += 1

    return {
        "total_machines": len(machines),
        "monitored_machines": 0,  # Never fabricate an active live mic session
        "normal_machines": sum(1 for m in machines if m["health_status"] == "Normal"),
        "abnormal_machines": sum(1 for m in machines if m["health_status"] == "Abnormal"),
        "total_detections": len(detections),
        "total_alerts": len(alerts),
        "unresolved_alerts": sum(1 for a in alerts if a["status"] == "Unresolved"),
        "models_available": sum(1 for c in cats if c["model_available"]),
        "total_categories": len(MACHINE_CATEGORIES),
        "category_distribution": cat_dist,
        "prediction_distribution": pred_dist,
        "daily_detections": daily,
        "recent_activity": detections[:8],
        "is_demo": True,
    }
