"""Alert evaluation, severity mapping, and cooldown deduplication."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from src.config import CATEGORY_BY_SLUG
from src.database import create_alert_record, get_all_settings, get_last_alert_time


def get_inspection_action(category_slug: str, prediction: str, specific_fault_label: str | None = None) -> str:
    """Return honest, safety-aligned recommended inspection guidance."""
    cat = CATEGORY_BY_SLUG.get(category_slug)
    if prediction == "Normal":
        return cat.inspection_normal if cat else "Continue standard scheduled monitoring."
    if prediction == "Abnormal":
        base = cat.inspection_abnormal if cat else "Schedule qualified mechanical inspection following LOTO procedures."
        if specific_fault_label:
            return f"Model flagged '{specific_fault_label}'. {base}"
        return base
    return (
        "No valid prediction was produced. Verify that a compatible trained model is registered "
        "for this machine category and inspect manually if abnormal sound is suspected."
    )


def determine_severity(confidence: float | None, anomaly_score: float | None, abnormal_threshold: float) -> str:
    if confidence is not None:
        if confidence >= max(0.85, abnormal_threshold + 0.25):
            return "Critical"
        return "Warning"
    if anomaly_score is not None and anomaly_score >= 0.75:
        return "Critical"
    return "Warning"


def maybe_create_alert(
    *,
    machine_id: int,
    machine_code: str,
    category_slug: str,
    detection_id: int | None,
    prediction: str,
    confidence: float | None,
    anomaly_score: float | None,
    specific_fault_label: str | None = None,
    detection_mode: str = "upload",
    cooldown_sec: int | None = None,
    threshold: float | None = None,
) -> dict[str, Any] | None:
    """Create an alert for an Abnormal detection while respecting alert settings and cooldown."""
    if prediction != "Abnormal":
        return None

    settings = get_all_settings()
    if not settings.get("alerts_enabled", True):
        return None

    eff_cooldown = int(settings.get("alert_cooldown_sec", 60)) if cooldown_sec is None else int(cooldown_sec)
    eff_threshold = float(settings.get("abnormal_threshold", 0.5)) if threshold is None else float(threshold)

    if eff_cooldown > 0:
        last_ts = get_last_alert_time(machine_id)
        if last_ts is not None:
            elapsed = (datetime.now(timezone.utc) - last_ts).total_seconds()
            if elapsed < eff_cooldown:
                return None

    severity = determine_severity(confidence, anomaly_score, eff_threshold)
    cat_name = CATEGORY_BY_SLUG[category_slug].name if category_slug in CATEGORY_BY_SLUG else category_slug
    label_suffix = f" ({specific_fault_label})" if specific_fault_label else ""
    title = f"Abnormal acoustic condition detected on {machine_code}{label_suffix}"
    mode_label = "Real-time monitoring" if detection_mode == "realtime" else "Audio upload analysis"

    desc_parts = [f"{mode_label} flagged an abnormal acoustic pattern on {cat_name} machine {machine_code}."]
    if confidence is not None:
        desc_parts.append(f"Model score: {confidence * 100:.1f}%.")
    if anomaly_score is not None:
        desc_parts.append(f"Anomaly score: {anomaly_score:.3f}.")
    desc_parts.append("Acoustic screening is not a guaranteed fault diagnosis; schedule physical verification.")

    inspection = get_inspection_action(category_slug, prediction, specific_fault_label)
    return create_alert_record(
        machine_id=machine_id,
        category_slug=category_slug,
        severity=severity,
        title=title,
        description=" ".join(desc_parts),
        suggested_inspection=inspection,
        detection_id=detection_id,
    )
