"""Session-aware workspace data access layer enforcing demo isolation and user ownership."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import streamlit as st

from src.database import (
    get_dashboard_metrics,
    get_detection,
    list_alerts,
    list_categories,
    list_detections,
    list_machines,
    list_monitoring_sessions,
)
from src.demo_data import (
    get_demo_alerts,
    get_demo_categories,
    get_demo_dashboard_metrics,
    get_demo_detections,
    get_demo_machines,
    get_demo_sessions,
)


def is_demo_mode() -> bool:
    return bool(st.session_state.get("auth_mode") == "demo")


def current_user() -> dict[str, Any] | None:
    user = st.session_state.get("auth_user")
    return user if isinstance(user, dict) else None


def active_owner_id() -> int | None:
    if is_demo_mode():
        return None
    u = current_user()
    if u and u.get("id") is not None:
        return int(u["id"])
    return None


def ws_metrics() -> dict[str, Any]:
    if is_demo_mode():
        return get_demo_dashboard_metrics()
    return get_dashboard_metrics(owner_user_id=active_owner_id())


def ws_categories() -> list[dict[str, Any]]:
    if is_demo_mode():
        return get_demo_categories()
    return list_categories(owner_user_id=active_owner_id())


def ws_machines(category_slug: str | None = None, search: str | None = None) -> list[dict[str, Any]]:
    if is_demo_mode():
        rows = get_demo_machines()
        if category_slug:
            rows = [m for m in rows if m["category_slug"] == category_slug]
        if search:
            q = search.strip().lower()
            rows = [
                m for m in rows
                if q in m["machine_code"].lower()
                or q in m["name"].lower()
                or q in m["location"].lower()
                or q in m["department"].lower()
            ]
        return rows
    return list_machines(category_slug=category_slug, search=search, owner_user_id=active_owner_id())


def ws_detections(
    *,
    category_slug: str | None = None,
    machine_id: int | None = None,
    detection_mode: str | None = None,
    prediction: str | None = None,
    start_date: datetime | None = None,
    end_date: datetime | None = None,
    search: str | None = None,
    limit: int = 500,
) -> list[dict[str, Any]]:
    if is_demo_mode():
        rows = get_demo_detections()
        if category_slug:
            rows = [r for r in rows if r["category_slug"] == category_slug]
        if machine_id is not None:
            rows = [r for r in rows if r["machine_id"] == machine_id]
        if detection_mode:
            rows = [r for r in rows if r["detection_mode"] == detection_mode]
        if prediction:
            rows = [r for r in rows if r["prediction"] == prediction]
        if start_date is not None:
            rows = [r for r in rows if r["timestamp"] >= start_date]
        if end_date is not None:
            rows = [r for r in rows if r["timestamp"] <= end_date]
        if search:
            q = search.strip().lower()
            rows = [
                r for r in rows
                if q in r["detection_code"].lower()
                or q in r["machine_name"].lower()
                or q in r["machine_code"].lower()
                or q in r["prediction"].lower()
            ]
        return rows[:limit]
    return list_detections(
        category_slug=category_slug,
        machine_id=machine_id,
        detection_mode=detection_mode,
        prediction=prediction,
        start_date=start_date,
        end_date=end_date,
        search=search,
        limit=limit,
        owner_user_id=active_owner_id(),
    )


def ws_get_detection(detection_id: int) -> dict[str, Any] | None:
    if is_demo_mode():
        return next((d for d in get_demo_detections() if d["id"] == detection_id), None)
    return get_detection(detection_id, owner_user_id=active_owner_id())


def ws_alerts(
    *,
    status: str | None = None,
    severity: str | None = None,
    category_slug: str | None = None,
    machine_id: int | None = None,
    search: str | None = None,
    limit: int = 300,
) -> list[dict[str, Any]]:
    if is_demo_mode():
        rows = get_demo_alerts()
        if status:
            rows = [a for a in rows if a["status"] == status]
        if severity:
            rows = [a for a in rows if a["severity"] == severity]
        if category_slug:
            rows = [a for a in rows if a["category_slug"] == category_slug]
        if machine_id is not None:
            rows = [a for a in rows if a["machine_id"] == machine_id]
        if search:
            q = search.strip().lower()
            rows = [
                a for a in rows
                if q in a["alert_code"].lower()
                or q in a["machine_code"].lower()
                or q in a["machine_name"].lower()
                or q in a["title"].lower()
            ]
        return rows[:limit]
    return list_alerts(
        status=status,
        severity=severity,
        category_slug=category_slug,
        machine_id=machine_id,
        search=search,
        limit=limit,
        owner_user_id=active_owner_id(),
    )


def ws_sessions(machine_id: int | None = None, limit: int = 100) -> list[dict[str, Any]]:
    if is_demo_mode():
        rows = get_demo_sessions()
        if machine_id is not None:
            rows = [s for s in rows if s["machine_id"] == machine_id]
        return rows[:limit]
    return list_monitoring_sessions(machine_id=machine_id, limit=limit, owner_user_id=active_owner_id())
