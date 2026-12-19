"""FastAPI REST backend for MachineGuard AI."""

from __future__ import annotations

import base64
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel, Field

from src.audio_processing import AudioValidationError
from src.auth import (
    authenticate_user,
    register_user,
    request_password_reset,
    revoke_session,
    validate_session,
)
from src.config import CATEGORY_BY_SLUG, OPERATIONAL_STATUSES, config, configure_logging
from src.database import (
    create_machine,
    delete_machine,
    get_all_settings,
    get_category,
    get_dashboard_metrics,
    get_detection,
    get_machine,
    get_monitoring_session,
    init_db,
    list_alerts,
    list_categories,
    list_detections,
    list_machines,
    list_model_entries,
    list_model_evaluations,
    list_monitoring_sessions,
    resolve_alert,
    update_machine,
    update_setting,
)
from src.model_registry import get_category_model_status, register_disk_models
from src.prediction import analyze_uploaded_wav
from src.copilot_engine import run_copilot_query
from src.report_generator import (
    generate_detection_pdf,
    generate_detections_csv,
    generate_fleet_summary_pdf,
    generate_project_bundle_zip,
)

logger = configure_logging()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    register_disk_models()
    logger.info("MachineGuard AI API initialized.")
    yield


app = FastAPI(
    title="MachineGuard AI API",
    description="REST API for industrial machine acoustic monitoring, fault detection, asset CRUD, alerts, and reports.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(config.cors_allowed_origins),
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "DELETE"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------

class MachineCreate(BaseModel):
    machine_code: str = Field(..., min_length=1, max_length=64)
    name: str = Field(..., min_length=1, max_length=128)
    category_slug: str
    machine_type: str = "Unspecified"
    manufacturer: str | None = None
    model_number: str | None = None
    location: str = "Plant Floor"
    department: str = "Operations"
    installation_date: str | None = None
    operational_status: str = "Active"
    notes: str | None = None


class MachineUpdate(BaseModel):
    machine_code: str | None = Field(None, min_length=1, max_length=64)
    name: str | None = Field(None, min_length=1, max_length=128)
    category_slug: str | None = None
    machine_type: str | None = None
    manufacturer: str | None = None
    model_number: str | None = None
    location: str | None = None
    department: str | None = None
    installation_date: str | None = None
    operational_status: str | None = None
    notes: str | None = None


class ResolveAlertPayload(BaseModel):
    resolution_notes: str = ""


class SettingUpdatePayload(BaseModel):
    value: Any


class CopilotAskPayload(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    llm_api_url: str = ""
    llm_api_key: str = ""
    llm_model: str = ""


class RegisterPayload(BaseModel):
    full_name: str = Field(..., min_length=2, max_length=128)
    email: str = Field(..., min_length=3, max_length=254)
    password: str = Field(..., min_length=1, max_length=128)
    confirm_password: str = Field(..., min_length=1, max_length=128)
    accepted_terms: bool = False


class LoginPayload(BaseModel):
    email: str = Field(..., min_length=3, max_length=254)
    password: str = Field(..., min_length=1, max_length=128)
    remember_me: bool = False


class PasswordResetPayload(BaseModel):
    email: str = Field(..., min_length=3, max_length=254)


def _extract_bearer(authorization: str | None) -> str | None:
    if not authorization:
        return None
    parts = authorization.strip().split(" ", 1)
    if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
        return parts[1].strip()
    return None


def _resolve_owner_optional(authorization: str | None) -> int | None:
    token = _extract_bearer(authorization)
    if token is None:
        return None
    user = validate_session(token)
    if user is None:
        raise HTTPException(status_code=401, detail="Invalid or expired session token.")
    return int(user["id"])


# ---------------------------------------------------------------------------
# Authentication Endpoints
# ---------------------------------------------------------------------------

@app.post("/auth/register", status_code=201)
def api_register(payload: RegisterPayload) -> dict[str, Any]:
    res = register_user(
        full_name=payload.full_name,
        email=payload.email,
        password=payload.password,
        confirm_password=payload.confirm_password,
        accepted_terms=payload.accepted_terms,
    )
    if not res.ok:
        code = 409 if res.error_code == "duplicate_email" else 400
        raise HTTPException(status_code=code, detail=res.message)
    return {
        "ok": True,
        "message": res.message,
        "user": res.user,
        "access_token": res.session_token,
        "token_type": "bearer" if res.session_token else None,
        "expires_at": res.expires_at.isoformat() if res.expires_at else None,
    }


@app.post("/auth/login")
def api_login(payload: LoginPayload) -> dict[str, Any]:
    res = authenticate_user(payload.email, payload.password, remember_me=payload.remember_me)
    if not res.ok:
        status = 429 if res.error_code == "rate_limited" else 401
        raise HTTPException(status_code=status, detail=res.message)
    return {
        "ok": True,
        "message": res.message,
        "user": res.user,
        "access_token": res.session_token,
        "token_type": "bearer",
        "expires_at": res.expires_at.isoformat() if res.expires_at else None,
    }


@app.post("/auth/logout")
def api_logout(authorization: str | None = Header(None)) -> dict[str, Any]:
    token = _extract_bearer(authorization)
    revoked = revoke_session(token)
    return {"ok": True, "revoked": revoked}


@app.get("/auth/me")
def api_auth_me(authorization: str | None = Header(None)) -> dict[str, Any]:
    token = _extract_bearer(authorization)
    user = validate_session(token)
    if user is None:
        raise HTTPException(status_code=401, detail="Authentication required or session expired.")
    return user


@app.post("/auth/password-reset")
def api_password_reset(payload: PasswordResetPayload) -> dict[str, Any]:
    ok, msg = request_password_reset(payload.email)
    if not ok:
        raise HTTPException(status_code=400, detail=msg)
    return {"ok": True, "message": msg}


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
def health() -> dict[str, Any]:
    metrics = get_dashboard_metrics()
    return {
        "status": "ok",
        "service": config.app_name,
        "environment": config.app_env,
        "database_connected": True,
        "total_categories": metrics["total_categories"],
        "models_available": metrics["models_available"],
        "total_machines": metrics["total_machines"],
    }


@app.get("/dashboard/summary")
def dashboard_summary(authorization: str | None = Header(None)) -> dict[str, Any]:
    owner_id = _resolve_owner_optional(authorization)
    return get_dashboard_metrics(owner_user_id=owner_id)


@app.get("/categories")
def api_list_categories() -> list[dict[str, Any]]:
    return list_categories()


@app.get("/categories/{category_slug}")
def api_get_category(category_slug: str) -> dict[str, Any]:
    cat = get_category(category_slug)
    if cat is None:
        raise HTTPException(status_code=404, detail=f"Category '{category_slug}' not found.")
    return cat


@app.get("/machines")
def api_list_machines(
    category_slug: str | None = Query(None),
    search: str | None = Query(None),
    authorization: str | None = Header(None),
) -> list[dict[str, Any]]:
    owner_id = _resolve_owner_optional(authorization)
    return list_machines(category_slug=category_slug, search=search, owner_user_id=owner_id)


@app.post("/machines", status_code=201)
def api_create_machine(payload: MachineCreate, authorization: str | None = Header(None)) -> dict[str, Any]:
    owner_id = _resolve_owner_optional(authorization)
    if payload.category_slug not in CATEGORY_BY_SLUG:
        raise HTTPException(status_code=400, detail=f"Invalid category_slug: {payload.category_slug}")
    if payload.operational_status not in OPERATIONAL_STATUSES:
        raise HTTPException(status_code=400, detail=f"Invalid operational_status. Allowed: {OPERATIONAL_STATUSES}")
    try:
        return create_machine(**payload.model_dump(), owner_user_id=owner_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/machines/{machine_id}")
def api_get_machine(machine_id: int, authorization: str | None = Header(None)) -> dict[str, Any]:
    owner_id = _resolve_owner_optional(authorization)
    machine = get_machine(machine_id, owner_user_id=owner_id)
    if machine is None:
        raise HTTPException(status_code=404, detail=f"Machine {machine_id} not found.")
    return machine


@app.put("/machines/{machine_id}")
def api_update_machine(machine_id: int, payload: MachineUpdate, authorization: str | None = Header(None)) -> dict[str, Any]:
    owner_id = _resolve_owner_optional(authorization)
    updates = {k: v for k, v in payload.model_dump().items() if v is not None}
    if not updates:
        raise HTTPException(status_code=400, detail="No fields supplied for update.")
    try:
        return update_machine(machine_id, owner_user_id=owner_id, **updates)
    except ValueError as exc:
        status_code = 404 if "not found" in str(exc).lower() else 400
        raise HTTPException(status_code=status_code, detail=str(exc)) from exc


@app.delete("/machines/{machine_id}")
def api_delete_machine(machine_id: int, authorization: str | None = Header(None)) -> dict[str, Any]:
    owner_id = _resolve_owner_optional(authorization)
    deleted = delete_machine(machine_id, owner_user_id=owner_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Machine {machine_id} not found.")
    return {"deleted": True, "machine_id": machine_id}


@app.post("/audio/analyze")
async def api_analyze_audio(
    file: UploadFile = File(...),
    category_slug: str = Form(...),
    machine_id: int | None = Form(None),
    persist: bool = Form(True),
) -> dict[str, Any]:
    if category_slug not in CATEGORY_BY_SLUG:
        raise HTTPException(status_code=400, detail=f"Unsupported category_slug '{category_slug}'.")
    machine_code: str | None = None
    if machine_id is not None:
        machine = get_machine(machine_id)
        if machine is None:
            raise HTTPException(status_code=404, detail=f"Machine id {machine_id} not found.")
        machine_code = machine["machine_code"]
        if machine["category_slug"] != category_slug:
            raise HTTPException(
                status_code=400,
                detail="Selected machine belongs to a different category than category_slug.",
            )

    raw_bytes = await file.read()
    try:
        result, metadata, _audio = analyze_uploaded_wav(
            raw_bytes,
            file.filename or "uploaded.wav",
            category_slug=category_slug,
            machine_id=machine_id if persist else None,
            machine_code=machine_code,
            detection_mode="upload",
            persist=bool(persist and machine_id is not None),
        )
    except AudioValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "category_slug": result.category_slug,
        "prediction": result.prediction,
        "model_available": result.model_available,
        "specific_fault_label": result.specific_fault_label,
        "confidence": result.confidence,
        "confidence_is_calibrated": result.confidence_is_calibrated,
        "anomaly_score": result.anomaly_score,
        "model_name": result.model_name,
        "model_version": result.model_version,
        "supports_specific_faults": result.supports_specific_faults,
        "analysis_latency_ms": result.analysis_latency_ms,
        "audio_metadata": {
            "filename": metadata.filename,
            "duration_sec": metadata.duration_sec,
            "original_sample_rate": metadata.original_sample_rate,
            "target_sample_rate": metadata.target_sample_rate,
            "channels": metadata.channels,
            "file_size_bytes": metadata.file_size_bytes,
            "rms_energy": metadata.rms_energy,
        },
        "feature_summary": result.feature_summary,
        "suggested_action": result.suggested_action,
        "message": result.message,
        "detection_id": result.saved_detection["id"] if result.saved_detection else None,
        "detection_code": result.saved_detection["detection_code"] if result.saved_detection else None,
        "alert_code": result.created_alert["alert_code"] if result.created_alert else None,
    }


@app.get("/detections")
def api_list_detections(
    category_slug: str | None = Query(None),
    machine_id: int | None = Query(None),
    detection_mode: str | None = Query(None),
    prediction: str | None = Query(None),
    search: str | None = Query(None),
    limit: int = Query(200, ge=1, le=2000),
    authorization: str | None = Header(None),
) -> list[dict[str, Any]]:
    owner_id = _resolve_owner_optional(authorization)
    return list_detections(
        category_slug=category_slug,
        machine_id=machine_id,
        detection_mode=detection_mode,
        prediction=prediction,
        search=search,
        limit=limit,
        owner_user_id=owner_id,
    )


@app.get("/detections/export/csv")
def api_export_detections_csv(
    category_slug: str | None = Query(None),
    machine_id: int | None = Query(None),
    authorization: str | None = Header(None),
) -> Response:
    owner_id = _resolve_owner_optional(authorization)
    rows = list_detections(category_slug=category_slug, machine_id=machine_id, limit=2000, owner_user_id=owner_id)
    data = generate_detections_csv(rows)
    return Response(
        content=data,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="machineguard_detections.csv"'},
    )


@app.get("/detections/{detection_id}")
def api_get_detection(detection_id: int, authorization: str | None = Header(None)) -> dict[str, Any]:
    owner_id = _resolve_owner_optional(authorization)
    det = get_detection(detection_id, owner_user_id=owner_id)
    if det is None:
        raise HTTPException(status_code=404, detail=f"Detection {detection_id} not found.")
    return det


@app.get("/detections/{detection_id}/report/pdf")
def api_detection_pdf(detection_id: int, authorization: str | None = Header(None)) -> Response:
    owner_id = _resolve_owner_optional(authorization)
    det = get_detection(detection_id, owner_user_id=owner_id)
    if det is None:
        raise HTTPException(status_code=404, detail=f"Detection {detection_id} not found.")
    pdf = generate_detection_pdf(det)
    return Response(
        content=pdf,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{det["detection_code"]}.pdf"'},
    )


@app.get("/alerts")
def api_list_alerts(
    status: str | None = Query(None),
    severity: str | None = Query(None),
    category_slug: str | None = Query(None),
    machine_id: int | None = Query(None),
    authorization: str | None = Header(None),
) -> list[dict[str, Any]]:
    owner_id = _resolve_owner_optional(authorization)
    return list_alerts(
        status=status,
        severity=severity,
        category_slug=category_slug,
        machine_id=machine_id,
        owner_user_id=owner_id,
    )


@app.put("/alerts/{alert_id}/resolve")
def api_resolve_alert(alert_id: int, payload: ResolveAlertPayload, authorization: str | None = Header(None)) -> dict[str, Any]:
    owner_id = _resolve_owner_optional(authorization)
    updated = resolve_alert(alert_id, payload.resolution_notes, owner_user_id=owner_id)
    if updated is None:
        raise HTTPException(status_code=404, detail=f"Alert {alert_id} not found.")
    return updated


@app.get("/models")
def api_list_models() -> dict[str, Any]:
    return {
        "categories": [get_category_model_status(slug) for slug in CATEGORY_BY_SLUG],
        "registry": list_model_entries(),
        "evaluations": list_model_evaluations(),
    }


@app.get("/models/{category}")
def api_get_model(category: str) -> dict[str, Any]:
    if category not in CATEGORY_BY_SLUG:
        raise HTTPException(status_code=404, detail=f"Unknown category '{category}'.")
    return {
        "status": get_category_model_status(category),
        "registry": list_model_entries(category_slug=category),
        "evaluations": list_model_evaluations(category_slug=category),
    }


@app.get("/monitoring/sessions")
def api_list_sessions(machine_id: int | None = Query(None)) -> list[dict[str, Any]]:
    return list_monitoring_sessions(machine_id=machine_id)


@app.get("/monitoring/sessions/{session_id}")
def api_get_session(session_id: int) -> dict[str, Any]:
    sess = get_monitoring_session(session_id)
    if sess is None:
        raise HTTPException(status_code=404, detail=f"Monitoring session {session_id} not found.")
    return sess


@app.get("/settings")
def api_get_settings() -> dict[str, Any]:
    return get_all_settings()


@app.get("/settings/{key}")
def api_get_single_setting(key: str) -> dict[str, Any]:
    s = get_all_settings()
    if key not in s:
        raise HTTPException(status_code=404, detail=f"Setting '{key}' not found.")
    return {"key": key, "value": s[key]}


@app.get("/reports/fleet/pdf")
def api_export_fleet_pdf() -> Response:
    pdf = generate_fleet_summary_pdf(
        metrics=get_dashboard_metrics(),
        machines=list_machines(),
        alerts=list_alerts(limit=500),
        evaluations=list_model_evaluations(),
        detections=list_detections(limit=500),
    )
    return Response(
        content=pdf,
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="machineguard_fleet_report.pdf"'},
    )


@app.post("/copilot/ask")
def api_copilot_ask(payload: CopilotAskPayload, authorization: str | None = Header(None)) -> dict[str, Any]:
    owner_id = _resolve_owner_optional(authorization)
    resp = run_copilot_query(
        payload.query,
        llm_api_url=payload.llm_api_url,
        llm_api_key=payload.llm_api_key,
        llm_model=payload.llm_model,
        owner_user_id=owner_id,
    )
    return {
        "markdown": resp.markdown,
        "used_llm": resp.used_llm,
        "command_matched": resp.command_matched,
        "charts": [
            {
                "title": ch.title,
                "filename": ch.filename,
                "caption": ch.caption,
                "png_base64": base64.b64encode(ch.png_bytes).decode("ascii"),
            }
            for ch in resp.charts
        ],
    }


@app.get("/reports/bundle/zip")
def api_export_bundle_zip() -> Response:
    bundle = generate_project_bundle_zip(
        metrics=get_dashboard_metrics(),
        machines=list_machines(),
        detections=list_detections(limit=2000),
        alerts=list_alerts(limit=1000),
        evaluations=list_model_evaluations(),
    )
    return Response(
        content=bundle,
        media_type="application/zip",
        headers={"Content-Disposition": 'attachment; filename="machineguard_project_bundle.zip"'},
    )


@app.put("/settings/{key}")
def api_update_setting(key: str, payload: SettingUpdatePayload) -> dict[str, Any]:
    ok, msg = update_setting(key, payload.value)
    if not ok:
        raise HTTPException(status_code=400, detail=msg)
    return {"key": key, "value": payload.value, "message": msg}
