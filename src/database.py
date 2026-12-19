"""Database engine, initialization, seeding, and CRUD operations."""

from __future__ import annotations

import json
import logging
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Generator

from sqlalchemy import Engine, create_engine, desc, event, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from src.config import (
    CATEGORY_BY_SLUG,
    DATASET_STATUS_MISSING,
    DATASET_STATUS_PRESENT,
    DEFAULT_SETTINGS_CATALOG,
    MACHINE_CATEGORIES,
    MODEL_STATUS_AVAILABLE,
    MODEL_STATUS_TRAINING_REQUIRED,
    OPERATIONAL_STATUSES,
    config,
    validate_setting,
)
from src.models import (
    Alert,
    AppSetting,
    Base,
    DetectionRecord,
    Machine,
    MachineCategory,
    ModelEvaluation,
    ModelRegistryEntry,
    MonitoringSession,
    utcnow,
)

logger = logging.getLogger("machineguard.database")

_ENGINE: Engine | None = None
_SESSION_FACTORY: sessionmaker[Session] | None = None
_ACTIVE_DB_URL: str | None = None


def _build_engine(database_url: str) -> Engine:
    is_sqlite = database_url.startswith("sqlite")
    connect_args: dict[str, Any] = {}
    if is_sqlite:
        connect_args["check_same_thread"] = False
        if database_url.startswith("sqlite:///") and not database_url.endswith(":memory:"):
            db_path = Path(database_url.replace("sqlite:///", "", 1))
            db_path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(database_url, future=True, pool_pre_ping=True, connect_args=connect_args)

    if is_sqlite:
        @event.listens_for(engine, "connect")
        def _set_sqlite_pragmas(dbapi_conn: Any, _connection_record: Any) -> None:
            cursor = dbapi_conn.cursor()
            cursor.execute("PRAGMA foreign_keys=ON;")
            cursor.execute("PRAGMA journal_mode=WAL;")
            cursor.execute("PRAGMA busy_timeout=5000;")
            cursor.close()

    return engine


def configure_database(database_url: str | None = None) -> Engine:
    """Configure (or reconfigure, e.g. in tests) the SQLAlchemy engine."""
    global _ENGINE, _SESSION_FACTORY, _ACTIVE_DB_URL
    target_url = database_url or config.database_url
    if _ENGINE is not None and _ACTIVE_DB_URL == target_url:
        return _ENGINE
    if _ENGINE is not None:
        _ENGINE.dispose()
    _ENGINE = _build_engine(target_url)
    _SESSION_FACTORY = sessionmaker(bind=_ENGINE, expire_on_commit=False, future=True)
    _ACTIVE_DB_URL = target_url
    return _ENGINE


def get_engine() -> Engine:
    if _ENGINE is None:
        return configure_database()
    return _ENGINE


def get_session() -> Session:
    if _SESSION_FACTORY is None:
        configure_database()
    assert _SESSION_FACTORY is not None
    return _SESSION_FACTORY()


@contextmanager
def session_scope() -> Generator[Session, None, None]:
    session = get_session()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def _detect_dataset_present(category_slug: str) -> bool:
    """Return True only when actual .wav files exist on disk for a category."""
    ds_root = config.dataset_dir
    if not ds_root.exists():
        return False
    cat = CATEGORY_BY_SLUG.get(category_slug)
    candidates = [category_slug]
    if cat:
        candidates.extend(cat.mimii_aliases)
    for name in set(candidates):
        folder = ds_root / name
        if folder.is_dir():
            if any(folder.rglob("*.wav")):
                return True
    return False


def _ensure_owner_columns(engine: Engine) -> None:
    """Safely add owner_user_id column to existing SQLite tables without dropping data."""
    if not str(engine.url).startswith("sqlite"):
        return
    tables = ("machines", "monitoring_sessions", "detections", "alerts")
    with engine.begin() as conn:
        for table in tables:
            cols = [row[1] for row in conn.exec_driver_sql(f"PRAGMA table_info({table})").fetchall()]
            if cols and "owner_user_id" not in cols:
                conn.exec_driver_sql(
                    f"ALTER TABLE {table} ADD COLUMN owner_user_id INTEGER REFERENCES users(id) ON DELETE CASCADE"
                )
                conn.exec_driver_sql(
                    f"CREATE INDEX IF NOT EXISTS ix_{table}_owner_user_id ON {table} (owner_user_id)"
                )


def init_db(database_url: str | None = None) -> None:
    """Create schema if missing, migrate legacy columns safely, and seed reference data."""
    config.ensure_directories()
    engine = configure_database(database_url)
    Base.metadata.create_all(bind=engine)
    _ensure_owner_columns(engine)
    seed_categories()
    seed_default_settings()
    sync_category_statuses()


def seed_categories() -> None:
    with session_scope() as db:
        for cat in MACHINE_CATEGORIES:
            existing = db.get(MachineCategory, cat.slug)
            if existing is None:
                db.add(
                    MachineCategory(
                        slug=cat.slug,
                        name=cat.name,
                        short_name=cat.short_name,
                        icon=cat.icon,
                        description=cat.description,
                        examples_json=json.dumps(list(cat.examples)),
                        model_status=MODEL_STATUS_TRAINING_REQUIRED,
                        active_model_version=None,
                        supported_detection_types_json=json.dumps([]),
                        dataset_status=DATASET_STATUS_PRESENT if _detect_dataset_present(cat.slug) else DATASET_STATUS_MISSING,
                        monitoring_enabled=True,
                    )
                )
            else:
                existing.name = cat.name
                existing.short_name = cat.short_name
                existing.icon = cat.icon
                existing.description = cat.description
                existing.examples_json = json.dumps(list(cat.examples))


def seed_default_settings() -> None:
    with session_scope() as db:
        for item in DEFAULT_SETTINGS_CATALOG:
            if db.get(AppSetting, item["key"]) is None:
                db.add(
                    AppSetting(
                        key=item["key"],
                        value_json=json.dumps(item["value"]),
                        value_type=item["type"],
                        category=item["category"],
                        description=item["description"],
                    )
                )


def sync_category_statuses() -> None:
    """Synchronize category dataset & model statuses strictly from real DB & disk state."""
    with session_scope() as db:
        categories = db.scalars(select(MachineCategory)).all()
        for cat in categories:
            cat.dataset_status = DATASET_STATUS_PRESENT if _detect_dataset_present(cat.slug) else DATASET_STATUS_MISSING
            active_model = db.scalar(
                select(ModelRegistryEntry)
                .where(ModelRegistryEntry.category_slug == cat.slug, ModelRegistryEntry.is_active.is_(True))
                .order_by(desc(ModelRegistryEntry.registered_at))
            )
            if active_model is not None and Path(active_model.artifact_path).exists() and Path(active_model.metadata_path).exists():
                cat.model_status = active_model.status
                cat.active_model_version = active_model.version
                cat.supported_detection_types_json = active_model.supported_labels_json
            else:
                cat.model_status = MODEL_STATUS_TRAINING_REQUIRED
                cat.active_model_version = None
                cat.supported_detection_types_json = json.dumps([])


# ---------------------------------------------------------------------------
# Code generators
# ---------------------------------------------------------------------------

def generate_code(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:8].upper()}"


# ---------------------------------------------------------------------------
# Settings CRUD
# ---------------------------------------------------------------------------

def get_all_settings() -> dict[str, Any]:
    defaults = {item["key"]: item["value"] for item in DEFAULT_SETTINGS_CATALOG}
    with session_scope() as db:
        rows = db.scalars(select(AppSetting)).all()
        for row in rows:
            try:
                defaults[row.key] = json.loads(row.value_json)
            except json.JSONDecodeError:
                pass
    return defaults


def get_setting_rows() -> list[AppSetting]:
    with session_scope() as db:
        return list(db.scalars(select(AppSetting).order_by(AppSetting.category, AppSetting.key)).all())


def update_setting(key: str, value: Any) -> tuple[bool, str]:
    ok, msg = validate_setting(key, value)
    if not ok:
        return False, msg
    with session_scope() as db:
        row = db.get(AppSetting, key)
        if row is None:
            row = AppSetting(
                key=key,
                value_json=json.dumps(value),
                value_type=type(value).__name__,
                category="Custom",
                description="",
            )
            db.add(row)
        else:
            row.value_json = json.dumps(value)
    return True, "Setting updated."


# ---------------------------------------------------------------------------
# Category queries
# ---------------------------------------------------------------------------

def list_categories(owner_user_id: int | None = None) -> list[dict[str, Any]]:
    with session_scope() as db:
        cats = db.scalars(select(MachineCategory)).all()
        m_stmt = select(Machine.category_slug, func.count(Machine.id))
        d_stmt = select(DetectionRecord.category_slug, func.count(DetectionRecord.id))
        if owner_user_id is not None:
            m_stmt = m_stmt.where(Machine.owner_user_id == owner_user_id)
            d_stmt = d_stmt.where(DetectionRecord.owner_user_id == owner_user_id)
        machine_counts = dict(db.execute(m_stmt.group_by(Machine.category_slug)).all())
        detection_counts = dict(db.execute(d_stmt.group_by(DetectionRecord.category_slug)).all())
        order = {c.slug: idx for idx, c in enumerate(MACHINE_CATEGORIES)}
        cats_sorted = sorted(cats, key=lambda c: order.get(c.slug, 999))
        result: list[dict[str, Any]] = []
        for c in cats_sorted:
            result.append(
                {
                    "slug": c.slug,
                    "name": c.name,
                    "short_name": c.short_name,
                    "icon": c.icon,
                    "description": c.description,
                    "examples": json.loads(c.examples_json or "[]"),
                    "model_status": c.model_status,
                    "active_model_version": c.active_model_version,
                    "supported_detection_types": json.loads(c.supported_detection_types_json or "[]"),
                    "dataset_status": c.dataset_status,
                    "monitoring_enabled": c.monitoring_enabled,
                    "machine_count": int(machine_counts.get(c.slug, 0)),
                    "detection_count": int(detection_counts.get(c.slug, 0)),
                    "model_available": c.model_status == MODEL_STATUS_AVAILABLE,
                }
            )
        return result


def get_category(slug: str) -> dict[str, Any] | None:
    for cat in list_categories():
        if cat["slug"] == slug:
            return cat
    return None


# ---------------------------------------------------------------------------
# Machine CRUD
# ---------------------------------------------------------------------------

def _machine_to_dict(m: Machine) -> dict[str, Any]:
    return {
        "id": m.id,
        "owner_user_id": m.owner_user_id,
        "machine_code": m.machine_code,
        "name": m.name,
        "category_slug": m.category_slug,
        "category_name": CATEGORY_BY_SLUG[m.category_slug].name if m.category_slug in CATEGORY_BY_SLUG else m.category_slug,
        "machine_type": m.machine_type,
        "manufacturer": m.manufacturer or "",
        "model_number": m.model_number or "",
        "location": m.location,
        "department": m.department,
        "installation_date": m.installation_date or "",
        "operational_status": m.operational_status,
        "health_status": m.health_status,
        "notes": m.notes or "",
        "created_at": m.created_at,
        "updated_at": m.updated_at,
    }


def create_machine(
    *,
    machine_code: str,
    name: str,
    category_slug: str,
    machine_type: str = "Unspecified",
    manufacturer: str | None = None,
    model_number: str | None = None,
    location: str = "Plant Floor",
    department: str = "Operations",
    installation_date: str | None = None,
    operational_status: str = "Active",
    notes: str | None = None,
    owner_user_id: int | None = None,
) -> dict[str, Any]:
    code = machine_code.strip()
    clean_name = name.strip()
    if not code:
        raise ValueError("Machine ID / code is required.")
    if not clean_name:
        raise ValueError("Machine name is required.")
    if category_slug not in CATEGORY_BY_SLUG:
        raise ValueError(f"Unsupported machine category: {category_slug}")
    if operational_status not in OPERATIONAL_STATUSES:
        raise ValueError(f"Operational status must be one of {OPERATIONAL_STATUSES}.")

    with session_scope() as db:
        dup_stmt = select(Machine.id).where(Machine.machine_code == code)
        if owner_user_id is not None:
            dup_stmt = dup_stmt.where(Machine.owner_user_id == owner_user_id)
        else:
            dup_stmt = dup_stmt.where(Machine.owner_user_id.is_(None))
        if db.scalar(dup_stmt) is not None:
            raise ValueError(f"A machine with ID '{code}' already exists in your workspace.")

        machine = Machine(
            owner_user_id=owner_user_id,
            machine_code=code,
            name=clean_name,
            category_slug=category_slug,
            machine_type=(machine_type or "Unspecified").strip(),
            manufacturer=(manufacturer or "").strip() or None,
            model_number=(model_number or "").strip() or None,
            location=(location or "Plant Floor").strip(),
            department=(department or "Operations").strip(),
            installation_date=(installation_date or "").strip() or None,
            operational_status=operational_status,
            health_status="Unknown",
            notes=(notes or "").strip() or None,
        )
        db.add(machine)
        try:
            db.flush()
        except IntegrityError as exc:
            raise ValueError(f"A machine with ID '{code}' already exists.") from exc
        db.refresh(machine)
        return _machine_to_dict(machine)


def list_machines(
    category_slug: str | None = None,
    search: str | None = None,
    owner_user_id: int | None = None,
) -> list[dict[str, Any]]:
    with session_scope() as db:
        stmt = select(Machine).order_by(desc(Machine.created_at))
        if owner_user_id is not None:
            stmt = stmt.where(Machine.owner_user_id == owner_user_id)
        if category_slug:
            stmt = stmt.where(Machine.category_slug == category_slug)
        rows = db.scalars(stmt).all()
        machines = [_machine_to_dict(m) for m in rows]
        if search:
            q = search.strip().lower()
            machines = [
                m
                for m in machines
                if q in m["machine_code"].lower()
                or q in m["name"].lower()
                or q in m["location"].lower()
                or q in m["department"].lower()
                or q in m["machine_type"].lower()
            ]
        return machines


def get_machine(machine_id: int, owner_user_id: int | None = None) -> dict[str, Any] | None:
    with session_scope() as db:
        m = db.get(Machine, machine_id)
        if m is None:
            return None
        if owner_user_id is not None and m.owner_user_id != owner_user_id:
            return None
        return _machine_to_dict(m)


def get_machine_by_code(machine_code: str, owner_user_id: int | None = None) -> dict[str, Any] | None:
    with session_scope() as db:
        stmt = select(Machine).where(Machine.machine_code == machine_code.strip())
        if owner_user_id is not None:
            stmt = stmt.where(Machine.owner_user_id == owner_user_id)
        m = db.scalar(stmt)
        return _machine_to_dict(m) if m else None


def update_machine(machine_id: int, owner_user_id: int | None = None, **updates: Any) -> dict[str, Any]:
    allowed = {
        "machine_code",
        "name",
        "category_slug",
        "machine_type",
        "manufacturer",
        "model_number",
        "location",
        "department",
        "installation_date",
        "operational_status",
        "health_status",
        "notes",
    }
    with session_scope() as db:
        machine = db.get(Machine, machine_id)
        if machine is None or (owner_user_id is not None and machine.owner_user_id != owner_user_id):
            raise ValueError(f"Machine id {machine_id} not found.")
        for k, v in updates.items():
            if k not in allowed:
                continue
            if k == "category_slug" and v not in CATEGORY_BY_SLUG:
                raise ValueError(f"Unsupported category: {v}")
            if k == "operational_status" and v not in OPERATIONAL_STATUSES:
                raise ValueError(f"Invalid operational status: {v}")
            if k in {"machine_code", "name"} and (not v or not str(v).strip()):
                raise ValueError(f"{k} cannot be empty.")
            setattr(machine, k, v.strip() if isinstance(v, str) else v)
        machine.updated_at = utcnow()
        try:
            db.flush()
        except IntegrityError as exc:
            raise ValueError("Machine ID conflicts with an existing machine.") from exc
        db.refresh(machine)
        return _machine_to_dict(machine)


def delete_machine(machine_id: int, owner_user_id: int | None = None) -> bool:
    with session_scope() as db:
        machine = db.get(Machine, machine_id)
        if machine is None or (owner_user_id is not None and machine.owner_user_id != owner_user_id):
            return False
        db.delete(machine)
        return True


# ---------------------------------------------------------------------------
# Detection CRUD
# ---------------------------------------------------------------------------

def _detection_to_dict(d: DetectionRecord, machine: Machine | None = None) -> dict[str, Any]:
    m = machine or d.machine
    return {
        "id": d.id,
        "detection_code": d.detection_code,
        "machine_id": d.machine_id,
        "machine_code": m.machine_code if m else "",
        "machine_name": m.name if m else "",
        "category_slug": d.category_slug,
        "category_name": CATEGORY_BY_SLUG[d.category_slug].name if d.category_slug in CATEGORY_BY_SLUG else d.category_slug,
        "session_id": d.session_id,
        "detection_mode": d.detection_mode,
        "prediction": d.prediction,
        "specific_fault_label": d.specific_fault_label,
        "confidence": d.confidence,
        "confidence_is_calibrated": d.confidence_is_calibrated,
        "anomaly_score": d.anomaly_score,
        "model_name": d.model_name or "Unavailable",
        "model_version": d.model_version or "N/A",
        "audio_duration_sec": d.audio_duration_sec,
        "sample_rate": d.sample_rate,
        "channels": d.channels,
        "file_size_bytes": d.file_size_bytes,
        "audio_ref": d.audio_ref,
        "analysis_latency_ms": d.analysis_latency_ms,
        "feature_summary": json.loads(d.feature_summary_json or "{}"),
        "suggested_action": d.suggested_action,
        "timestamp": d.timestamp,
    }


def create_detection(
    *,
    machine_id: int,
    category_slug: str,
    detection_mode: str,
    prediction: str,
    specific_fault_label: str | None = None,
    confidence: float | None = None,
    confidence_is_calibrated: bool = False,
    anomaly_score: float | None = None,
    model_name: str | None = None,
    model_version: str | None = None,
    audio_duration_sec: float | None = None,
    sample_rate: int | None = None,
    channels: int | None = None,
    file_size_bytes: int | None = None,
    audio_ref: str | None = None,
    analysis_latency_ms: float | None = None,
    feature_summary: dict[str, Any] | None = None,
    suggested_action: str = "",
    session_id: int | None = None,
    update_machine_health: bool = True,
    owner_user_id: int | None = None,
) -> dict[str, Any]:
    with session_scope() as db:
        machine = db.get(Machine, machine_id)
        if machine is None or (owner_user_id is not None and machine.owner_user_id != owner_user_id):
            raise ValueError(f"Machine id {machine_id} not found.")
        eff_owner = owner_user_id if owner_user_id is not None else machine.owner_user_id
        record = DetectionRecord(
            detection_code=generate_code("DET"),
            machine_id=machine_id,
            owner_user_id=eff_owner,
            category_slug=category_slug,
            session_id=session_id,
            detection_mode=detection_mode,
            prediction=prediction,
            specific_fault_label=specific_fault_label,
            confidence=confidence,
            confidence_is_calibrated=confidence_is_calibrated,
            anomaly_score=anomaly_score,
            model_name=model_name,
            model_version=model_version,
            audio_duration_sec=audio_duration_sec,
            sample_rate=sample_rate,
            channels=channels,
            file_size_bytes=file_size_bytes,
            audio_ref=audio_ref,
            analysis_latency_ms=analysis_latency_ms,
            feature_summary_json=json.dumps(feature_summary or {}),
            suggested_action=suggested_action,
            timestamp=utcnow(),
        )
        db.add(record)
        if update_machine_health and prediction in {"Normal", "Abnormal"}:
            machine.health_status = prediction
            machine.updated_at = utcnow()
        db.flush()
        db.refresh(record)
        return _detection_to_dict(record, machine)


def list_detections(
    *,
    category_slug: str | None = None,
    machine_id: int | None = None,
    detection_mode: str | None = None,
    prediction: str | None = None,
    start_date: datetime | None = None,
    end_date: datetime | None = None,
    search: str | None = None,
    limit: int = 500,
    owner_user_id: int | None = None,
) -> list[dict[str, Any]]:
    with session_scope() as db:
        stmt = select(DetectionRecord).order_by(desc(DetectionRecord.timestamp)).limit(limit)
        if owner_user_id is not None:
            stmt = stmt.where(DetectionRecord.owner_user_id == owner_user_id)
        if category_slug:
            stmt = stmt.where(DetectionRecord.category_slug == category_slug)
        if machine_id is not None:
            stmt = stmt.where(DetectionRecord.machine_id == machine_id)
        if detection_mode:
            stmt = stmt.where(DetectionRecord.detection_mode == detection_mode)
        if prediction:
            stmt = stmt.where(DetectionRecord.prediction == prediction)
        if start_date is not None:
            stmt = stmt.where(DetectionRecord.timestamp >= start_date)
        if end_date is not None:
            stmt = stmt.where(DetectionRecord.timestamp <= end_date)
        rows = db.scalars(stmt).all()
        items = [_detection_to_dict(r) for r in rows]
        # Attach latest alert status per detection
        det_ids = [item["id"] for item in items]
        alert_status_map: dict[int, str] = {}
        if det_ids:
            alerts = db.scalars(select(Alert).where(Alert.detection_id.in_(det_ids))).all()
            for a in alerts:
                if a.detection_id is not None:
                    alert_status_map[a.detection_id] = a.status
        for item in items:
            item["alert_status"] = alert_status_map.get(item["id"], "None")
        if search:
            q = search.strip().lower()
            items = [
                i
                for i in items
                if q in i["detection_code"].lower()
                or q in i["machine_name"].lower()
                or q in i["machine_code"].lower()
                or q in i["category_name"].lower()
                or q in i["prediction"].lower()
            ]
        return items


def get_detection(detection_id: int, owner_user_id: int | None = None) -> dict[str, Any] | None:
    with session_scope() as db:
        row = db.get(DetectionRecord, detection_id)
        if row is None or (owner_user_id is not None and row.owner_user_id != owner_user_id):
            return None
        data = _detection_to_dict(row)
        alert = db.scalar(select(Alert).where(Alert.detection_id == detection_id).order_by(desc(Alert.created_at)))
        data["alert_status"] = alert.status if alert else "None"
        data["alert_code"] = alert.alert_code if alert else None
        return data


# ---------------------------------------------------------------------------
# Monitoring Session CRUD
# ---------------------------------------------------------------------------

def _session_to_dict(s: MonitoringSession) -> dict[str, Any]:
    return {
        "id": s.id,
        "session_code": s.session_code,
        "machine_id": s.machine_id,
        "machine_code": s.machine.machine_code if s.machine else "",
        "machine_name": s.machine.name if s.machine else "",
        "category_slug": s.category_slug,
        "status": s.status,
        "sample_rate": s.sample_rate,
        "window_duration_sec": s.window_duration_sec,
        "hop_duration_sec": s.hop_duration_sec,
        "start_time": s.start_time,
        "end_time": s.end_time,
        "total_windows_processed": s.total_windows_processed,
        "abnormal_windows": s.abnormal_windows,
        "abnormal_events": s.abnormal_events,
        "avg_latency_ms": s.avg_latency_ms,
        "notes": s.notes or "",
    }


def create_monitoring_session(
    *,
    machine_id: int,
    category_slug: str,
    sample_rate: int,
    window_duration_sec: float,
    hop_duration_sec: float,
    status: str = "Starting",
    notes: str | None = None,
    owner_user_id: int | None = None,
) -> dict[str, Any]:
    with session_scope() as db:
        machine = db.get(Machine, machine_id)
        eff_owner = owner_user_id if owner_user_id is not None else (machine.owner_user_id if machine else None)
        s = MonitoringSession(
            session_code=generate_code("SES"),
            machine_id=machine_id,
            owner_user_id=eff_owner,
            category_slug=category_slug,
            status=status,
            sample_rate=sample_rate,
            window_duration_sec=window_duration_sec,
            hop_duration_sec=hop_duration_sec,
            start_time=utcnow(),
            notes=notes,
        )
        db.add(s)
        db.flush()
        db.refresh(s)
        return _session_to_dict(s)


def update_monitoring_session(session_id: int, **updates: Any) -> dict[str, Any] | None:
    allowed = {"status", "end_time", "total_windows_processed", "abnormal_windows", "abnormal_events", "avg_latency_ms", "notes"}
    with session_scope() as db:
        s = db.get(MonitoringSession, session_id)
        if s is None:
            return None
        for k, v in updates.items():
            if k in allowed:
                setattr(s, k, v)
        db.flush()
        db.refresh(s)
        return _session_to_dict(s)


def list_monitoring_sessions(
    machine_id: int | None = None,
    limit: int = 100,
    owner_user_id: int | None = None,
) -> list[dict[str, Any]]:
    with session_scope() as db:
        stmt = select(MonitoringSession).order_by(desc(MonitoringSession.start_time)).limit(limit)
        if owner_user_id is not None:
            stmt = stmt.where(MonitoringSession.owner_user_id == owner_user_id)
        if machine_id is not None:
            stmt = stmt.where(MonitoringSession.machine_id == machine_id)
        rows = db.scalars(stmt).all()
        return [_session_to_dict(r) for r in rows]


def get_monitoring_session(session_id: int, owner_user_id: int | None = None) -> dict[str, Any] | None:
    with session_scope() as db:
        row = db.get(MonitoringSession, session_id)
        if row is None or (owner_user_id is not None and row.owner_user_id != owner_user_id):
            return None
        return _session_to_dict(row)


# ---------------------------------------------------------------------------
# Alert CRUD
# ---------------------------------------------------------------------------

def _alert_to_dict(a: Alert) -> dict[str, Any]:
    return {
        "id": a.id,
        "alert_code": a.alert_code,
        "machine_id": a.machine_id,
        "machine_code": a.machine.machine_code if a.machine else "",
        "machine_name": a.machine.name if a.machine else "",
        "detection_id": a.detection_id,
        "detection_code": a.detection.detection_code if a.detection else None,
        "category_slug": a.category_slug,
        "category_name": CATEGORY_BY_SLUG[a.category_slug].name if a.category_slug in CATEGORY_BY_SLUG else a.category_slug,
        "severity": a.severity,
        "title": a.title,
        "description": a.description,
        "suggested_inspection": a.suggested_inspection,
        "status": a.status,
        "created_at": a.created_at,
        "resolved_at": a.resolved_at,
        "resolution_notes": a.resolution_notes or "",
    }


def get_last_alert_time(machine_id: int) -> datetime | None:
    with session_scope() as db:
        ts = db.scalar(
            select(Alert.created_at)
            .where(Alert.machine_id == machine_id)
            .order_by(desc(Alert.created_at))
            .limit(1)
        )
        if ts is not None and ts.tzinfo is None:
            return ts.replace(tzinfo=timezone.utc)
        return ts


def create_alert_record(
    *,
    machine_id: int,
    category_slug: str,
    severity: str,
    title: str,
    description: str,
    suggested_inspection: str = "",
    detection_id: int | None = None,
    owner_user_id: int | None = None,
) -> dict[str, Any]:
    with session_scope() as db:
        machine = db.get(Machine, machine_id)
        eff_owner = owner_user_id if owner_user_id is not None else (machine.owner_user_id if machine else None)
        alert = Alert(
            alert_code=generate_code("ALT"),
            machine_id=machine_id,
            owner_user_id=eff_owner,
            detection_id=detection_id,
            category_slug=category_slug,
            severity=severity,
            title=title,
            description=description,
            suggested_inspection=suggested_inspection,
            status="Unresolved",
            created_at=utcnow(),
        )
        db.add(alert)
        db.flush()
        db.refresh(alert)
        return _alert_to_dict(alert)


def list_alerts(
    *,
    status: str | None = None,
    severity: str | None = None,
    category_slug: str | None = None,
    machine_id: int | None = None,
    search: str | None = None,
    limit: int = 300,
    owner_user_id: int | None = None,
) -> list[dict[str, Any]]:
    with session_scope() as db:
        stmt = select(Alert).order_by(desc(Alert.created_at)).limit(limit)
        if owner_user_id is not None:
            stmt = stmt.where(Alert.owner_user_id == owner_user_id)
        if status:
            stmt = stmt.where(Alert.status == status)
        if severity:
            stmt = stmt.where(Alert.severity == severity)
        if category_slug:
            stmt = stmt.where(Alert.category_slug == category_slug)
        if machine_id is not None:
            stmt = stmt.where(Alert.machine_id == machine_id)
        rows = db.scalars(stmt).all()
        items = [_alert_to_dict(r) for r in rows]
        if search:
            q = search.strip().lower()
            items = [
                a
                for a in items
                if q in a["alert_code"].lower()
                or q in a["machine_name"].lower()
                or q in a["machine_code"].lower()
                or q in a["title"].lower()
                or q in a["description"].lower()
            ]
        return items


def resolve_alert(alert_id: int, resolution_notes: str = "", owner_user_id: int | None = None) -> dict[str, Any] | None:
    with session_scope() as db:
        alert = db.get(Alert, alert_id)
        if alert is None or (owner_user_id is not None and alert.owner_user_id != owner_user_id):
            return None
        alert.status = "Resolved"
        alert.resolved_at = utcnow()
        alert.resolution_notes = resolution_notes.strip() or None
        db.flush()
        db.refresh(alert)
        return _alert_to_dict(alert)


# ---------------------------------------------------------------------------
# Model Registry & Evaluation CRUD
# ---------------------------------------------------------------------------

def register_model_entry(
    *,
    category_slug: str,
    model_name: str,
    algorithm: str,
    version: str,
    artifact_path: str,
    metadata_path: str,
    status: str = MODEL_STATUS_AVAILABLE,
    is_active: bool = True,
    is_calibrated: bool = False,
    supported_labels: list[str] | None = None,
    feature_count: int = 0,
    sample_rate: int = 16000,
    window_duration_sec: float = 2.0,
    preprocessing_config: dict[str, Any] | None = None,
    notes: str | None = None,
) -> dict[str, Any]:
    with session_scope() as db:
        if is_active:
            existing_actives = db.scalars(
                select(ModelRegistryEntry).where(
                    ModelRegistryEntry.category_slug == category_slug,
                    ModelRegistryEntry.is_active.is_(True),
                )
            ).all()
            for item in existing_actives:
                item.is_active = False

        entry = db.scalar(
            select(ModelRegistryEntry).where(
                ModelRegistryEntry.category_slug == category_slug,
                ModelRegistryEntry.version == version,
            )
        )
        labels_json = json.dumps(supported_labels or ["Normal", "Abnormal"])
        prep_json = json.dumps(preprocessing_config or {})
        if entry is None:
            entry = ModelRegistryEntry(
                category_slug=category_slug,
                model_name=model_name,
                algorithm=algorithm,
                version=version,
                artifact_path=str(artifact_path),
                metadata_path=str(metadata_path),
                status=status,
                is_active=is_active,
                is_calibrated=is_calibrated,
                supported_labels_json=labels_json,
                feature_count=feature_count,
                sample_rate=sample_rate,
                window_duration_sec=window_duration_sec,
                preprocessing_config_json=prep_json,
                notes=notes,
            )
            db.add(entry)
        else:
            entry.model_name = model_name
            entry.algorithm = algorithm
            entry.artifact_path = str(artifact_path)
            entry.metadata_path = str(metadata_path)
            entry.status = status
            entry.is_active = is_active
            entry.is_calibrated = is_calibrated
            entry.supported_labels_json = labels_json
            entry.feature_count = feature_count
            entry.sample_rate = sample_rate
            entry.window_duration_sec = window_duration_sec
            entry.preprocessing_config_json = prep_json
            entry.notes = notes
            entry.registered_at = utcnow()
        db.flush()
        db.refresh(entry)

        cat = db.get(MachineCategory, category_slug)
        if cat is not None and is_active:
            cat.model_status = status
            cat.active_model_version = version
            cat.supported_detection_types_json = labels_json
            cat.updated_at = utcnow()

        return _model_entry_to_dict(entry)


def _model_entry_to_dict(e: ModelRegistryEntry) -> dict[str, Any]:
    return {
        "id": e.id,
        "category_slug": e.category_slug,
        "category_name": CATEGORY_BY_SLUG[e.category_slug].name if e.category_slug in CATEGORY_BY_SLUG else e.category_slug,
        "model_name": e.model_name,
        "algorithm": e.algorithm,
        "version": e.version,
        "artifact_path": e.artifact_path,
        "metadata_path": e.metadata_path,
        "status": e.status,
        "is_active": e.is_active,
        "is_calibrated": e.is_calibrated,
        "supported_labels": json.loads(e.supported_labels_json or "[]"),
        "feature_count": e.feature_count,
        "sample_rate": e.sample_rate,
        "window_duration_sec": e.window_duration_sec,
        "preprocessing_config": json.loads(e.preprocessing_config_json or "{}"),
        "registered_at": e.registered_at,
        "notes": e.notes or "",
    }


def list_model_entries(category_slug: str | None = None, active_only: bool = False) -> list[dict[str, Any]]:
    with session_scope() as db:
        stmt = select(ModelRegistryEntry).order_by(desc(ModelRegistryEntry.registered_at))
        if category_slug:
            stmt = stmt.where(ModelRegistryEntry.category_slug == category_slug)
        if active_only:
            stmt = stmt.where(ModelRegistryEntry.is_active.is_(True))
        return [_model_entry_to_dict(e) for e in db.scalars(stmt).all()]


def record_model_evaluation(
    *,
    model_registry_id: int,
    category_slug: str,
    model_name: str,
    version: str,
    dataset_source: str,
    dataset_info: str,
    split_strategy: str,
    train_samples: int,
    test_samples: int,
    class_distribution: dict[str, Any],
    accuracy: float,
    precision: float,
    recall: float,
    f1_score: float,
    roc_auc: float | None,
    brier_score: float | None,
    confusion_matrix: list[list[int]],
    labels: list[str],
    comparison: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    with session_scope() as db:
        ev = ModelEvaluation(
            model_registry_id=model_registry_id,
            category_slug=category_slug,
            model_name=model_name,
            version=version,
            dataset_source=dataset_source,
            dataset_info=dataset_info,
            split_strategy=split_strategy,
            train_samples=train_samples,
            test_samples=test_samples,
            class_distribution_json=json.dumps(class_distribution),
            accuracy=accuracy,
            precision=precision,
            recall=recall,
            f1_score=f1_score,
            roc_auc=roc_auc,
            brier_score=brier_score,
            confusion_matrix_json=json.dumps(confusion_matrix),
            labels_json=json.dumps(labels),
            comparison_json=json.dumps(comparison or []),
            evaluated_at=utcnow(),
        )
        db.add(ev)
        db.flush()
        db.refresh(ev)
        return _evaluation_to_dict(ev)


def _evaluation_to_dict(ev: ModelEvaluation) -> dict[str, Any]:
    return {
        "id": ev.id,
        "model_registry_id": ev.model_registry_id,
        "category_slug": ev.category_slug,
        "category_name": CATEGORY_BY_SLUG[ev.category_slug].name if ev.category_slug in CATEGORY_BY_SLUG else ev.category_slug,
        "model_name": ev.model_name,
        "version": ev.version,
        "dataset_source": ev.dataset_source,
        "dataset_info": ev.dataset_info,
        "split_strategy": ev.split_strategy,
        "train_samples": ev.train_samples,
        "test_samples": ev.test_samples,
        "class_distribution": json.loads(ev.class_distribution_json or "{}"),
        "accuracy": ev.accuracy,
        "precision": ev.precision,
        "recall": ev.recall,
        "f1_score": ev.f1_score,
        "roc_auc": ev.roc_auc,
        "brier_score": ev.brier_score,
        "confusion_matrix": json.loads(ev.confusion_matrix_json or "[]"),
        "labels": json.loads(ev.labels_json or "[]"),
        "comparison": json.loads(ev.comparison_json or "[]"),
        "evaluated_at": ev.evaluated_at,
    }


def list_model_evaluations(category_slug: str | None = None) -> list[dict[str, Any]]:
    with session_scope() as db:
        stmt = select(ModelEvaluation).order_by(desc(ModelEvaluation.evaluated_at))
        if category_slug:
            stmt = stmt.where(ModelEvaluation.category_slug == category_slug)
        return [_evaluation_to_dict(e) for e in db.scalars(stmt).all()]


# ---------------------------------------------------------------------------
# Dashboard Aggregates
# ---------------------------------------------------------------------------

def get_dashboard_metrics(owner_user_id: int | None = None) -> dict[str, Any]:
    """Compute strictly genuine aggregate metrics from the database, scoped to owner when provided."""
    with session_scope() as db:
        m_q = select(func.count(Machine.id))
        mon_q = select(func.count(func.distinct(MonitoringSession.machine_id))).where(
            MonitoringSession.status.in_(["Monitoring", "Processing audio", "Abnormality detected"])
        )
        norm_q = select(func.count(Machine.id)).where(Machine.health_status == "Normal")
        abn_q = select(func.count(Machine.id)).where(Machine.health_status == "Abnormal")
        det_q = select(func.count(DetectionRecord.id))
        al_q = select(func.count(Alert.id))
        open_al_q = select(func.count(Alert.id)).where(Alert.status == "Unresolved")
        cat_dist_q = select(Machine.category_slug, func.count(Machine.id))
        pred_dist_q = select(DetectionRecord.prediction, func.count(DetectionRecord.id))
        recent_cutoff = utcnow() - timedelta(days=14)
        recent_q = select(DetectionRecord).where(DetectionRecord.timestamp >= recent_cutoff)
        recent_act_q = select(DetectionRecord)

        if owner_user_id is not None:
            m_q = m_q.where(Machine.owner_user_id == owner_user_id)
            mon_q = mon_q.where(MonitoringSession.owner_user_id == owner_user_id)
            norm_q = norm_q.where(Machine.owner_user_id == owner_user_id)
            abn_q = abn_q.where(Machine.owner_user_id == owner_user_id)
            det_q = det_q.where(DetectionRecord.owner_user_id == owner_user_id)
            al_q = al_q.where(Alert.owner_user_id == owner_user_id)
            open_al_q = open_al_q.where(Alert.owner_user_id == owner_user_id)
            cat_dist_q = cat_dist_q.where(Machine.owner_user_id == owner_user_id)
            pred_dist_q = pred_dist_q.where(DetectionRecord.owner_user_id == owner_user_id)
            recent_q = recent_q.where(DetectionRecord.owner_user_id == owner_user_id)
            recent_act_q = recent_act_q.where(DetectionRecord.owner_user_id == owner_user_id)

        total_machines = int(db.scalar(m_q) or 0)
        monitored_machines = int(db.scalar(mon_q) or 0)
        normal_machines = int(db.scalar(norm_q) or 0)
        abnormal_machines = int(db.scalar(abn_q) or 0)
        total_detections = int(db.scalar(det_q) or 0)
        total_alerts = int(db.scalar(al_q) or 0)
        unresolved_alerts = int(db.scalar(open_al_q) or 0)
        models_available = int(
            db.scalar(
                select(func.count(MachineCategory.slug)).where(
                    MachineCategory.model_status == MODEL_STATUS_AVAILABLE
                )
            )
            or 0
        )

        category_dist_rows = db.execute(cat_dist_q.group_by(Machine.category_slug)).all()
        category_distribution = {
            CATEGORY_BY_SLUG[slug].short_name if slug in CATEGORY_BY_SLUG else slug: int(cnt)
            for slug, cnt in category_dist_rows
        }

        prediction_dist_rows = db.execute(pred_dist_q.group_by(DetectionRecord.prediction)).all()
        prediction_distribution = {str(pred): int(cnt) for pred, cnt in prediction_dist_rows}

        recent_dets = db.scalars(recent_q.order_by(DetectionRecord.timestamp)).all()
        daily_counts: dict[str, dict[str, int]] = {}
        for d in recent_dets:
            day = d.timestamp.strftime("%Y-%m-%d")
            bucket = daily_counts.setdefault(day, {"Normal": 0, "Abnormal": 0, "Other": 0})
            if d.prediction == "Normal":
                bucket["Normal"] += 1
            elif d.prediction == "Abnormal":
                bucket["Abnormal"] += 1
            else:
                bucket["Other"] += 1

        recent_activity = [_detection_to_dict(r) for r in db.scalars(
            recent_act_q.order_by(desc(DetectionRecord.timestamp)).limit(8)
        ).all()]

        return {
            "total_machines": total_machines,
            "monitored_machines": monitored_machines,
            "normal_machines": normal_machines,
            "abnormal_machines": abnormal_machines,
            "total_detections": total_detections,
            "total_alerts": total_alerts,
            "unresolved_alerts": unresolved_alerts,
            "models_available": models_available,
            "total_categories": len(MACHINE_CATEGORIES),
            "category_distribution": category_distribution,
            "prediction_distribution": prediction_distribution,
            "daily_detections": daily_counts,
            "recent_activity": recent_activity,
        }
