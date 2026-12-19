"""SQLAlchemy ORM database models for MachineGuard AI."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    """Declarative base for all MachineGuard AI tables."""


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_uid: Mapped[str] = mapped_column(String(36), unique=True, nullable=False, index=True)
    full_name: Mapped[str] = mapped_column(String(128), nullable=False)
    email: Mapped[str] = mapped_column(String(254), unique=True, nullable=False, index=True)
    password_hash: Mapped[str] = mapped_column(String(512), nullable=False)
    role: Mapped[str] = mapped_column(String(32), nullable=False, default="user")
    account_status: Mapped[str] = mapped_column(String(32), nullable=False, default="active")
    email_verified: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    terms_accepted_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)
    last_login_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    sessions: Mapped[list["AuthSession"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )


class AuthSession(Base):
    __tablename__ = "auth_sessions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    token_hash: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    user_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    remember_me: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    last_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    user: Mapped["User"] = relationship(back_populates="sessions")


class LoginAttempt(Base):
    __tablename__ = "login_attempts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    identifier: Mapped[str] = mapped_column(String(254), nullable=False, index=True)
    succeeded: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    attempted_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)


class MachineCategory(Base):
    __tablename__ = "machine_categories"

    slug: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    short_name: Mapped[str] = mapped_column(String(64), nullable=False)
    icon: Mapped[str] = mapped_column(String(64), nullable=False, default="box")
    description: Mapped[str] = mapped_column(Text, nullable=False)
    examples_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    model_status: Mapped[str] = mapped_column(String(64), nullable=False, default="Training Required")
    active_model_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    supported_detection_types_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    dataset_status: Mapped[str] = mapped_column(String(64), nullable=False, default="Dataset Required")
    monitoring_enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)

    machines: Mapped[list["Machine"]] = relationship(back_populates="category")
    registry_entries: Mapped[list["ModelRegistryEntry"]] = relationship(back_populates="category")


class Machine(Base):
    __tablename__ = "machines"
    __table_args__ = (
        UniqueConstraint("owner_user_id", "machine_code", name="uq_machine_owner_code"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    owner_user_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=True, index=True
    )
    machine_code: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    category_slug: Mapped[str] = mapped_column(
        String(64), ForeignKey("machine_categories.slug", ondelete="RESTRICT"), nullable=False, index=True
    )
    machine_type: Mapped[str] = mapped_column(String(128), nullable=False, default="Unspecified")
    manufacturer: Mapped[str | None] = mapped_column(String(128), nullable=True)
    model_number: Mapped[str | None] = mapped_column(String(128), nullable=True)
    location: Mapped[str] = mapped_column(String(128), nullable=False, default="Plant Floor")
    department: Mapped[str] = mapped_column(String(128), nullable=False, default="Operations")
    installation_date: Mapped[str | None] = mapped_column(String(32), nullable=True)
    operational_status: Mapped[str] = mapped_column(String(32), nullable=False, default="Active")
    health_status: Mapped[str] = mapped_column(String(32), nullable=False, default="Unknown")
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)

    category: Mapped["MachineCategory"] = relationship(back_populates="machines")
    detections: Mapped[list["DetectionRecord"]] = relationship(
        back_populates="machine", cascade="all, delete-orphan"
    )
    sessions: Mapped[list["MonitoringSession"]] = relationship(
        back_populates="machine", cascade="all, delete-orphan"
    )
    alerts: Mapped[list["Alert"]] = relationship(
        back_populates="machine", cascade="all, delete-orphan"
    )


class MonitoringSession(Base):
    __tablename__ = "monitoring_sessions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_code: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    machine_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("machines.id", ondelete="CASCADE"), nullable=False, index=True
    )
    owner_user_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=True, index=True
    )
    category_slug: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="Starting")
    sample_rate: Mapped[int] = mapped_column(Integer, nullable=False, default=16000)
    window_duration_sec: Mapped[float] = mapped_column(Float, nullable=False, default=2.0)
    hop_duration_sec: Mapped[float] = mapped_column(Float, nullable=False, default=1.0)
    start_time: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    end_time: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    total_windows_processed: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    abnormal_windows: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    abnormal_events: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    avg_latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)

    machine: Mapped["Machine"] = relationship(back_populates="sessions")
    detections: Mapped[list["DetectionRecord"]] = relationship(back_populates="session")


class DetectionRecord(Base):
    __tablename__ = "detections"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    detection_code: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    machine_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("machines.id", ondelete="CASCADE"), nullable=False, index=True
    )
    owner_user_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=True, index=True
    )
    category_slug: Mapped[str] = mapped_column(
        String(64), ForeignKey("machine_categories.slug", ondelete="RESTRICT"), nullable=False, index=True
    )
    session_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("monitoring_sessions.id", ondelete="SET NULL"), nullable=True
    )
    detection_mode: Mapped[str] = mapped_column(String(32), nullable=False, default="upload")
    prediction: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    specific_fault_label: Mapped[str | None] = mapped_column(String(128), nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    confidence_is_calibrated: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    anomaly_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    model_name: Mapped[str | None] = mapped_column(String(128), nullable=True)
    model_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    audio_duration_sec: Mapped[float | None] = mapped_column(Float, nullable=True)
    sample_rate: Mapped[int | None] = mapped_column(Integer, nullable=True)
    channels: Mapped[int | None] = mapped_column(Integer, nullable=True)
    file_size_bytes: Mapped[int | None] = mapped_column(Integer, nullable=True)
    audio_ref: Mapped[str | None] = mapped_column(String(256), nullable=True)
    analysis_latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    feature_summary_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    suggested_action: Mapped[str] = mapped_column(Text, nullable=False, default="")
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)

    machine: Mapped["Machine"] = relationship(back_populates="detections")
    session: Mapped["MonitoringSession | None"] = relationship(back_populates="detections")
    alerts: Mapped[list["Alert"]] = relationship(back_populates="detection")


class Alert(Base):
    __tablename__ = "alerts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    alert_code: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    machine_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("machines.id", ondelete="CASCADE"), nullable=False, index=True
    )
    owner_user_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=True, index=True
    )
    detection_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("detections.id", ondelete="SET NULL"), nullable=True
    )
    category_slug: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    severity: Mapped[str] = mapped_column(String(32), nullable=False, default="Warning")
    title: Mapped[str] = mapped_column(String(256), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    suggested_inspection: Mapped[str] = mapped_column(Text, nullable=False, default="")
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="Unresolved", index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    resolution_notes: Mapped[str | None] = mapped_column(Text, nullable=True)

    machine: Mapped["Machine"] = relationship(back_populates="alerts")
    detection: Mapped["DetectionRecord | None"] = relationship(back_populates="alerts")


class ModelRegistryEntry(Base):
    __tablename__ = "model_registry"
    __table_args__ = (
        UniqueConstraint("category_slug", "version", name="uq_model_category_version"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    category_slug: Mapped[str] = mapped_column(
        String(64), ForeignKey("machine_categories.slug", ondelete="CASCADE"), nullable=False, index=True
    )
    model_name: Mapped[str] = mapped_column(String(128), nullable=False)
    algorithm: Mapped[str] = mapped_column(String(64), nullable=False)
    version: Mapped[str] = mapped_column(String(64), nullable=False)
    artifact_path: Mapped[str] = mapped_column(String(512), nullable=False)
    metadata_path: Mapped[str] = mapped_column(String(512), nullable=False)
    status: Mapped[str] = mapped_column(String(64), nullable=False, default="Model Available")
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    is_calibrated: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    supported_labels_json: Mapped[str] = mapped_column(Text, nullable=False, default='["Normal","Abnormal"]')
    feature_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    sample_rate: Mapped[int] = mapped_column(Integer, nullable=False, default=16000)
    window_duration_sec: Mapped[float] = mapped_column(Float, nullable=False, default=2.0)
    preprocessing_config_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    registered_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)

    category: Mapped["MachineCategory"] = relationship(back_populates="registry_entries")
    evaluations: Mapped[list["ModelEvaluation"]] = relationship(
        back_populates="registry_entry", cascade="all, delete-orphan"
    )


class ModelEvaluation(Base):
    __tablename__ = "model_evaluations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_registry_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("model_registry.id", ondelete="CASCADE"), nullable=False, index=True
    )
    category_slug: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    model_name: Mapped[str] = mapped_column(String(128), nullable=False)
    version: Mapped[str] = mapped_column(String(64), nullable=False)
    dataset_source: Mapped[str] = mapped_column(String(256), nullable=False, default="Unspecified")
    dataset_info: Mapped[str] = mapped_column(Text, nullable=False, default="")
    split_strategy: Mapped[str] = mapped_column(String(128), nullable=False, default="group_split")
    train_samples: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    test_samples: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    class_distribution_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    accuracy: Mapped[float] = mapped_column(Float, nullable=False)
    precision: Mapped[float] = mapped_column(Float, nullable=False)
    recall: Mapped[float] = mapped_column(Float, nullable=False)
    f1_score: Mapped[float] = mapped_column(Float, nullable=False)
    roc_auc: Mapped[float | None] = mapped_column(Float, nullable=True)
    brier_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    confusion_matrix_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    labels_json: Mapped[str] = mapped_column(Text, nullable=False, default='["Normal","Abnormal"]')
    comparison_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    evaluated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    registry_entry: Mapped["ModelRegistryEntry"] = relationship(back_populates="evaluations")


class AppSetting(Base):
    __tablename__ = "app_settings"

    key: Mapped[str] = mapped_column(String(128), primary_key=True)
    value_json: Mapped[str] = mapped_column(Text, nullable=False)
    value_type: Mapped[str] = mapped_column(String(32), nullable=False, default="str")
    category: Mapped[str] = mapped_column(String(64), nullable=False, default="General")
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)
