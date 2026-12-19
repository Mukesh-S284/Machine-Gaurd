"""Application configuration, constants, validation, and 12+1 machine category catalog."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

BASE_DIR = Path(__file__).resolve().parent.parent

if load_dotenv is not None:
    env_file = BASE_DIR / ".env"
    if env_file.exists():
        load_dotenv(env_file)


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _resolve_path(raw: str | None, fallback: Path) -> Path:
    if not raw or not raw.strip():
        return fallback
    candidate = Path(raw.strip())
    if not candidate.is_absolute():
        candidate = (BASE_DIR / candidate).resolve()
    return candidate


@dataclass(frozen=True)
class CategoryDefinition:
    """Static metadata for one supported industrial machine category."""

    slug: str
    name: str
    short_name: str
    icon: str
    description: str
    examples: tuple[str, ...]
    mimii_aliases: tuple[str, ...] = ()
    inspection_normal: str = (
        "No abnormal acoustic signature detected by the model. Continue routine scheduled monitoring "
        "and maintain standard lubrication and inspection logs."
    )
    inspection_abnormal: str = (
        "Acoustic anomaly flagged. Schedule a qualified maintenance technician to inspect bearings, "
        "fasteners, alignment, and operating load following lockout/tagout safety procedures."
    )


MACHINE_CATEGORIES: tuple[CategoryDefinition, ...] = (
    CategoryDefinition(
        slug="electric_motors",
        name="Electric Motors",
        short_name="Motors",
        icon="zap",
        description="Rotating electrical machines converting electrical power into mechanical torque.",
        examples=("Induction motors", "DC motors", "Servo motors"),
        mimii_aliases=("motor", "electric_motor", "electric_motors"),
        inspection_abnormal=(
            "Acoustic anomaly flagged on electric motor. Follow LOTO procedures and inspect bearings, "
            "shaft alignment, rotor balance, cooling fan shroud, and electrical phase balance."
        ),
    ),
    CategoryDefinition(
        slug="pumps",
        name="Pumps",
        short_name="Pumps",
        icon="droplets",
        description="Fluid-handling equipment moving liquids under pressure across industrial circuits.",
        examples=("Centrifugal pumps", "Submersible pumps", "Hydraulic pumps"),
        mimii_aliases=("pump", "pumps"),
        inspection_abnormal=(
            "Acoustic anomaly flagged on pump. Inspect for cavitation, suction air entrainment, "
            "impeller wear, mechanical seal leakage, and bearing looseness."
        ),
    ),
    CategoryDefinition(
        slug="fans_blowers",
        name="Fans and Blowers",
        short_name="Fans",
        icon="fan",
        description="Air-moving assemblies for cooling, exhaust, ventilation, and process airflow.",
        examples=("Cooling fans", "Exhaust fans", "Industrial blowers", "Ventilation fans"),
        mimii_aliases=("fan", "fans", "blower", "fans_blowers"),
        inspection_abnormal=(
            "Acoustic anomaly flagged on fan/blower. Check blade fouling or imbalance, belt tension, "
            "housing resonance, mounting bolts, and motor bearings."
        ),
    ),
    CategoryDefinition(
        slug="compressors",
        name="Compressors",
        short_name="Compressors",
        icon="wind",
        description="High-pressure gas compression units supplying pneumatic and process air systems.",
        examples=("Air compressors", "Rotary compressors"),
        mimii_aliases=("compressor", "compressors"),
        inspection_abnormal=(
            "Acoustic anomaly flagged on compressor. Check intake filters, discharge valves, "
            "check valves, belt/coupling condition, lubrication level, and tank relief valves."
        ),
    ),
    CategoryDefinition(
        slug="gearboxes",
        name="Gearboxes and Gear Drives",
        short_name="Gearboxes",
        icon="cog",
        description="Mechanical torque-conversion assemblies transmitting power through meshing gears.",
        examples=("Industrial gearboxes", "Gear drives", "Transmission systems"),
        mimii_aliases=("gearbox", "gearboxes", "gear_drive"),
        inspection_abnormal=(
            "Acoustic anomaly flagged on gearbox. Inspect gear oil level and metallic debris, "
            "tooth wear/pitting, shaft backlash, and radial/axial bearing play."
        ),
    ),
    CategoryDefinition(
        slug="conveyor_systems",
        name="Conveyor Systems",
        short_name="Conveyors",
        icon="move-horizontal",
        description="Continuous material-handling lines transporting parts or bulk material.",
        examples=("Belt conveyors", "Roller conveyors"),
        mimii_aliases=("conveyor", "conveyors", "conveyor_systems"),
        inspection_abnormal=(
            "Acoustic anomaly flagged on conveyor. Inspect idler rollers, belt tracking and splice "
            "integrity, drive drum lagging, and chain/gear reducer lubrication."
        ),
    ),
    CategoryDefinition(
        slug="valves",
        name="Valves",
        short_name="Valves",
        icon="git-commit-horizontal",
        description="Actuated flow-control devices regulating liquid, gas, or pneumatic circuits.",
        examples=("Control valves", "Pneumatic valves"),
        mimii_aliases=("valve", "valves"),
        inspection_abnormal=(
            "Acoustic anomaly flagged on valve. Check actuator air supply, stem packing, seat "
            "erosion or internal leakage, solenoid chatter, and sticking travel."
        ),
    ),
    CategoryDefinition(
        slug="cnc_machines",
        name="CNC Machines",
        short_name="CNC",
        icon="cpu",
        description="Precision computer-controlled metal-cutting and machining centers.",
        examples=("CNC lathes", "Milling machines", "Industrial machining equipment"),
        mimii_aliases=("cnc", "cnc_machine", "cnc_machines"),
        inspection_abnormal=(
            "Acoustic anomaly flagged on CNC machine. Inspect spindle bearings, toolholder runout, "
            "cutting tool wear/chatter, axis ballscrews, and coolant pump flow."
        ),
    ),
    CategoryDefinition(
        slug="hydraulic_systems",
        name="Hydraulic Systems",
        short_name="Hydraulics",
        icon="gauge",
        description="Pressurized fluid-power units driving heavy industrial actuators and presses.",
        examples=("Hydraulic power units", "Hydraulic equipment"),
        mimii_aliases=("hydraulic", "hydraulics", "hydraulic_systems"),
        inspection_abnormal=(
            "Acoustic anomaly flagged on hydraulic system. Check fluid aeration/cavitation, "
            "pressure relief valve chatter, hose pulse resonance, and pump wear."
        ),
    ),
    CategoryDefinition(
        slug="linear_systems",
        name="Slide Rails and Linear Systems",
        short_name="Linear",
        icon="sliders-horizontal",
        description="Precision linear-motion guides, carriages, and actuators for positioning.",
        examples=("Linear guides", "Linear actuators", "Slide rail systems"),
        mimii_aliases=("slider", "slide_rail", "linear", "linear_systems"),
        inspection_abnormal=(
            "Acoustic anomaly flagged on linear slide system. Inspect rail lubrication, carriage "
            "seals for debris ingress, ballscrew backlash, and rail parallelism."
        ),
    ),
    CategoryDefinition(
        slug="industrial_robots",
        name="Industrial Robots",
        short_name="Robots",
        icon="bot",
        description="Multi-axis articulated robotic arms and automated manufacturing cells.",
        examples=("Robotic arms", "Industrial automation robots"),
        mimii_aliases=("robot", "robots", "industrial_robots"),
        inspection_abnormal=(
            "Acoustic anomaly flagged on industrial robot. Inspect joint harmonic/cycloidal reducers, "
            "servo brake release, cable dress pack rub, and grease schedule."
        ),
    ),
    CategoryDefinition(
        slug="generators",
        name="Generators",
        short_name="Generators",
        icon="battery-charging",
        description="Standby and continuous power-generation sets converting fuel or mechanical energy.",
        examples=("Diesel generators", "Electrical generators"),
        mimii_aliases=("generator", "generators"),
        inspection_abnormal=(
            "Acoustic anomaly flagged on generator. Check alternator bearings, engine mount isolators, "
            "exhaust/intake leaks, coupling alignment, and load stability."
        ),
    ),
    CategoryDefinition(
        slug="other",
        name="Other",
        short_name="Other",
        icon="box",
        description="Additional industrial machinery not covered by the 12 primary categories.",
        examples=("Custom equipment", "Auxiliary plant machinery"),
        mimii_aliases=("other",),
    ),
)

CATEGORY_BY_SLUG: dict[str, CategoryDefinition] = {c.slug: c for c in MACHINE_CATEGORIES}
CATEGORY_SLUGS: tuple[str, ...] = tuple(c.slug for c in MACHINE_CATEGORIES)

MODEL_STATUS_AVAILABLE = "Model Available"
MODEL_STATUS_UNAVAILABLE = "Model Not Available"
MODEL_STATUS_TRAINING_REQUIRED = "Training Required"
MODEL_STATUS_EVAL_REQUIRED = "Evaluation Required"

DATASET_STATUS_PRESENT = "Dataset Available"
DATASET_STATUS_MISSING = "Dataset Required"

OPERATIONAL_STATUSES = ("Active", "Inactive", "Maintenance", "Decommissioned")
ALERT_SEVERITIES = ("Info", "Warning", "Critical")
ALLOWED_AUDIO_EXTENSIONS = (".wav",)


def resolve_category_alias(raw_name: str) -> str | None:
    """Resolve a folder or dataset name (e.g. 'fan', 'slider') to a canonical category slug."""
    normalized = raw_name.strip().lower().replace("-", "_").replace(" ", "_")
    if normalized in CATEGORY_BY_SLUG:
        return normalized
    for cat in MACHINE_CATEGORIES:
        if normalized in cat.mimii_aliases or normalized == cat.name.lower().replace(" ", "_"):
            return cat.slug
    return None


def get_ice_servers() -> list[dict[str, Any]]:
    raw = os.getenv("WEBRTC_ICE_SERVERS", '[{"urls":["stun:stun.l.google.com:19302"]}]')
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return parsed
    except json.JSONDecodeError:
        pass
    return [{"urls": ["stun:stun.l.google.com:19302"]}]


@dataclass
class AppConfig:
    """Runtime configuration resolved from environment variables."""

    app_name: str = field(default_factory=lambda: os.getenv("APP_NAME", "MachineGuard AI"))
    tagline: str = "Intelligent Machine Monitoring. Early Fault Detection."
    app_env: str = field(default_factory=lambda: os.getenv("APP_ENV", "development"))
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))
    api_host: str = field(default_factory=lambda: os.getenv("API_HOST", "0.0.0.0"))
    api_port: int = field(default_factory=lambda: _env_int("API_PORT", 8000))
    api_base_url: str = field(default_factory=lambda: os.getenv("API_BASE_URL", "http://localhost:8000"))
    cors_allowed_origins: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            o.strip()
            for o in os.getenv(
                "CORS_ALLOWED_ORIGINS", "http://localhost:8501,http://127.0.0.1:8501"
            ).split(",")
            if o.strip()
        )
    )

    data_dir: Path = field(default_factory=lambda: BASE_DIR / "data")
    models_dir: Path = field(default_factory=lambda: _resolve_path(os.getenv("MODELS_DIR"), BASE_DIR / "models"))
    uploads_dir: Path = field(default_factory=lambda: _resolve_path(os.getenv("UPLOADS_DIR"), BASE_DIR / "uploads"))
    reports_dir: Path = field(default_factory=lambda: _resolve_path(os.getenv("REPORTS_DIR"), BASE_DIR / "reports"))
    dataset_dir: Path = field(default_factory=lambda: _resolve_path(os.getenv("DATASET_DIR"), BASE_DIR / "dataset"))
    assets_dir: Path = field(default_factory=lambda: BASE_DIR / "assets")
    database_url: str = field(
        default_factory=lambda: os.getenv(
            "DATABASE_URL", f"sqlite:///{(BASE_DIR / 'data' / 'machineguard.db').as_posix()}"
        )
    )

    sample_rate: int = field(default_factory=lambda: _env_int("AUDIO_SAMPLE_RATE", 16000))
    window_duration_sec: float = field(default_factory=lambda: _env_float("AUDIO_WINDOW_DURATION_SEC", 2.0))
    hop_duration_sec: float = field(default_factory=lambda: _env_float("AUDIO_HOP_DURATION_SEC", 1.0))
    max_upload_size_mb: int = field(default_factory=lambda: _env_int("MAX_UPLOAD_SIZE_MB", 25))
    min_audio_duration_sec: float = field(default_factory=lambda: _env_float("MIN_AUDIO_DURATION_SEC", 0.25))
    max_audio_duration_sec: float = field(default_factory=lambda: _env_float("MAX_AUDIO_DURATION_SEC", 300.0))
    retain_uploaded_audio: bool = field(default_factory=lambda: _env_bool("RETAIN_UPLOADED_AUDIO", True))

    n_mfcc: int = field(default_factory=lambda: _env_int("FEATURE_N_MFCC", 13))
    n_fft: int = field(default_factory=lambda: _env_int("FEATURE_N_FFT", 1024))
    hop_length: int = field(default_factory=lambda: _env_int("FEATURE_HOP_LENGTH", 512))
    include_chroma: bool = field(default_factory=lambda: _env_bool("FEATURE_INCLUDE_CHROMA", True))
    normalize_audio: bool = field(default_factory=lambda: _env_bool("FEATURE_NORMALIZE_AUDIO", True))

    abnormal_threshold: float = field(default_factory=lambda: _env_float("DETECTION_ABNORMAL_THRESHOLD", 0.5))
    smoothing_window: int = field(default_factory=lambda: _env_int("DETECTION_SMOOTHING_WINDOW", 3))
    alert_cooldown_sec: int = field(default_factory=lambda: _env_int("ALERT_COOLDOWN_SEC", 60))
    silence_rms_threshold: float = field(default_factory=lambda: _env_float("REALTIME_SILENCE_RMS_THRESHOLD", 0.002))
    max_buffer_seconds: float = 12.0

    # Authentication & Access Control
    auth_session_hours: int = field(default_factory=lambda: _env_int("AUTH_SESSION_HOURS", 12))
    auth_remember_days: int = field(default_factory=lambda: _env_int("AUTH_REMEMBER_DAYS", 14))
    auth_rate_limit_max_attempts: int = field(default_factory=lambda: _env_int("AUTH_RATE_LIMIT_MAX_ATTEMPTS", 5))
    auth_rate_limit_window_min: int = field(default_factory=lambda: _env_int("AUTH_RATE_LIMIT_WINDOW_MIN", 15))
    auth_require_email_verification: bool = field(
        default_factory=lambda: _env_bool("AUTH_REQUIRE_EMAIL_VERIFICATION", False)
    )
    support_email: str = field(default_factory=lambda: os.getenv("SUPPORT_EMAIL", "").strip())

    def ensure_directories(self) -> None:
        for path in (self.data_dir, self.models_dir, self.uploads_dir, self.reports_dir, self.dataset_dir, self.assets_dir):
            path.mkdir(parents=True, exist_ok=True)
        for cat in MACHINE_CATEGORIES:
            (self.models_dir / cat.slug).mkdir(parents=True, exist_ok=True)

    def default_preprocessing_config(self) -> dict[str, Any]:
        return {
            "sample_rate": self.sample_rate,
            "mono": True,
            "normalize_audio": self.normalize_audio,
            "highpass_cutoff_hz": 0.0,
            "window_duration_sec": self.window_duration_sec,
            "hop_duration_sec": self.hop_duration_sec,
        }

    def default_feature_config(self) -> dict[str, Any]:
        return {
            "sample_rate": self.sample_rate,
            "n_mfcc": self.n_mfcc,
            "n_fft": self.n_fft,
            "hop_length": self.hop_length,
            "include_chroma": self.include_chroma,
            "stats": ["mean", "std", "min", "max"],
        }


DEFAULT_SETTINGS_CATALOG: list[dict[str, Any]] = [
    {"key": "sample_rate", "value": 16000, "type": "int", "category": "Audio", "description": "Target audio sample rate (Hz) used across upload, real-time, and training."},
    {"key": "window_duration_sec", "value": 2.0, "type": "float", "category": "Audio", "description": "Audio analysis window duration (seconds) for real-time segmentation."},
    {"key": "hop_duration_sec", "value": 1.0, "type": "float", "category": "Audio", "description": "Step interval (seconds) between consecutive real-time analysis windows."},
    {"key": "normalize_audio", "value": True, "type": "bool", "category": "Audio", "description": "Apply peak amplitude normalization before feature extraction."},
    {"key": "highpass_cutoff_hz", "value": 0.0, "type": "float", "category": "Audio", "description": "Optional high-pass filter cutoff (Hz) to attenuate low-frequency rumble (0 disables)."},
    {"key": "max_upload_size_mb", "value": 25, "type": "int", "category": "Audio", "description": "Maximum allowed uploaded WAV file size (MB)."},
    {"key": "retain_uploaded_audio", "value": True, "type": "bool", "category": "Storage", "description": "Store validated uploaded audio files on disk for later inspection."},
    {"key": "n_mfcc", "value": 13, "type": "int", "category": "Features", "description": "Number of MFCC coefficients extracted per frame."},
    {"key": "n_fft", "value": 1024, "type": "int", "category": "Features", "description": "FFT window size for spectral feature extraction."},
    {"key": "hop_length", "value": 512, "type": "int", "category": "Features", "description": "STFT hop length in samples."},
    {"key": "include_chroma", "value": True, "type": "bool", "category": "Features", "description": "Include chroma STFT summary statistics in feature vector."},
    {"key": "abnormal_threshold", "value": 0.5, "type": "float", "category": "Detection", "description": "Probability threshold above which a machine sound is flagged Abnormal."},
    {"key": "smoothing_window", "value": 3, "type": "int", "category": "Detection", "description": "Number of consecutive real-time windows smoothed to reduce false positives."},
    {"key": "alert_cooldown_sec", "value": 60, "type": "int", "category": "Alerts", "description": "Minimum seconds between consecutive alerts for the same machine."},
    {"key": "silence_rms_threshold", "value": 0.002, "type": "float", "category": "Detection", "description": "RMS energy threshold below which live audio is treated as silence."},
    {"key": "alerts_enabled", "value": True, "type": "bool", "category": "Alerts", "description": "Automatically create database alerts on confirmed abnormal detections."},
    {"key": "email_notifications_enabled", "value": False, "type": "bool", "category": "Notifications", "description": "Future integration placeholder: email alert dispatch (requires SMTP setup)."},
    {"key": "theme_accent", "value": "emerald", "type": "str", "category": "Appearance", "description": "Accent palette preference (emerald, cyan, amber)."},
    {"key": "auto_select_active_model", "value": True, "type": "bool", "category": "Models", "description": "Automatically load the latest active compatible model per category."},
]


def validate_setting(key: str, value: Any) -> tuple[bool, str]:
    """Validate an application setting key/value pair."""
    rules: dict[str, tuple[type | tuple[type, ...], Any, Any]] = {
        "sample_rate": (int, 8000, 48000),
        "window_duration_sec": ((int, float), 0.5, 10.0),
        "hop_duration_sec": ((int, float), 0.25, 10.0),
        "max_upload_size_mb": (int, 1, 200),
        "highpass_cutoff_hz": ((int, float), 0.0, 2000.0),
        "n_mfcc": (int, 5, 40),
        "n_fft": (int, 256, 4096),
        "hop_length": (int, 64, 2048),
        "abnormal_threshold": ((int, float), 0.05, 0.99),
        "smoothing_window": (int, 1, 15),
        "alert_cooldown_sec": (int, 0, 86400),
        "silence_rms_threshold": ((int, float), 0.0, 0.2),
    }
    if key in {"normalize_audio", "include_chroma", "retain_uploaded_audio", "alerts_enabled", "email_notifications_enabled", "auto_select_active_model"}:
        if not isinstance(value, bool):
            return False, f"{key} must be a boolean."
        return True, ""
    if key == "theme_accent":
        if value not in {"emerald", "cyan", "amber"}:
            return False, "theme_accent must be one of: emerald, cyan, amber."
        return True, ""
    if key in rules:
        expected_type, lo, hi = rules[key]
        if isinstance(value, bool) or not isinstance(value, expected_type):
            return False, f"{key} must be numeric."
        if value < lo or value > hi:
            return False, f"{key} must be between {lo} and {hi}."
        if key == "n_fft" and (int(value) & (int(value) - 1)) != 0:
            return False, "n_fft must be a power of 2 (e.g., 512, 1024, 2048)."
        return True, ""
    return True, ""


def configure_logging(level: str | None = None) -> logging.Logger:
    log_level = getattr(logging, (level or os.getenv("LOG_LEVEL", "INFO")).upper(), logging.INFO)
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    return logging.getLogger("machineguard")


config = AppConfig()
