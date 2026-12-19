"""Category-specific versioned model registry, compatibility validator, and cache."""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib

from src.config import (
    CATEGORY_BY_SLUG,
    MODEL_STATUS_AVAILABLE,
    MODEL_STATUS_EVAL_REQUIRED,
    MODEL_STATUS_TRAINING_REQUIRED,
    MODEL_STATUS_UNAVAILABLE,
    config,
)
from src.database import list_model_entries, list_model_evaluations, record_model_evaluation, register_model_entry

from src.feature_extraction import build_feature_names

logger = logging.getLogger("machineguard.model_registry")


@dataclass
class LoadedModelBundle:
    """Validated in-memory model bundle ready for inference."""

    category_slug: str
    version: str
    model_name: str
    algorithm: str
    model_type: str  # "classifier" | "anomaly_detector"
    model: Any
    supported_labels: list[str]
    label_mapping: dict[int, str]
    feature_names: list[str]
    preprocessing_config: dict[str, Any]
    feature_config: dict[str, Any]
    is_calibrated: bool
    calibration_method: str | None
    decision_threshold: float
    artifact_path: Path
    metadata: dict[str, Any]

    @property
    def supports_specific_faults(self) -> bool:
        return len(set(self.supported_labels) - {"Normal", "Abnormal"}) > 0


_CACHE_LOCK = threading.Lock()
_MODEL_CACHE: dict[str, tuple[float, LoadedModelBundle]] = {}
_JSON_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}


def _read_json_cached(path: Path) -> dict[str, Any]:
    """Read and cache JSON files keyed by mtime to avoid redundant disk I/O across reruns."""
    key = str(path.resolve())
    mtime = path.stat().st_mtime
    with _CACHE_LOCK:
        cached = _JSON_CACHE.get(key)
        if cached is not None and cached[0] == mtime:
            return cached[1]
    data = json.loads(path.read_text(encoding="utf-8"))
    with _CACHE_LOCK:
        _JSON_CACHE[key] = (mtime, data)
    return data


def _is_within_models_dir(path: Path) -> bool:
    try:
        resolved = path.resolve()
        models_root = config.models_dir.resolve()
        return models_root in resolved.parents
    except OSError:
        return False


def clear_model_cache() -> None:
    with _CACHE_LOCK:
        _MODEL_CACHE.clear()
        _JSON_CACHE.clear()


def _validate_metadata(metadata: dict[str, Any], expected_category: str) -> tuple[bool, str]:
    required = ("category_slug", "version", "algorithm", "feature_names", "preprocessing_config", "feature_config")
    for key in required:
        if key not in metadata:
            return False, f"Model metadata missing required field '{key}'."
    if metadata["category_slug"] != expected_category:
        return (
            False,
            f"Model category mismatch: artifact trained for '{metadata['category_slug']}', "
            f"requested '{expected_category}'.",
        )
    if not isinstance(metadata["feature_names"], list) or len(metadata["feature_names"]) == 0:
        return False, "Model metadata has empty or invalid feature_names schema."
    if not isinstance(metadata["preprocessing_config"], dict):
        return False, "Model metadata has invalid preprocessing_config."
    if not isinstance(metadata["feature_config"], dict):
        return False, "Model metadata has invalid feature_config."
    sr = metadata["preprocessing_config"].get("sample_rate")
    if not isinstance(sr, (int, float)) or isinstance(sr, bool) or int(sr) < 8000 or int(sr) > 48000:
        return False, f"Model preprocessing_config has unsupported sample_rate '{sr}'."
    try:
        expected_names = build_feature_names(metadata["feature_config"])
        if list(metadata["feature_names"]) != expected_names:
            return (
                False,
                "Model feature schema mismatch: saved feature_names do not match saved feature_config.",
            )
    except Exception as exc:
        return False, f"Model feature_config could not be validated: {exc}"
    return True, ""


def _resolve_active_metadata_and_artifact(category_slug: str) -> tuple[Path | None, Path | None, dict[str, Any] | None]:
    """Locate active registered model for category, checking DB registry first then disk."""
    entries = list_model_entries(category_slug=category_slug, active_only=True)
    for entry in entries:
        artifact = Path(entry["artifact_path"])
        meta_path = Path(entry["metadata_path"])
        if artifact.exists() and meta_path.exists() and _is_within_models_dir(artifact):
            return artifact, meta_path, entry

    # Fallback scan on disk for valid registered metadata.json files (never creates fake models)
    cat_dir = config.models_dir / category_slug
    if not cat_dir.is_dir():
        return None, None, None
    meta_files = sorted(cat_dir.glob("*/metadata.json"), reverse=True)
    for meta_path in meta_files:
        try:
            meta = _read_json_cached(meta_path)
        except Exception:
            continue
        artifact_name = meta.get("artifact_filename", "model.joblib")
        artifact = meta_path.parent / artifact_name
        if artifact.exists() and _is_within_models_dir(artifact):
            ok, _ = _validate_metadata(meta, category_slug)
            if ok:
                return artifact, meta_path, None
    return None, None, None


def get_category_model_status(category_slug: str) -> dict[str, Any]:
    """Inspect real availability and compatibility status for a machine category."""
    if category_slug not in CATEGORY_BY_SLUG:
        return {
            "category_slug": category_slug,
            "available": False,
            "status": MODEL_STATUS_UNAVAILABLE,
            "version": None,
            "message": f"Unknown category '{category_slug}'.",
        }
    artifact, meta_path, db_entry = _resolve_active_metadata_and_artifact(category_slug)
    if artifact is None or meta_path is None:
        # Distinguish a broken DB registry entry (missing artifact) from an untrained category
        active_entries = list_model_entries(category_slug=category_slug, active_only=True)
        if active_entries:
            return {
                "category_slug": category_slug,
                "available": False,
                "status": MODEL_STATUS_UNAVAILABLE,
                "version": active_entries[0].get("version"),
                "message": (
                    f"Registered model artifact for {CATEGORY_BY_SLUG[category_slug].name} is missing or outside "
                    "the trusted models directory. Re-register or retrain the model."
                ),
            }
        return {
            "category_slug": category_slug,
            "available": False,
            "status": MODEL_STATUS_TRAINING_REQUIRED,
            "version": None,
            "message": (
                f"No trained model is currently registered for {CATEGORY_BY_SLUG[category_slug].name}. "
                "Provide labelled recordings and run training/train_model.py."
            ),
        }
    try:
        meta = _read_json_cached(meta_path)
    except Exception as exc:
        return {
            "category_slug": category_slug,
            "available": False,
            "status": MODEL_STATUS_EVAL_REQUIRED,
            "version": None,
            "message": f"Model metadata could not be read: {exc}",
        }
    ok, err = _validate_metadata(meta, category_slug)
    if not ok:
        return {
            "category_slug": category_slug,
            "available": False,
            "status": MODEL_STATUS_EVAL_REQUIRED,
            "version": meta.get("version"),
            "compatibility_error": err,
            "message": err,
        }
    eval_path = meta_path.parent / "evaluation.json"
    has_eval_file = eval_path.exists()
    eval_completed = bool(meta.get("evaluation_completed", False)) or has_eval_file
    eval_metrics: dict[str, Any] = {}
    if has_eval_file:
        try:
            ev_raw = _read_json_cached(eval_path)
            eval_metrics = {
                "accuracy": ev_raw.get("accuracy"),
                "precision": ev_raw.get("precision"),
                "recall": ev_raw.get("recall"),
                "f1_score": ev_raw.get("f1_score"),
                "roc_auc": ev_raw.get("roc_auc"),
                "brier_score": ev_raw.get("brier_score"),
                "test_samples": ev_raw.get("test_samples"),
                "train_samples": ev_raw.get("train_samples"),
                "split_strategy": ev_raw.get("split_strategy"),
                "dataset_source": ev_raw.get("dataset_source"),
            }
        except Exception:
            eval_metrics = {}
    status_label = MODEL_STATUS_AVAILABLE if eval_completed else MODEL_STATUS_EVAL_REQUIRED
    msg = (
        "Compatible trained and evaluated model available."
        if eval_completed
        else "Model file exists, but held-out evaluation is incomplete. Predictions remain disabled until evaluated."
    )
    return {
        "category_slug": category_slug,
        "available": eval_completed,
        "status": status_label,
        "version": meta["version"],
        "model_name": meta.get("model_name", meta["algorithm"]),
        "algorithm": meta["algorithm"],
        "is_calibrated": bool(meta.get("is_calibrated", False)),
        "supported_labels": meta.get("supported_labels", ["Normal", "Abnormal"]),
        "feature_count": len(meta["feature_names"]),
        "sample_rate": int(meta["preprocessing_config"].get("sample_rate", config.sample_rate)),
        "window_duration_sec": float(meta["preprocessing_config"].get("window_duration_sec", config.window_duration_sec)),
        "dataset_source": eval_metrics.get("dataset_source") or meta.get("dataset_source") or "Unspecified",
        "split_strategy": eval_metrics.get("split_strategy") or meta.get("split_strategy") or "Unspecified",
        "evaluation_completed": eval_completed,
        "has_evaluation_file": has_eval_file,
        "evaluation_metrics": eval_metrics,
        "schema_compatible": True,
        "artifact_path": str(artifact),
        "metadata_path": str(meta_path),
        "message": msg,
        "db_registered": db_entry is not None,
    }


def load_model_for_category(category_slug: str) -> tuple[LoadedModelBundle | None, str]:
    """Load and cache a validated category-specific model bundle safely.

    Returns (bundle, message). Never loads artifacts from outside models_dir
    and never loads incompatible models silently.
    """
    status_info = get_category_model_status(category_slug)
    if not status_info["available"]:
        return None, status_info["message"]

    artifact = Path(status_info["artifact_path"]).resolve()
    meta_path = Path(status_info["metadata_path"]).resolve()
    if not _is_within_models_dir(artifact) or not _is_within_models_dir(meta_path):
        return None, "Refusing to load model artifact outside the trusted models directory."

    mtime = artifact.stat().st_mtime
    cache_key = f"{category_slug}:{artifact}"
    with _CACHE_LOCK:
        cached = _MODEL_CACHE.get(cache_key)
        if cached is not None and cached[0] == mtime:
            return cached[1], "Loaded from cache."

    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        ok, err = _validate_metadata(meta, category_slug)
        if not ok:
            return None, err
        model = joblib.load(artifact)
    except Exception as exc:
        logger.exception("Failed to load model artifact for %s", category_slug)
        return None, f"Failed to load model artifact: {exc}"

    raw_mapping = meta.get("label_mapping", {"0": "Normal", "1": "Abnormal"})
    label_mapping = {int(k): str(v) for k, v in raw_mapping.items()}

    bundle = LoadedModelBundle(
        category_slug=category_slug,
        version=str(meta["version"]),
        model_name=str(meta.get("model_name", meta["algorithm"])),
        algorithm=str(meta["algorithm"]),
        model_type=str(meta.get("model_type", "classifier")),
        model=model,
        supported_labels=list(meta.get("supported_labels", ["Normal", "Abnormal"])),
        label_mapping=label_mapping,
        feature_names=list(meta["feature_names"]),
        preprocessing_config=dict(meta["preprocessing_config"]),
        feature_config=dict(meta["feature_config"]),
        is_calibrated=bool(meta.get("is_calibrated", False)),
        calibration_method=meta.get("calibration_method"),
        decision_threshold=float(meta.get("decision_threshold", 0.5)),
        artifact_path=artifact,
        metadata=meta,
    )

    with _CACHE_LOCK:
        _MODEL_CACHE[cache_key] = (mtime, bundle)

    return bundle, "Model loaded."


def register_disk_models() -> list[dict[str, Any]]:
    """Scan models/<category>/<version>/metadata.json and register valid artifacts in SQLite."""
    registered: list[dict[str, Any]] = []
    if not config.models_dir.exists():
        return registered
    for cat_slug in CATEGORY_BY_SLUG:
        cat_dir = config.models_dir / cat_slug
        if not cat_dir.is_dir():
            continue
        for meta_path in sorted(cat_dir.glob("*/metadata.json")):
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                ok, _ = _validate_metadata(meta, cat_slug)
                if not ok:
                    continue
                artifact = meta_path.parent / meta.get("artifact_filename", "model.joblib")
                if not artifact.exists():
                    continue
                entry = register_model_entry(
                    category_slug=cat_slug,
                    model_name=str(meta.get("model_name", meta["algorithm"])),
                    algorithm=str(meta["algorithm"]),
                    version=str(meta["version"]),
                    artifact_path=str(artifact.resolve()),
                    metadata_path=str(meta_path.resolve()),
                    status=(
                        MODEL_STATUS_AVAILABLE
                        if (bool(meta.get("evaluation_completed", False)) or (meta_path.parent / "evaluation.json").exists())
                        else MODEL_STATUS_EVAL_REQUIRED
                    ),
                    is_active=True,
                    is_calibrated=bool(meta.get("is_calibrated", False)),
                    supported_labels=list(meta.get("supported_labels", ["Normal", "Abnormal"])),
                    feature_count=len(meta["feature_names"]),
                    sample_rate=int(meta["preprocessing_config"].get("sample_rate", config.sample_rate)),
                    window_duration_sec=float(meta["preprocessing_config"].get("window_duration_sec", config.window_duration_sec)),
                    preprocessing_config=dict(meta["preprocessing_config"]),
                    notes=meta.get("notes"),
                )
                registered.append(entry)
                eval_path = meta_path.parent / "evaluation.json"
                if eval_path.exists():
                    existing_evals = list_model_evaluations(category_slug=cat_slug)
                    if not any(ev["version"] == str(meta["version"]) for ev in existing_evals):
                        try:
                            ev = json.loads(eval_path.read_text(encoding="utf-8"))
                            record_model_evaluation(
                                model_registry_id=entry["id"],
                                category_slug=cat_slug,
                                model_name=str(ev.get("model_name", entry["model_name"])),
                                version=str(ev.get("version", entry["version"])),
                                dataset_source=str(ev.get("dataset_source", meta.get("dataset_source", "Unspecified"))),
                                dataset_info=str(ev.get("dataset_info", "")),
                                split_strategy=str(ev.get("split_strategy", meta.get("split_strategy", "group_split"))),
                                train_samples=int(ev.get("train_samples", 0)),
                                test_samples=int(ev.get("test_samples", 0)),
                                class_distribution=dict(ev.get("class_distribution", {})),
                                accuracy=float(ev["accuracy"]),
                                precision=float(ev["precision"]),
                                recall=float(ev["recall"]),
                                f1_score=float(ev["f1_score"]),
                                roc_auc=float(ev["roc_auc"]) if ev.get("roc_auc") is not None else None,
                                brier_score=float(ev["brier_score"]) if ev.get("brier_score") is not None else None,
                                confusion_matrix=list(ev.get("confusion_matrix", [])),
                                labels=list(ev.get("labels", ["Normal", "Abnormal"])),
                                comparison=list(ev.get("comparison", [])),
                            )
                        except Exception as ev_exc:
                            logger.warning("Could not import evaluation.json for %s/%s: %s", cat_slug, meta["version"], ev_exc)
            except Exception as exc:
                logger.warning("Skipping invalid model metadata %s: %s", meta_path, exc)
    return registered
