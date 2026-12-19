"""Unified audio preprocessing, feature extraction, and ML inference pipeline."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.alerts import get_inspection_action, maybe_create_alert
from src.audio_processing import (
    AudioMetadata,
    preprocess_audio,
    save_uploaded_audio,
    validate_wav_input,
)
from src.config import config
from src.database import create_detection, get_all_settings
from src.feature_extraction import build_feature_names, extract_features, summarize_features
from src.model_registry import LoadedModelBundle, load_model_for_category

logger = logging.getLogger("machineguard.prediction")


@dataclass
class PredictionResult:
    """Structured result returned by the shared inference pipeline."""

    category_slug: str
    prediction: str  # "Normal" | "Abnormal" | "Model Unavailable" | "Inconclusive"
    model_available: bool
    specific_fault_label: str | None = None
    confidence: float | None = None
    confidence_is_calibrated: bool = False
    abnormal_probability: float | None = None
    anomaly_score: float | None = None
    model_name: str = "Unavailable"
    model_version: str = "N/A"
    algorithm: str = "N/A"
    supports_specific_faults: bool = False
    analysis_latency_ms: float = 0.0
    sample_rate: int = 16000
    audio_duration_sec: float = 0.0
    feature_vector: np.ndarray | None = None
    feature_names: list[str] = field(default_factory=list)
    feature_summary: dict[str, float] = field(default_factory=dict)
    suggested_action: str = ""
    message: str = ""
    saved_detection: dict[str, Any] | None = None
    created_alert: dict[str, Any] | None = None


def _run_model_inference(
    bundle: LoadedModelBundle,
    vector: np.ndarray,
    threshold: float,
) -> tuple[str, str | None, float | None, float | None, float | None]:
    """Execute model prediction safely and distinguish calibrated vs uncalibrated outputs."""
    x = vector.reshape(1, -1)
    model = bundle.model
    specific_fault: str | None = None
    confidence: float | None = None
    abnormal_prob: float | None = None
    anomaly_score: float | None = None

    if bundle.model_type == "anomaly_detector":
        # IsolationForest convention: predict() -> 1 normal, -1 anomaly; score_samples() lower = more anomalous
        raw_pred = int(model.predict(x)[0])
        if hasattr(model, "decision_function"):
            decision = float(model.decision_function(x)[0])
            # Map raw margin monotonically to a normalized anomaly score (NOT a calibrated probability)
            anomaly_score = float(1.0 / (1.0 + np.exp(4.0 * decision)))
        prediction = "Abnormal" if raw_pred == -1 else "Normal"
        return prediction, None, None, None, anomaly_score

    # Supervised classifier
    if hasattr(model, "predict_proba"):
        probs = np.asarray(model.predict_proba(x)[0], dtype=np.float64)
        classes = list(getattr(model, "classes_", sorted(bundle.label_mapping.keys())))
        class_labels = [bundle.label_mapping.get(int(c), str(c)) for c in classes]

        if set(class_labels) == {"Normal", "Abnormal"} and "Abnormal" in class_labels:
            abn_idx = class_labels.index("Abnormal")
            abnormal_prob = float(probs[abn_idx])
            prediction = "Abnormal" if abnormal_prob >= threshold else "Normal"
            confidence = abnormal_prob if prediction == "Abnormal" else float(1.0 - abnormal_prob)
            anomaly_score = abnormal_prob
        else:
            best_idx = int(np.argmax(probs))
            best_label = class_labels[best_idx]
            confidence = float(probs[best_idx])
            if best_label.lower() == "normal":
                prediction = "Normal"
                abnormal_prob = float(1.0 - confidence)
            else:
                prediction = "Abnormal"
                specific_fault = best_label
                abnormal_prob = confidence
            anomaly_score = abnormal_prob
    else:
        raw_pred = int(model.predict(x)[0])
        mapped = bundle.label_mapping.get(raw_pred, str(raw_pred))
        if mapped.lower() == "normal":
            prediction = "Normal"
        elif mapped.lower() == "abnormal":
            prediction = "Abnormal"
        else:
            prediction = "Abnormal"
            specific_fault = mapped

    return prediction, specific_fault, confidence, abnormal_prob, anomaly_score


def predict_audio_array(
    audio: np.ndarray,
    orig_sr: int,
    category_slug: str,
    *,
    threshold_override: float | None = None,
    bundle_override: LoadedModelBundle | None = None,
) -> PredictionResult:
    """Run unified preprocessing -> feature extraction -> compatible model inference."""
    t0 = time.perf_counter()

    if bundle_override is not None:
        if bundle_override.category_slug != category_slug:
            return PredictionResult(
                category_slug=category_slug,
                prediction="Model Unavailable",
                model_available=False,
                message="Provided model bundle does not match the selected machine category.",
                suggested_action=get_inspection_action(category_slug, "Model Unavailable"),
            )
        bundle, load_msg = bundle_override, "OK"
    else:
        bundle, load_msg = load_model_for_category(category_slug)

    if bundle is None:
        # Still extract real acoustic summary so UI can show genuine signal statistics
        settings = get_all_settings()
        prep_cfg = {
            "sample_rate": int(settings.get("sample_rate", config.sample_rate)),
            "mono": True,
            "normalize_audio": bool(settings.get("normalize_audio", True)),
            "highpass_cutoff_hz": float(settings.get("highpass_cutoff_hz", 0.0)),
        }
        feat_cfg = {
            "sample_rate": prep_cfg["sample_rate"],
            "n_mfcc": int(settings.get("n_mfcc", config.n_mfcc)),
            "n_fft": int(settings.get("n_fft", config.n_fft)),
            "hop_length": int(settings.get("hop_length", config.hop_length)),
            "include_chroma": bool(settings.get("include_chroma", config.include_chroma)),
            "stats": ["mean", "std", "min", "max"],
        }
        processed, sr = preprocess_audio(audio, orig_sr, prep_cfg)
        vec, names = extract_features(processed, sr, feat_cfg)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return PredictionResult(
            category_slug=category_slug,
            prediction="Model Unavailable",
            model_available=False,
            analysis_latency_ms=round(elapsed_ms, 2),
            sample_rate=sr,
            audio_duration_sec=float(processed.size / sr),
            feature_vector=vec,
            feature_names=names,
            feature_summary=summarize_features(vec, names),
            suggested_action=get_inspection_action(category_slug, "Model Unavailable"),
            message=load_msg,
        )

    # Enforce model's exact saved preprocessing & feature configuration
    processed, sr = preprocess_audio(audio, orig_sr, bundle.preprocessing_config)
    expected_names = build_feature_names(bundle.feature_config)
    if expected_names != bundle.feature_names:
        return PredictionResult(
            category_slug=category_slug,
            prediction="Model Unavailable",
            model_available=False,
            model_name=bundle.model_name,
            model_version=bundle.version,
            algorithm=bundle.algorithm,
            message=(
                "Model feature schema incompatibility detected: saved feature_names do not match "
                "saved feature_config. Retrain or re-register this model."
            ),
            suggested_action=get_inspection_action(category_slug, "Model Unavailable"),
        )

    vec, names = extract_features(processed, sr, bundle.feature_config)
    if len(names) != len(bundle.feature_names) or names != bundle.feature_names:
        return PredictionResult(
            category_slug=category_slug,
            prediction="Model Unavailable",
            model_available=False,
            model_name=bundle.model_name,
            model_version=bundle.version,
            message="Extracted feature vector schema mismatch against trained model.",
            suggested_action=get_inspection_action(category_slug, "Model Unavailable"),
        )

    settings = get_all_settings()
    threshold = (
        float(threshold_override)
        if threshold_override is not None
        else float(settings.get("abnormal_threshold", bundle.decision_threshold))
    )

    prediction, specific_fault, confidence, abn_prob, anomaly_score = _run_model_inference(
        bundle, vec, threshold
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    action = get_inspection_action(category_slug, prediction, specific_fault)
    summary = summarize_features(vec, names)

    return PredictionResult(
        category_slug=category_slug,
        prediction=prediction,
        model_available=True,
        specific_fault_label=specific_fault,
        confidence=confidence,
        confidence_is_calibrated=bundle.is_calibrated,
        abnormal_probability=abn_prob,
        anomaly_score=anomaly_score,
        model_name=bundle.model_name,
        model_version=bundle.version,
        algorithm=bundle.algorithm,
        supports_specific_faults=bundle.supports_specific_faults,
        analysis_latency_ms=round(elapsed_ms, 2),
        sample_rate=sr,
        audio_duration_sec=float(processed.size / sr),
        feature_vector=vec,
        feature_names=names,
        feature_summary=summary,
        suggested_action=action,
        message=(
            "Prediction generated using verified category model."
            if bundle.is_calibrated
            else "Prediction generated. Model score is uncalibrated (probability calibration not yet evaluated)."
        ),
    )


def analyze_uploaded_wav(
    raw_bytes: bytes,
    filename: str,
    *,
    category_slug: str,
    machine_id: int | None = None,
    machine_code: str | None = None,
    detection_mode: str = "upload",
    persist: bool = True,
    retain_audio: bool | None = None,
    owner_user_id: int | None = None,
) -> tuple[PredictionResult, AudioMetadata, np.ndarray]:
    """Validate, preprocess, analyze, and optionally persist an uploaded WAV recording."""
    settings = get_all_settings()
    max_mb = int(settings.get("max_upload_size_mb", config.max_upload_size_mb))
    audio, orig_sr, metadata = validate_wav_input(raw_bytes, filename=filename, max_size_mb=max_mb)
    result = predict_audio_array(audio, orig_sr, category_slug)
    metadata.target_sample_rate = result.sample_rate

    if persist and machine_id is not None:
        audio_ref: str | None = None
        should_retain = bool(settings.get("retain_uploaded_audio", config.retain_uploaded_audio)) if retain_audio is None else retain_audio
        if should_retain:
            audio_ref = save_uploaded_audio(raw_bytes, metadata.filename)

        saved = create_detection(
            machine_id=machine_id,
            category_slug=category_slug,
            detection_mode=detection_mode,
            prediction=result.prediction,
            specific_fault_label=result.specific_fault_label,
            confidence=result.confidence,
            confidence_is_calibrated=result.confidence_is_calibrated,
            anomaly_score=result.anomaly_score,
            model_name=result.model_name,
            model_version=result.model_version,
            audio_duration_sec=metadata.duration_sec,
            sample_rate=result.sample_rate,
            channels=metadata.channels,
            file_size_bytes=metadata.file_size_bytes,
            audio_ref=audio_ref,
            analysis_latency_ms=result.analysis_latency_ms,
            feature_summary=result.feature_summary,
            suggested_action=result.suggested_action,
            update_machine_health=(result.prediction in {"Normal", "Abnormal"}),
            owner_user_id=owner_user_id,
        )
        result.saved_detection = saved

        if result.prediction == "Abnormal" and machine_code:
            alert = maybe_create_alert(
                machine_id=machine_id,
                machine_code=machine_code,
                category_slug=category_slug,
                detection_id=saved["id"],
                prediction=result.prediction,
                confidence=result.confidence,
                anomaly_score=result.anomaly_score,
                specific_fault_label=result.specific_fault_label,
                detection_mode=detection_mode,
            )
            result.created_alert = alert

    return result, metadata, audio
