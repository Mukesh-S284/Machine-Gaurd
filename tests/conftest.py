"""Shared pytest fixtures using an isolated temporary SQLite database and synthetic test signals.

NOTE: Synthetic sine/noise WAV signals are used strictly for automated software verification,
never as evidence of industrial fault-detection accuracy.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pytest
import soundfile as sf
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import config as config_module
from src import database as db_module
from src.feature_extraction import extract_features
from src.model_registry import clear_model_cache


def make_wav_bytes(
    signal_arr: np.ndarray,
    sample_rate: int = 16000,
    subtype: str = "PCM_16",
) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, signal_arr.astype(np.float32), sample_rate, format="WAV", subtype=subtype)
    return buf.getvalue()


def make_sine_signal(
    freq_hz: float = 220.0,
    duration_sec: float = 2.0,
    sample_rate: int = 16000,
    amplitude: float = 0.4,
    noise_std: float = 0.01,
    channels: int = 1,
    seed: int = 0,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(int(round(duration_sec * sample_rate)), dtype=np.float32) / float(sample_rate)
    mono = amplitude * np.sin(2.0 * np.pi * freq_hz * t) + rng.normal(0.0, noise_std, t.size).astype(np.float32)
    if channels == 1:
        return mono
    return np.column_stack([mono for _ in range(channels)])


@pytest.fixture()
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    """Redirect DB, uploads, reports, models, and dataset directories to a clean temp folder."""
    data_dir = tmp_path / "data"
    models_dir = tmp_path / "models"
    uploads_dir = tmp_path / "uploads"
    reports_dir = tmp_path / "reports"
    dataset_dir = tmp_path / "dataset"
    for p in (data_dir, models_dir, uploads_dir, reports_dir, dataset_dir):
        p.mkdir(parents=True, exist_ok=True)
    db_url = f"sqlite:///{(data_dir / 'test_machineguard.db').as_posix()}"

    monkeypatch.setattr(config_module.config, "data_dir", data_dir)
    monkeypatch.setattr(config_module.config, "models_dir", models_dir)
    monkeypatch.setattr(config_module.config, "uploads_dir", uploads_dir)
    monkeypatch.setattr(config_module.config, "reports_dir", reports_dir)
    monkeypatch.setattr(config_module.config, "dataset_dir", dataset_dir)
    monkeypatch.setattr(config_module.config, "database_url", db_url)

    clear_model_cache()
    db_module.init_db(db_url)
    yield {
        "tmp": tmp_path,
        "data": data_dir,
        "models": models_dir,
        "uploads": uploads_dir,
        "reports": reports_dir,
        "dataset": dataset_dir,
    }
    clear_model_cache()


@pytest.fixture()
def trained_test_model(isolated_env: dict[str, Path]) -> dict[str, Any]:
    """Create a tiny valid software-test-only model artifact under isolated temp models/fans_blowers."""
    category_slug = "fans_blowers"
    version = "v_test_001"
    out_dir = isolated_env["models"] / category_slug / version
    out_dir.mkdir(parents=True, exist_ok=True)

    sr = 16000
    prep_cfg = {
        "sample_rate": sr,
        "mono": True,
        "normalize_audio": True,
        "highpass_cutoff_hz": 0.0,
        "window_duration_sec": 2.0,
        "hop_duration_sec": 1.0,
    }
    feat_cfg = {
        "sample_rate": sr,
        "n_mfcc": 13,
        "n_fft": 1024,
        "hop_length": 512,
        "include_chroma": True,
        "stats": ["mean", "std", "min", "max"],
    }

    X_rows = []
    y_rows = []
    feature_names: list[str] = []
    for i in range(6):
        sig_n = make_sine_signal(freq_hz=180.0 + i * 5.0, duration_sec=2.0, sample_rate=sr, noise_std=0.005, seed=i)
        vec_n, names = extract_features(sig_n, sr, feat_cfg)
        X_rows.append(vec_n)
        y_rows.append(0)
        feature_names = names

        sig_a = make_sine_signal(freq_hz=1800.0 + i * 25.0, duration_sec=2.0, sample_rate=sr, noise_std=0.25, seed=100 + i)
        vec_a, _ = extract_features(sig_a, sr, feat_cfg)
        X_rows.append(vec_a)
        y_rows.append(1)

    pipe = Pipeline([("scaler", StandardScaler()), ("clf", RandomForestClassifier(n_estimators=20, random_state=42))])
    pipe.fit(np.vstack(X_rows), np.asarray(y_rows))

    artifact_path = out_dir / "model.joblib"
    metadata_path = out_dir / "metadata.json"
    joblib.dump(pipe, artifact_path)
    meta = {
        "category_slug": category_slug,
        "version": version,
        "model_name": "Test RandomForest",
        "algorithm": "RandomForestClassifier",
        "model_type": "classifier",
        "artifact_filename": "model.joblib",
        "supported_labels": ["Normal", "Abnormal"],
        "label_mapping": {"0": "Normal", "1": "Abnormal"},
        "feature_names": feature_names,
        "preprocessing_config": prep_cfg,
        "feature_config": feat_cfg,
        "is_calibrated": False,
        "calibration_method": None,
        "decision_threshold": 0.5,
        "evaluation_completed": True,
        "notes": "Synthetic test-only fixture model.",
    }
    metadata_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    reg = db_module.register_model_entry(
        category_slug=category_slug,
        model_name="Test RandomForest",
        algorithm="RandomForestClassifier",
        version=version,
        artifact_path=str(artifact_path.resolve()),
        metadata_path=str(metadata_path.resolve()),
        is_active=True,
        is_calibrated=False,
        supported_labels=["Normal", "Abnormal"],
        feature_count=len(feature_names),
        sample_rate=sr,
        window_duration_sec=2.0,
        preprocessing_config=prep_cfg,
    )
    return {"category_slug": category_slug, "version": version, "registry": reg, "artifact": artifact_path}
