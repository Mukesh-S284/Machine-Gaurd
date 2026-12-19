"""Unit tests for deterministic acoustic feature extraction."""

from __future__ import annotations

import numpy as np
import pytest

from src.feature_extraction import build_feature_names, extract_features, summarize_features
from tests.conftest import make_sine_signal


def test_feature_vector_consistency_and_schema() -> None:
    cfg = {"sample_rate": 16000, "n_mfcc": 13, "n_fft": 1024, "hop_length": 512, "include_chroma": True, "stats": ["mean", "std", "min", "max"]}
    sig = make_sine_signal(250.0, 2.0, 16000, seed=7)
    vec1, names1 = extract_features(sig, 16000, cfg)
    vec2, names2 = extract_features(sig, 16000, cfg)
    assert names1 == build_feature_names(cfg) == names2
    # (13 MFCC + 5 spectral/time + 12 chroma) * 4 stats = 120
    assert len(names1) == 120
    assert vec1.shape == (120,)
    assert np.allclose(vec1, vec2)
    assert np.isfinite(vec1).all()


def test_extract_features_without_chroma() -> None:
    cfg = {"sample_rate": 16000, "n_mfcc": 10, "n_fft": 1024, "hop_length": 512, "include_chroma": False, "stats": ["mean", "std", "min", "max"]}
    vec, names = extract_features(make_sine_signal(400.0, 1.0, 16000), 16000, cfg)
    assert len(names) == (10 + 5) * 4
    assert vec.shape[0] == len(names)


def test_extract_features_handles_empty_audio() -> None:
    with pytest.raises(ValueError, match="empty"):
        extract_features(np.zeros(0, dtype=np.float32), 16000)


def test_extract_features_handles_short_and_nan_audio() -> None:
    short = np.array([0.0, np.nan, 0.2, -0.2, np.inf, 0.1] * 10, dtype=np.float32)
    vec, names = extract_features(short, 16000)
    assert vec.shape[0] == len(names)
    assert np.isfinite(vec).all()
    summary = summarize_features(vec, names)
    assert "rms_energy_mean" in summary
    assert summary["_total_features"] == float(len(names))


def test_extract_rich_features_with_deltas_and_mel_bands() -> None:
    cfg = {
        "sample_rate": 16000,
        "n_mfcc": 13,
        "n_fft": 1024,
        "hop_length": 512,
        "include_chroma": True,
        "include_deltas": True,
        "n_mel_bands": 16,
        "stats": ["mean", "std", "min", "max"],
    }
    vec, names = extract_features(make_sine_signal(320.0, 2.0, 16000, seed=3), 16000, cfg)
    # (13 MFCC + 13 delta + 5 spectral/time + 12 chroma + 16 mel bands) * 4 = 236
    assert len(names) == 236
    assert vec.shape == (236,)
    assert np.isfinite(vec).all()
