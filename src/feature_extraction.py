"""Consistent acoustic feature extraction shared by training, upload, and real-time pipelines."""

from __future__ import annotations

from typing import Any

import librosa
import numpy as np

from src.config import config

STATS = ("mean", "std", "min", "max")


def build_feature_names(feature_config: dict[str, Any] | None = None) -> list[str]:
    """Return the exact ordered feature schema for a given feature configuration."""
    cfg = feature_config or config.default_feature_config()
    n_mfcc = int(cfg.get("n_mfcc", config.n_mfcc))
    include_chroma = bool(cfg.get("include_chroma", config.include_chroma))
    include_deltas = bool(cfg.get("include_deltas", False))
    n_mel_bands = int(cfg.get("n_mel_bands", 0))
    stats = tuple(cfg.get("stats", STATS))

    base_names: list[str] = [f"mfcc_{i + 1}" for i in range(n_mfcc)]
    if include_deltas:
        base_names.extend([f"mfcc_delta_{i + 1}" for i in range(n_mfcc)])
    base_names.extend(
        [
            "rms_energy",
            "spectral_centroid",
            "spectral_bandwidth",
            "zero_crossing_rate",
            "spectral_rolloff",
        ]
    )
    if include_chroma:
        base_names.extend([f"chroma_{i + 1}" for i in range(12)])
    if n_mel_bands > 0:
        base_names.extend([f"log_mel_band_{i + 1}" for i in range(n_mel_bands)])

    ordered: list[str] = []
    for base in base_names:
        for stat in stats:
            ordered.append(f"{base}_{stat}")
    return ordered


def _summarize_rows(matrix: np.ndarray, stats: tuple[str, ...]) -> list[float]:
    values: list[float] = []
    for row in matrix:
        clean = np.nan_to_num(row, nan=0.0, posinf=0.0, neginf=0.0)
        if clean.size == 0:
            clean = np.zeros(1, dtype=np.float32)
        for stat in stats:
            if stat == "mean":
                values.append(float(np.mean(clean)))
            elif stat == "std":
                values.append(float(np.std(clean)))
            elif stat == "min":
                values.append(float(np.min(clean)))
            elif stat == "max":
                values.append(float(np.max(clean)))
            else:
                raise ValueError(f"Unsupported summary statistic: {stat}")
    return values


def extract_features(
    audio: np.ndarray,
    sample_rate: int | None = None,
    feature_config: dict[str, Any] | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Extract deterministic acoustic feature vector and matching ordered feature names.

    Features extracted:
    - MFCC (1..n_mfcc)
    - RMS energy
    - Spectral centroid
    - Spectral bandwidth
    - Zero-crossing rate
    - Spectral rolloff
    - Chroma STFT (optional, 12 pitch classes)

    Summary statistics: mean, std, min, max.
    """
    cfg = feature_config or config.default_feature_config()
    sr = int(sample_rate or cfg.get("sample_rate", config.sample_rate))
    n_mfcc = int(cfg.get("n_mfcc", config.n_mfcc))
    n_fft = int(cfg.get("n_fft", config.n_fft))
    hop_length = int(cfg.get("hop_length", config.hop_length))
    include_chroma = bool(cfg.get("include_chroma", config.include_chroma))
    include_deltas = bool(cfg.get("include_deltas", False))
    n_mel_bands = int(cfg.get("n_mel_bands", 0))
    stats = tuple(cfg.get("stats", STATS))

    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        arr = np.mean(arr, axis=1, dtype=np.float32) if arr.shape[1] <= 16 else arr.reshape(-1)
    if arr.size == 0:
        raise ValueError("Cannot extract features from empty audio.")
    if sr <= 0:
        raise ValueError("Sample rate must be positive.")

    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    # Pad very short audio safely so STFT/MFCC windows remain numerically valid
    eff_nfft = min(n_fft, max(64, int(arr.size)))
    if arr.size < n_fft:
        padded = np.zeros(n_fft, dtype=np.float32)
        padded[: arr.size] = arr
        arr = padded
        eff_nfft = n_fft
    eff_hop = max(1, min(hop_length, eff_nfft // 2))

    stft_mag = np.abs(librosa.stft(y=arr, n_fft=eff_nfft, hop_length=eff_hop))
    mel_spec = librosa.feature.melspectrogram(S=stft_mag**2, sr=sr, n_fft=eff_nfft, hop_length=eff_hop)
    log_mel = librosa.power_to_db(mel_spec + 1e-10)
    mfcc = librosa.feature.mfcc(S=log_mel, sr=sr, n_mfcc=n_mfcc)

    rms = librosa.feature.rms(S=stft_mag, frame_length=eff_nfft, hop_length=eff_hop)
    centroid = librosa.feature.spectral_centroid(S=stft_mag, sr=sr, n_fft=eff_nfft, hop_length=eff_hop)
    bandwidth = librosa.feature.spectral_bandwidth(S=stft_mag, sr=sr, n_fft=eff_nfft, hop_length=eff_hop)
    zcr = librosa.feature.zero_crossing_rate(y=arr, frame_length=eff_nfft, hop_length=eff_hop)
    rolloff = librosa.feature.spectral_rolloff(S=stft_mag, sr=sr, n_fft=eff_nfft, hop_length=eff_hop)

    blocks = [mfcc]
    if include_deltas:
        width = max(3, min(9, mfcc.shape[1] if mfcc.shape[1] % 2 == 1 else mfcc.shape[1] - 1))
        if mfcc.shape[1] >= 3:
            mfcc_delta = librosa.feature.delta(mfcc, width=width)
        else:
            mfcc_delta = np.zeros_like(mfcc)
        blocks.append(mfcc_delta)
    blocks.extend([rms, centroid, bandwidth, zcr, rolloff])
    if include_chroma:
        chroma = librosa.feature.chroma_stft(S=stft_mag**2, sr=sr, n_fft=eff_nfft, hop_length=eff_hop)
        blocks.append(chroma)
    if n_mel_bands > 0:
        pooled_mel = librosa.feature.melspectrogram(S=stft_mag**2, sr=sr, n_fft=eff_nfft, hop_length=eff_hop, n_mels=n_mel_bands)
        pooled_log_mel = librosa.power_to_db(pooled_mel + 1e-10)
        blocks.append(pooled_log_mel)

    vector_list: list[float] = []
    for block in blocks:
        vector_list.extend(_summarize_rows(block, stats))

    vector = np.asarray(vector_list, dtype=np.float32)
    vector = np.nan_to_num(vector, nan=0.0, posinf=0.0, neginf=0.0)
    names = build_feature_names(cfg)
    if vector.shape[0] != len(names):
        raise RuntimeError(f"Feature vector length mismatch: got {vector.shape[0]}, expected {len(names)}.")
    return vector, names


def summarize_features(vector: np.ndarray, feature_names: list[str]) -> dict[str, float]:
    """Return a concise human-readable dictionary of key acoustic descriptors."""
    mapping = {name: float(val) for name, val in zip(feature_names, vector)}
    preferred = [
        "rms_energy_mean",
        "rms_energy_std",
        "rms_energy_max",
        "spectral_centroid_mean",
        "spectral_centroid_std",
        "spectral_bandwidth_mean",
        "zero_crossing_rate_mean",
        "spectral_rolloff_mean",
        "mfcc_1_mean",
        "mfcc_1_std",
        "mfcc_2_mean",
        "mfcc_3_mean",
        "mfcc_4_mean",
    ]
    summary = {k: round(mapping[k], 6) for k in preferred if k in mapping}
    summary["_total_features"] = float(len(feature_names))
    return summary
