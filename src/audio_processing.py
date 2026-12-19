"""Reusable audio validation, loading, preprocessing, segmentation, and visualization utilities."""

from __future__ import annotations

import io
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy import signal

from src.config import ALLOWED_AUDIO_EXTENSIONS, config

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


class AudioValidationError(ValueError):
    """Raised when an uploaded or supplied audio recording fails validation."""


@dataclass
class AudioMetadata:
    """Validated metadata extracted directly from the decoded audio."""

    filename: str
    file_size_bytes: int
    original_sample_rate: int
    channels: int
    frames: int
    duration_sec: float
    subtype: str
    format_name: str
    target_sample_rate: int
    rms_energy: float
    peak_amplitude: float


def sanitize_filename(filename: str) -> str:
    """Produce a safe basename without path separators or unsafe characters."""
    base = Path(filename or "recording.wav").name
    cleaned = _SAFE_NAME_RE.sub("_", base).strip("._")
    if not cleaned:
        cleaned = "recording.wav"
    if not cleaned.lower().endswith(".wav"):
        cleaned = f"{Path(cleaned).stem}.wav"
    return cleaned[:120]


def validate_wav_input(
    source: bytes | Path | str,
    *,
    filename: str | None = None,
    max_size_mb: int | None = None,
    min_duration_sec: float | None = None,
    max_duration_sec: float | None = None,
) -> tuple[np.ndarray, int, AudioMetadata]:
    """Validate and decode a WAV file from bytes or filesystem path.

    Rejects wrong extensions, empty files, oversized files, corrupt headers,
    zero-frame files, NaN/Inf waveforms, and out-of-range durations.
    """
    max_mb = max_size_mb if max_size_mb is not None else config.max_upload_size_mb
    min_dur = min_duration_sec if min_duration_sec is not None else config.min_audio_duration_sec
    max_dur = max_duration_sec if max_duration_sec is not None else config.max_audio_duration_sec

    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists() or not path.is_file():
            raise AudioValidationError(f"Audio file not found: {path.name}")
        display_name = filename or path.name
        ext = Path(display_name).suffix.lower()
        if ext not in ALLOWED_AUDIO_EXTENSIONS:
            raise AudioValidationError(
                f"Unsupported file format '{ext or 'unknown'}'. Only WAV (.wav) recordings are supported."
            )
        file_size = path.stat().st_size
        if file_size <= 0:
            raise AudioValidationError("Audio file is empty (0 bytes).")
        if file_size > max_mb * 1024 * 1024:
            raise AudioValidationError(
                f"Audio file ({file_size / (1024 * 1024):.1f} MB) exceeds maximum allowed size of {max_mb} MB."
            )
        raw_bytes = path.read_bytes()
    else:
        raw_bytes = bytes(source)
        display_name = filename or "uploaded.wav"
        ext = Path(display_name).suffix.lower()
        if ext not in ALLOWED_AUDIO_EXTENSIONS:
            raise AudioValidationError(
                f"Unsupported file format '{ext or 'unknown'}'. Only WAV (.wav) recordings are supported."
            )
        file_size = len(raw_bytes)
        if file_size <= 0:
            raise AudioValidationError("Uploaded audio file is empty (0 bytes).")
        if file_size > max_mb * 1024 * 1024:
            raise AudioValidationError(
                f"Uploaded audio ({file_size / (1024 * 1024):.1f} MB) exceeds maximum allowed size of {max_mb} MB."
            )

    if len(raw_bytes) < 12 or raw_bytes[:4] not in {b"RIFF", b"RF64"} or raw_bytes[8:12] != b"WAVE":
        raise AudioValidationError("Invalid or corrupted WAV file: missing RIFF/WAVE header.")

    try:
        info = sf.info(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise AudioValidationError(f"Unable to decode WAV metadata: {exc}") from exc

    if info.format.upper() != "WAV":
        raise AudioValidationError(f"Decoded container format '{info.format}' is not WAV.")
    if info.samplerate <= 0:
        raise AudioValidationError("Audio file reports an invalid sample rate.")
    if info.channels <= 0:
        raise AudioValidationError("Audio file reports zero audio channels.")
    if info.frames <= 0:
        raise AudioValidationError("Audio file contains zero audio samples.")

    try:
        audio, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=True)
    except Exception as exc:
        raise AudioValidationError(f"Failed to decode WAV audio samples: {exc}") from exc

    if audio.size == 0:
        raise AudioValidationError("Decoded audio buffer is empty.")
    if not np.isfinite(audio).all():
        raise AudioValidationError("Audio file contains invalid NaN or Inf sample values.")

    duration = float(audio.shape[0] / sr)
    if duration < min_dur:
        raise AudioValidationError(
            f"Recording is too short ({duration:.2f}s). Minimum required duration is {min_dur:.2f}s."
        )
    if duration > max_dur:
        raise AudioValidationError(
            f"Recording is too long ({duration:.1f}s). Maximum allowed duration is {max_dur:.0f}s."
        )

    mono_preview = np.mean(audio, axis=1)
    rms = float(np.sqrt(np.mean(np.square(mono_preview))))
    peak = float(np.max(np.abs(mono_preview)))

    metadata = AudioMetadata(
        filename=sanitize_filename(display_name),
        file_size_bytes=file_size,
        original_sample_rate=int(sr),
        channels=int(audio.shape[1]),
        frames=int(audio.shape[0]),
        duration_sec=duration,
        subtype=str(info.subtype),
        format_name=str(info.format),
        target_sample_rate=config.sample_rate,
        rms_energy=rms,
        peak_amplitude=peak,
    )
    return audio, int(sr), metadata


def to_mono(audio: np.ndarray) -> np.ndarray:
    """Convert (N,) or (N, C) float32 array to contiguous 1-D mono float32."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        return arr
    if arr.ndim == 2:
        # Handle both (samples, channels) from soundfile and (channels, samples) if small dim 0
        if arr.shape[1] <= 16:
            return np.mean(arr, axis=1, dtype=np.float32)
        return np.mean(arr, axis=0, dtype=np.float32)
    return arr.reshape(-1).astype(np.float32)


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample 1-D mono audio accurately using polyphase filtering."""
    if orig_sr == target_sr or audio.size == 0:
        return audio.astype(np.float32, copy=False)
    if orig_sr <= 0 or target_sr <= 0:
        raise ValueError("Sample rates must be positive integers.")
    gcd = int(np.gcd(orig_sr, target_sr))
    up = target_sr // gcd
    down = orig_sr // gcd
    resampled = signal.resample_poly(audio.astype(np.float32), up, down)
    return resampled.astype(np.float32)


def apply_highpass_filter(audio: np.ndarray, sample_rate: int, cutoff_hz: float) -> np.ndarray:
    """Apply optional zero-phase Butterworth high-pass filter when cutoff_hz > 0."""
    if cutoff_hz <= 0 or audio.size < 32:
        return audio
    nyquist = sample_rate / 2.0
    if cutoff_hz >= nyquist:
        return audio
    sos = signal.butter(4, cutoff_hz / nyquist, btype="highpass", output="sos")
    return signal.sosfiltfilt(sos, audio).astype(np.float32)


def normalize_amplitude(audio: np.ndarray, target_peak: float = 0.95) -> np.ndarray:
    """Peak-normalize audio while leaving silence unamplified."""
    if audio.size == 0:
        return audio
    peak = float(np.max(np.abs(audio)))
    if peak < 1e-6:
        return audio.astype(np.float32, copy=False)
    return (audio * (target_peak / peak)).astype(np.float32)


def preprocess_audio(
    audio: np.ndarray,
    orig_sr: int,
    preprocessing_config: dict[str, Any] | None = None,
) -> tuple[np.ndarray, int]:
    """Run unified preprocessing used identically for training, upload, and real-time inference."""
    cfg = preprocessing_config or config.default_preprocessing_config()
    target_sr = int(cfg.get("sample_rate", config.sample_rate))
    do_mono = bool(cfg.get("mono", True))
    do_norm = bool(cfg.get("normalize_audio", config.normalize_audio))
    hp_cutoff = float(cfg.get("highpass_cutoff_hz", 0.0))

    processed = to_mono(audio) if do_mono else np.asarray(audio, dtype=np.float32).reshape(-1)
    if processed.size == 0:
        raise AudioValidationError("Audio array is empty after mono conversion.")

    # Remove DC offset gently without suppressing fault harmonics
    processed = processed - float(np.mean(processed))

    processed = resample_audio(processed, int(orig_sr), target_sr)

    if hp_cutoff > 0.0:
        processed = apply_highpass_filter(processed, target_sr, hp_cutoff)

    if do_norm:
        processed = normalize_amplitude(processed)

    processed = np.nan_to_num(processed, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return processed, target_sr


def segment_audio(
    audio: np.ndarray,
    sample_rate: int,
    window_duration_sec: float | None = None,
    hop_duration_sec: float | None = None,
    pad_short: bool = False,
) -> list[np.ndarray]:
    """Split a mono waveform into fixed-duration overlapping windows."""
    win_sec = window_duration_sec if window_duration_sec is not None else config.window_duration_sec
    hop_sec = hop_duration_sec if hop_duration_sec is not None else config.hop_duration_sec
    win_len = max(1, int(round(win_sec * sample_rate)))
    hop_len = max(1, int(round(hop_sec * sample_rate)))

    if audio.size == 0:
        return []
    if audio.size < win_len:
        if pad_short:
            padded = np.zeros(win_len, dtype=np.float32)
            padded[: audio.size] = audio
            return [padded]
        return [audio.astype(np.float32)]

    segments: list[np.ndarray] = []
    start = 0
    while start + win_len <= audio.size:
        segments.append(audio[start : start + win_len].astype(np.float32))
        start += hop_len
    return segments


def save_uploaded_audio(raw_bytes: bytes, original_filename: str, uploads_dir: Path | None = None) -> str:
    """Safely persist validated uploaded audio and return a relative file reference."""
    target_dir = uploads_dir or config.uploads_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    safe_name = sanitize_filename(original_filename)
    unique_name = f"{uuid.uuid4().hex[:12]}_{safe_name}"
    dest = (target_dir / unique_name).resolve()
    if target_dir.resolve() not in dest.parents:
        raise AudioValidationError("Invalid upload destination path.")
    dest.write_bytes(raw_bytes)
    return unique_name


def compute_waveform_trace(audio: np.ndarray, sample_rate: int, max_points: int = 2000) -> tuple[np.ndarray, np.ndarray]:
    """Return time (s) and amplitude arrays downsampled cleanly for UI plotting."""
    if audio.size == 0 or sample_rate <= 0:
        return np.array([], dtype=np.float32), np.array([], dtype=np.float32)
    mono = to_mono(audio)
    if mono.size <= max_points:
        times = np.arange(mono.size, dtype=np.float32) / float(sample_rate)
        return times, mono
    stride = int(np.ceil(mono.size / max_points))
    trimmed_len = (mono.size // stride) * stride
    reshaped = mono[:trimmed_len].reshape(-1, stride)
    # Use min/max envelope preservation so transient fault spikes remain visible
    mins = reshaped.min(axis=1)
    maxs = reshaped.max(axis=1)
    envelope = np.empty(mins.size * 2, dtype=np.float32)
    envelope[0::2] = mins
    envelope[1::2] = maxs
    times = np.linspace(0.0, mono.size / float(sample_rate), envelope.size, dtype=np.float32)
    return times, envelope


def compute_spectrogram_data(
    audio: np.ndarray,
    sample_rate: int,
    n_fft: int = 1024,
    hop_length: int = 512,
    max_time_frames: int = 240,
    max_freq_bins: int = 128,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute magnitude STFT spectrogram in dB suitable for interactive Plotly heatmaps."""
    mono = to_mono(audio)
    if mono.size < 16 or sample_rate <= 0:
        return np.array([]), np.array([]), np.empty((0, 0))
    eff_nfft = min(n_fft, max(16, 1 << (mono.size - 1).bit_length()))
    eff_nfft = min(eff_nfft, mono.size)
    noverlap = max(0, min(eff_nfft - 1, eff_nfft - hop_length))
    freqs, times, zxx = signal.stft(
        mono,
        fs=sample_rate,
        nperseg=eff_nfft,
        noverlap=noverlap,
        window="hann",
    )
    mag = np.abs(zxx)
    ref = max(float(np.max(mag)), 1e-8)
    db = 20.0 * np.log10(np.maximum(mag / ref, 1e-5))

    if db.shape[0] > max_freq_bins:
        f_step = int(np.ceil(db.shape[0] / max_freq_bins))
        db = db[::f_step, :]
        freqs = freqs[::f_step]
    if db.shape[1] > max_time_frames:
        t_step = int(np.ceil(db.shape[1] / max_time_frames))
        db = db[:, ::t_step]
        times = times[::t_step]
    return times.astype(np.float32), freqs.astype(np.float32), db.astype(np.float32)
