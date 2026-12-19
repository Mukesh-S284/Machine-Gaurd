"""Unit tests for WAV validation, preprocessing, resampling, segmentation, and spectrograms."""

from __future__ import annotations

import numpy as np
import pytest

from src.audio_processing import (
    AudioValidationError,
    compute_spectrogram_data,
    compute_waveform_trace,
    preprocess_audio,
    sanitize_filename,
    segment_audio,
    validate_wav_input,
)
from tests.conftest import make_sine_signal, make_wav_bytes


def test_validate_valid_mono_wav() -> None:
    wav = make_wav_bytes(make_sine_signal(220.0, 1.5, 16000), 16000)
    audio, sr, meta = validate_wav_input(wav, filename="fan_test.wav")
    assert sr == 16000
    assert audio.shape[1] == 1
    assert 1.49 <= meta.duration_sec <= 1.51
    assert meta.channels == 1
    assert meta.rms_energy > 0.0


def test_validate_rejects_wrong_extension() -> None:
    wav = make_wav_bytes(make_sine_signal(), 16000)
    with pytest.raises(AudioValidationError, match="Unsupported file format"):
        validate_wav_input(wav, filename="motor.mp3")


def test_validate_rejects_empty_bytes() -> None:
    with pytest.raises(AudioValidationError, match="empty"):
        validate_wav_input(b"", filename="empty.wav")


def test_validate_rejects_corrupt_wav() -> None:
    with pytest.raises(AudioValidationError, match="RIFF/WAVE"):
        validate_wav_input(b"NOT_A_REAL_WAV_FILE_CONTENT", filename="corrupt.wav")


def test_validate_rejects_too_short_wav() -> None:
    tiny = make_wav_bytes(make_sine_signal(duration_sec=0.05), 16000)
    with pytest.raises(AudioValidationError, match="too short"):
        validate_wav_input(tiny, filename="tiny.wav")


def test_validate_rejects_oversized_wav() -> None:
    wav = make_wav_bytes(make_sine_signal(duration_sec=2.0), 48000)
    with pytest.raises(AudioValidationError, match="exceeds maximum"):
        validate_wav_input(wav, filename="big.wav", max_size_mb=0)


def test_mono_conversion_and_resampling() -> None:
    stereo_44k = make_sine_signal(440.0, 1.0, 44100, channels=2)
    processed, out_sr = preprocess_audio(
        stereo_44k,
        44100,
        {"sample_rate": 16000, "mono": True, "normalize_audio": True, "highpass_cutoff_hz": 50.0},
    )
    assert out_sr == 16000
    assert processed.ndim == 1
    assert abs(processed.size - 16000) <= 20
    assert np.isfinite(processed).all()
    assert float(np.max(np.abs(processed))) <= 1.0


def test_silence_not_amplified_by_normalization() -> None:
    silence = np.zeros((16000, 1), dtype=np.float32)
    processed, sr = preprocess_audio(silence, 16000, {"sample_rate": 16000, "mono": True, "normalize_audio": True})
    assert sr == 16000
    assert float(np.max(np.abs(processed))) == 0.0


def test_segmentation_window_and_hop() -> None:
    audio = np.ones(16000 * 5, dtype=np.float32)
    segs = segment_audio(audio, 16000, window_duration_sec=2.0, hop_duration_sec=1.0)
    assert len(segs) == 4
    assert all(s.size == 32000 for s in segs)


def test_waveform_and_spectrogram_shapes() -> None:
    sig = make_sine_signal(300.0, 2.0, 16000)
    t, env = compute_waveform_trace(sig, 16000, max_points=500)
    assert t.size == env.size and t.size > 0
    times, freqs, db = compute_spectrogram_data(sig, 16000)
    assert db.ndim == 2 and db.shape == (freqs.size, times.size)
    assert np.isfinite(db).all()


def test_sanitize_filename_blocks_traversal() -> None:
    cleaned = sanitize_filename("../../evil/secret<>file.wav")
    assert "/" not in cleaned and "\\" not in cleaned and ".." not in cleaned
    assert cleaned.endswith(".wav")
