"""Tests for AudioFrameBuffer and RealtimeDetectionEngine using synthetic frames."""

from __future__ import annotations

import numpy as np

from src.audio_capture import AudioFrameBuffer
from src.database import create_machine
from src.realtime_engine import RealtimeDetectionEngine
from tests.conftest import make_sine_signal


def test_audio_frame_buffer_resamples_and_handles_overflow() -> None:
    buf = AudioFrameBuffer(target_sample_rate=16000, max_buffer_seconds=1.0)
    chunk_48k = make_sine_signal(440.0, 0.5, 48000, channels=2).T  # (2, 24000) PyAV planar layout
    assert buf.push(chunk_48k, 48000) is True
    assert abs(buf.stats()["buffered_samples"] - 8000) <= 50

    # Push another 1.0s to trigger overflow drop cleanly
    chunk_48k_long = make_sine_signal(440.0, 1.0, 48000)
    assert buf.push(chunk_48k_long, 48000) is True
    assert buf.stats()["overflow_dropped_samples"] > 0
    assert buf.stats()["buffered_samples"] <= 16000

    # Invalid NaN frame safely rejected
    assert buf.push(np.array([np.nan, 0.1], dtype=np.float32), 16000) is False
    assert buf.stats()["invalid_frames_dropped"] == 1


def test_realtime_engine_smoothing_and_silence(isolated_env, trained_test_model) -> None:
    m = create_machine(machine_code="FAN-RT1", name="Live Test Fan", category_slug="fans_blowers")
    engine = RealtimeDetectionEngine(
        machine_id=m["id"],
        machine_code=m["machine_code"],
        category_slug="fans_blowers",
        sample_rate=16000,
        window_duration_sec=2.0,
        hop_duration_sec=1.0,
        smoothing_window=2,
        silence_rms_threshold=0.005,
        alert_cooldown_sec=60,
        persist_to_db=True,
    )
    engine.start()
    try:
        # Silence ignored
        silent_event = engine.process_single_window(np.zeros(32000, dtype=np.float32))
        assert silent_event is None
        assert engine.snapshot().is_silent is True

        # Process abnormal windows -> smoothed abnormal event persisted once with cooldown
        abn = make_sine_signal(1850.0, 2.0, 16000, noise_std=0.25, seed=12)
        ev1 = engine.process_single_window(abn)
        ev2 = engine.process_single_window(abn)
        assert ev1 is not None and ev2 is not None
        assert ev2.smoothed_prediction == "Abnormal"
        snap = engine.snapshot()
        assert snap.abnormal_events >= 1
        assert snap.state == "Abnormality detected"
        assert snap.last_detection_time is not None
    finally:
        engine.stop()
    assert engine.snapshot().state == "Monitoring stopped"
