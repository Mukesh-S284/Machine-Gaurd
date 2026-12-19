"""Background real-time acoustic detection engine decoupled from WebRTC callbacks."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np

from src.alerts import maybe_create_alert
from src.audio_capture import AudioFrameBuffer
from src.config import config
from src.database import (
    create_detection,
    create_monitoring_session,
    get_all_settings,
    update_monitoring_session,
)
from src.model_registry import LoadedModelBundle, load_model_for_category
from src.prediction import predict_audio_array

logger = logging.getLogger("machineguard.realtime_engine")


@dataclass
class LiveEvent:
    timestamp: str
    prediction: str
    smoothed_prediction: str
    confidence: float | None
    confidence_is_calibrated: bool
    anomaly_score: float | None
    rms_level: float
    latency_ms: float
    alert_created: bool = False
    detection_code: str | None = None
    note: str = ""


@dataclass
class EngineSnapshot:
    """Thread-safe snapshot consumed by the Streamlit UI without touching worker internals."""

    state: str
    monitoring_active: bool
    model_available: bool
    model_name: str
    model_version: str
    current_prediction: str
    smoothed_prediction: str
    confidence: float | None
    confidence_is_calibrated: bool
    anomaly_score: float | None
    rms_level: float
    peak_level: float
    is_silent: bool
    last_latency_ms: float
    avg_latency_ms: float
    elapsed_sec: float
    windows_processed: int
    abnormal_windows: int
    abnormal_events: int
    buffer_seconds: float
    overflow_dropped: int
    invalid_frames: int
    session_code: str | None
    last_error: str | None
    last_detection_time: str | None = None
    processing: bool = False
    recent_waveform: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    events: list[LiveEvent] = field(default_factory=list)


class RealtimeDetectionEngine:
    """Consumes audio windows from AudioFrameBuffer on a background thread and runs inference.

    Design guarantees:
    - Never blocks the WebRTC audio callback.
    - Smooths predictions across `smoothing_window` consecutive windows.
    - Never writes to SQLite on every audio frame — only persists confirmed events
      (transition into Abnormal or periodic heartbeats/cooldown-gated records) and
      session summary updates.
    - Detects microphone disconnect / silence explicitly.
    """

    def __init__(
        self,
        *,
        machine_id: int,
        machine_code: str,
        category_slug: str,
        sample_rate: int | None = None,
        window_duration_sec: float | None = None,
        hop_duration_sec: float | None = None,
        smoothing_window: int | None = None,
        abnormal_threshold: float | None = None,
        silence_rms_threshold: float | None = None,
        alert_cooldown_sec: int | None = None,
        persist_to_db: bool = True,
        disconnect_timeout_sec: float = 4.0,
        owner_user_id: int | None = None,
    ) -> None:
        settings = get_all_settings()
        self.machine_id = machine_id
        self.machine_code = machine_code
        self.category_slug = category_slug
        self.owner_user_id = owner_user_id
        self.sample_rate = int(sample_rate or settings.get("sample_rate", config.sample_rate))
        self.window_duration_sec = float(window_duration_sec or settings.get("window_duration_sec", config.window_duration_sec))
        self.hop_duration_sec = float(hop_duration_sec or settings.get("hop_duration_sec", config.hop_duration_sec))
        self.smoothing_window = max(1, int(smoothing_window or settings.get("smoothing_window", config.smoothing_window)))
        self.abnormal_threshold = float(
            abnormal_threshold if abnormal_threshold is not None else settings.get("abnormal_threshold", config.abnormal_threshold)
        )
        self.silence_rms_threshold = float(
            silence_rms_threshold if silence_rms_threshold is not None else settings.get("silence_rms_threshold", config.silence_rms_threshold)
        )
        self.alert_cooldown_sec = int(
            alert_cooldown_sec if alert_cooldown_sec is not None else settings.get("alert_cooldown_sec", config.alert_cooldown_sec)
        )
        self.persist_to_db = persist_to_db
        self.disconnect_timeout_sec = disconnect_timeout_sec

        self.buffer = AudioFrameBuffer(target_sample_rate=self.sample_rate, max_buffer_seconds=config.max_buffer_seconds)
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._bundle: LoadedModelBundle | None = None
        self._model_msg: str = ""
        self._session_id: int | None = None
        self._session_code: str | None = None
        self._started_at: float | None = None
        self._last_saved_detection_time: float = 0.0

        self._state = "Monitoring stopped"
        self._current_prediction = "Waiting"
        self._smoothed_prediction = "Waiting"
        self._confidence: float | None = None
        self._confidence_calibrated = False
        self._anomaly_score: float | None = None
        self._is_silent = False
        self._last_latency_ms = 0.0
        self._latencies: deque[float] = deque(maxlen=100)
        self._windows_processed = 0
        self._abnormal_windows = 0
        self._abnormal_events = 0
        self._last_error: str | None = None
        self._last_detection_time: str | None = None
        self._processing = False
        self._recent_probs: deque[float] = deque(maxlen=self.smoothing_window)
        self._recent_labels: deque[str] = deque(maxlen=self.smoothing_window)
        self._events: deque[LiveEvent] = deque(maxlen=60)
        self._prev_smoothed: str = "Waiting"

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._bundle, self._model_msg = load_model_for_category(self.category_slug)
            self._stop_event.clear()
            self._started_at = time.monotonic()
            self._state = "Connecting" if self._bundle is not None else "Model unavailable"
            self._last_error = None if self._bundle is not None else self._model_msg
            self._recent_probs.clear()
            self._recent_labels.clear()
            self._prev_smoothed = "Waiting"

            if self.persist_to_db:
                sess = create_monitoring_session(
                    machine_id=self.machine_id,
                    category_slug=self.category_slug,
                    sample_rate=self.sample_rate,
                    window_duration_sec=self.window_duration_sec,
                    hop_duration_sec=self.hop_duration_sec,
                    status="Starting" if self._bundle is not None else "Model Unavailable",
                    notes=None if self._bundle is not None else self._model_msg,
                    owner_user_id=self.owner_user_id,
                )
                self._session_id = sess["id"]
                self._session_code = sess["session_code"]

            self._thread = threading.Thread(target=self._run_loop, name=f"mg-rt-{self.machine_code}", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)
        with self._lock:
            self._state = "Monitoring stopped"
            avg_lat = float(np.mean(self._latencies)) if self._latencies else None
            if self.persist_to_db and self._session_id is not None:
                try:
                    update_monitoring_session(
                        self._session_id,
                        status="Stopped",
                        end_time=datetime.now(timezone.utc),
                        total_windows_processed=self._windows_processed,
                        abnormal_windows=self._abnormal_windows,
                        abnormal_events=self._abnormal_events,
                        avg_latency_ms=avg_lat,
                    )
                except Exception as exc:
                    logger.warning("Could not finalize monitoring session: %s", exc)

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def process_single_window(self, window: np.ndarray) -> LiveEvent | None:
        """Process one audio window immediately (used by worker thread and unit tests)."""
        if window.size == 0:
            return None

        rms = float(np.sqrt(np.mean(np.square(window))))
        now_str = datetime.now(timezone.utc).strftime("%H:%M:%S")

        if rms < self.silence_rms_threshold:
            with self._lock:
                self._is_silent = True
                self._current_prediction = "Silence"
                self._state = "Waiting for audio" if self._windows_processed == 0 else "Monitoring"
            return None

        with self._lock:
            self._is_silent = False
            self._processing = True
            self._state = "Processing audio"
            bundle = self._bundle

        if bundle is None:
            with self._lock:
                self._processing = False
                self._state = "Model unavailable"
                self._current_prediction = "Model Unavailable"
                self._smoothed_prediction = "Model Unavailable"
                self._windows_processed += 1
            return LiveEvent(
                timestamp=now_str,
                prediction="Model Unavailable",
                smoothed_prediction="Model Unavailable",
                confidence=None,
                confidence_is_calibrated=False,
                anomaly_score=None,
                rms_level=rms,
                latency_ms=0.0,
                note=self._model_msg,
            )

        try:
            res = predict_audio_array(
                window,
                self.sample_rate,
                self.category_slug,
                threshold_override=self.abnormal_threshold,
                bundle_override=bundle,
            )
        finally:
            with self._lock:
                self._processing = False

        # Smooth predictions across consecutive windows to curb false alarms
        with self._lock:
            self._recent_labels.append(res.prediction)
            if res.abnormal_probability is not None:
                self._recent_probs.append(res.abnormal_probability)
                smoothed_prob = float(np.mean(self._recent_probs))
                smoothed_pred = "Abnormal" if smoothed_prob >= self.abnormal_threshold else "Normal"
                smoothed_conf = smoothed_prob if smoothed_pred == "Abnormal" else float(1.0 - smoothed_prob)
            elif res.anomaly_score is not None:
                self._recent_probs.append(res.anomaly_score)
                smoothed_score = float(np.mean(self._recent_probs))
                smoothed_pred = "Abnormal" if smoothed_score >= self.abnormal_threshold else "Normal"
                smoothed_conf = None
            else:
                abn_votes = sum(1 for lbl in self._recent_labels if lbl == "Abnormal")
                smoothed_pred = "Abnormal" if abn_votes > (len(self._recent_labels) / 2.0) else "Normal"
                smoothed_conf = None

            self._state = "Abnormality detected" if smoothed_pred == "Abnormal" else "Monitoring"
            self._last_detection_time = now_str
            self._current_prediction = res.prediction
            self._smoothed_prediction = smoothed_pred
            self._confidence = smoothed_conf if smoothed_conf is not None else res.confidence
            self._confidence_calibrated = res.confidence_is_calibrated
            self._anomaly_score = res.anomaly_score
            self._last_latency_ms = res.analysis_latency_ms
            self._latencies.append(res.analysis_latency_ms)
            self._windows_processed += 1
            if res.prediction == "Abnormal":
                self._abnormal_windows += 1

            now_mono = time.monotonic()
            should_save_abnormal = (
                smoothed_pred == "Abnormal"
                and (
                    self._prev_smoothed != "Abnormal"
                    or (now_mono - self._last_saved_detection_time) >= max(10.0, float(self.alert_cooldown_sec))
                )
            )
            should_save_recovery = self._prev_smoothed == "Abnormal" and smoothed_pred == "Normal"
            self._prev_smoothed = smoothed_pred
            session_id = self._session_id
            prev_events = self._abnormal_events

        alert_created = False
        det_code: str | None = None
        note = ""

        if self.persist_to_db and (should_save_abnormal or should_save_recovery):
            try:
                saved = create_detection(
                    machine_id=self.machine_id,
                    category_slug=self.category_slug,
                    session_id=session_id,
                    detection_mode="realtime",
                    prediction=smoothed_pred,
                    specific_fault_label=res.specific_fault_label,
                    confidence=smoothed_conf if smoothed_conf is not None else res.confidence,
                    confidence_is_calibrated=res.confidence_is_calibrated,
                    anomaly_score=res.anomaly_score,
                    model_name=res.model_name,
                    model_version=res.model_version,
                    audio_duration_sec=float(window.size / self.sample_rate),
                    sample_rate=self.sample_rate,
                    channels=1,
                    analysis_latency_ms=res.analysis_latency_ms,
                    feature_summary=res.feature_summary,
                    suggested_action=res.suggested_action,
                    update_machine_health=True,
                    owner_user_id=self.owner_user_id,
                )
                det_code = saved["detection_code"]
                with self._lock:
                    self._last_saved_detection_time = now_mono
                if should_save_abnormal:
                    with self._lock:
                        self._abnormal_events += 1
                        prev_events = self._abnormal_events
                    alert = maybe_create_alert(
                        machine_id=self.machine_id,
                        machine_code=self.machine_code,
                        category_slug=self.category_slug,
                        detection_id=saved["id"],
                        prediction="Abnormal",
                        confidence=smoothed_conf if smoothed_conf is not None else res.confidence,
                        anomaly_score=res.anomaly_score,
                        specific_fault_label=res.specific_fault_label,
                        detection_mode="realtime",
                        cooldown_sec=self.alert_cooldown_sec,
                        threshold=self.abnormal_threshold,
                    )
                    alert_created = alert is not None
                    note = "Confirmed abnormal event logged" + (" + alert created." if alert_created else " (cooldown active).")
                else:
                    note = "Recovered to Normal acoustic state."
                if session_id is not None:
                    avg_lat = float(np.mean(self._latencies)) if self._latencies else None
                    update_monitoring_session(
                        session_id,
                        status="Monitoring",
                        total_windows_processed=self._windows_processed,
                        abnormal_windows=self._abnormal_windows,
                        abnormal_events=prev_events,
                        avg_latency_ms=avg_lat,
                    )
            except Exception as exc:
                logger.exception("Error persisting real-time detection event")
                with self._lock:
                    self._last_error = str(exc)

        event = LiveEvent(
            timestamp=now_str,
            prediction=res.prediction,
            smoothed_prediction=smoothed_pred,
            confidence=smoothed_conf if smoothed_conf is not None else res.confidence,
            confidence_is_calibrated=res.confidence_is_calibrated,
            anomaly_score=res.anomaly_score,
            rms_level=rms,
            latency_ms=res.analysis_latency_ms,
            alert_created=alert_created,
            detection_code=det_code,
            note=note,
        )
        with self._lock:
            self._events.appendleft(event)
        return event

    def _run_loop(self) -> None:
        win_samples = max(1, int(round(self.window_duration_sec * self.sample_rate)))
        next_run = time.monotonic() + min(0.5, self.hop_duration_sec)
        last_session_sync = time.monotonic()

        while not self._stop_event.is_set():
            now = time.monotonic()
            bstats = self.buffer.stats()
            age = bstats["last_frame_age_sec"]

            if age is None:
                with self._lock:
                    self._state = "Model unavailable" if self._bundle is None else "Waiting for audio"
                self._stop_event.wait(0.2)
                continue

            if age > self.disconnect_timeout_sec:
                with self._lock:
                    self._state = "Microphone disconnected"
                self._stop_event.wait(0.3)
                continue

            if bstats["buffered_samples"] < win_samples:
                with self._lock:
                    self._state = "Connecting" if self._bundle is not None else "Model unavailable"
                self._stop_event.wait(0.15)
                continue

            if now < next_run:
                self._stop_event.wait(min(0.1, next_run - now))
                continue

            next_run = now + self.hop_duration_sec
            window = self.buffer.get_latest(win_samples)
            try:
                self.process_single_window(window)
                # Periodically update session stats every 10 seconds
                if self.persist_to_db and self._session_id is not None and (now - last_session_sync) >= 10.0:
                    last_session_sync = now
                    with self._lock:
                        avg_lat = float(np.mean(self._latencies)) if self._latencies else None
                        update_monitoring_session(
                            self._session_id,
                            status=self._state,
                            total_windows_processed=self._windows_processed,
                            abnormal_windows=self._abnormal_windows,
                            abnormal_events=self._abnormal_events,
                            avg_latency_ms=avg_lat,
                        )
            except Exception as exc:
                logger.exception("Real-time worker error")
                with self._lock:
                    self._last_error = str(exc)
                    self._state = "Error"

    def snapshot(self) -> EngineSnapshot:
        bstats = self.buffer.stats()
        wave_samples = int(min(self.sample_rate * 2, max(1, bstats["buffered_samples"])))
        recent_wave = self.buffer.get_latest(wave_samples) if bstats["buffered_samples"] > 0 else np.zeros(0, dtype=np.float32)
        with self._lock:
            elapsed = (time.monotonic() - self._started_at) if (self._started_at and self.is_running()) else 0.0
            avg_lat = float(np.mean(self._latencies)) if self._latencies else 0.0
            return EngineSnapshot(
                state=self._state,
                monitoring_active=self.is_running(),
                model_available=self._bundle is not None,
                model_name=self._bundle.model_name if self._bundle else "Unavailable",
                model_version=self._bundle.version if self._bundle else "N/A",
                current_prediction=self._current_prediction,
                smoothed_prediction=self._smoothed_prediction,
                confidence=self._confidence,
                confidence_is_calibrated=self._confidence_calibrated,
                anomaly_score=self._anomaly_score,
                rms_level=bstats["last_rms"],
                peak_level=bstats["last_peak"],
                is_silent=self._is_silent,
                last_latency_ms=self._last_latency_ms,
                avg_latency_ms=round(avg_lat, 2),
                elapsed_sec=elapsed,
                windows_processed=self._windows_processed,
                abnormal_windows=self._abnormal_windows,
                abnormal_events=self._abnormal_events,
                buffer_seconds=bstats["buffered_seconds"],
                overflow_dropped=bstats["overflow_dropped_samples"],
                invalid_frames=bstats["invalid_frames_dropped"],
                session_code=self._session_code,
                last_error=self._last_error,
                last_detection_time=self._last_detection_time,
                processing=self._processing,
                recent_waveform=recent_wave,
                events=list(self._events),
            )
