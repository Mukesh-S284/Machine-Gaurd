"""Thread-safe audio buffering and WebRTC / optional local microphone capture adapters."""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

import numpy as np

from src.audio_processing import resample_audio

logger = logging.getLogger("machineguard.audio_capture")

try:
    import av  # type: ignore
    from streamlit_webrtc import AudioProcessorBase  # type: ignore

    WEBRTC_AVAILABLE = True
except ImportError:  # pragma: no cover
    av = None
    AudioProcessorBase = object  # type: ignore
    WEBRTC_AVAILABLE = False

try:
    import sounddevice as sd  # type: ignore

    SOUNDDEVICE_AVAILABLE = True
except Exception:  # pragma: no cover
    sd = None
    SOUNDDEVICE_AVAILABLE = False


class AudioFrameBuffer:
    """Thread-safe ring buffer holding mono float32 audio at the target sample rate.

    Designed so WebRTC callbacks push frames with minimal overhead and zero
    blocking ML or database calls.
    """

    def __init__(self, target_sample_rate: int = 16000, max_buffer_seconds: float = 12.0) -> None:
        self.target_sample_rate = int(target_sample_rate)
        self.max_samples = max(self.target_sample_rate, int(round(max_buffer_seconds * self.target_sample_rate)))
        self._buffer = np.zeros(0, dtype=np.float32)
        self._lock = threading.Lock()
        self.total_samples_received = 0
        self.overflow_dropped_samples = 0
        self.invalid_frames_dropped = 0
        self.last_frame_time: float | None = None
        self.last_rms: float = 0.0
        self.last_peak: float = 0.0
        self.source_sample_rate: int | None = None

    def reset(self) -> None:
        with self._lock:
            self._buffer = np.zeros(0, dtype=np.float32)
            self.total_samples_received = 0
            self.overflow_dropped_samples = 0
            self.invalid_frames_dropped = 0
            self.last_frame_time = None
            self.last_rms = 0.0
            self.last_peak = 0.0

    def push(self, samples: np.ndarray, sample_rate: int) -> bool:
        """Append audio samples, converting to mono float32 and resampling if required."""
        try:
            arr = np.asarray(samples)
            if arr.size == 0 or sample_rate <= 0:
                with self._lock:
                    self.invalid_frames_dropped += 1
                return False

            # Convert integer PCM safely to [-1.0, 1.0] float32
            if np.issubdtype(arr.dtype, np.integer):
                max_val = float(max(abs(np.iinfo(arr.dtype).min), np.iinfo(arr.dtype).max))
                arr_f = arr.astype(np.float32) / max_val
            else:
                arr_f = arr.astype(np.float32)

            if not np.isfinite(arr_f).all():
                with self._lock:
                    self.invalid_frames_dropped += 1
                return False

            # PyAV audio frames typically arrive as (channels, samples) or interleaved (1, samples*channels)
            if arr_f.ndim == 2:
                mono = np.mean(arr_f, axis=0, dtype=np.float32) if arr_f.shape[0] <= 16 else np.mean(arr_f, axis=1, dtype=np.float32)
            elif arr_f.ndim > 2:
                mono = arr_f.reshape(-1).astype(np.float32)
            else:
                mono = arr_f

            if mono.size == 0:
                with self._lock:
                    self.invalid_frames_dropped += 1
                return False

            if int(sample_rate) != self.target_sample_rate:
                mono = resample_audio(mono, int(sample_rate), self.target_sample_rate)

            rms = float(np.sqrt(np.mean(np.square(mono))))
            peak = float(np.max(np.abs(mono)))

            with self._lock:
                self.source_sample_rate = int(sample_rate)
                self.last_frame_time = time.monotonic()
                self.last_rms = rms
                self.last_peak = peak
                self.total_samples_received += int(mono.size)

                combined = np.concatenate([self._buffer, mono]) if self._buffer.size else mono
                if combined.size > self.max_samples:
                    drop = combined.size - self.max_samples
                    combined = combined[drop:]
                    self.overflow_dropped_samples += int(drop)
                self._buffer = combined
            return True
        except Exception as exc:  # pragma: no cover
            logger.debug("Dropped malformed audio frame: %s", exc)
            with self._lock:
                self.invalid_frames_dropped += 1
            return False

    def get_latest(self, num_samples: int) -> np.ndarray:
        """Return a copy of the most recent `num_samples` samples (may be shorter if buffer warming)."""
        with self._lock:
            if self._buffer.size == 0 or num_samples <= 0:
                return np.zeros(0, dtype=np.float32)
            if self._buffer.size <= num_samples:
                return self._buffer.copy()
            return self._buffer[-num_samples:].copy()

    def stats(self) -> dict[str, Any]:
        with self._lock:
            age = (time.monotonic() - self.last_frame_time) if self.last_frame_time is not None else None
            return {
                "buffered_samples": int(self._buffer.size),
                "buffered_seconds": float(self._buffer.size / self.target_sample_rate),
                "total_samples_received": self.total_samples_received,
                "overflow_dropped_samples": self.overflow_dropped_samples,
                "invalid_frames_dropped": self.invalid_frames_dropped,
                "last_frame_age_sec": age,
                "last_rms": self.last_rms,
                "last_peak": self.last_peak,
                "source_sample_rate": self.source_sample_rate,
            }


def decode_av_audio_frame(frame: Any) -> tuple[np.ndarray, int]:
    """Decode a PyAV AudioFrame into (channels, samples) float32 numpy array + sample_rate."""
    arr = frame.to_ndarray()
    sample_rate = int(getattr(frame, "sample_rate", 48000))
    channels = len(frame.layout.channels) if getattr(frame, "layout", None) else 1
    fmt_name = str(getattr(getattr(frame, "format", None), "name", ""))

    # Packed formats come out as shape (1, samples * channels)
    if channels > 1 and arr.ndim == 2 and arr.shape[0] == 1 and not fmt_name.endswith("p"):
        arr = arr.reshape(-1, channels).T
    return arr, sample_rate


def make_webrtc_audio_processor_class(buffer: AudioFrameBuffer) -> type[Any]:
    """Build a streamlit-webrtc AudioProcessorBase bound to a thread-safe AudioFrameBuffer."""
    if not WEBRTC_AVAILABLE:
        raise RuntimeError("streamlit-webrtc and av must be installed for WebRTC microphone capture.")

    class MachineGuardAudioProcessor(AudioProcessorBase):  # type: ignore[misc,valid-type]
        def __init__(self) -> None:
            self._buffer = buffer

        def recv(self, frame: Any) -> Any:
            try:
                arr, sr = decode_av_audio_frame(frame)
                self._buffer.push(arr, sr)
            except Exception as exc:
                logger.debug("WebRTC recv error: %s", exc)
            return frame

    return MachineGuardAudioProcessor


def list_local_input_devices() -> list[dict[str, Any]]:
    """List local audio input devices if sounddevice is available (optional local mode)."""
    if not SOUNDDEVICE_AVAILABLE or sd is None:
        return []
    devices: list[dict[str, Any]] = []
    try:
        for idx, info in enumerate(sd.query_devices()):
            if info.get("max_input_channels", 0) > 0:
                devices.append(
                    {
                        "index": idx,
                        "name": str(info.get("name", f"Device {idx}")),
                        "channels": int(info.get("max_input_channels", 1)),
                        "default_samplerate": int(info.get("default_samplerate", 16000)),
                    }
                )
    except Exception as exc:
        logger.debug("Could not query local audio devices: %s", exc)
    return devices
