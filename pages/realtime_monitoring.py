"""Page 4: Real-Time Machine Monitoring — genuine WebRTC browser microphone capture & live inference."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.audio_capture import (
    WEBRTC_AVAILABLE,
    list_local_input_devices,
    make_webrtc_audio_processor_class,
)
from src.config import CATEGORY_BY_SLUG, get_ice_servers
from src.database import get_all_settings
from src.workspace_data import active_owner_id, is_demo_mode, ws_categories, ws_machines
from src.model_registry import get_category_model_status
from src.realtime_engine import RealtimeDetectionEngine
from src.ui_components import (
    PLOTLY_CONFIG,
    fmt_confidence,
    make_spectrogram_figure,
    make_waveform_figure,
    render_disclaimer,
    render_empty_state,
    render_page_header,
    status_badge,
)

try:
    from streamlit_webrtc import WebRtcMode, webrtc_streamer  # type: ignore
except ImportError:  # pragma: no cover
    WebRtcMode = None
    webrtc_streamer = None


def _get_engine_key(machine_id: int, category_slug: str) -> str:
    return f"rt_engine_{category_slug}_{machine_id}"


@st.fragment(run_every="1.5s")
def _render_live_telemetry(engine_key: str, category_name: str, machine_code: str, is_playing: bool) -> None:
    engine: RealtimeDetectionEngine | None = st.session_state.get(engine_key)
    if engine is None:
        st.markdown(
            f"""
            <div class="mg-card">
              <div style="display:flex;justify-content:space-between;align-items:center;">
                <strong>Live Engine Telemetry</strong>
                {status_badge("Monitoring stopped")}
              </div>
              <div style="font-size:0.84rem;color:#475569;margin-top:8px;">
                Establish browser microphone permission via the WebRTC control above, then click <strong>START MONITORING</strong>.
                No simulated waveform or fabricated predictions are generated while idle.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    snap = engine.snapshot()
    was_playing_key = f"{engine_key}_was_playing"
    was_playing = bool(st.session_state.get(was_playing_key, False))
    if is_playing:
        st.session_state[was_playing_key] = True

    if not is_playing and not engine.is_running():
        state_label = "Disconnected" if was_playing else "Waiting for microphone permission"
    elif not is_playing and engine.is_running():
        state_label = "Microphone disconnected"
    elif engine.is_running() and snap.processing:
        state_label = "Processing audio"
    elif engine.is_running() and snap.buffer_seconds == 0:
        state_label = "Connected" if snap.model_available else "Model unavailable"
    else:
        state_label = snap.state

    # Deduplicated toast notification when a NEW confirmed abnormal event occurs
    last_toast_key = f"{engine_key}_last_toast_abn"
    prev_toast_count = int(st.session_state.get(last_toast_key, 0))
    if snap.abnormal_events > prev_toast_count:
        st.session_state[last_toast_key] = snap.abnormal_events
        st.toast(f"Abnormality detected on {machine_code} ({snap.abnormal_events} confirmed event(s)).")

    # Status Bar
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        live_dot = (
            '<span class="mg-live-dot" title="Receiving live audio"></span>'
            if (is_playing and snap.buffer_seconds > 0 and not snap.is_silent)
            else '<span class="mg-live-dot-idle" title="Idle or silent"></span>'
        )
        st.markdown(
            f'<div class="mg-card" style="padding:14px;"><div class="mg-kpi-label">{live_dot}Monitoring State</div>'
            f'<div style="margin-top:8px;">{status_badge(state_label)}</div></div>',
            unsafe_allow_html=True,
        )
    with s2:
        pred_text = snap.smoothed_prediction if snap.windows_processed > 0 else "Waiting"
        st.markdown(
            f'<div class="mg-card" style="padding:14px;"><div class="mg-kpi-label">Smoothed Prediction</div>'
            f'<div style="margin-top:8px;">{status_badge(pred_text)}</div></div>',
            unsafe_allow_html=True,
        )
    with s3:
        st.metric("Duration", f"{snap.elapsed_sec:.1f} s", f"{snap.windows_processed} windows")
    with s4:
        st.metric("Latency (Actual)", f"{snap.last_latency_ms:.1f} ms" if snap.windows_processed else "—", f"avg {snap.avg_latency_ms:.1f} ms" if snap.windows_processed else "waiting")

    # Audio level meter (genuine RMS)
    level_pct = min(100, int(round(snap.rms_level * 400)))
    meter_color = "#ef4444" if level_pct > 85 else "#f59e0b" if level_pct > 55 else "#10b981"
    st.markdown(
        f"""
        <div class="mg-card" style="padding:14px 18px;">
          <div style="display:flex;justify-content:space-between;font-size:0.8rem;color:#475569;margin-bottom:6px;">
            <span>Live Microphone Audio Level (RMS: {snap.rms_level:.5f} · Peak: {snap.peak_level:.4f})</span>
            <span>{category_name} · {machine_code} · Buffer: {snap.buffer_seconds:.1f}s</span>
          </div>
          <div class="mg-meter-wrap">
            <div class="mg-meter-fill" style="width:{level_pct}%;background:{meter_color};"></div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if snap.smoothed_prediction == "Abnormal" and snap.windows_processed > 0:
        st.error(
            f"**Abnormality Alert Active on {machine_code}** — Smoothed detection flagged Abnormal condition "
            f"(events saved: {snap.abnormal_events}). Schedule physical inspection following safety procedures."
        )
    elif snap.state == "Model unavailable":
        st.warning(f"Model unavailable for **{category_name}**. Live microphone capture works, but ML predictions are disabled.")
    elif snap.state == "Microphone disconnected":
        st.error("Microphone stream interrupted — no new audio frames received within the disconnect timeout.")
    elif snap.is_silent and snap.windows_processed == 0 and engine.is_running():
        st.info("Audio frames received, but signal energy is below the silence threshold. Ensure microphone is unmuted near the machine.")

    # Genuine Live Waveform & Spectrogram
    if snap.recent_waveform.size > 64:
        wc, sc = st.columns(2)
        with wc:
            st.plotly_chart(
                make_waveform_figure(snap.recent_waveform, engine.sample_rate, "Live Waveform (Last 2s Buffered)", "#0284c7", height=230),
                use_container_width=True,
                config=PLOTLY_CONFIG,
            )
        with sc:
            st.plotly_chart(
                make_spectrogram_figure(snap.recent_waveform, engine.sample_rate, "Live Spectrogram (dB)", height=230),
                use_container_width=True,
                config=PLOTLY_CONFIG,
            )
    else:
        render_empty_state(
            "Waiting for Live Microphone Audio",
            "No real audio frames have arrived yet. Grant browser microphone permission and click START in the WebRTC widget above to stream real sound.",
        )

    # Secondary metrics
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Current Confidence", fmt_confidence(snap.confidence, snap.confidence_is_calibrated))
    m2.metric("Last Detection (UTC)", snap.last_detection_time or "—")
    m3.metric("Confirmed Events", str(snap.abnormal_events))
    m4.metric("Overflows / Dropped", f"{snap.overflow_dropped} / {snap.invalid_frames}")
    st.caption(f"Model: **{snap.model_name}** ({snap.model_version}) · Session: `{snap.session_code or 'not started'}`")

    # Recent Events
    st.markdown('<div class="mg-section-title">Recent Live Events</div>', unsafe_allow_html=True)
    if snap.events:
        rows = [
            {
                "Time (UTC)": e.timestamp,
                "Window Pred": e.prediction,
                "Smoothed": e.smoothed_prediction,
                "Score": fmt_confidence(e.confidence, e.confidence_is_calibrated),
                "RMS": f"{e.rms_level:.4f}",
                "Latency (ms)": f"{e.latency_ms:.1f}",
                "Saved Event": e.detection_code or "—",
                "Alert": "Created" if e.alert_created else "—",
                "Note": e.note,
            }
            for e in snap.events[:15]
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.caption("No processed analysis windows yet in this session.")


def render() -> None:
    render_page_header(
        "Real-Time Machine Monitoring",
        "Continuous acoustic screening using genuine browser microphone audio via WebRTC. Separate workflow from offline audio uploads.",
        badge_text="Live WebRTC Mode",
        badge_tone="green",
    )

    if not WEBRTC_AVAILABLE or webrtc_streamer is None:
        st.error(
            "`streamlit-webrtc` / `aiortc` / `av` is not installed in the active environment. "
            "Install dependencies from `requirements.txt` to enable browser microphone capture."
        )
        render_disclaimer()
        return

    demo = is_demo_mode()
    owner_id = active_owner_id()
    settings = get_all_settings()
    categories = ws_categories()
    cat_slugs = [c["slug"] for c in categories]
    cat_names = {c["slug"]: c["name"] for c in categories}

    preselect_slug = st.session_state.pop("preselect_category", None)
    default_idx = cat_slugs.index(preselect_slug) if preselect_slug in cat_slugs else 0

    col_cfg1, col_cfg2 = st.columns(2)
    with col_cfg1:
        selected_cat = st.selectbox(
            "1. Machine Category",
            options=cat_slugs,
            index=default_idx,
            format_func=lambda s: f"{cat_names[s]} ({CATEGORY_BY_SLUG[s].short_name})",
        )
    with col_cfg2:
        cat_machines = ws_machines(category_slug=selected_cat)
        if cat_machines:
            m_map = {m["id"]: f"{m['machine_code']} — {m['name']}" for m in cat_machines}
            selected_machine_id = st.selectbox("2. Registered Machine", options=list(m_map.keys()), format_func=lambda i: m_map[i])
            selected_machine = next(m for m in cat_machines if m["id"] == selected_machine_id)
        else:
            selected_machine = None
            st.warning(f"No machines registered under {cat_names[selected_cat]}. Register one first to save live sessions.")

    model_info = get_category_model_status(selected_cat)
    if demo:
        st.info(
            "**Demo Mode:** Real-time microphone screening runs in browser/session memory only — "
            "no sessions, detections, or alerts are saved to any account. Hardware microphone permission is still required for live waveforms."
        )
    if not model_info["available"]:
        st.warning(
            f"**Model Unavailable ({model_info['status']})** for {cat_names[selected_cat]}. "
            "Microphone level & waveform capture can still be verified, but fault predictions will remain disabled until trained."
        )

    # Browser / Device guidance
    with st.expander("Microphone Access & Browser Permission Instructions", expanded=False):
        st.markdown(
            """
            - **HTTPS requirement:** Modern browsers only grant `getUserMedia` microphone access on `https://` URLs or `http://localhost`.
            - **Permission denied:** Click the lock/camera icon in your browser address bar, set **Microphone → Allow**, then reload this page.
            - **Device selection:** Choose the desired microphone/audio sensor inside your browser's permission dialog or OS default input settings.
            - **Audio safety:** Real-time inference runs in a background thread decoupled from the WebRTC audio callback and applies prediction smoothing across consecutive windows.
            """
        )
        local_devs = list_local_input_devices()
        if local_devs:
            st.caption(f"Local OS audio inputs detected (for optional desktop `sounddevice` mode): " + ", ".join(d["name"] for d in local_devs[:5]))
        else:
            st.caption("Local OS audio enumeration (`sounddevice`) unavailable; using browser WebRTC audio capture.")

    if selected_machine is None:
        render_empty_state(
            "Select a Registered Machine to Enable Monitoring",
            "Register a machine in the selected category under Machine Management or Machine Categories before starting a monitored session.",
        )
        render_disclaimer()
        return

    engine_key = _get_engine_key(selected_machine["id"], selected_cat)
    if engine_key not in st.session_state:
        st.session_state[engine_key] = RealtimeDetectionEngine(
            machine_id=selected_machine["id"],
            machine_code=selected_machine["machine_code"],
            category_slug=selected_cat,
            sample_rate=int(settings.get("sample_rate", 16000)),
            window_duration_sec=float(settings.get("window_duration_sec", 2.0)),
            hop_duration_sec=float(settings.get("hop_duration_sec", 1.0)),
            smoothing_window=int(settings.get("smoothing_window", 3)),
            abnormal_threshold=float(settings.get("abnormal_threshold", 0.5)),
            silence_rms_threshold=float(settings.get("silence_rms_threshold", 0.002)),
            alert_cooldown_sec=int(settings.get("alert_cooldown_sec", 60)),
            persist_to_db=(not demo),
            owner_user_id=owner_id,
        )
    engine: RealtimeDetectionEngine = st.session_state[engine_key]

    st.markdown('<div class="mg-section-title">3. Connect Browser Microphone (WebRTC)</div>', unsafe_allow_html=True)
    processor_cls = make_webrtc_audio_processor_class(engine.buffer)
    webrtc_ctx = webrtc_streamer(
        key=f"mg-webrtc-{selected_cat}-{selected_machine['id']}",
        mode=WebRtcMode.SENDONLY,
        audio_processor_factory=processor_cls,
        media_stream_constraints={"video": False, "audio": True},
        rtc_configuration={"iceServers": get_ice_servers()},
        async_processing=True,
    )
    is_playing = bool(webrtc_ctx and webrtc_ctx.state.playing)
    was_playing_key = f"{engine_key}_was_playing"
    if is_playing:
        mic_status = "Connected"
        st.session_state[was_playing_key] = True
    elif st.session_state.get(was_playing_key, False):
        mic_status = "Disconnected"
    else:
        mic_status = "Waiting for microphone permission"
    st.markdown(f"**Microphone Status:** {status_badge(mic_status)}", unsafe_allow_html=True)

    bc1, bc2, bc3 = st.columns([1, 1, 2])
    with bc1:
        start_disabled = engine.is_running() or not is_playing
        if st.button(
            "START MONITORING",
            type="primary",
            use_container_width=True,
            disabled=start_disabled,
            help="Grant browser microphone permission in the WebRTC control above before starting." if not is_playing else "Begin continuous real-time screening on live audio frames.",
        ):
            if not is_playing:
                st.toast("Microphone is not connected yet. Click START in WebRTC first.")
                st.warning("Click **START** in the browser WebRTC microphone control above to grant microphone permission and begin audio streaming.")
            else:
                engine.start()
                st.toast(f"Live monitoring started for {selected_machine['machine_code']}.")
                st.rerun()
    with bc2:
        if st.button("STOP MONITORING", use_container_width=True, disabled=not engine.is_running()):
            engine.stop()
            st.toast(f"Monitoring stopped for {selected_machine['machine_code']}.")
            st.rerun()
    with bc3:
        st.caption(
            f"Window: {engine.window_duration_sec:.1f}s · Hop: {engine.hop_duration_sec:.1f}s · "
            f"Smoothing: {engine.smoothing_window} windows · Cooldown: {engine.alert_cooldown_sec}s"
        )

    st.markdown('<div class="mg-section-title">4. Live Acoustic Analysis</div>', unsafe_allow_html=True)
    _render_live_telemetry(engine_key, cat_names[selected_cat], selected_machine["machine_code"], is_playing)
    render_disclaimer()
