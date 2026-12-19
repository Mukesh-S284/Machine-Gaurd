"""Page 10: Settings — validated runtime configuration persisted to SQLite."""

from __future__ import annotations

import streamlit as st

from src.config import config
from src.database import get_all_settings, sync_category_statuses, update_setting
from src.model_registry import clear_model_cache, register_disk_models
from src.ui_components import render_disclaimer, render_page_header
from src.workspace_data import is_demo_mode


def render() -> None:
    render_page_header(
        "Platform Settings",
        "Configure audio preprocessing, feature extraction, anomaly thresholds, alert cooldowns, and storage preferences.",
    )

    demo = is_demo_mode()
    if demo:
        st.warning("System settings are read-only in **Demo Mode**. Create an account to customize your workspace configuration.")
    s = get_all_settings()

    tab_audio, tab_detect, tab_system, tab_about = st.tabs(
        ["Audio & Features", "Detection & Alerts", "Models & Storage", "About"]
    )

    with tab_audio:
        with st.form("audio_settings_form"):
            c1, c2 = st.columns(2)
            with c1:
                sample_rate = st.number_input("Target Sample Rate (Hz)", min_value=8000, max_value=48000, value=int(s["sample_rate"]), step=1000)
                window_sec = st.number_input("Window Duration (s)", min_value=0.5, max_value=10.0, value=float(s["window_duration_sec"]), step=0.5)
                hop_sec = st.number_input("Hop Duration (s)", min_value=0.25, max_value=10.0, value=float(s["hop_duration_sec"]), step=0.25)
                max_upload = st.number_input("Max Upload Size (MB)", min_value=1, max_value=200, value=int(s["max_upload_size_mb"]))
                hp_cutoff = st.number_input("High-pass Cutoff (Hz, 0 disables)", min_value=0.0, max_value=2000.0, value=float(s["highpass_cutoff_hz"]), step=10.0)
            with c2:
                n_mfcc = st.number_input("MFCC Coefficients", min_value=5, max_value=40, value=int(s["n_mfcc"]))
                n_fft = st.selectbox("STFT FFT Size", options=[256, 512, 1024, 2048, 4096], index=[256, 512, 1024, 2048, 4096].index(int(s["n_fft"])) if int(s["n_fft"]) in [256, 512, 1024, 2048, 4096] else 2)
                hop_length = st.number_input("STFT Hop Length (samples)", min_value=64, max_value=2048, value=int(s["hop_length"]), step=64)
                include_chroma = st.checkbox("Include Chroma STFT Features", value=bool(s["include_chroma"]))
                normalize_audio = st.checkbox("Peak Normalize Audio", value=bool(s["normalize_audio"]))

            if st.form_submit_button("Save Audio & Feature Settings", type="primary", disabled=demo):
                updates = {
                    "sample_rate": int(sample_rate),
                    "window_duration_sec": float(window_sec),
                    "hop_duration_sec": float(hop_sec),
                    "max_upload_size_mb": int(max_upload),
                    "highpass_cutoff_hz": float(hp_cutoff),
                    "n_mfcc": int(n_mfcc),
                    "n_fft": int(n_fft),
                    "hop_length": int(hop_length),
                    "include_chroma": bool(include_chroma),
                    "normalize_audio": bool(normalize_audio),
                }
                errors = []
                for k, v in updates.items():
                    ok, msg = update_setting(k, v)
                    if not ok:
                        errors.append(msg)
                if errors:
                    st.error(" · ".join(errors))
                else:
                    st.toast("Audio & feature settings saved.")
                    st.success("Audio and feature extraction settings saved. Note: Trained models continue using the exact preprocessing schema saved with each model.")

    with tab_detect:
        with st.form("detect_settings_form"):
            c1, c2 = st.columns(2)
            with c1:
                threshold = st.slider("Abnormal Detection Threshold", min_value=0.05, max_value=0.99, value=float(s["abnormal_threshold"]), step=0.01)
                smoothing = st.number_input("Real-time Smoothing Window (windows)", min_value=1, max_value=15, value=int(s["smoothing_window"]))
                silence_rms = st.number_input("Silence RMS Threshold", min_value=0.0, max_value=0.2, value=float(s["silence_rms_threshold"]), step=0.001, format="%.4f")
            with c2:
                cooldown = st.number_input("Alert Cooldown (seconds)", min_value=0, max_value=86400, value=int(s["alert_cooldown_sec"]), step=10)
                alerts_enabled = st.checkbox("Enable Automatic Abnormality Alerts", value=bool(s["alerts_enabled"]))
                email_enabled = st.checkbox("Email Notifications (future SMTP integration — disabled)", value=bool(s["email_notifications_enabled"]), disabled=True)
                st.caption("Active UI Theme: Executive Light-Industrial (Deep Navy #062849 · Safety Orange #F97316 · Porcelain #F4F7FB)")

            if st.form_submit_button("Save Detection & Alert Settings", type="primary", disabled=demo):
                updates = {
                    "abnormal_threshold": float(threshold),
                    "smoothing_window": int(smoothing),
                    "silence_rms_threshold": float(silence_rms),
                    "alert_cooldown_sec": int(cooldown),
                    "alerts_enabled": bool(alerts_enabled),
                    "email_notifications_enabled": bool(email_enabled),
                }
                errors = []
                for k, v in updates.items():
                    ok, msg = update_setting(k, v)
                    if not ok:
                        errors.append(msg)
                if errors:
                    st.error(" · ".join(errors))
                else:
                    st.toast("Detection & alert settings saved.")
                    st.success("Detection and alert preferences saved.")

    with tab_system:
        # Never expose secrets or raw credentials
        db_display = "SQLite (local file)" if config.database_url.startswith("sqlite") else "Configured remote database"
        st.markdown(
            f"""
            <div class="mg-card">
              <div class="mg-section-title" style="margin-top:0;">Runtime Paths & Storage</div>
              <div style="font-size:0.86rem;color:#334155;line-height:1.9;">
                <strong>Environment:</strong> {config.app_env}<br/>
                <strong>Database Backend:</strong> {db_display}<br/>
                <strong>Models Directory:</strong> <code>{config.models_dir.name}/</code><br/>
                <strong>Uploads Directory:</strong> <code>{config.uploads_dir.name}/</code><br/>
                <strong>Reports Directory:</strong> <code>{config.reports_dir.name}/</code><br/>
                <strong>Dataset Directory:</strong> <code>{config.dataset_dir.name}/</code><br/>
                <strong>API Base URL:</strong> <code>{config.api_base_url}</code>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        retain = st.checkbox("Retain uploaded WAV audio files on disk for later report playback", value=bool(s.get("retain_uploaded_audio", True)))
        if st.button("Update Retention Setting", disabled=demo):
            update_setting("retain_uploaded_audio", bool(retain))
            st.success("Retention setting updated.")

        if st.button("Rescan Model Registry & Clear Cache", type="primary", disabled=demo):
            clear_model_cache()
            found = register_disk_models()
            sync_category_statuses()
            st.toast(f"Registry rescanned: {len(found)} valid model(s).")
            st.success(f"Model registry rescanned. Active valid artifacts registered: {len(found)}.")

    with tab_about:
        st.markdown(
            f"""
            <div class="mg-card">
              <h3 style="margin:0 0 6px 0;color:#062849;">{config.app_name}</h3>
              <div style="font-size:0.9rem;color:#ea580c;font-weight:600;margin-bottom:12px;">{config.tagline}</div>
              <p style="font-size:0.87rem;color:#334155;line-height:1.6;">
                MachineGuard AI is a predictive-maintenance acoustic monitoring platform combining
                validated WAV audio upload diagnostics, real-time WebRTC microphone screening,
                category-specific scikit-learn model registries, leak-free evaluation pipelines,
                SQLite persistence, alert deduplication, and downloadable PDF/CSV reporting.
              </p>
              <div style="font-size:0.82rem;color:#475569;line-height:1.8;">
                <strong>Version:</strong> 1.2.0<br/>
                <strong>Stack:</strong> Python · Streamlit · FastAPI · Librosa · SoundFile · Scikit-learn · SQLAlchemy · Plotly · WebRTC<br/>
                <strong>Safety Notice:</strong> Acoustic screening does not replace certified mechanical inspection or LOTO safety rules.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    render_disclaimer()
