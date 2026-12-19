"""Page: Project Workspace Hub — Crewlyze-inspired executive mode switcher and project actions."""

from __future__ import annotations

import streamlit as st

from src.database import get_dashboard_metrics, list_alerts, list_detections, list_machines, list_model_evaluations
from src.report_generator import generate_fleet_summary_pdf, generate_project_bundle_zip
from src.ui_components import navigate_to, render_disclaimer, svg_icon


def render() -> None:
    metrics = get_dashboard_metrics()
    st.markdown(
        f"""
        <div style="text-align:center;padding:18px 12px 10px 12px;">
          <div style="display:inline-flex;align-items:center;gap:8px;padding:5px 14px;border-radius:999px;background:rgba(16,185,129,0.12);border:1px solid rgba(16,185,129,0.34);color:#34d399;font-size:0.75rem;font-weight:700;letter-spacing:0.04em;text-transform:uppercase;margin-bottom:14px;">
            <span class="mg-badge-dot"></span>{metrics['models_available']} / {metrics['total_categories']} Category Models Ready
          </div>
          <h1 style="font-size:2.1rem;font-weight:800;color:#f8fafc;margin:0;letter-spacing:-0.025em;">Choose Your Workspace Mode</h1>
          <p style="font-size:0.98rem;color:#94a3b8;max-width:650px;margin:10px auto 26px auto;line-height:1.5;">
            Select how you want to inspect machines, stream live acoustic sensors, or interrogate your fleet telemetry with the AI Maintenance Copilot. Switch modes anytime from the sidebar.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        st.markdown(
            f"""
            <div class="mg-hub-card">
              <div>
                <div class="mg-hub-icon" style="background:rgba(16,185,129,0.14);border:1px solid rgba(16,185,129,0.35);">
                  {svg_icon("activity", "#34d399", 26)}
                </div>
                <h3 class="mg-hub-title">Offline Audio Analysis</h3>
                <p class="mg-hub-desc">
                  Upload recorded WAV machine audio to validate metadata, inspect waveforms and STFT spectrograms, run category-specific ML inference, and download PDF diagnostic reports.
                </p>
              </div>
              <div class="mg-hub-meta">11-step validated pipeline · PDF &amp; CSV export</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Open Audio Lab", type="primary", use_container_width=True, key="hub_upload"):
            navigate_to("upload_detection")

    with c2:
        st.markdown(
            f"""
            <div class="mg-hub-card">
              <div>
                <div class="mg-hub-icon" style="background:rgba(56,189,248,0.14);border:1px solid rgba(56,189,248,0.35);">
                  {svg_icon("mic", "#38bdf8", 26)}
                </div>
                <h3 class="mg-hub-title">Live Acoustic Monitor</h3>
                <p class="mg-hub-desc">
                  Connect a browser microphone via WebRTC for continuous real-time machine screening with ring-buffered audio, prediction smoothing, silence guards, and cooldown-gated alerts.
                </p>
              </div>
              <div class="mg-hub-meta">WebRTC streaming · Thread-safe engine</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Open Live Monitor", use_container_width=True, key="hub_live"):
            navigate_to("realtime_monitoring")

    with c3:
        st.markdown(
            f"""
            <div class="mg-hub-card">
              <div>
                <div class="mg-hub-icon" style="background:rgba(245,158,11,0.14);border:1px solid rgba(245,158,11,0.35);">
                  {svg_icon("bot", "#fbbf24", 26)}
                </div>
                <h3 class="mg-hub-title">AI Maintenance Copilot</h3>
                <p class="mg-hub-desc">
                  Ask real-time questions about fleet health, compare trained algorithms, trigger slash commands, generate custom FFT/waveform/metric charts, and download PNGs in one click.
                </p>
              </div>
              <div class="mg-hub-meta">Local SQL + optional LLM · 1-click PNG charts</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Open AI Copilot", use_container_width=True, key="hub_copilot"):
            navigate_to("ai_copilot")

    st.markdown("<div style='height:20px;'></div>", unsafe_allow_html=True)

    # Quick stats & project exports strip
    st.markdown(
        f"""
        <div class="mg-card" style="padding:18px 22px;">
          <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:14px;">
            <div>
              <div style="font-size:0.75rem;text-transform:uppercase;letter-spacing:0.06em;color:#64748b;font-weight:700;">Workspace Snapshot</div>
              <div style="font-size:0.94rem;color:#e2e8f0;margin-top:4px;">
                <strong>{metrics['total_machines']}</strong> machines &nbsp;·&nbsp;
                <strong>{metrics['total_detections']}</strong> detections &nbsp;·&nbsp;
                <strong>{metrics['unresolved_alerts']}</strong> open alerts &nbsp;·&nbsp;
                <strong>{metrics['models_available']}/{metrics['total_categories']}</strong> models ready
              </div>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    ex1, ex2, ex3, ex4 = st.columns(4)
    with ex1:
        if st.button("Dashboard", use_container_width=True):
            navigate_to("dashboard")
    with ex2:
        if st.button("Categories", use_container_width=True):
            navigate_to("machine_categories")
    with ex3:
        st.download_button(
            "Fleet PDF",
            data=generate_fleet_summary_pdf(
                metrics=metrics,
                machines=list_machines(),
                alerts=list_alerts(limit=500),
                evaluations=list_model_evaluations(),
                detections=list_detections(limit=500),
            ),
            file_name="machineguard_fleet_report.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
    with ex4:
        st.download_button(
            "Export .zip",
            data=generate_project_bundle_zip(
                metrics=metrics,
                machines=list_machines(),
                detections=list_detections(limit=2000),
                alerts=list_alerts(limit=1000),
                evaluations=list_model_evaluations(),
            ),
            file_name="machineguard_project_bundle.zip",
            mime="application/zip",
            use_container_width=True,
        )

    render_disclaimer()
