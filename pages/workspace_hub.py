"""Page: Project Workspace Hub — Crewlyze-inspired executive mode switcher and project actions."""

from __future__ import annotations

import base64
from pathlib import Path

import streamlit as st

from src.database import get_dashboard_metrics, list_alerts, list_detections, list_machines, list_model_evaluations
from src.report_generator import generate_fleet_summary_pdf, generate_project_bundle_zip
from src.ui_components import navigate_to, render_disclaimer, svg_icon

_FULL_LOGO = Path(__file__).resolve().parent.parent / "assets" / "logo_full_transparent.png"


def _full_logo_uri() -> str:
    if _FULL_LOGO.exists():
        b64 = base64.b64encode(_FULL_LOGO.read_bytes()).decode("ascii")
        return f"data:image/png;base64,{b64}"
    return ""


def render() -> None:
    metrics = get_dashboard_metrics()
    logo_uri = _full_logo_uri()
    logo_img = f'<img src="{logo_uri}" alt="MachineGuard AI" style="max-height:118px;width:auto;margin-bottom:10px;" />' if logo_uri else ""
    st.markdown(
        f"""
        <div class="mg-hub-hero">
          {logo_img}
          <div style="margin:6px 0 12px 0;">
            <span class="mg-badge mg-badge-green"><span class="mg-badge-dot"></span>{metrics['models_available']} / {metrics['total_categories']} Category Models Ready</span>
          </div>
          <h1 style="font-size:1.85rem;font-weight:800;color:#062849;margin:0;letter-spacing:-0.025em;">Choose Your Workspace Mode</h1>
          <p style="font-size:0.95rem;color:#475569;max-width:650px;margin:8px auto 0 auto;line-height:1.5;">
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
                <div class="mg-hub-icon" style="background:#fff7ed;border:1px solid #fed7aa;">
                  {svg_icon("activity", "#f97316", 24)}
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
                <div class="mg-hub-icon" style="background:#f0f9ff;border:1px solid #bae6fd;">
                  {svg_icon("mic", "#0284c7", 24)}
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
                <div class="mg-hub-icon" style="background:#ecfdf5;border:1px solid #a7f3d0;">
                  {svg_icon("bot", "#059669", 24)}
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

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

    st.markdown(
        f"""
        <div class="mg-card" style="padding:16px 20px;border-left:4px solid #f97316;">
          <div style="font-size:0.74rem;text-transform:uppercase;letter-spacing:0.06em;color:#64748b;font-weight:700;">Workspace Snapshot</div>
          <div style="font-size:0.95rem;color:#062849;margin-top:4px;">
            <strong>{metrics['total_machines']}</strong> machines &nbsp;·&nbsp;
            <strong>{metrics['total_detections']}</strong> detections &nbsp;·&nbsp;
            <strong>{metrics['unresolved_alerts']}</strong> open alerts &nbsp;·&nbsp;
            <strong>{metrics['models_available']}/{metrics['total_categories']}</strong> models ready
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
