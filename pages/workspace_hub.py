"""Page: Project Workspace Hub — executive mode switcher, live fleet summary, and cached exports."""

from __future__ import annotations

import base64
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.ui_components import (
    PLOTLY_CONFIG,
    _base_plotly_layout,
    cached_fleet_pdf,
    cached_project_zip,
    db_export_signature,
    fmt_confidence,
    fmt_timestamp,
    navigate_to,
    render_disclaimer,
    render_empty_state,
    render_kpi_card,
    status_badge,
    svg_icon,
)
from src.workspace_data import active_owner_id, is_demo_mode, ws_alerts, ws_metrics

_FULL_LOGO = Path(__file__).resolve().parent.parent / "assets" / "logo_full_transparent.png"


@st.cache_data(show_spinner=False)
def _full_logo_uri() -> str:
    if _FULL_LOGO.exists():
        b64 = base64.b64encode(_FULL_LOGO.read_bytes()).decode("ascii")
        return f"data:image/png;base64,{b64}"
    return ""


def render() -> None:
    demo = is_demo_mode()
    owner_id = active_owner_id()
    metrics = ws_metrics()
    export_sig = db_export_signature(metrics, scope_key="demo" if demo else f"user:{owner_id}")
    logo_uri = _full_logo_uri()
    logo_img = (
        f'<img src="{logo_uri}" alt="MachineGuard AI" style="max-height:112px;width:auto;margin-bottom:8px;" />'
        if logo_uri
        else ""
    )

    # Hero Mode Selector (preserved brand design)
    st.markdown(
        f"""
        <div class="mg-hub-hero mg-fade-in">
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
            <div class="mg-hub-card mg-fade-in">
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
            <div class="mg-hub-card mg-fade-in">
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
            <div class="mg-hub-card mg-fade-in">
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

    # Quick Action Shortcuts
    st.markdown('<div class="mg-section-title">Quick Shortcuts</div>', unsafe_allow_html=True)
    ex1, ex2, ex3, ex4, ex5 = st.columns(5)
    with ex1:
        if st.button("Dashboard", use_container_width=True, key="hub_go_dash"):
            navigate_to("dashboard")
    with ex2:
        if st.button("Categories", use_container_width=True, key="hub_go_cats"):
            navigate_to("machine_categories")
    with ex3:
        if st.button("Add Machine", use_container_width=True, key="hub_go_add"):
            navigate_to("machine_management", open_add_machine=True)
    with ex4:
        if st.session_state.get("_hub_pdf_ready_sig") != export_sig:
            if st.button("Prepare PDF", use_container_width=True, key="hub_prep_pdf"):
                st.session_state["_hub_pdf_ready_sig"] = export_sig
                st.rerun()
        else:
            st.download_button(
                "Download PDF",
                data=cached_fleet_pdf(export_sig, owner_user_id=owner_id, is_demo=demo),
                file_name="machineguard_demo_report.pdf" if demo else "machineguard_fleet_report.pdf",
                mime="application/pdf",
                use_container_width=True,
                key="hub_dl_pdf",
            )
    with ex5:
        if st.session_state.get("_hub_zip_ready_sig") != export_sig:
            if st.button("Prepare .zip", use_container_width=True, key="hub_prep_zip"):
                st.session_state["_hub_zip_ready_sig"] = export_sig
                st.rerun()
        else:
            st.download_button(
                "Download .zip",
                data=cached_project_zip(export_sig, owner_user_id=owner_id, is_demo=demo),
                file_name="machineguard_demo_bundle.zip" if demo else "machineguard_project_bundle.zip",
                mime="application/zip",
                use_container_width=True,
                key="hub_dl_zip",
            )

    # Live Fleet Overview (strictly real SQLite database metrics or isolated demo sample)
    overview_title = "Sample Fleet Overview (Demo Data)" if demo else "Live Fleet Overview"
    st.markdown(f'<div class="mg-section-title">{overview_title}</div>', unsafe_allow_html=True)
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    with k1:
        render_kpi_card("Machines", metrics["total_machines"], "Registered assets", "server", "cyan")
    with k2:
        render_kpi_card("Monitored", metrics["monitored_machines"], "Active sessions", "mic", "cyan")
    with k3:
        render_kpi_card("Normal", metrics["normal_machines"], "Healthy status", "check-circle", "green")
    with k4:
        render_kpi_card(
            "Abnormal",
            metrics["abnormal_machines"],
            "Needs inspection",
            "alert-triangle",
            "red" if metrics["abnormal_machines"] > 0 else "green",
        )
    with k5:
        render_kpi_card("Detections", metrics["total_detections"], "Logged records", "activity", "orange")
    with k6:
        render_kpi_card(
            "Open Alerts",
            metrics["unresolved_alerts"],
            "Unresolved",
            "shield",
            "red" if metrics["unresolved_alerts"] > 0 else "green",
        )

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

    # Machine Health Summary & Category Distribution
    hl, hr = st.columns([1.0, 1.3], gap="medium")
    with hl:
        total_m = metrics["total_machines"]
        normal_m = metrics["normal_machines"]
        abnormal_m = metrics["abnormal_machines"]
        unknown_m = max(0, total_m - normal_m - abnormal_m)
        if total_m > 0:
            n_pct = round(normal_m / total_m * 100, 1)
            a_pct = round(abnormal_m / total_m * 100, 1)
            u_pct = max(0.0, round(100.0 - n_pct - a_pct, 1))
            st.markdown(
                f"""
                <div class="mg-card mg-fade-in" style="border-left:4px solid #062849;">
                  <div style="font-size:0.74rem;text-transform:uppercase;letter-spacing:0.06em;color:#475569;font-weight:700;">Machine Health Summary</div>
                  <div style="font-size:1.15rem;font-weight:800;color:#062849;margin-top:6px;">
                    {n_pct:.0f}% Normal &nbsp;·&nbsp; <span style="color:{'#dc2626' if abnormal_m else '#475569'};">{a_pct:.0f}% Abnormal</span>
                  </div>
                  <div class="mg-health-track">
                    <div class="mg-health-seg" style="width:{n_pct}%;background:#059669;" title="Normal: {normal_m}"></div>
                    <div class="mg-health-seg" style="width:{a_pct}%;background:#dc2626;" title="Abnormal: {abnormal_m}"></div>
                    <div class="mg-health-seg" style="width:{u_pct}%;background:#94a3b8;" title="Not yet screened: {unknown_m}"></div>
                  </div>
                  <div style="display:flex;gap:14px;flex-wrap:wrap;font-size:0.78rem;color:#475569;">
                    <span><strong style="color:#059669;">{normal_m}</strong> Normal</span>
                    <span><strong style="color:#dc2626;">{abnormal_m}</strong> Abnormal</span>
                    <span><strong style="color:#64748b;">{unknown_m}</strong> Unscreened</span>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            render_empty_state(
                "No Machines Registered Yet",
                "Register your first machine in Machine Management to track real-time health status ratios here. No placeholder metrics are shown.",
            )

    with hr:
        cat_dist = metrics["category_distribution"]
        if cat_dist:
            fig = go.Figure(
                data=[
                    go.Bar(
                        x=list(cat_dist.keys()),
                        y=list(cat_dist.values()),
                        marker_color="#062849",
                        hovertemplate="%{x}: <b>%{y}</b> machine(s)<extra></extra>",
                    )
                ]
            )
            layout = _base_plotly_layout("Category Distribution (Registered Machines)", height=225)
            layout["yaxis"]["title"] = "Machines"
            layout["yaxis"]["dtick"] = 1
            fig.update_layout(**layout)
            st.plotly_chart(fig, use_container_width=True, config=PLOTLY_CONFIG)
        else:
            render_empty_state(
                "No Category Distribution Yet",
                "Add machines across any of the 12+ categories to populate the live fleet distribution chart.",
            )

    # Recent Detection Activity & Recent Alerts
    al, ar = st.columns([1.35, 1.0], gap="medium")
    with al:
        st.markdown('<div class="mg-section-title">Recent Detection Activity</div>', unsafe_allow_html=True)
        recent = metrics["recent_activity"]
        if recent:
            rows = [
                {
                    "ID": r["detection_code"],
                    "Timestamp": fmt_timestamp(r["timestamp"]),
                    "Machine": r["machine_code"],
                    "Category": r["category_name"],
                    "Mode": r["detection_mode"].title(),
                    "Result": r["prediction"],
                    "Score": fmt_confidence(r["confidence"], r["confidence_is_calibrated"]),
                }
                for r in recent[:6]
            ]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            if st.button("View Full Detection History", use_container_width=True, key="hub_go_hist"):
                navigate_to("detection_history")
        else:
            render_empty_state(
                "No Recent Detections",
                "Upload a WAV file or start a live WebRTC monitoring session to log real detection records.",
            )

    with ar:
        st.markdown('<div class="mg-section-title">Recent Active Alerts</div>', unsafe_allow_html=True)
        open_alerts = ws_alerts(status="Unresolved", limit=4)
        if open_alerts:
            for a in open_alerts:
                st.markdown(
                    f"""
                    <div class="mg-card mg-fade-in" style="padding:12px 15px;margin-bottom:10px;border-left:3px solid {'#dc2626' if a['severity'] == 'Critical' else '#f97316'};">
                      <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;">
                        <strong style="font-size:0.86rem;color:#062849;">{a['machine_code']}</strong>
                        {status_badge(a['severity'])}
                      </div>
                      <div style="font-size:0.81rem;color:#334155;margin-top:4px;">{a['title']}</div>
                      <div style="font-size:0.73rem;color:#64748b;margin-top:3px;">{fmt_timestamp(a['created_at'])} · {a['category_name']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            if st.button("Open Alerts Center", use_container_width=True, key="hub_go_alerts"):
                navigate_to("alerts")
        else:
            render_empty_state(
                "No Active Alerts",
                "All monitored systems are clear of unresolved abnormality alerts.",
            )

    render_disclaimer()
