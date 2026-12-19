"""Page 1: Dashboard / Home — real database metrics, health overview, and quick actions."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.workspace_data import is_demo_mode, ws_alerts, ws_metrics
from src.ui_components import (
    PLOTLY_CONFIG,
    _base_plotly_layout,
    fmt_confidence,
    fmt_timestamp,
    navigate_to,
    render_disclaimer,
    render_empty_state,
    render_kpi_card,
    render_page_header,
    status_badge,
)


def render() -> None:
    demo = is_demo_mode()
    metrics = ws_metrics()
    render_page_header(
        "Operations Dashboard" + (" — Sample Demo Data" if demo else ""),
        (
            "Interactive demonstration showing sample machines, simulated detections, and alert triage. Real user records remain untouched."
            if demo
            else "Real-time overview of registered industrial assets, acoustic detections, and active maintenance alerts."
        ),
        badge_text=f"{metrics['models_available']} / {metrics['total_categories']} Models Ready",
        badge_tone="green" if metrics["models_available"] > 0 else "amber",
    )

    # Quick Actions
    st.markdown('<div class="mg-section-title" style="margin-top:0;">Quick Actions</div>', unsafe_allow_html=True)
    qa1, qa2, qa3, qa4 = st.columns(4)
    with qa1:
        if st.button("Upload Audio", type="primary", use_container_width=True):
            navigate_to("upload_detection")
    with qa2:
        if st.button("Live Monitor", use_container_width=True):
            navigate_to("realtime_monitoring")
    with qa3:
        if st.button("Add Machine", use_container_width=True):
            navigate_to("machine_management", open_add_machine=True)
    with qa4:
        if st.button("History", use_container_width=True):
            navigate_to("detection_history")

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

    # KPI Row 1
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Total Machines",
            metrics["total_machines"],
            f"Across {metrics['total_categories']} categories",
            "server",
            "cyan",
        )
    with c2:
        render_kpi_card(
            "Monitored",
            metrics["monitored_machines"],
            "Active live sessions",
            "mic",
            "cyan",
        )
    with c3:
        render_kpi_card(
            "Normal",
            metrics["normal_machines"],
            "Latest screening OK",
            "check-circle",
            "green",
        )
    with c4:
        render_kpi_card(
            "Abnormal",
            metrics["abnormal_machines"],
            "Need inspection",
            "alert-triangle",
            "red" if metrics["abnormal_machines"] > 0 else "green",
        )

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

    # KPI Row 2
    c5, c6, c7, c8 = st.columns(4)
    with c5:
        render_kpi_card(
            "Detections",
            metrics["total_detections"],
            "Stored records",
            "activity",
            "cyan",
        )
    with c6:
        render_kpi_card(
            "Fault Alerts",
            metrics["total_alerts"],
            "All anomaly alerts",
            "shield",
            "amber" if metrics["total_alerts"] > 0 else "cyan",
        )
    with c7:
        render_kpi_card(
            "Open Alerts",
            metrics["unresolved_alerts"],
            "Awaiting action",
            "alert-triangle",
            "red" if metrics["unresolved_alerts"] > 0 else "green",
        )
    with c8:
        render_kpi_card(
            "Models Ready",
            f"{metrics['models_available']}/{metrics['total_categories']}",
            "Inference ready",
            "layers",
            "green" if metrics["models_available"] > 0 else "amber",
        )

    # Getting started banner when workspace DB is brand new
    if metrics["total_machines"] == 0 and metrics["total_detections"] == 0:
        render_empty_state(
            "Welcome to MachineGuard AI",
            "Your monitoring database is currently empty — no fabricated assets or synthetic detections are displayed. "
            "Start by registering a machine in Machine Management, checking category model availability under Machine Categories, "
            "and uploading a WAV recording for analysis.",
        )

    # Analytics Charts
    st.markdown('<div class="mg-section-title">Fleet & Detection Analytics</div>', unsafe_allow_html=True)
    ch1, ch2 = st.columns(2)

    with ch1:
        cat_dist = metrics["category_distribution"]
        if cat_dist:
            fig = go.Figure(
                data=[
                    go.Bar(
                        x=list(cat_dist.keys()),
                        y=list(cat_dist.values()),
                        marker_color="#062849",
                        marker_line_width=0,
                        hovertemplate="%{x}: <b>%{y}</b> machine(s)<extra></extra>",
                    )
                ]
            )
            layout = _base_plotly_layout("Registered Machines by Category", height=300)
            layout["yaxis"]["title"] = "Machines"
            layout["yaxis"]["dtick"] = 1
            fig.update_layout(**layout)
            st.plotly_chart(fig, use_container_width=True, config=PLOTLY_CONFIG)
        else:
            render_empty_state("No Category Distribution Yet", "Register industrial machines to populate the fleet distribution chart.")

    with ch2:
        pred_dist = metrics["prediction_distribution"]
        if pred_dist:
            color_map = {"Normal": "#10b981", "Abnormal": "#ef4444", "Model Unavailable": "#f59e0b"}
            labels = list(pred_dist.keys())
            values = list(pred_dist.values())
            fig = go.Figure(
                data=[
                    go.Pie(
                        labels=labels,
                        values=values,
                        hole=0.58,
                        marker={"colors": [color_map.get(l, "#64748b") for l in labels]},
                        textinfo="label+value",
                    )
                ]
            )
            layout = _base_plotly_layout("Detection Outcomes Breakdown", height=300)
            fig.update_layout(**layout)
            st.plotly_chart(fig, use_container_width=True, config=PLOTLY_CONFIG)
        else:
            render_empty_state("No Detection Statistics Yet", "Run an audio upload analysis or real-time monitoring session to record detection outcomes.")

    daily = metrics["daily_detections"]
    if daily:
        days = sorted(daily.keys())
        fig_t = go.Figure()
        fig_t.add_trace(go.Bar(name="Normal", x=days, y=[daily[d]["Normal"] for d in days], marker_color="#10b981"))
        fig_t.add_trace(go.Bar(name="Abnormal", x=days, y=[daily[d]["Abnormal"] for d in days], marker_color="#ef4444"))
        fig_t.add_trace(go.Bar(name="Other / Unavailable", x=days, y=[daily[d]["Other"] for d in days], marker_color="#f59e0b"))
        layout_t = _base_plotly_layout("Detection Activity (Last 14 Days)", height=260)
        layout_t["barmode"] = "stack"
        layout_t["yaxis"]["title"] = "Events"
        layout_t["yaxis"]["dtick"] = 1
        fig_t.update_layout(**layout_t)
        st.plotly_chart(fig_t, use_container_width=True, config=PLOTLY_CONFIG)

    # Recent Activity & Unresolved Alerts
    left, right = st.columns([1.45, 1.0])
    with left:
        st.markdown('<div class="mg-section-title">Recent Activity</div>', unsafe_allow_html=True)
        recent = metrics["recent_activity"]
        if recent:
            rows = [
                {
                    "Detection ID": r["detection_code"],
                    "Timestamp": fmt_timestamp(r["timestamp"]),
                    "Machine": f"{r['machine_code']} — {r['machine_name']}",
                    "Category": r["category_name"],
                    "Mode": r["detection_mode"].title(),
                    "Result": r["prediction"],
                    "Score": fmt_confidence(r["confidence"], r["confidence_is_calibrated"]),
                }
                for r in recent
            ]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            chosen_code = st.selectbox(
                "Inspect recent detection report",
                options=[r["detection_code"] for r in recent],
                label_visibility="collapsed",
            )
            if st.button("Open Selected Detection Report"):
                match = next((r for r in recent if r["detection_code"] == chosen_code), None)
                if match:
                    navigate_to("detection_results", selected_detection_id=match["id"])
        else:
            render_empty_state("No Recent Activity", "No detection events have been logged yet.")

    with right:
        st.markdown('<div class="mg-section-title">Active Alerts</div>', unsafe_allow_html=True)
        open_alerts = ws_alerts(status="Unresolved", limit=5)
        if open_alerts:
            for a in open_alerts:
                st.markdown(
                    f"""
                    <div class="mg-card" style="padding:14px 16px;">
                      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
                        <strong style="font-size:0.88rem;color:#062849;">{a['machine_code']}</strong>
                        {status_badge(a['severity'])}
                      </div>
                      <div style="font-size:0.82rem;color:#334155;margin-bottom:4px;">{a['title']}</div>
                      <div style="font-size:0.74rem;color:#64748b;">{fmt_timestamp(a['created_at'])} · {a['category_name']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            if st.button("Manage All Alerts", use_container_width=True):
                navigate_to("alerts")
        else:
            render_empty_state("No Unresolved Alerts", "All monitored systems are clear of unresolved abnormality alerts.")

    render_disclaimer()
