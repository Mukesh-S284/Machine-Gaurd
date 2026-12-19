"""MachineGuard AI — Streamlit main entry point with custom dark industrial sidebar navigation."""

from __future__ import annotations

import streamlit as st

import base64
from pathlib import Path

_LOGO_PATH = Path(__file__).resolve().parent / "assets" / "logo.png"
_FAVICON_PATH = Path(__file__).resolve().parent / "assets" / "favicon.ico"

st.set_page_config(
    page_title="MachineGuard AI — Industrial Fault Detection",
    page_icon=str(_LOGO_PATH) if _LOGO_PATH.exists() else (str(_FAVICON_PATH) if _FAVICON_PATH.exists() else None),
    layout="wide",
    initial_sidebar_state="expanded",
)

from pages import (  # noqa: E402
    ai_copilot,
    alerts,
    dashboard,
    detection_history,
    detection_results,
    machine_categories,
    machine_management,
    model_performance,
    realtime_monitoring,
    settings,
    upload_detection,
    workspace_hub,
)
from src.config import config, configure_logging  # noqa: E402
from src.database import get_dashboard_metrics, init_db, list_alerts, list_detections, list_machines, list_model_evaluations  # noqa: E402
from src.floating_assistant import render_floating_assistant  # noqa: E402
from src.model_registry import register_disk_models  # noqa: E402
from src.report_generator import generate_detections_csv, generate_fleet_summary_pdf, generate_project_bundle_zip  # noqa: E402
from src.ui_components import inject_css, svg_icon  # noqa: E402

configure_logging()


@st.cache_resource
def _bootstrap() -> bool:
    init_db()
    register_disk_models()
    return True


_bootstrap()
inject_css()

NAV_GROUPS: list[tuple[str, list[tuple[str, str, object]]]] = [
    (
        "Overview",
        [
            ("workspace_hub", "Workspace Hub", workspace_hub.render),
            ("dashboard", "Dashboard", dashboard.render),
            ("machine_categories", "Machine Categories", machine_categories.render),
        ],
    ),
    (
        "Detection & AI",
        [
            ("ai_copilot", "AI Copilot", ai_copilot.render),
            ("upload_detection", "Audio Upload", upload_detection.render),
            ("realtime_monitoring", "Live Monitoring", realtime_monitoring.render),
        ],
    ),
    (
        "Diagnostics",
        [
            ("detection_results", "Detection Results", detection_results.render),
            ("detection_history", "Detection History", detection_history.render),
            ("alerts", "Alerts", alerts.render),
        ],
    ),
    (
        "Operations",
        [
            ("machine_management", "Machine Management", machine_management.render),
            ("model_performance", "Model Performance", model_performance.render),
            ("settings", "Settings", settings.render),
        ],
    ),
]

PAGE_DISPATCH = {key: fn for _grp, items in NAV_GROUPS for key, _label, fn in items}

if "current_page" not in st.session_state or st.session_state["current_page"] not in PAGE_DISPATCH:
    st.session_state["current_page"] = "workspace_hub"

metrics = get_dashboard_metrics()

def _logo_data_uri() -> str:
    if _LOGO_PATH.exists():
        b64 = base64.b64encode(_LOGO_PATH.read_bytes()).decode("ascii")
        return f"data:image/png;base64,{b64}"
    return ""


with st.sidebar:
    logo_uri = _logo_data_uri()
    brand_mark_html = (
        f'<div class="mg-brand-logo-wrap"><img src="{logo_uri}" alt="MachineGuard AI" /></div>'
        if logo_uri
        else f'<div class="mg-brand-logo-wrap">{svg_icon("shield", "#062849", 22)}</div>'
    )
    st.markdown(
        f"""
        <div class="mg-brand">
          {brand_mark_html}
          <div>
            <div class="mg-brand-name">MachineGuard <span>AI</span></div>
            <div class="mg-brand-sub">Industrial Acoustic AI</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    for group_name, items in NAV_GROUPS:
        st.markdown(f'<div class="mg-nav-group">{group_name}</div>', unsafe_allow_html=True)
        for key, label, _fn in items:
            badge = f" ({metrics['unresolved_alerts']})" if key == "alerts" and metrics["unresolved_alerts"] > 0 else ""
            is_active = st.session_state["current_page"] == key
            if st.button(
                f"{label}{badge}",
                key=f"nav_{key}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                if key == "machine_categories":
                    st.session_state.pop("selected_category_slug", None)
                st.session_state["current_page"] = key
                st.rerun()

    st.markdown('<div class="mg-nav-group">Project Actions</div>', unsafe_allow_html=True)
    with st.expander("Exports & Bundle", expanded=False):
        st.download_button(
            "Export PDF Report",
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
            key="sb_export_pdf",
        )
        st.download_button(
            "Export Project (.zip)",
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
            key="sb_export_zip",
        )
        st.download_button(
            "Download CSV Log",
            data=generate_detections_csv(list_detections(limit=2000)),
            file_name="machineguard_detections.csv",
            mime="text/csv",
            use_container_width=True,
            key="sb_export_csv",
        )

    st.markdown(
        f"""
        <div style="margin-top:12px;padding:12px;border-radius:10px;background:rgba(255,255,255,0.07);border:1px solid rgba(255,255,255,0.16);font-size:0.76rem;color:#cbd5e1;line-height:1.7;">
          <div style="font-weight:700;color:#ffffff;margin-bottom:4px;">System Telemetry</div>
          Machines Registered: <strong style="color:#ffffff;">{metrics['total_machines']}</strong><br/>
          Models Ready: <strong style="color:{'#34d399' if metrics['models_available'] > 0 else '#fbbf24'};">{metrics['models_available']}/{metrics['total_categories']}</strong><br/>
          Open Alerts: <strong style="color:{'#f87171' if metrics['unresolved_alerts'] > 0 else '#34d399'};">{metrics['unresolved_alerts']}</strong>
        </div>
        """,
        unsafe_allow_html=True,
    )

PAGE_DISPATCH[st.session_state["current_page"]]()
render_floating_assistant()
