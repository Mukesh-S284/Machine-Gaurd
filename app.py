"""MachineGuard AI — Streamlit entry point with lazy page loading, auth gate, and isolated Demo Mode."""

from __future__ import annotations

import base64
import importlib
from pathlib import Path

import streamlit as st

_LOGO_PATH = Path(__file__).resolve().parent / "assets" / "logo.png"
_FAVICON_PATH = Path(__file__).resolve().parent / "assets" / "favicon.ico"

st.set_page_config(
    page_title="MachineGuard AI — Industrial Fault Detection",
    page_icon=str(_LOGO_PATH) if _LOGO_PATH.exists() else (str(_FAVICON_PATH) if _FAVICON_PATH.exists() else None),
    layout="wide",
    initial_sidebar_state="expanded",
)

from src.auth_ui import (  # noqa: E402
    exit_demo_mode,
    flush_pending_cookie_op,
    logout_and_return_home,
    pop_flash_toast,
    render_demo_banner,
    render_public_shell_css,
    restore_auth_state,
    user_initials,
)
from src.config import configure_logging  # noqa: E402
from src.database import init_db  # noqa: E402
from src.model_registry import register_disk_models  # noqa: E402
from src.ui_components import (  # noqa: E402
    cached_detections_csv,
    cached_fleet_pdf,
    cached_project_zip,
    db_export_signature,
    inject_css,
    svg_icon,
)
from src.workspace_data import active_owner_id, current_user, is_demo_mode, ws_metrics  # noqa: E402

configure_logging()


@st.cache_resource
def _bootstrap() -> bool:
    init_db()
    register_disk_models()
    return True


@st.cache_data(show_spinner=False)
def _logo_data_uri() -> str:
    if _LOGO_PATH.exists():
        b64 = base64.b64encode(_LOGO_PATH.read_bytes()).decode("ascii")
        return f"data:image/png;base64,{b64}"
    return ""


def _render_module(module_name: str) -> None:
    """Lazy-import only the active page so Landing/Login/tabs skip heavy unused audio/ML imports."""
    mod = importlib.import_module(module_name)
    mod.render()


_bootstrap()
inject_css()
flush_pending_cookie_op()
restore_auth_state()
pop_flash_toast()

NAV_GROUPS: list[tuple[str, list[tuple[str, str, str]]]] = [
    (
        "Overview",
        [
            ("workspace_hub", "Workspace Hub", "pages.workspace_hub"),
            ("dashboard", "Dashboard", "pages.dashboard"),
            ("machine_categories", "Machine Categories", "pages.machine_categories"),
        ],
    ),
    (
        "Detection & AI",
        [
            ("ai_copilot", "AI Copilot", "pages.ai_copilot"),
            ("upload_detection", "Audio Upload", "pages.upload_detection"),
            ("realtime_monitoring", "Live Monitoring", "pages.realtime_monitoring"),
        ],
    ),
    (
        "Diagnostics",
        [
            ("detection_results", "Detection Results", "pages.detection_results"),
            ("detection_history", "Detection History", "pages.detection_history"),
            ("alerts", "Alerts", "pages.alerts"),
        ],
    ),
    (
        "Operations",
        [
            ("machine_management", "Machine Management", "pages.machine_management"),
            ("model_performance", "Model Performance", "pages.model_performance"),
            ("settings", "Settings", "pages.settings"),
        ],
    ),
]

PAGE_DISPATCH = {key: mod_name for _grp, items in NAV_GROUPS for key, _label, mod_name in items}
PUBLIC_DISPATCH = {
    "landing": "pages.landing_page",
    "login": "pages.login_page",
    "register": "pages.register_page",
}

# ---------------------------------------------------------------------------
# Strict Access Control Gate — block protected routes without valid session
# ---------------------------------------------------------------------------
auth_mode = st.session_state.get("auth_mode")
requested_qp = st.query_params.get("page")

if auth_mode not in {"user", "demo"}:
    render_public_shell_css()
    if requested_qp in PAGE_DISPATCH:
        st.session_state["public_route"] = "login"
        st.warning("Please sign in or click **Try Demo** to access protected MachineGuard AI pages.")
    elif requested_qp in PUBLIC_DISPATCH:
        st.session_state["public_route"] = requested_qp
    route = st.session_state.get("public_route", "landing")
    if route not in PUBLIC_DISPATCH:
        route = "landing"
        st.session_state["public_route"] = route
    _render_module(PUBLIC_DISPATCH[route])
    st.stop()

# ---------------------------------------------------------------------------
# Authenticated User or Isolated Demo Workspace
# ---------------------------------------------------------------------------
if requested_qp in PAGE_DISPATCH:
    st.session_state["current_page"] = requested_qp
if "current_page" not in st.session_state or st.session_state["current_page"] not in PAGE_DISPATCH:
    st.session_state["current_page"] = "workspace_hub"

demo = is_demo_mode()
owner_id = active_owner_id()
user = current_user() or {"full_name": "Account", "email": ""}
metrics = ws_metrics()
scope_key = "demo" if demo else f"user:{owner_id}"
export_sig = db_export_signature(metrics, scope_key=scope_key)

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
            <div class="mg-brand-sub">{'Demo Sandbox' if demo else 'Industrial Acoustic AI'}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    for group_name, items in NAV_GROUPS:
        st.markdown(f'<div class="mg-nav-group">{group_name}</div>', unsafe_allow_html=True)
        for key, label, _mod_name in items:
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
                st.query_params["page"] = key
                st.rerun()

    st.markdown('<div class="mg-nav-group">Project Actions</div>', unsafe_allow_html=True)
    with st.expander("Exports & Bundle", expanded=False):
        # Lazy generation: never build heavy PDFs/ZIPs during normal page navigation
        if st.session_state.get("_sb_exports_ready_sig") != export_sig:
            if st.button("Prepare Exports", key="sb_prep_exports", use_container_width=True):
                st.session_state["_sb_exports_ready_sig"] = export_sig
                st.rerun()
            st.caption("Generates PDF, ZIP & CSV only on demand for faster browsing.")
        else:
            st.download_button(
                "Export PDF Report",
                data=cached_fleet_pdf(export_sig, owner_user_id=owner_id, is_demo=demo),
                file_name="machineguard_demo_report.pdf" if demo else "machineguard_fleet_report.pdf",
                mime="application/pdf",
                use_container_width=True,
                key="sb_export_pdf",
            )
            st.download_button(
                "Export Project (.zip)",
                data=cached_project_zip(export_sig, owner_user_id=owner_id, is_demo=demo),
                file_name="machineguard_demo_bundle.zip" if demo else "machineguard_project_bundle.zip",
                mime="application/zip",
                use_container_width=True,
                key="sb_export_zip",
            )
            st.download_button(
                "Download CSV Log",
                data=cached_detections_csv(export_sig, owner_user_id=owner_id, is_demo=demo),
                file_name="machineguard_demo_detections.csv" if demo else "machineguard_detections.csv",
                mime="text/csv",
                use_container_width=True,
                key="sb_export_csv",
            )

    st.markdown(
        f"""
        <div style="margin-top:10px;padding:11px 12px;border-radius:10px;background:rgba(255,255,255,0.07);border:1px solid rgba(255,255,255,0.16);font-size:0.75rem;color:#cbd5e1;line-height:1.65;">
          <div style="font-weight:700;color:#ffffff;margin-bottom:3px;">{'Sample Telemetry (Demo)' if demo else 'System Telemetry'}</div>
          Machines: <strong style="color:#ffffff;">{metrics['total_machines']}</strong><br/>
          Models Ready: <strong style="color:{'#34d399' if metrics['models_available'] > 0 else '#fbbf24'};">{metrics['models_available']}/{metrics['total_categories']}</strong><br/>
          Open Alerts: <strong style="color:{'#f87171' if metrics['unresolved_alerts'] > 0 else '#34d399'};">{metrics['unresolved_alerts']}</strong>
        </div>
        """,
        unsafe_allow_html=True,
    )

    initials = user_initials(str(user.get("full_name", "U")))
    st.markdown(
        f"""
        <div class="mg-user-chip">
          <div class="mg-user-avatar">{initials}</div>
          <div style="min-width:0;overflow:hidden;">
            <div style="font-size:0.8rem;font-weight:700;color:#ffffff;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">{user.get('full_name', 'Account')}</div>
            <div style="font-size:0.68rem;color:#bae6fd;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">{'Read-only Demo Session' if demo else user.get('email', '')}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if demo:
        if st.button("Exit Demo", key="sb_exit_demo", use_container_width=True):
            exit_demo_mode()
    else:
        if st.button("Log Out", key="sb_logout", use_container_width=True):
            logout_and_return_home()

render_demo_banner()
_render_module(PAGE_DISPATCH[st.session_state["current_page"]])

from src.floating_assistant import render_floating_assistant  # noqa: E402

render_floating_assistant(owner_user_id=owner_id, is_demo=demo, metrics_override=metrics)
