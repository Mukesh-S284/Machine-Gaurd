"""Page 8: Alerts & Notifications — anomaly alert triage, filtering, and resolution workflow."""

from __future__ import annotations

import streamlit as st

from src.database import resolve_alert
from src.workspace_data import active_owner_id, is_demo_mode, ws_alerts, ws_categories
from src.ui_components import (
    fmt_timestamp,
    navigate_to,
    render_disclaimer,
    render_empty_state,
    render_kpi_card,
    render_page_header,
    status_badge,
)


def render() -> None:
    render_page_header(
        "Alerts & Notifications",
        "Manage confirmed abnormal acoustic detection alerts with cooldown deduplication and resolution tracking.",
    )

    demo = is_demo_mode()
    owner_id = active_owner_id()
    all_alerts = ws_alerts(limit=500)
    open_count = sum(1 for a in all_alerts if a["status"] == "Unresolved")
    crit_count = sum(1 for a in all_alerts if a["severity"] == "Critical" and a["status"] == "Unresolved")
    resolved_count = sum(1 for a in all_alerts if a["status"] == "Resolved")

    k1, k2, k3 = st.columns(3)
    with k1:
        render_kpi_card("Unresolved Alerts", open_count, "Open maintenance notifications", "alert-triangle", "amber" if open_count else "green")
    with k2:
        render_kpi_card("Critical Open", crit_count, "High-priority screening flags", "shield", "red" if crit_count else "green")
    with k3:
        render_kpi_card("Resolved Alerts", resolved_count, "Closed alert records", "check-circle", "green")

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

    categories = ws_categories()
    cat_map = {"": "All Categories", **{c["slug"]: c["name"] for c in categories}}
    fc1, fc2, fc3, fc4 = st.columns(4)
    with fc1:
        search = st.text_input("Search Alerts", placeholder="Alert code, machine ID, text...")
    with fc2:
        status_filter = st.selectbox("Status", options=["", "Unresolved", "Resolved"], format_func=lambda k: "All Statuses" if not k else k)
    with fc3:
        sev_filter = st.selectbox("Severity", options=["", "Critical", "Warning", "Info"], format_func=lambda k: "All Severities" if not k else k)
    with fc4:
        cat_filter = st.selectbox("Category", options=list(cat_map.keys()), format_func=lambda k: cat_map[k])

    alerts = ws_alerts(
        status=status_filter or None,
        severity=sev_filter or None,
        category_slug=cat_filter or None,
        search=search or None,
        limit=300,
    )

    if not alerts:
        render_empty_state(
            "No Alerts Found",
            "No abnormality alerts match your current filters. Alerts are generated automatically when abnormal detections pass the configured cooldown rule.",
        )
        render_disclaimer()
        return

    for alert in alerts:
        st.markdown(
            f"""
            <div class="mg-card">
              <div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:8px;">
                <div>
                  <span style="font-size:0.78rem;color:#64748b;font-weight:600;">{alert['alert_code']} · {fmt_timestamp(alert['created_at'])}</span>
                  <h4 style="margin:4px 0 4px 0;color:#062849;font-size:1.02rem;">{alert['title']}</h4>
                  <div style="font-size:0.84rem;color:#475569;">
                    Machine: <strong>{alert['machine_code']} ({alert['machine_name']})</strong> · Category: {alert['category_name']}
                  </div>
                </div>
                <div style="display:flex;gap:8px;">
                  {status_badge(alert['severity'])}
                  {status_badge(alert['status'])}
                </div>
              </div>
              <p style="font-size:0.86rem;color:#334155;margin:10px 0 6px 0;">{alert['description']}</p>
              <div style="font-size:0.82rem;color:#475569;"><strong>Suggested Inspection:</strong> {alert['suggested_inspection']}</div>
              {f'<div style="font-size:0.8rem;color:#047857;font-weight:600;margin-top:8px;">Resolved {fmt_timestamp(alert["resolved_at"])} — {alert["resolution_notes"] or "Marked resolved."}</div>' if alert["status"] == "Resolved" else ""}
            </div>
            """,
            unsafe_allow_html=True,
        )
        bc1, bc2, bc3 = st.columns([2.2, 1, 1])
        with bc1:
            if alert["status"] != "Resolved":
                notes = st.text_input("Resolution notes", key=f"res_note_{alert['id']}", placeholder="Optional inspection outcome...", label_visibility="collapsed")
            else:
                notes = ""
        with bc2:
            if alert.get("detection_id"):
                if st.button("View Detection", key=f"view_det_{alert['id']}", use_container_width=True):
                    navigate_to("detection_results", selected_detection_id=alert["detection_id"])
        with bc3:
            if alert["status"] != "Resolved":
                if st.button(
                    "Mark Resolved",
                    key=f"resolve_{alert['id']}",
                    type="primary",
                    use_container_width=True,
                    disabled=demo,
                    help="Disabled in Demo Mode — real accounts can resolve and audit alerts." if demo else "Mark this alert resolved.",
                ):
                    resolve_alert(alert["id"], notes, owner_user_id=owner_id)
                    st.toast(f"Alert {alert['alert_code']} resolved.")
                    st.success(f"Alert {alert['alert_code']} marked resolved.")
                    st.rerun()

    st.info("Email and external webhook alert integrations are disabled by default and can be configured in future releases via Settings.")
    render_disclaimer()
