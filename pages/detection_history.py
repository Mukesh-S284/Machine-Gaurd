"""Page 6: Detection History — searchable, filterable, sortable historical log with CSV export."""

from __future__ import annotations

from datetime import datetime, time, timezone

import pandas as pd
import streamlit as st

from src.workspace_data import is_demo_mode, ws_categories, ws_detections, ws_machines
from src.report_generator import generate_detections_csv
from src.ui_components import (
    fmt_confidence,
    fmt_timestamp,
    navigate_to,
    render_disclaimer,
    render_empty_state,
    render_page_header,
)


def render() -> None:
    render_page_header(
        "Detection History",
        "Complete audit trail of offline upload analyses and real-time monitoring events stored in SQLite.",
    )

    demo = is_demo_mode()
    categories = ws_categories()
    machines = ws_machines()
    cat_map = {"": "All Categories", **{c["slug"]: c["name"] for c in categories}}
    mach_map = {0: "All Machines", **{m["id"]: f"{m['machine_code']} — {m['name']}" for m in machines}}

    with st.expander("Search & Filter Controls", expanded=True):
        f1, f2, f3, f4 = st.columns(4)
        with f1:
            search = st.text_input("Search", placeholder="ID, machine, prediction...")
        with f2:
            cat_filter = st.selectbox("Category", options=list(cat_map.keys()), format_func=lambda k: cat_map[k])
        with f3:
            mach_filter = st.selectbox("Machine", options=list(mach_map.keys()), format_func=lambda k: mach_map[k])
        with f4:
            mode_filter = st.selectbox("Detection Mode", options=["", "upload", "realtime"], format_func=lambda k: "All Modes" if not k else k.title())

        d1, d2, d3, d4 = st.columns(4)
        with d1:
            pred_filter = st.selectbox("Result", options=["", "Normal", "Abnormal", "Model Unavailable"], format_func=lambda k: "All Results" if not k else k)
        with d2:
            start_day = st.date_input("Start Date (optional)", value=None, format="YYYY-MM-DD")
        with d3:
            end_day = st.date_input("End Date (optional)", value=None, format="YYYY-MM-DD")
        with d4:
            sort_choice = st.selectbox("Sort By", options=["Newest First", "Oldest First", "Highest Score", "Lowest Score"])

    start_dt = datetime.combine(start_day, time.min, tzinfo=timezone.utc) if start_day else None
    end_dt = datetime.combine(end_day, time.max, tzinfo=timezone.utc) if end_day else None

    records = ws_detections(
        category_slug=cat_filter or None,
        machine_id=mach_filter if mach_filter != 0 else None,
        detection_mode=mode_filter or None,
        prediction=pred_filter or None,
        start_date=start_dt,
        end_date=end_dt,
        search=search or None,
        limit=1000,
    )

    if sort_choice == "Oldest First":
        records.sort(key=lambda r: str(r["timestamp"]))
    elif sort_choice == "Highest Score":
        records.sort(key=lambda r: (r["confidence"] if r["confidence"] is not None else -1.0), reverse=True)
    elif sort_choice == "Lowest Score":
        records.sort(key=lambda r: (r["confidence"] if r["confidence"] is not None else 999.0))

    if not records:
        render_empty_state(
            "No Matching Detection Records",
            "No detections match the current filters or the database has no recorded analyses yet.",
        )
        if demo:
            st.info("Showing simulated sample detection records for demonstration. Sign in with a personal account to record real analyses.")
        render_disclaimer()
        return

    top_l, top_r = st.columns([3, 1])
    with top_l:
        st.caption(f"Showing **{len(records)}** recorded detection(s).")
    with top_r:
        st.download_button(
            "Export Filtered CSV",
            data=generate_detections_csv(records),
            file_name="machineguard_detection_history.csv",
            mime="text/csv",
            use_container_width=True,
        )

    rows = [
        {
            "Detection ID": r["detection_code"],
            "Date & Time": fmt_timestamp(r["timestamp"]),
            "Machine Name": f"{r['machine_code']} — {r['machine_name']}",
            "Category": r["category_name"],
            "Mode": r["detection_mode"].title(),
            "Result": r["prediction"],
            "Confidence": fmt_confidence(r["confidence"], r["confidence_is_calibrated"]),
            "Alert Status": r.get("alert_status", "None"),
        }
        for r in records
    ]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    ic1, ic2 = st.columns([3, 1])
    with ic1:
        selected_code = st.selectbox("Select record to view full diagnostic report", options=[r["detection_code"] for r in records])
    with ic2:
        st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
        if st.button("View Full Report", type="primary", use_container_width=True):
            target = next((r for r in records if r["detection_code"] == selected_code), None)
            if target:
                navigate_to("detection_results", selected_detection_id=target["id"])

    if demo:
        st.info("Showing simulated sample detection records for demonstration. Sign in with a personal account to record real analyses.")
    render_disclaimer()
