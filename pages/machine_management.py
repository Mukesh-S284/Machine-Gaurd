"""Page 9: Machine Management — complete Create, Read, Update, Delete (CRUD) with confirmation dialogs."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import CATEGORY_BY_SLUG, OPERATIONAL_STATUSES
from src.database import (
    create_machine,
    delete_machine,
    update_machine,
)
from src.workspace_data import active_owner_id, is_demo_mode, ws_categories, ws_detections, ws_machines, ws_sessions
from src.model_registry import get_category_model_status
from src.ui_components import (
    fmt_confidence,
    fmt_timestamp,
    navigate_to,
    render_disclaimer,
    render_empty_state,
    render_page_header,
    status_badge,
)


def render() -> None:
    render_page_header(
        "Machine Management",
        "Register, inspect, update, and remove monitored industrial equipment across all 12+ categories.",
    )

    demo = is_demo_mode()
    owner_id = active_owner_id()
    categories = ws_categories()
    cat_slugs = [c["slug"] for c in categories]
    cat_names = {c["slug"]: c["name"] for c in categories}

    open_add = bool(st.session_state.pop("open_add_machine", False))
    tab_labels = ["All Machines", "Register Machine"]
    tabs = st.tabs(tab_labels)
    if open_add:
        st.info("Use the **Register Machine** tab below to add a new industrial machine.")

    # --- TAB 2: REGISTER ---
    with tabs[1]:
        st.markdown('<div class="mg-section-title" style="margin-top:0;">Register New Machine</div>', unsafe_allow_html=True)
        if demo:
            st.warning("Demo Mode is read-only. Create a free account to register, edit, or delete real machines.")
        with st.form("create_machine_form", clear_on_submit=True):
            c1, c2 = st.columns(2)
            with c1:
                machine_code = st.text_input("Machine ID / Code *", placeholder="e.g., MTR-001")
                name = st.text_input("Machine Name *", placeholder="e.g., Main Induction Motor Line 2")
                cat_slug = st.selectbox("Machine Category *", options=cat_slugs, format_func=lambda s: cat_names[s])
                machine_type = st.text_input("Machine Type *", placeholder="e.g., Induction motor")
                location = st.text_input("Location *", value="Plant Floor")
            with c2:
                department = st.text_input("Department", value="Operations")
                manufacturer = st.text_input("Manufacturer (optional)")
                model_number = st.text_input("Model Number (optional)")
                install_date = st.text_input("Installation Date (optional)", placeholder="YYYY-MM-DD")
                op_status = st.selectbox("Operational Status", options=list(OPERATIONAL_STATUSES))
            notes = st.text_area("Notes (optional)", height=80)
            submitted = st.form_submit_button("Register Machine", type="primary", disabled=demo)
            if submitted and not demo:
                try:
                    created = create_machine(
                        machine_code=machine_code,
                        name=name,
                        category_slug=cat_slug,
                        machine_type=machine_type,
                        manufacturer=manufacturer,
                        model_number=model_number,
                        location=location,
                        department=department,
                        installation_date=install_date,
                        operational_status=op_status,
                        notes=notes,
                        owner_user_id=owner_id,
                    )
                    st.toast(f"Registered {created['machine_code']}.")
                    st.success(f"Registered **{created['machine_code']} — {created['name']}** successfully.")
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))

    # --- TAB 1: LIST / VIEW / EDIT / DELETE ---
    with tabs[0]:
        fc1, fc2 = st.columns([2, 1])
        with fc1:
            search = st.text_input("Search machines", placeholder="Filter by ID, name, location, department...")
        with fc2:
            cat_filter = st.selectbox(
                "Filter category",
                options=[""] + cat_slugs,
                format_func=lambda s: "All Categories" if not s else cat_names[s],
            )

        machines = ws_machines(category_slug=cat_filter or None, search=search or None)
        if not machines:
            render_empty_state(
                "No Machines Registered",
                "Open the 'Register Machine' tab to add your first industrial machine asset.",
            )
            render_disclaimer()
            return

        table_rows = [
            {
                "Machine ID": m["machine_code"],
                "Name": m["name"],
                "Category": m["category_name"],
                "Type": m["machine_type"],
                "Location": m["location"],
                "Status": m["operational_status"],
                "Health": m["health_status"],
            }
            for m in machines
        ]
        st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

        st.markdown('<div class="mg-section-title">Inspect, Edit, or Delete Machine</div>', unsafe_allow_html=True)
        m_map = {m["id"]: f"{m['machine_code']} — {m['name']} ({m['category_name']})" for m in machines}
        selected_id = st.selectbox("Select Machine", options=list(m_map.keys()), format_func=lambda i: m_map[i])
        machine = next(m for m in machines if m["id"] == selected_id)
        model_info = get_category_model_status(machine["category_slug"])

        st.markdown(
            f"""
            <div class="mg-card">
              <div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:8px;">
                <div>
                  <strong style="font-size:1.15rem;color:#062849;">{machine['machine_code']} — {machine['name']}</strong>
                  <div style="font-size:0.84rem;color:#475569;margin-top:4px;">
                    {machine['category_name']} · {machine['machine_type']} · {machine['location']} ({machine['department']})
                  </div>
                  <div style="font-size:0.8rem;color:#64748b;margin-top:3px;">
                    Manufacturer: {machine['manufacturer'] or '—'} · Model: {machine['model_number'] or '—'} ·
                    Installed: {machine['installation_date'] or '—'}
                  </div>
                </div>
                <div style="display:flex;gap:8px;flex-wrap:wrap;">
                  {status_badge(machine['operational_status'])}
                  {status_badge(machine['health_status'])}
                  {status_badge(model_info['status'])}
                </div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        act1, act2, act3 = st.columns(3)
        with act1:
            if st.button("Upload Audio for Machine", use_container_width=True):
                navigate_to("upload_detection", preselect_category=machine["category_slug"])
        with act2:
            if st.button("Monitor Machine Live", use_container_width=True):
                navigate_to("realtime_monitoring", preselect_category=machine["category_slug"])
        with act3:
            confirm_key = f"confirm_del_{machine['id']}"
            if st.button("Delete Machine", use_container_width=True, disabled=demo, help="Disabled in Demo Mode." if demo else "Delete this machine."):
                st.session_state[confirm_key] = True

        if not demo and st.session_state.get(f"confirm_del_{machine['id']}"):
            st.warning(
                f"Confirm deletion of **{machine['machine_code']} — {machine['name']}**? "
                "This also removes associated detection records, sessions, and alerts."
            )
            dc1, dc2 = st.columns(2)
            with dc1:
                if st.button("Yes, Permanently Delete", type="primary", use_container_width=True, key=f"do_del_{machine['id']}"):
                    delete_machine(machine["id"], owner_user_id=owner_id)
                    st.session_state.pop(f"confirm_del_{machine['id']}", None)
                    st.toast(f"Deleted machine {machine['machine_code']}.")
                    st.success(f"Deleted machine {machine['machine_code']}.")
                    st.rerun()
            with dc2:
                if st.button("Cancel", use_container_width=True, key=f"cancel_del_{machine['id']}"):
                    st.session_state.pop(f"confirm_del_{machine['id']}", None)
                    st.rerun()

        sub_edit, sub_det, sub_sess = st.tabs(["Edit Details", "Detection History", "Monitoring Sessions"])
        with sub_edit:
            with st.form(f"edit_machine_{machine['id']}"):
                ec1, ec2 = st.columns(2)
                with ec1:
                    e_code = st.text_input("Machine ID", value=machine["machine_code"])
                    e_name = st.text_input("Machine Name", value=machine["name"])
                    e_cat = st.selectbox(
                        "Category",
                        options=cat_slugs,
                        index=cat_slugs.index(machine["category_slug"]),
                        format_func=lambda s: cat_names[s],
                    )
                    e_type = st.text_input("Machine Type", value=machine["machine_type"])
                    e_loc = st.text_input("Location", value=machine["location"])
                with ec2:
                    e_dept = st.text_input("Department", value=machine["department"])
                    e_mfg = st.text_input("Manufacturer", value=machine["manufacturer"])
                    e_model = st.text_input("Model Number", value=machine["model_number"])
                    e_inst = st.text_input("Installation Date", value=machine["installation_date"])
                    e_op = st.selectbox(
                        "Operational Status",
                        options=list(OPERATIONAL_STATUSES),
                        index=OPERATIONAL_STATUSES.index(machine["operational_status"])
                        if machine["operational_status"] in OPERATIONAL_STATUSES
                        else 0,
                    )
                e_notes = st.text_area("Notes", value=machine["notes"], height=70)
                if st.form_submit_button("Save Changes", type="primary", disabled=demo):
                    try:
                        update_machine(
                            machine["id"],
                            owner_user_id=owner_id,
                            machine_code=e_code,
                            name=e_name,
                            category_slug=e_cat,
                            machine_type=e_type,
                            location=e_loc,
                            department=e_dept,
                            manufacturer=e_mfg or None,
                            model_number=e_model or None,
                            installation_date=e_inst or None,
                            operational_status=e_op,
                            notes=e_notes or None,
                        )
                        st.toast(f"Updated {e_code}.")
                        st.success("Machine updated successfully.")
                        st.rerun()
                    except ValueError as exc:
                        st.error(str(exc))

        with sub_det:
            m_dets = ws_detections(machine_id=machine["id"], limit=50)
            if m_dets:
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Detection ID": d["detection_code"],
                                "Date": fmt_timestamp(d["timestamp"]),
                                "Mode": d["detection_mode"].title(),
                                "Result": d["prediction"],
                                "Score": fmt_confidence(d["confidence"], d["confidence_is_calibrated"]),
                                "Model": f"{d['model_name']} ({d['model_version']})",
                            }
                            for d in m_dets
                        ]
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.caption("No detections logged for this machine yet.")

        with sub_sess:
            sessions = ws_sessions(machine_id=machine["id"], limit=30)
            if sessions:
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Session": s["session_code"],
                                "Status": s["status"],
                                "Start": fmt_timestamp(s["start_time"]),
                                "End": fmt_timestamp(s["end_time"]),
                                "Windows": s["total_windows_processed"],
                                "Abnormal Events": s["abnormal_events"],
                                "Avg Latency (ms)": f"{s['avg_latency_ms']:.1f}" if s["avg_latency_ms"] is not None else "—",
                            }
                            for s in sessions
                        ]
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.caption("No live monitoring sessions recorded for this machine yet.")

    render_disclaimer()
