"""Page 2: Machine Categories — all 12 industrial categories + Other with detail drilldown."""

from __future__ import annotations

import streamlit as st

from src.config import OPERATIONAL_STATUSES
from src.database import create_machine
from src.workspace_data import active_owner_id, is_demo_mode, ws_categories, ws_detections, ws_machines
from src.model_registry import get_category_model_status
from src.ui_components import (
    fmt_timestamp,
    navigate_to,
    render_category_card_html,
    render_disclaimer,
    render_empty_state,
    render_page_header,
    status_badge,
)


def _render_category_detail(cat: dict) -> None:
    if st.button("← Back to All Categories"):
        st.session_state.pop("selected_category_slug", None)
        st.rerun()

    model_info = get_category_model_status(cat["slug"])
    render_page_header(
        cat["name"],
        cat["description"],
        badge_text=model_info["status"],
        badge_tone="green" if model_info["available"] else "amber",
    )

    col_a, col_b, col_c = st.columns([1.2, 1.0, 1.0])
    with col_a:
        examples_html = " · ".join(cat["examples"])
        st.markdown(
            f"""
            <div class="mg-card">
              <div style="font-size:0.76rem;text-transform:uppercase;color:#475569;font-weight:700;">Supported Machine Types</div>
              <div style="font-size:0.95rem;color:#062849;margin-top:6px;">{examples_html}</div>
              <div style="margin-top:12px;font-size:0.82rem;color:#475569;">
                Dataset Status: {status_badge(cat['dataset_status'])}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_b:
        labels = ", ".join(model_info.get("supported_labels", [])) if model_info["available"] else "None ready"
        ver = model_info.get("version") or "N/A"
        cal = "Calibrated" if model_info.get("is_calibrated") else "Uncalibrated"
        extra = f" · {cal}" if model_info.get("version") else ""
        spec_html = ""
        if model_info.get("feature_count"):
            ev_m = model_info.get("evaluation_metrics") or {}
            acc_str = f" · F1: <strong>{float(ev_m['f1_score']) * 100:.1f}%</strong>" if ev_m.get("f1_score") is not None else ""
            spec_html = (
                f'<div style="font-size:0.78rem;color:#64748b;margin-top:4px;">'
                f'SR: <strong>{int(model_info["sample_rate"]):,} Hz</strong> · '
                f'Features: <strong>{model_info["feature_count"]}</strong>{acc_str}'
                f'</div>'
                f'<div style="font-size:0.76rem;color:#64748b;margin-top:2px;">Dataset: {model_info.get("dataset_source", "Unspecified")}</div>'
            )
        st.markdown(
            f"""
            <div class="mg-card">
              <div style="font-size:0.76rem;text-transform:uppercase;color:#475569;font-weight:700;">Model Registry Status</div>
              <div style="margin-top:8px;">{status_badge(model_info['status'])}</div>
              <div style="font-size:0.82rem;color:#334155;margin-top:8px;">Version: <strong>{ver}</strong>{extra}</div>
              <div style="font-size:0.82rem;color:#475569;margin-top:4px;">Supported outputs: {labels}</div>
              {spec_html}
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_c:
        st.markdown('<div class="mg-card">', unsafe_allow_html=True)
        if st.button("Upload Audio Analysis", type="primary", use_container_width=True, key="cat_go_upload"):
            navigate_to("upload_detection", preselect_category=cat["slug"])
        if st.button("Start Live Monitoring", use_container_width=True, key="cat_go_live"):
            navigate_to("realtime_monitoring", preselect_category=cat["slug"])
        st.markdown("</div>", unsafe_allow_html=True)

    if not model_info["available"]:
        st.warning(
            f"**Model Not Available ({model_info['status']}):** {model_info['message']} "
            "You can still register machines and inspect uploaded audio waveforms/spectrograms, "
            "but fault predictions are disabled until a compatible model is trained and evaluated."
        )
        st.code(
            f"python training/prepare_dataset.py --dataset-dir dataset --category {cat['slug']}\n"
            f"python training/train_model.py --manifest dataset/manifest_{cat['slug']}.csv --category {cat['slug']}",
            language="bash",
        )
    elif set(model_info.get("supported_labels", [])) <= {"Normal", "Abnormal"}:
        st.info(
            "This model supports binary screening (**Normal** vs **Abnormal**) only. "
            "Specific fault-class diagnosis is not advertised because no multiclass fault model is trained."
        )

    tab_machines, tab_register, tab_history = st.tabs(
        [f"Registered Machines ({cat['machine_count']})", "Register New Machine", f"Detection History ({cat['detection_count']})"]
    )

    demo = is_demo_mode()
    owner_id = active_owner_id()
    with tab_machines:
        machines = ws_machines(category_slug=cat["slug"])
        if machines:
            for m in machines:
                st.markdown(
                    f"""
                    <div class="mg-card" style="padding:14px 18px;">
                      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
                        <div>
                          <strong style="font-size:0.96rem;color:#062849;">{m['machine_code']} — {m['name']}</strong>
                          <div style="font-size:0.8rem;color:#475569;margin-top:3px;">
                            {m['machine_type']} · {m['location']} ({m['department']})
                          </div>
                        </div>
                        <div style="display:flex;gap:8px;">
                          {status_badge(m['operational_status'])}
                          {status_badge(m['health_status'])}
                        </div>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            render_empty_state(
                f"No {cat['name']} Registered",
                "Switch to the 'Register New Machine' tab to add an asset in this category.",
            )

    with tab_register:
        if demo:
            st.warning("Registering machines is disabled in **Demo Mode** to protect real user records. Create a free account to add your own assets.")
        with st.form(f"register_in_{cat['slug']}", clear_on_submit=True):
            fc1, fc2 = st.columns(2)
            with fc1:
                m_code = st.text_input("Machine ID / Code *", placeholder="e.g., FAN-001")
                m_name = st.text_input("Machine Name *", placeholder="e.g., Exhaust Fan North Bay")
                m_type = st.selectbox("Machine Type", options=list(cat["examples"]) + ["Other"])
                m_loc = st.text_input("Location *", value="Plant Floor")
            with fc2:
                m_dept = st.text_input("Department", value="Operations")
                m_mfg = st.text_input("Manufacturer (optional)")
                m_model = st.text_input("Model Number (optional)")
                m_status = st.selectbox("Operational Status", options=list(OPERATIONAL_STATUSES))
            m_notes = st.text_area("Notes (optional)", height=70)
            submitted = st.form_submit_button("Register Machine", type="primary", disabled=demo)
            if submitted and not demo:
                try:
                    created = create_machine(
                        machine_code=m_code,
                        name=m_name,
                        category_slug=cat["slug"],
                        machine_type=m_type,
                        manufacturer=m_mfg,
                        model_number=m_model,
                        location=m_loc,
                        department=m_dept,
                        operational_status=m_status,
                        notes=m_notes,
                        owner_user_id=owner_id,
                    )
                    st.toast(f"Registered {created['machine_code']}.")
                    st.success(f"Registered machine **{created['machine_code']} — {created['name']}**.")
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))

    with tab_history:
        dets = ws_detections(category_slug=cat["slug"], limit=50)
        if dets:
            for d in dets:
                st.markdown(
                    f"""
                    <div class="mg-card" style="padding:12px 16px;">
                      <div style="display:flex;justify-content:space-between;align-items:center;">
                        <div>
                          <strong style="color:#062849;">{d['detection_code']}</strong>
                          <span style="color:#475569;font-size:0.82rem;"> · {d['machine_code']} · {d['detection_mode'].title()}</span>
                        </div>
                        {status_badge(d['prediction'])}
                      </div>
                      <div style="font-size:0.78rem;color:#64748b;margin-top:4px;">
                        {fmt_timestamp(d['timestamp'])} · Model: {d['model_name']} ({d['model_version']})
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            render_empty_state("No Category Detections Yet", "Run upload analysis or real-time monitoring for this category to log detections.")

    render_disclaimer()


def render() -> None:
    categories = ws_categories()
    selected_slug = st.session_state.get("selected_category_slug")
    if selected_slug:
        match = next((c for c in categories if c["slug"] == selected_slug), None)
        if match:
            _render_category_detail(match)
            return

    ready_count = sum(1 for c in categories if c["model_available"])
    render_page_header(
        "Machine Categories",
        "All 12 industrial machine categories plus Other. Each category uses an independent model registry.",
        badge_text=f"{ready_count} Model(s) Available",
        badge_tone="green" if ready_count > 0 else "amber",
    )

    search = st.text_input("Filter categories", placeholder="Search motors, pumps, fans, compressors, valves...")
    if search:
        q = search.strip().lower()
        categories = [
            c
            for c in categories
            if q in c["name"].lower()
            or q in c["description"].lower()
            or any(q in ex.lower() for ex in c["examples"])
        ]

    if not categories:
        render_empty_state("No Matching Categories", "Clear the filter to browse all supported machine categories.")
        return

    cols_per_row = 3
    for i in range(0, len(categories), cols_per_row):
        row_cats = categories[i : i + cols_per_row]
        cols = st.columns(cols_per_row)
        for col, cat in zip(cols, row_cats):
            with col:
                st.markdown(render_category_card_html(cat), unsafe_allow_html=True)
                if st.button(f"Open {cat['short_name']}", key=f"open_cat_{cat['slug']}", use_container_width=True):
                    st.session_state["selected_category_slug"] = cat["slug"]
                    st.rerun()

    render_disclaimer()
