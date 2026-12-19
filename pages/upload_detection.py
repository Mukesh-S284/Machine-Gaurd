"""Page 3: Audio Upload & Fault Detection — standalone 11-step offline recording workflow."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.audio_processing import AudioValidationError, preprocess_audio, validate_wav_input
from src.config import CATEGORY_BY_SLUG, config
from src.database import create_machine, get_all_settings
from src.workspace_data import active_owner_id, is_demo_mode, ws_categories, ws_machines
from src.model_registry import get_category_model_status
from src.prediction import analyze_uploaded_wav
from src.report_generator import generate_detection_pdf, generate_detections_csv
from src.ui_components import (
    PLOTLY_CONFIG,
    fmt_confidence,
    make_spectrogram_figure,
    make_waveform_figure,
    navigate_to,
    render_disclaimer,
    render_page_header,
    status_badge,
)


def render() -> None:
    render_page_header(
        "Audio Upload & Fault Detection",
        "Analyze recorded WAV machine audio through the validated preprocessing, feature extraction, and category-specific ML pipeline.",
        badge_text="Offline Analysis Mode",
        badge_tone="cyan",
    )

    demo = is_demo_mode()
    owner_id = active_owner_id()
    settings = get_all_settings()
    categories = ws_categories()
    cat_slugs = [c["slug"] for c in categories]
    cat_names = {c["slug"]: c["name"] for c in categories}

    preselect_slug = st.session_state.pop("preselect_category", None)
    default_idx = cat_slugs.index(preselect_slug) if preselect_slug in cat_slugs else 0

    # Step 1: Select machine category
    st.markdown('<div class="mg-section-title" style="margin-top:0;">Step 1 — Select Machine Category</div>', unsafe_allow_html=True)
    selected_cat = st.selectbox(
        "Machine Category",
        options=cat_slugs,
        index=default_idx,
        format_func=lambda s: f"{cat_names[s]} ({CATEGORY_BY_SLUG[s].short_name})",
        label_visibility="collapsed",
    )
    model_status = get_category_model_status(selected_cat)
    if model_status["available"]:
        cal_txt = "Calibrated probabilities" if model_status.get("is_calibrated") else "Uncalibrated scores"
        st.markdown(
            f'{status_badge(model_status["status"])} '
            f'<span style="color:#475569;font-size:0.84rem;margin-left:8px;">'
            f'{model_status["model_name"]} · Version {model_status["version"]} · {cal_txt} · {model_status["feature_count"]} features</span>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'{status_badge(model_status["status"])} '
            f'<span style="color:#b45309;font-size:0.84rem;margin-left:8px;">'
            f'{model_status["message"]} Audio inspection & feature extraction remain available; predictions will report Model Unavailable.</span>',
            unsafe_allow_html=True,
        )

    # Step 2: Select registered machine or register inline
    st.markdown('<div class="mg-section-title">Step 2 — Select Registered Machine</div>', unsafe_allow_html=True)
    cat_machines = ws_machines(category_slug=selected_cat)
    machine_choice_mode = st.radio(
        "Asset selection",
        options=["Select Existing Machine"] if demo else ["Select Existing Machine", "Register New Machine"],
        horizontal=True,
        label_visibility="collapsed",
    )

    selected_machine: dict | None = None
    if machine_choice_mode == "Select Existing Machine":
        if cat_machines:
            options = {m["id"]: f"{m['machine_code']} — {m['name']} ({m['location']})" for m in cat_machines}
            m_id = st.selectbox("Registered Machine", options=list(options.keys()), format_func=lambda i: options[i])
            selected_machine = next((m for m in cat_machines if m["id"] == m_id), None)
        else:
            st.info(f"No machines are registered under **{cat_names[selected_cat]}** yet. Switch to 'Register New Machine' or analyze without saving to a machine.")
    else:
        with st.form("upload_quick_add_machine"):
            qc1, qc2, qc3 = st.columns(3)
            with qc1:
                qm_code = st.text_input("Machine ID *", placeholder="e.g., PMP-101")
            with qc2:
                qm_name = st.text_input("Machine Name *", placeholder="e.g., Coolant Pump A")
            with qc3:
                qm_loc = st.text_input("Location", value="Plant Floor")
            if st.form_submit_button("Save Machine", type="primary"):
                try:
                    created = create_machine(
                        machine_code=qm_code,
                        name=qm_name,
                        category_slug=selected_cat,
                        machine_type=CATEGORY_BY_SLUG[selected_cat].examples[0],
                        location=qm_loc,
                        owner_user_id=owner_id,
                    )
                    st.success(f"Registered **{created['machine_code']} — {created['name']}**.")
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))

    # Step 3: Upload audio
    max_mb = int(settings.get("max_upload_size_mb", config.max_upload_size_mb))
    st.markdown('<div class="mg-section-title">Step 3 — Upload Recorded Machine Audio (.wav)</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader(
        f"Supported format: WAV (.wav), maximum {max_mb} MB, duration {config.min_audio_duration_sec}s – {config.max_audio_duration_sec:.0f}s.",
        type=None,  # Allow wrong extensions to be caught and clearly rejected by our validator
        key="audio_upload_widget",
    )

    if uploaded is None:
        st.caption("Upload a WAV recording to validate audio metadata, inspect its waveform and spectrogram, and execute model inference.")
        render_disclaimer()
        return

    raw_bytes = uploaded.getvalue()
    filename = uploaded.name
    current_file_sig = f"{selected_cat}:{filename}:{len(raw_bytes)}"
    if st.session_state.get("last_upload_analysis", {}).get("file_sig") != current_file_sig:
        st.session_state.pop("last_upload_analysis", None)

    # Step 4: Validate uploaded file
    try:
        audio_raw, orig_sr, meta = validate_wav_input(raw_bytes, filename=filename, max_size_mb=max_mb)
    except AudioValidationError as exc:
        st.toast("Invalid WAV recording rejected.")
        st.error(f"**Audio validation failed:** {exc}")
        render_disclaimer()
        return

    sr_note = ""
    if model_status["available"] and meta.original_sample_rate != int(model_status["sample_rate"]):
        sr_note = f" (will resample to {int(model_status['sample_rate']):,} Hz to match trained model)"
    st.success(f"Validated WAV recording: **{meta.filename}** ({meta.duration_sec:.2f} s, {meta.original_sample_rate:,} Hz, {meta.channels} ch){sr_note}.")

    # Step 5: Audio information
    st.markdown('<div class="mg-section-title">Steps 4–5 — Audio Properties</div>', unsafe_allow_html=True)
    ic1, ic2, ic3, ic4, ic5 = st.columns(5)
    ic1.metric("Duration", f"{meta.duration_sec:.2f} s")
    ic2.metric("Sample Rate", f"{meta.original_sample_rate:,} Hz")
    ic3.metric("Channels", str(meta.channels))
    ic4.metric("File Size", f"{meta.file_size_bytes / 1024:.1f} KB")
    ic5.metric("RMS Energy", f"{meta.rms_energy:.4f}")

    # Step 6: Playback
    st.markdown('<div class="mg-section-title">Step 6 — Listen to Uploaded Recording</div>', unsafe_allow_html=True)
    st.audio(raw_bytes, format="audio/wav")

    # Steps 7–8: Waveform & Spectrogram from genuine preprocessed signal
    st.markdown('<div class="mg-section-title">Steps 7–8 — Waveform & Spectrogram</div>', unsafe_allow_html=True)
    prep_cfg = {
        "sample_rate": int(settings.get("sample_rate", config.sample_rate)),
        "mono": True,
        "normalize_audio": bool(settings.get("normalize_audio", True)),
        "highpass_cutoff_hz": float(settings.get("highpass_cutoff_hz", 0.0)),
    }
    processed, target_sr = preprocess_audio(audio_raw, orig_sr, prep_cfg)
    wc, sc = st.columns(2)
    with wc:
        st.plotly_chart(make_waveform_figure(processed, target_sr, "Preprocessed Waveform (Mono)", "#059669"), use_container_width=True, config=PLOTLY_CONFIG)
    with sc:
        st.plotly_chart(make_spectrogram_figure(processed, target_sr, "STFT Spectrogram (dB)"), use_container_width=True, config=PLOTLY_CONFIG)

    # Steps 9–11: Analyze & persist
    st.markdown('<div class="mg-section-title">Steps 9–11 — Run Feature Extraction & ML Detection</div>', unsafe_allow_html=True)
    save_record = st.checkbox(
        "Save result to database detection history",
        value=(selected_machine is not None and not demo),
        disabled=(selected_machine is None or demo),
        help=(
            "Disabled in Demo Mode — real ML inference still runs in memory without modifying database records."
            if demo
            else "Select or register a machine in Step 2 to persist detection records and trigger alerts."
        ),
    )
    if st.button("Analyze Audio Recording", type="primary", use_container_width=True):
        with st.status("Running validated acoustic pipeline...", expanded=True) as status_ui:
            try:
                status_ui.write("Validating audio metadata and preprocessing waveform...")
                progress_bar = st.progress(30)
                status_ui.write("Extracting acoustic features and querying category model registry...")
                progress_bar.progress(65)
                result, analyzed_meta, _ = analyze_uploaded_wav(
                    raw_bytes,
                    filename,
                    category_slug=selected_cat,
                    machine_id=selected_machine["id"] if (save_record and selected_machine and not demo) else None,
                    machine_code=selected_machine["machine_code"] if selected_machine else None,
                    detection_mode="upload",
                    persist=bool(save_record and selected_machine and not demo),
                    owner_user_id=owner_id,
                )
                progress_bar.progress(100)
                status_ui.update(label=f"Analysis complete — {result.prediction} ({result.analysis_latency_ms:.1f} ms)", state="complete", expanded=False)
                st.session_state["last_upload_analysis"] = {
                    "file_sig": current_file_sig,
                    "result": result,
                    "meta": analyzed_meta,
                    "machine": selected_machine,
                    "category_name": cat_names[selected_cat],
                }
                if result.created_alert:
                    st.toast(f"Alert {result.created_alert['alert_code']} created for {selected_machine['machine_code']}.")
                elif result.prediction == "Abnormal":
                    st.toast("Abnormal acoustic signature flagged.")
                elif result.prediction == "Normal":
                    st.toast("Screening completed: Normal.")
            except Exception as exc:
                status_ui.update(label="Analysis failed", state="error", expanded=True)
                st.toast("Audio analysis failed.")
                st.error(f"Analysis failed: {exc}")

    last = st.session_state.get("last_upload_analysis")
    if last:
        res = last["result"]
        meta_obj = last["meta"]
        m_obj = last["machine"]
        banner_tone = "green" if res.prediction == "Normal" else "red" if res.prediction == "Abnormal" else "amber"
        label_extra = f" — Specific fault: {res.specific_fault_label}" if res.specific_fault_label else ""
        st.markdown(
            f"""
            <div class="mg-banner mg-banner-{banner_tone}">
              <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
                <div style="font-size:1.25rem;font-weight:700;color:#062849;">Prediction: {res.prediction}{label_extra}</div>
                {status_badge(res.prediction)}
              </div>
              <div style="font-size:0.86rem;color:#334155;margin-top:8px;">{res.message}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        rc1, rc2, rc3, rc4 = st.columns(4)
        rc1.metric("Confidence / Score", fmt_confidence(res.confidence, res.confidence_is_calibrated))
        rc2.metric("Model Version", res.model_version)
        rc3.metric("Analysis Time", f"{res.analysis_latency_ms:.1f} ms")
        rc4.metric("Anomaly Score", f"{res.anomaly_score:.3f}" if res.anomaly_score is not None else "N/A")

        st.markdown(
            f"""
            <div class="mg-card">
              <div style="font-size:0.78rem;text-transform:uppercase;color:#475569;font-weight:700;">Recommended Inspection Action</div>
              <div style="font-size:0.9rem;color:#0f172a;margin-top:6px;">{res.suggested_action}</div>
              <div style="font-size:0.8rem;color:#64748b;margin-top:8px;">
                Category: {last['category_name']} · Machine: {m_obj['machine_code'] if m_obj else 'Unassigned'} ·
                Duration: {meta_obj.duration_sec:.2f}s · Processed SR: {res.sample_rate} Hz · Model: {res.model_name}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if res.created_alert:
            st.warning(f"Alert **{res.created_alert['alert_code']}** ({res.created_alert['severity']}) created for {m_obj['machine_code']}.")

        with st.expander("Extracted Acoustic Feature Summary"):
            feat_rows = [
                {"Descriptor": k.replace("_", " ").title(), "Value": v}
                for k, v in res.feature_summary.items()
                if not k.startswith("_")
            ]
            st.dataframe(pd.DataFrame(feat_rows), use_container_width=True, hide_index=True)
            st.caption(f"Total feature vector dimension: {int(res.feature_summary.get('_total_features', 0))}")

        report_dict = res.saved_detection or {
            "detection_code": "UNSAVED-PREVIEW",
            "timestamp": "Not persisted",
            "machine_name": m_obj["name"] if m_obj else "Unassigned",
            "machine_code": m_obj["machine_code"] if m_obj else "N/A",
            "category_name": last["category_name"],
            "detection_mode": "upload",
            "prediction": res.prediction,
            "specific_fault_label": res.specific_fault_label,
            "confidence": res.confidence,
            "confidence_is_calibrated": res.confidence_is_calibrated,
            "anomaly_score": res.anomaly_score,
            "model_name": res.model_name,
            "model_version": res.model_version,
            "audio_duration_sec": meta_obj.duration_sec,
            "sample_rate": res.sample_rate,
            "analysis_latency_ms": res.analysis_latency_ms,
            "alert_status": res.created_alert["status"] if res.created_alert else "None",
            "feature_summary": res.feature_summary,
            "suggested_action": res.suggested_action,
        }

        ec1, ec2, ec3 = st.columns(3)
        with ec1:
            st.download_button(
                "Download PDF Report",
                data=generate_detection_pdf(report_dict),
                file_name=f"{report_dict['detection_code']}.pdf",
                mime="application/pdf",
                use_container_width=True,
            )
        with ec2:
            st.download_button(
                "Download CSV Report",
                data=generate_detections_csv([report_dict]),
                file_name=f"{report_dict['detection_code']}.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with ec3:
            if res.saved_detection and st.button("Open Full Detection Report", use_container_width=True):
                navigate_to("detection_results", selected_detection_id=res.saved_detection["id"])

    render_disclaimer()
