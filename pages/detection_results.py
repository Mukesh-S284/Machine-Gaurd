"""Page 5: Detection Results — detailed single-record report viewer with waveform, spectrogram, and PDF/CSV export."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.audio_processing import preprocess_audio, validate_wav_input
from src.config import config
from src.workspace_data import ws_detections, ws_get_detection
from src.report_generator import generate_detection_pdf, generate_detections_csv
from src.ui_components import (
    PLOTLY_CONFIG,
    fmt_confidence,
    fmt_timestamp,
    make_spectrogram_figure,
    make_waveform_figure,
    render_disclaimer,
    render_empty_state,
    render_page_header,
    status_badge,
)


def render() -> None:
    render_page_header(
        "Detection Results",
        "Inspect complete acoustic screening metadata, feature descriptors, waveforms, and downloadable diagnostic reports.",
    )

    records = ws_detections(limit=300)
    if not records:
        render_empty_state(
            "No Detection Results Available",
            "Analyze an uploaded audio file or run a real-time monitoring session to generate detection reports.",
        )
        render_disclaimer()
        return

    options = {r["id"]: f"{r['detection_code']} · {r['machine_code']} · {r['prediction']} ({fmt_timestamp(r['timestamp'])})" for r in records}
    preselect = st.session_state.get("selected_detection_id")
    default_idx = list(options.keys()).index(preselect) if preselect in options else 0
    chosen_id = st.selectbox("Select Detection Record", options=list(options.keys()), index=default_idx, format_func=lambda i: options[i])
    st.session_state["selected_detection_id"] = chosen_id

    det = ws_get_detection(chosen_id)
    if det is None:
        st.error("Detection record could not be found.")
        return

    tone = "green" if det["prediction"] == "Normal" else "red" if det["prediction"] == "Abnormal" else "amber"
    st.markdown(
        f"""
        <div class="mg-banner mg-banner-{tone}">
          <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;">
            <div>
              <div style="font-size:0.78rem;text-transform:uppercase;color:#475569;letter-spacing:0.05em;">{det['detection_code']} · {det['detection_mode'].title()} Detection</div>
              <div style="font-size:1.5rem;font-weight:700;color:#062849;margin-top:2px;">{det['prediction']}</div>
            </div>
            {status_badge(det['prediction'])}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Confidence / Score", fmt_confidence(det["confidence"], det["confidence_is_calibrated"]))
    m2.metric("Anomaly Score", f"{det['anomaly_score']:.3f}" if det["anomaly_score"] is not None else "N/A")
    m3.metric("Model Version", det["model_version"])
    m4.metric("Latency", f"{det['analysis_latency_ms']:.1f} ms" if det["analysis_latency_ms"] is not None else "N/A")

    left, right = st.columns(2)
    with left:
        fault_text = (
            det["specific_fault_label"]
            if det.get("specific_fault_label")
            else "Detailed fault-class diagnosis is unavailable for this model (binary screening only)."
        )
        st.markdown(
            f"""
            <div class="mg-card">
              <div class="mg-section-title" style="margin-top:0;">Asset & Analysis Details</div>
              <div style="font-size:0.86rem;line-height:1.9;color:#334155;">
                <strong>Machine:</strong> {det['machine_name']} ({det['machine_code']})<br/>
                <strong>Category:</strong> {det['category_name']}<br/>
                <strong>Date / Time:</strong> {fmt_timestamp(det['timestamp'])}<br/>
                <strong>Mode:</strong> {det['detection_mode'].title()}<br/>
                <strong>Model:</strong> {det['model_name']} ({det['model_version']})<br/>
                <strong>Specific Fault Diagnosis:</strong> {fault_text}<br/>
                <strong>Alert Status:</strong> {det.get('alert_status', 'None')} {f"({det['alert_code']})" if det.get('alert_code') else ""}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            f"""
            <div class="mg-card">
              <div class="mg-section-title" style="margin-top:0;">Recommended Inspection Action</div>
              <div style="font-size:0.9rem;color:#0f172a;line-height:1.6;">{det['suggested_action']}</div>
              <div style="font-size:0.78rem;color:#64748b;margin-top:12px;">
                Note: Acoustic anomaly scores are screening indicators and are not guaranteed fault diagnoses.
                Confidence calibration status: {'Calibrated on held-out split' if det['confidence_is_calibrated'] else 'Uncalibrated model score'}.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Waveform & Spectrogram from stored audio file (safe path validation)
    audio_ref = det.get("audio_ref")
    if audio_ref:
        candidate = (config.uploads_dir / Path(audio_ref).name).resolve()
        if config.uploads_dir.resolve() in candidate.parents and candidate.exists():
            try:
                raw, sr, _meta = validate_wav_input(candidate)
                processed, target_sr = preprocess_audio(raw, sr)
                st.markdown('<div class="mg-section-title">Recorded Audio Analysis</div>', unsafe_allow_html=True)
                st.audio(candidate.read_bytes(), format="audio/wav")
                wc, sc = st.columns(2)
                with wc:
                    st.plotly_chart(make_waveform_figure(processed, target_sr, "Waveform", "#059669"), use_container_width=True, config=PLOTLY_CONFIG)
                with sc:
                    st.plotly_chart(make_spectrogram_figure(processed, target_sr, "Spectrogram (dB)"), use_container_width=True, config=PLOTLY_CONFIG)
            except Exception as exc:
                st.warning(f"Retained audio file could not be rendered: {exc}")

    # Feature summary table
    st.markdown('<div class="mg-section-title">Extracted Feature Summary</div>', unsafe_allow_html=True)
    feat_summary = det.get("feature_summary") or {}
    if feat_summary:
        rows = [
            {"Feature Descriptor": k.replace("_", " ").title(), "Value": f"{float(v):.6f}"}
            for k, v in feat_summary.items()
            if not k.startswith("_")
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.caption("No feature summary stored for this record.")

    # Export buttons
    dc1, dc2 = st.columns(2)
    with dc1:
        st.download_button(
            "Download PDF Report",
            data=generate_detection_pdf(det),
            file_name=f"{det['detection_code']}.pdf",
            mime="application/pdf",
            type="primary",
            use_container_width=True,
        )
    with dc2:
        st.download_button(
            "Download CSV Record",
            data=generate_detections_csv([det]),
            file_name=f"{det['detection_code']}.csv",
            mime="text/csv",
            use_container_width=True,
        )

    render_disclaimer()
