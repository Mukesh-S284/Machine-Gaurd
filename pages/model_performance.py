"""Page 7: Model Performance — real held-out ML evaluation metrics, confusion matrices, and model comparison."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.database import list_categories, list_model_entries, list_model_evaluations
from src.model_registry import get_category_model_status
from src.ui_components import (
    PLOTLY_CONFIG,
    _base_plotly_layout,
    fmt_timestamp,
    make_confusion_matrix_figure,
    render_disclaimer,
    render_empty_state,
    render_page_header,
    status_badge,
)


def render() -> None:
    render_page_header(
        "Model Performance & Registry",
        "Verified held-out evaluation metrics computed from real labelled recordings with leak-free group splits. No invented scores.",
    )

    categories = list_categories()
    evaluations = list_model_evaluations()
    registry = list_model_entries()

    # Registry Overview Table
    st.markdown('<div class="mg-section-title" style="margin-top:0;">Category Model Registry Status</div>', unsafe_allow_html=True)
    reg_rows = []
    for c in categories:
        info = get_category_model_status(c["slug"])
        reg_rows.append(
            {
                "Category": c["name"],
                "Status": info["status"],
                "Version": info.get("version") or "—",
                "Algorithm": info.get("algorithm") or "—",
                "Calib.": ("Yes" if info.get("is_calibrated") else "No") if info["available"] else "—",
                "Feat.": str(info.get("feature_count")) if info["available"] and info.get("feature_count") is not None else "—",
                "Dataset": c["dataset_status"],
            }
        )
    st.dataframe(
        pd.DataFrame(reg_rows),
        use_container_width=True,
        hide_index=True,
        height=min(520, 42 + 35 * len(reg_rows)),
    )

    if not evaluations:
        render_empty_state(
            "No Model Evaluation Records Yet",
            "Train a category-specific model using `training/prepare_dataset.py` and `training/train_model.py` "
            "with real labelled machine audio. Once trained and evaluated on a held-out recording/machine split, "
            "real accuracy, precision, recall, F1-score, confusion matrix, and model comparison charts will appear here automatically.",
        )
        st.code(
            "python training/prepare_dataset.py --dataset-dir dataset --category fans_blowers\n"
            "python training/train_model.py --manifest dataset/manifest_fans_blowers.csv --category fans_blowers "
            '--dataset-source "MIMII DUE dev_data_fan" --calibrate',
            language="bash",
        )
        render_disclaimer()
        return

    st.markdown('<div class="mg-section-title">Held-Out Evaluation Report</div>', unsafe_allow_html=True)
    eval_options = {
        e["id"]: f"{e['category_name']} — {e['model_name']} ({e['version']}) · {fmt_timestamp(e['evaluated_at'])}"
        for e in evaluations
    }
    chosen_id = st.selectbox("Select Evaluation Record", options=list(eval_options.keys()), format_func=lambda i: eval_options[i])
    ev = next(e for e in evaluations if e["id"] == chosen_id)
    reg_match = next((r for r in registry if r["id"] == ev["model_registry_id"]), None)

    st.markdown(
        f"""
        <div class="mg-card">
          <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;">
            <div>
              <strong style="font-size:1.1rem;color:#062849;">{ev['model_name']} · {ev['version']}</strong>
              <div style="font-size:0.84rem;color:#475569;margin-top:4px;">
                Category: <strong>{ev['category_name']}</strong> · Split: <strong>{ev['split_strategy']}</strong> ·
                Dataset: <strong>{ev['dataset_source']}</strong>
              </div>
              <div style="font-size:0.8rem;color:#64748b;margin-top:3px;">{ev['dataset_info']}</div>
            </div>
            {status_badge(reg_match['status'] if reg_match else 'Model Available')}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    m1, m2, m3 = st.columns(3)
    m1.metric("Accuracy", f"{ev['accuracy'] * 100:.1f}%")
    m2.metric("Precision", f"{ev['precision'] * 100:.1f}%")
    m3.metric("Recall", f"{ev['recall'] * 100:.1f}%")

    m4, m5, m6 = st.columns(3)
    m4.metric("F1-Score", f"{ev['f1_score'] * 100:.1f}%")
    m5.metric("Train Samples", str(ev["train_samples"]))
    m6.metric("Test Samples", str(ev["test_samples"]))

    if ev.get("roc_auc") is not None or ev.get("brier_score") is not None:
        sc1, sc2 = st.columns(2)
        sc1.metric("ROC-AUC", f"{ev['roc_auc']:.4f}" if ev.get("roc_auc") is not None else "N/A")
        sc2.metric("Brier Score (Lower = Better)", f"{ev['brier_score']:.4f}" if ev.get("brier_score") is not None else "N/A")
        st.caption(f"Evaluated: {fmt_timestamp(ev['evaluated_at'])} UTC · Split Strategy: {ev['split_strategy']}")

    left, right = st.columns(2)
    with left:
        if ev.get("confusion_matrix"):
            st.plotly_chart(
                make_confusion_matrix_figure(ev["confusion_matrix"], ev.get("labels") or ["Normal", "Abnormal"]),
                use_container_width=True,
                config=PLOTLY_CONFIG,
            )
    with right:
        dist = ev.get("class_distribution") or {}
        if dist:
            bar_keys = [k for k in ("train_normal", "train_abnormal", "test_normal", "test_abnormal") if k in dist]
            fig = go.Figure(
                data=[
                    go.Bar(
                        x=[k.replace("_", " ").title() for k in bar_keys],
                        y=[dist[k] for k in bar_keys],
                        marker_color=["#10b981", "#ef4444", "#34d399", "#f87171"][: len(bar_keys)],
                    )
                ]
            )
            layout = _base_plotly_layout("Train / Test Class Distribution", height=330)
            layout["margin"] = {"l": 50, "r": 24, "t": 40, "b": 62}
            layout["xaxis"]["tickangle"] = -18
            layout["yaxis"]["title"] = "Segments"
            fig.update_layout(**layout)
            st.plotly_chart(fig, use_container_width=True, config=PLOTLY_CONFIG)

    comparison = ev.get("comparison") or []
    if comparison:
        st.markdown('<div class="mg-section-title">Algorithm Comparison (Identical Leak-Free Split)</div>', unsafe_allow_html=True)
        cdf = pd.DataFrame(comparison)
        preferred_order = [
            c
            for c in ("model_name", "accuracy", "precision", "recall", "f1_score", "roc_auc", "brier_score", "is_calibrated")
            if c in cdf.columns
        ]
        st.dataframe(
            cdf,
            use_container_width=True,
            hide_index=True,
            column_order=preferred_order or None,
            column_config={
                "model_name": st.column_config.TextColumn("Model"),
                "accuracy": st.column_config.NumberColumn("Acc", format="%.3f"),
                "precision": st.column_config.NumberColumn("Prec", format="%.3f"),
                "recall": st.column_config.NumberColumn("Rec", format="%.3f"),
                "f1_score": st.column_config.NumberColumn("F1", format="%.3f"),
                "roc_auc": st.column_config.NumberColumn("AUC", format="%.3f"),
                "brier_score": st.column_config.NumberColumn("Brier", format="%.3f"),
                "is_calibrated": st.column_config.CheckboxColumn("Cal."),
            },
        )

        fig_cmp = go.Figure()
        for metric_name, color in (("accuracy", "#062849"), ("precision", "#f97316"), ("recall", "#0284c7"), ("f1_score", "#059669")):
            if metric_name in cdf.columns:
                fig_cmp.add_trace(
                    go.Bar(
                        name=metric_name.replace("_", " ").title(),
                        x=cdf["model_name"],
                        y=cdf[metric_name],
                        marker_color=color,
                    )
                )
        layout_cmp = _base_plotly_layout("Model Comparison Metrics", height=320)
        layout_cmp["barmode"] = "group"
        layout_cmp["yaxis"]["range"] = [0, 1.05]
        fig_cmp.update_layout(**layout_cmp)
        st.plotly_chart(fig_cmp, use_container_width=True, config=PLOTLY_CONFIG)

    render_disclaimer()
