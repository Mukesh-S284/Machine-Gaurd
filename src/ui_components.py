"""Shared dark industrial UI components, inline SVG icons, and Plotly chart builders."""

from __future__ import annotations

import html
from datetime import datetime
from typing import Any

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from src.audio_processing import compute_spectrogram_data, compute_waveform_trace
from src.config import MODEL_STATUS_AVAILABLE, config

_ICON_PATHS: dict[str, str] = {
    "zap": '<polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/>',
    "droplets": '<path d="M7 16.3c2.2 0 4-1.83 4-4.05 0-1.16-.57-2.26-1.71-3.19S7.29 6.75 7 5.3c-.29 1.45-1.14 2.84-2.29 3.76S3 11.1 3 12.25c0 2.22 1.8 4.05 4 4.05z"/><path d="M12.56 6.6A10.97 10.97 0 0 0 14 3.02c.5 2.5 2 4.9 4 6.5s3 3.5 3 5.5a6.98 6.98 0 0 1-11.91 4.97"/>',
    "fan": '<path d="M10.827 16.379a6.082 6.082 0 0 1-8.618-7.002l5.412 1.45a6.082 6.082 0 0 1 7.002-8.618l-1.45 5.412a6.082 6.082 0 0 1 8.618 7.002l-5.412-1.45a6.082 6.082 0 0 1-7.002 8.618l1.45-5.412Z"/><circle cx="12" cy="12" r="2"/>',
    "wind": '<path d="M17.7 7.7a2.5 2.5 0 1 1 1.8 4.3H2"/><path d="M9.6 4.6A2 2 0 1 1 11 8H2"/><path d="M12.6 19.4A2 2 0 1 0 14 16H2"/>',
    "cog": '<circle cx="12" cy="12" r="3"/><path d="M12 1v2m0 18v2M4.22 4.22l1.42 1.42m12.72 12.72 1.42 1.42M1 12h2m18 0h2M4.22 19.78l1.42-1.42M18.36 5.64l1.42-1.42"/>',
    "move-horizontal": '<polyline points="18 8 22 12 18 16"/><polyline points="6 8 2 12 6 16"/><line x1="2" y1="12" x2="22" y2="12"/>',
    "git-commit-horizontal": '<circle cx="12" cy="12" r="3"/><line x1="3" y1="12" x2="9" y2="12"/><line x1="15" y1="12" x2="21" y2="12"/>',
    "cpu": '<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M15 2v2M15 20v2M2 15h2M2 9h2M20 15h2M20 9h2M9 2v2M9 20v2"/>',
    "gauge": '<path d="m12 14 4-4"/><path d="M3.34 19a10 10 0 1 1 17.32 0"/>',
    "sliders-horizontal": '<line x1="21" y1="4" x2="14" y2="4"/><line x1="10" y1="4" x2="3" y2="4"/><line x1="21" y1="12" x2="12" y2="12"/><line x1="8" y1="12" x2="3" y2="12"/><line x1="21" y1="20" x2="16" y2="20"/><line x1="12" y1="20" x2="3" y2="20"/><line x1="14" y1="2" x2="14" y2="6"/><line x1="8" y1="10" x2="8" y2="14"/><line x1="16" y1="18" x2="16" y2="22"/>',
    "bot": '<path d="M12 8V4H8"/><rect width="16" height="12" x="4" y="8" rx="2"/><path d="M2 14h2M20 14h2M15 13v2M9 13v2"/>',
    "battery-charging": '<path d="M15 7h1a2 2 0 0 1 2 2v6a2 2 0 0 1-2 2h-2"/><path d="M6 7H4a2 2 0 0 0-2 2v6a2 2 0 0 0 2 2h1"/><path d="m11 7-3 5h4l-3 5"/><line x1="22" y1="11" x2="22" y2="13"/>',
    "box": '<path d="M21 8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16Z"/><path d="m3.3 7 8.7 5 8.7-5M12 22V12"/>',
    "activity": '<path d="M22 12h-4l-3 9L9 3l-3 9H2"/>',
    "shield": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>',
    "alert-triangle": '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/><path d="M12 9v4M12 17h.01"/>',
    "check-circle": '<circle cx="12" cy="12" r="10"/><path d="m9 12 2 2 4-4"/>',
    "mic": '<path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z"/><path d="M19 10v2a7 7 0 0 1-14 0v-2"/><line x1="12" y1="19" x2="12" y2="22"/>',
    "server": '<rect width="20" height="8" x="2" y="2" rx="2"/><rect width="20" height="8" x="2" y="14" rx="2"/><line x1="6" y1="6" x2="6.01" y2="6"/><line x1="6" y1="18" x2="6.01" y2="18"/>',
    "bar-chart": '<line x1="12" y1="20" x2="12" y2="10"/><line x1="18" y1="20" x2="18" y2="4"/><line x1="6" y1="20" x2="6" y2="16"/>',
    "layers": '<polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/>',
}


def svg_icon(name: str, color: str = "#38bdf8", size: int = 18) -> str:
    inner = _ICON_PATHS.get(name, _ICON_PATHS["box"])
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" '
        f'stroke-linecap="round" stroke-linejoin="round">{inner}</svg>'
    )


def inject_css() -> None:
    css_path = config.assets_dir / "styles.css"
    if css_path.exists():
        css = css_path.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def navigate_to(page_key: str, **state_updates: Any) -> None:
    st.session_state["current_page"] = page_key
    for k, v in state_updates.items():
        st.session_state[k] = v
    st.rerun()


def render_page_header(title: str, subtitle: str, badge_text: str | None = None, badge_tone: str = "cyan") -> None:
    badge_html = ""
    if badge_text:
        badge_html = f'<span class="mg-badge mg-badge-{badge_tone}"><span class="mg-badge-dot"></span>{html.escape(badge_text)}</span>'
    st.markdown(
        f"""
        <div class="mg-page-header mg-fade-in">
          <div>
            <h1 class="mg-page-title">{html.escape(title)}</h1>
            <p class="mg-page-subtitle">{html.escape(subtitle)}</p>
          </div>
          <div style="padding-top:4px;">{badge_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def status_badge(text: str) -> str:
    low = text.lower().strip()
    if low in {"normal", "active", "model available", "monitoring", "connected", "connected (streaming)", "resolved", "dataset available", "ok"}:
        tone = "green"
    elif low in {"abnormal", "abnormality detected", "critical", "error", "microphone disconnected", "disconnected", "incompatible"}:
        tone = "red"
    elif low in {
        "warning",
        "training required",
        "evaluation required",
        "model unavailable",
        "model not available",
        "maintenance",
        "waiting for audio",
        "waiting for microphone permission",
        "connecting",
        "processing audio",
        "unresolved",
        "dataset required",
    }:
        tone = "amber"
    else:
        tone = "slate"
    return f'<span class="mg-badge mg-badge-{tone}"><span class="mg-badge-dot"></span>{html.escape(text)}</span>'


def render_kpi_card(label: str, value: str | int, note: str, icon: str, accent: str = "cyan") -> None:
    palette = {
        "green": ("#059669", "#ecfdf5"),
        "red": ("#dc2626", "#fef2f2"),
        "amber": ("#d97706", "#fffbeb"),
        "cyan": ("#062849", "#eff6ff"),
        "orange": ("#ea580c", "#fff7ed"),
    }
    fg, bg = palette.get(accent, palette["cyan"])
    st.markdown(
        f"""
        <div class="mg-kpi-card mg-fade-in">
          <div class="mg-kpi-top">
            <span class="mg-kpi-label">{html.escape(label)}</span>
            <div class="mg-kpi-icon" style="background:{bg};">{svg_icon(icon, fg, 17)}</div>
          </div>
          <div class="mg-kpi-value">{html.escape(str(value))}</div>
          <div class="mg-kpi-note">{html.escape(note)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_empty_state(title: str, body: str) -> None:
    st.markdown(
        f"""
        <div class="mg-empty">
          <div class="mg-empty-title">{html.escape(title)}</div>
          <div class="mg-empty-body">{html.escape(body)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_disclaimer() -> None:
    st.markdown(
        """
        <div class="mg-disclaimer">
          MachineGuard AI is an acoustic screening and predictive-maintenance support tool.
          Detection outputs and anomaly scores do not constitute guaranteed fault diagnoses
          and must not replace qualified physical inspection or lockout/tagout safety procedures.
        </div>
        """,
        unsafe_allow_html=True,
    )


def fmt_timestamp(val: Any) -> str:
    if isinstance(val, datetime):
        return val.strftime("%Y-%m-%d %H:%M:%S")
    return str(val)[:19] if val else "N/A"


def fmt_confidence(confidence: float | None, is_calibrated: bool) -> str:
    if confidence is None:
        return "N/A"
    suffix = " (cal.)" if is_calibrated else " (uncal.)"
    return f"{confidence * 100:.1f}%{suffix}"


PLOTLY_CONFIG: dict[str, Any] = {
    "displayModeBar": "hover",
    "responsive": True,
    "displaylogo": False,
}


def db_export_signature(metrics: dict[str, Any], *, scope_key: str = "default") -> tuple[Any, ...]:
    """Lightweight deterministic key representing real DB or demo state so exports stay isolated & cached."""
    recent = metrics.get("recent_activity") or []
    latest_ts = str(recent[0]["timestamp"]) if recent else ""
    return (
        scope_key,
        int(metrics.get("total_machines", 0)),
        int(metrics.get("normal_machines", 0)),
        int(metrics.get("abnormal_machines", 0)),
        int(metrics.get("total_detections", 0)),
        int(metrics.get("total_alerts", 0)),
        int(metrics.get("unresolved_alerts", 0)),
        int(metrics.get("models_available", 0)),
        latest_ts,
    )


@st.cache_data(show_spinner=False, ttl=120)
def cached_fleet_pdf(sig: tuple[Any, ...], owner_user_id: int | None = None, is_demo: bool = False) -> bytes:
    from src.database import get_dashboard_metrics, list_alerts, list_detections, list_machines, list_model_evaluations
    from src.demo_data import get_demo_alerts, get_demo_dashboard_metrics, get_demo_detections, get_demo_machines
    from src.report_generator import generate_fleet_summary_pdf

    _ = sig
    if is_demo:
        return generate_fleet_summary_pdf(
            metrics=get_demo_dashboard_metrics(),
            machines=get_demo_machines(),
            alerts=get_demo_alerts(),
            evaluations=list_model_evaluations(),
            detections=get_demo_detections(),
        )
    return generate_fleet_summary_pdf(
        metrics=get_dashboard_metrics(owner_user_id=owner_user_id),
        machines=list_machines(owner_user_id=owner_user_id),
        alerts=list_alerts(limit=500, owner_user_id=owner_user_id),
        evaluations=list_model_evaluations(),
        detections=list_detections(limit=500, owner_user_id=owner_user_id),
    )


@st.cache_data(show_spinner=False, ttl=120)
def cached_project_zip(sig: tuple[Any, ...], owner_user_id: int | None = None, is_demo: bool = False) -> bytes:
    from src.database import get_dashboard_metrics, list_alerts, list_detections, list_machines, list_model_evaluations
    from src.demo_data import get_demo_alerts, get_demo_dashboard_metrics, get_demo_detections, get_demo_machines
    from src.report_generator import generate_project_bundle_zip

    _ = sig
    if is_demo:
        return generate_project_bundle_zip(
            metrics=get_demo_dashboard_metrics(),
            machines=get_demo_machines(),
            detections=get_demo_detections(),
            alerts=get_demo_alerts(),
            evaluations=list_model_evaluations(),
        )
    return generate_project_bundle_zip(
        metrics=get_dashboard_metrics(owner_user_id=owner_user_id),
        machines=list_machines(owner_user_id=owner_user_id),
        detections=list_detections(limit=2000, owner_user_id=owner_user_id),
        alerts=list_alerts(limit=1000, owner_user_id=owner_user_id),
        evaluations=list_model_evaluations(),
    )


@st.cache_data(show_spinner=False, ttl=120)
def cached_detections_csv(sig: tuple[Any, ...], owner_user_id: int | None = None, is_demo: bool = False) -> bytes:
    from src.database import list_detections
    from src.demo_data import get_demo_detections
    from src.report_generator import generate_detections_csv

    _ = sig
    rows = get_demo_detections() if is_demo else list_detections(limit=2000, owner_user_id=owner_user_id)
    return generate_detections_csv(rows)


def _base_plotly_layout(title: str, height: int = 300) -> dict[str, Any]:
    return {
        "title": {"text": title, "font": {"size": 13.5, "color": "#062849"}, "x": 0.01},
        "paper_bgcolor": "#ffffff",
        "plot_bgcolor": "#f8fafc",
        "font": {"color": "#334155", "size": 11},
        "height": height,
        "margin": {"l": 48, "r": 18, "t": 40, "b": 42},
        "xaxis": {"gridcolor": "#e2e8f0", "zerolinecolor": "#cbd5e1"},
        "yaxis": {"gridcolor": "#e2e8f0", "zerolinecolor": "#cbd5e1"},
        "hoverlabel": {
            "bgcolor": "#062849",
            "bordercolor": "#f97316",
            "font": {"color": "#ffffff", "size": 11.5, "family": "Inter, Segoe UI, sans-serif"},
        },
        "transition": {"duration": 220, "easing": "cubic-in-out"},
    }


def make_waveform_figure(audio: np.ndarray, sample_rate: int, title: str = "Waveform (Time Domain)", color: str = "#10b981", height: int = 250) -> go.Figure:
    times, env = compute_waveform_trace(audio, sample_rate)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=times,
            y=env,
            mode="lines",
            line={"color": color, "width": 1.1},
            name="Amplitude",
            hovertemplate="t=%{x:.2f}s<br>amp=%{y:.4f}<extra></extra>",
        )
    )
    layout = _base_plotly_layout(title, height=height)
    layout["xaxis"]["title"] = "Time (s)"
    layout["yaxis"]["title"] = "Amplitude"
    fig.update_layout(**layout)
    return fig


def make_spectrogram_figure(audio: np.ndarray, sample_rate: int, title: str = "STFT Spectrogram (dB)", height: int = 270) -> go.Figure:
    times, freqs, db = compute_spectrogram_data(audio, sample_rate)
    fig = go.Figure()
    if db.size > 0:
        fig.add_trace(
            go.Heatmap(
                x=times,
                y=freqs,
                z=db,
                colorscale="Viridis",
                colorbar={"title": "dB", "thickness": 12, "tickfont": {"color": "#334155"}},
                hovertemplate="t=%{x:.2f}s<br>f=%{y:.0f} Hz<br>%{z:.1f} dB<extra></extra>",
            )
        )
    layout = _base_plotly_layout(title, height=height)
    layout["xaxis"]["title"] = "Time (s)"
    layout["yaxis"]["title"] = "Frequency (Hz)"
    fig.update_layout(**layout)
    return fig


def make_confusion_matrix_figure(cm: list[list[int]], labels: list[str], title: str = "Confusion Matrix (Held-Out Test Set)") -> go.Figure:
    z = np.asarray(cm, dtype=int)
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=[f"Pred: {l}" for l in labels],
            y=[f"Actual: {l}" for l in labels],
            colorscale=[[0, "#eff6ff"], [0.5, "#0b3a66"], [1, "#f97316"]],
            text=z,
            texttemplate="%{text}",
            textfont={"size": 15, "color": "#062849"},
            showscale=True,
            colorbar={"thickness": 12},
        )
    )
    layout = _base_plotly_layout(title, height=330)
    layout["margin"] = {"l": 68, "r": 24, "t": 40, "b": 58}
    layout["yaxis"]["autorange"] = "reversed"
    fig.update_layout(**layout)
    return fig


def render_category_card_html(cat: dict[str, Any]) -> str:
    icon_color = "#059669" if cat["model_status"] == MODEL_STATUS_AVAILABLE else "#f97316"
    icon_bg = "#ecfdf5" if cat["model_status"] == MODEL_STATUS_AVAILABLE else "#fff7ed"
    icon_bdr = "#a7f3d0" if cat["model_status"] == MODEL_STATUS_AVAILABLE else "#fed7aa"
    examples = ", ".join(cat["examples"][:4])
    return f"""
    <div class="mg-cat-card">
      <div>
        <div style="display:flex;align-items:flex-start;justify-content:space-between;gap:6px;margin-bottom:8px;">
          <div style="display:flex;align-items:center;gap:8px;min-width:0;">
            <div style="width:32px;height:32px;border-radius:8px;background:{icon_bg};border:1px solid {icon_bdr};display:flex;align-items:center;justify-content:center;flex-shrink:0;">
              {svg_icon(cat['icon'], icon_color, 16)}
            </div>
            <h3 class="mg-cat-title" style="min-width:0;">{html.escape(cat['name'])}</h3>
          </div>
        </div>
        <div style="margin-bottom:8px;">{status_badge(cat['model_status'])}</div>
        <p class="mg-cat-desc">{html.escape(cat['description'])}</p>
        <div class="mg-cat-examples">Examples: {html.escape(examples)}</div>
      </div>
      <div class="mg-cat-stats">
        <span><strong>{cat['machine_count']}</strong> machines</span>
        <span><strong>{cat['detection_count']}</strong> detections</span>
        <span>{'Live Ready' if cat['model_available'] else 'Training Needed'}</span>
      </div>
    </div>
    """
