"""Real-time AI Maintenance Copilot & custom Matplotlib visualization engine.

Works 100% locally out of the box using genuine SQLite records and audio waveforms —
with optional bring-your-own OpenAI-compatible LLM enrichment (never hardcoded credentials).
"""

from __future__ import annotations

import io
import json
import os
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.audio_processing import compute_spectrogram_data, compute_waveform_trace, preprocess_audio, validate_wav_input
from src.config import CATEGORY_BY_SLUG, config
from src.database import (
    get_dashboard_metrics,
    list_alerts,
    list_categories,
    list_detections,
    list_machines,
    list_model_evaluations,
)

# Light-industrial Matplotlib palette matched to MachineGuard AI logo (Navy + Safety Orange + White)
_BG = "#FFFFFF"
_PANEL = "#F8FAFC"
_GRID = "#E2E8F0"
_TEXT = "#062849"
_MUTED = "#475569"
_GREEN = "#059669"
_CYAN = "#062849"
_AMBER = "#F97316"
_RED = "#DC2626"


@dataclass
class CopilotChart:
    """Generated high-DPI PNG chart attached to a Copilot response."""

    title: str
    filename: str
    png_bytes: bytes
    caption: str


@dataclass
class CopilotResponse:
    """Structured answer produced by the AI Maintenance Copilot."""

    markdown: str
    charts: list[CopilotChart] = field(default_factory=list)
    used_llm: bool = False
    command_matched: str | None = None


SLASH_COMMANDS: list[tuple[str, str]] = [
    ("/summary", "Full fleet health summary + KPI breakdown chart"),
    ("/models", "Model leaderboard chart (Accuracy, F1, ROC-AUC across all 9 trained categories)"),
    ("/compare", "Algorithm comparison chart for a specific category (e.g. /compare pumps)"),
    ("/alerts", "Open & resolved alerts summary + severity distribution chart"),
    ("/machines", "Registered machines overview + category coverage chart"),
    ("/timeline", "14-day Normal vs Abnormal detection timeline chart"),
    ("/spectrum", "FFT frequency spectrum of the latest retained recording (or /spectrum <category>)"),
    ("/waveform", "Waveform & STFT spectrogram PNG of the latest retained recording"),
    ("/help", "List all slash commands and example natural-language prompts"),
]


def _style_ax(ax: Any, title: str = "", xlabel: str = "", ylabel: str = "") -> None:
    ax.set_facecolor(_PANEL)
    ax.grid(color=_GRID, linestyle="--", linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=_MUTED, labelsize=8.5)
    for spine in ax.spines.values():
        spine.set_color("#334155")
    if title:
        ax.set_title(title, color=_TEXT, fontsize=11.5, fontweight="bold", pad=10, loc="left")
    if xlabel:
        ax.set_xlabel(xlabel, color=_MUTED, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=_MUTED, fontsize=9)


def _fig_to_png(fig: Any) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=170, facecolor=_BG, edgecolor="none", bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def _dedupe_latest_evals(evaluations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    latest: list[dict[str, Any]] = []
    for ev in evaluations:
        slug = str(ev.get("category_slug", ""))
        if slug not in seen:
            seen.add(slug)
            latest.append(ev)
    latest.sort(key=lambda e: float(e.get("f1_score", 0.0)), reverse=True)
    return latest


def chart_model_leaderboard(evaluations: list[dict[str, Any]]) -> CopilotChart | None:
    latest = _dedupe_latest_evals(evaluations)
    if not latest:
        return None
    names = [e["category_name"] for e in latest][::-1]
    f1s = [float(e["f1_score"]) * 100 for e in latest][::-1]
    aucs = [float(e["roc_auc"]) * 100 if e.get("roc_auc") is not None else 0.0 for e in latest][::-1]
    accs = [float(e["accuracy"]) * 100 for e in latest][::-1]

    y = np.arange(len(names))
    h = 0.26
    fig, ax = plt.subplots(figsize=(9.2, max(4.2, 0.55 * len(names) + 1.4)), facecolor=_BG)
    ax.barh(y + h, accs, height=h, color=_CYAN, label="Accuracy (%)")
    ax.barh(y, f1s, height=h, color=_GREEN, label="F1-Score (%)")
    ax.barh(y - h, aucs, height=h, color=_AMBER, label="ROC-AUC (×100)")
    ax.set_yticks(y)
    ax.set_yticklabels(names, color=_TEXT, fontsize=9)
    ax.set_xlim(0, 108)
    _style_ax(ax, "MachineGuard AI — Trained Model Leaderboard (Held-Out Test Set)", "Score (%)", "")
    ax.legend(facecolor=_PANEL, edgecolor="#334155", labelcolor=_TEXT, fontsize=8.5, loc="lower right")
    for idx, f1_val in enumerate(f1s):
        ax.text(f1_val + 1.2, idx, f"{f1_val:.1f}%", va="center", color=_TEXT, fontsize=7.5)
    return CopilotChart(
        title="Model Leaderboard",
        filename="machineguard_model_leaderboard.png",
        png_bytes=_fig_to_png(fig),
        caption="Held-out GroupShuffleSplit(recording_id) performance across active trained categories.",
    )


def chart_algorithm_comparison(ev: dict[str, Any]) -> CopilotChart | None:
    comp = ev.get("comparison") or []
    if not comp:
        return None
    models = [c["model_name"] for c in comp]
    x = np.arange(len(models))
    w = 0.2
    fig, ax = plt.subplots(figsize=(8.6, 4.3), facecolor=_BG)
    for offset, key, color, label in [
        (-1.5 * w, "accuracy", _CYAN, "Accuracy"),
        (-0.5 * w, "precision", _AMBER, "Precision"),
        (0.5 * w, "recall", _RED, "Recall"),
        (1.5 * w, "f1_score", _GREEN, "F1-Score"),
    ]:
        vals = [float(c.get(key) or 0.0) * 100 for c in comp]
        ax.bar(x + offset, vals, width=w, color=color, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels(models, color=_TEXT, fontsize=8.5, rotation=10)
    ax.set_ylim(0, 110)
    _style_ax(ax, f"Algorithm Comparison — {ev['category_name']} ({ev['version']})", "", "Score (%)")
    ax.legend(facecolor=_PANEL, edgecolor="#334155", labelcolor=_TEXT, fontsize=8.5, ncol=4, loc="upper right")
    return CopilotChart(
        title=f"{ev['category_name']} Comparison",
        filename=f"machineguard_compare_{ev['category_slug']}.png",
        png_bytes=_fig_to_png(fig),
        caption=f"Identical leak-free split comparison for {ev['category_name']} ({ev['dataset_source']}).",
    )


def chart_fleet_and_coverage(categories: list[dict[str, Any]], metrics: dict[str, Any], alerts: list[dict[str, Any]]) -> CopilotChart:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 4.0), facecolor=_BG)
    fig.patch.set_facecolor(_BG)

    ready = sum(1 for c in categories if c["model_available"])
    pending = len(categories) - ready
    ax1.set_facecolor(_PANEL)
    wedges, texts, autotexts = ax1.pie(
        [ready, pending],
        labels=["Model Available", "Training Required"],
        colors=[_GREEN, _AMBER],
        autopct="%1.0f%%",
        startangle=140,
        wedgeprops={"width": 0.42, "edgecolor": _BG, "linewidth": 2},
        textprops={"color": _TEXT, "fontsize": 8.5},
    )
    for t in autotexts:
        t.set_color("#FFFFFF")
        t.set_fontweight("bold")
    ax1.set_title("Category Model Readiness (13 Total)", color=_TEXT, fontsize=10.5, fontweight="bold", pad=10)

    sev_counts = {
        "Critical": sum(1 for a in alerts if a["severity"] == "Critical"),
        "Warning": sum(1 for a in alerts if a["severity"] == "Warning"),
        "Resolved": sum(1 for a in alerts if a["status"] == "Resolved"),
        "Normal Dets": int(metrics.get("prediction_distribution", {}).get("Normal", 0)),
        "Abnormal Dets": int(metrics.get("prediction_distribution", {}).get("Abnormal", 0)),
    }
    ax2.bar(list(sev_counts.keys()), list(sev_counts.values()), color=[_RED, _AMBER, _GREEN, _CYAN, "#FB7185"])
    _style_ax(ax2, "Operational Events & Alerts", "", "Count")
    ax2.tick_params(axis="x", rotation=18, colors=_TEXT, labelsize=8)
    ax2.yaxis.get_major_locator().set_params(integer=True)
    plt.tight_layout(pad=1.6)
    return CopilotChart(
        title="Fleet Readiness & Events",
        filename="machineguard_fleet_overview.png",
        png_bytes=_fig_to_png(fig),
        caption="Live readiness across all 12 primary categories + Other alongside recorded alert/detection counts.",
    )


def chart_detection_timeline(metrics: dict[str, Any]) -> CopilotChart | None:
    daily = metrics.get("daily_detections") or {}
    if not daily:
        return None
    days = sorted(daily.keys())
    norm = [daily[d]["Normal"] for d in days]
    abn = [daily[d]["Abnormal"] for d in days]
    oth = [daily[d]["Other"] for d in days]
    x = np.arange(len(days))
    fig, ax = plt.subplots(figsize=(8.8, 3.8), facecolor=_BG)
    ax.bar(x, norm, color=_GREEN, label="Normal")
    ax.bar(x, abn, bottom=norm, color=_RED, label="Abnormal")
    ax.bar(x, oth, bottom=np.array(norm) + np.array(abn), color=_AMBER, label="Other / Unavailable")
    ax.set_xticks(x)
    ax.set_xticklabels(days, rotation=25, ha="right", color=_TEXT, fontsize=8)
    _style_ax(ax, "14-Day Detection Activity Timeline", "Date (UTC)", "Detections")
    ax.legend(facecolor=_PANEL, edgecolor="#334155", labelcolor=_TEXT, fontsize=8.5)
    ax.yaxis.get_major_locator().set_params(integer=True)
    return CopilotChart(
        title="Detection Timeline",
        filename="machineguard_detection_timeline.png",
        png_bytes=_fig_to_png(fig),
        caption="Daily breakdown of stored Normal, Abnormal, and Unavailable detections.",
    )


def _locate_audio_for_analysis(preferred_category: str | None = None) -> tuple[Path | None, str]:
    """Locate latest retained uploaded WAV, or fall back to a clearly labelled dataset reference WAV."""
    dets = list_detections(category_slug=preferred_category, limit=25)
    for d in dets:
        ref = d.get("audio_ref")
        if ref:
            p = (config.uploads_dir / Path(ref).name).resolve()
            if config.uploads_dir.resolve() in p.parents and p.exists():
                return p, f"retained upload ({d['detection_code']})"
    if preferred_category:
        cat_dir = config.dataset_dir / preferred_category
        if cat_dir.is_dir():
            wavs = sorted(cat_dir.rglob("*.wav"))
            if wavs:
                return wavs[0], f"dataset reference ({preferred_category}/{wavs[0].name})"
    return None, "none"


def chart_audio_spectrum(wav_path: Path, source_label: str) -> CopilotChart:
    raw, sr, _meta = validate_wav_input(wav_path)
    processed, target_sr = preprocess_audio(raw, sr)
    n = min(processed.size, target_sr * 4)
    seg = processed[:n] * np.hanning(n)
    freqs = np.fft.rfftfreq(n, d=1.0 / target_sr)
    mag = np.abs(np.fft.rfft(seg))
    mag_db = 20.0 * np.log10(np.maximum(mag / max(float(np.max(mag)), 1e-8), 1e-5))
    peak_idx = int(np.argmax(mag[1:]) + 1) if mag.size > 2 else 0
    peak_freq = float(freqs[peak_idx]) if freqs.size else 0.0

    fig, ax = plt.subplots(figsize=(8.8, 3.8), facecolor=_BG)
    ax.plot(freqs, mag_db, color=_CYAN, linewidth=1.0)
    ax.fill_between(freqs, -100, mag_db, color=_CYAN, alpha=0.14)
    ax.axvline(peak_freq, color=_AMBER, linestyle="--", linewidth=1.1, label=f"Dominant Peak: {peak_freq:.0f} Hz")
    ax.set_xlim(0, target_sr / 2)
    ax.set_ylim(-95, 5)
    _style_ax(ax, f"FFT Frequency Spectrum — {source_label}", "Frequency (Hz)", "Magnitude (dB)")
    ax.legend(facecolor=_PANEL, edgecolor="#334155", labelcolor=_TEXT, fontsize=8.5)
    return CopilotChart(
        title="FFT Acoustic Spectrum",
        filename="machineguard_fft_spectrum.png",
        png_bytes=_fig_to_png(fig),
        caption=f"Computed directly from {source_label} (SR={target_sr} Hz, peak={peak_freq:.1f} Hz).",
    )


def chart_audio_waveform_spectrogram(wav_path: Path, source_label: str) -> CopilotChart:
    raw, sr, _meta = validate_wav_input(wav_path)
    processed, target_sr = preprocess_audio(raw, sr)
    t_env, env = compute_waveform_trace(processed, target_sr, max_points=1800)
    times, freqs, db = compute_spectrogram_data(processed, target_sr)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.8, 5.4), facecolor=_BG)
    ax1.plot(t_env, env, color=_GREEN, linewidth=0.9)
    _style_ax(ax1, f"Waveform — {source_label}", "Time (s)", "Amplitude")

    if db.size > 0:
        im = ax2.pcolormesh(times, freqs, db, shading="auto", cmap="viridis")
        cbar = fig.colorbar(im, ax=ax2, pad=0.02)
        cbar.ax.tick_params(colors=_MUTED, labelsize=7.5)
        cbar.set_label("dB", color=_MUTED, fontsize=8)
    _style_ax(ax2, "STFT Spectrogram (dB)", "Time (s)", "Frequency (Hz)")
    plt.tight_layout(pad=1.4)
    return CopilotChart(
        title="Waveform & Spectrogram",
        filename="machineguard_waveform_spectrogram.png",
        png_bytes=_fig_to_png(fig),
        caption=f"Preprocessed mono signal visualization from {source_label}.",
    )


def _extract_category_from_text(text: str) -> str | None:
    low = text.lower()
    for slug, cat in CATEGORY_BY_SLUG.items():
        if slug in low or cat.name.lower() in low or cat.short_name.lower() in low:
            return slug
        for alias in cat.mimii_aliases:
            if alias in low:
                return slug
    return None


def _call_optional_llm(
    *,
    user_query: str,
    context_summary: str,
    api_url: str,
    api_key: str,
    model_name: str,
) -> str | None:
    """Call an optional user-configured OpenAI-compatible LLM endpoint safely."""
    if not api_url or not api_key or not model_name:
        return None
    endpoint = api_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model_name,
        "temperature": 0.2,
        "max_tokens": 500,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are MachineGuard AI Copilot, an industrial predictive-maintenance analyst. "
                    "Answer strictly from the provided live JSON telemetry. Never invent machines, alerts, "
                    "or accuracy numbers. Remind users that acoustic screening is not a guaranteed fault diagnosis."
                ),
            },
            {
                "role": "user",
                "content": f"LIVE TELEMETRY JSON:\n{context_summary}\n\nUSER QUESTION:\n{user_query}",
            },
        ],
    }
    try:
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
                "User-Agent": "MachineGuardAI/1.0",
            },
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return str(data["choices"][0]["message"]["content"]).strip()
    except Exception:
        return None


def run_copilot_query(
    query: str,
    *,
    llm_api_url: str = "",
    llm_api_key: str = "",
    llm_model: str = "",
    owner_user_id: int | None = None,
    is_demo: bool = False,
) -> CopilotResponse:
    """Process a slash command or natural-language question using isolated demo or user-scoped DB state."""
    q = (query or "").strip()
    low = q.lower()

    if is_demo:
        from src.demo_data import (
            get_demo_alerts,
            get_demo_categories,
            get_demo_dashboard_metrics,
            get_demo_detections,
            get_demo_machines,
        )

        metrics = get_demo_dashboard_metrics()
        categories = get_demo_categories()
        machines = get_demo_machines()
        alerts = get_demo_alerts()
        detections = get_demo_detections()
    else:
        metrics = get_dashboard_metrics(owner_user_id=owner_user_id)
        categories = list_categories(owner_user_id=owner_user_id)
        machines = list_machines(owner_user_id=owner_user_id)
        alerts = list_alerts(limit=300, owner_user_id=owner_user_id)
        detections = list_detections(limit=100, owner_user_id=owner_user_id)
    evaluations = list_model_evaluations()
    latest_evals = _dedupe_latest_evals(evaluations)
    cat_hint = _extract_category_from_text(low)

    charts: list[CopilotChart] = []
    cmd: str | None = None

    if low.startswith("/help") or "commands" in low:
        cmd = "/help"
        lines = ["### Available Slash Commands", ""]
        for c, desc in SLASH_COMMANDS:
            lines.append(f"- **`{c}`** — {desc}")
        lines.append("\nYou can also ask natural-language questions such as *\"Which model performs best?\"*, *\"Compare valves algorithms\"*, *\"Show open alerts\"*, or *\"Plot FFT spectrum for electric motors\"*.")
        return CopilotResponse(markdown="\n".join(lines), command_matched=cmd)

    if low.startswith("/models") or any(k in low for k in ("leaderboard", "best model", "accuracy", "roc-auc", "f1")):
        cmd = "/models"
        c = chart_model_leaderboard(evaluations)
        if c:
            charts.append(c)
        lines = [
            f"### Model Registry Summary ({metrics['models_available']} / {metrics['total_categories']} Ready)",
            "",
            "| Category | Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |",
            "|---|---|---|---|---|---|---|",
        ]
        for ev in latest_evals:
            auc = f"{float(ev['roc_auc']):.3f}" if ev.get("roc_auc") is not None else "N/A"
            lines.append(
                f"| {ev['category_name']} | {ev['model_name']} | {ev['accuracy']*100:.1f}% | "
                f"{ev['precision']*100:.1f}% | {ev['recall']*100:.1f}% | {ev['f1_score']*100:.1f}% | {auc} |"
            )
        pending = [cat["name"] for cat in categories if not cat["model_available"]]
        if pending:
            lines.append(f"\n**Training Required ({len(pending)}):** {', '.join(pending)}.")
        md = "\n".join(lines)

    elif low.startswith("/compare") or "compare" in low:
        cmd = "/compare"
        target_ev = None
        if cat_hint:
            target_ev = next((e for e in latest_evals if e["category_slug"] == cat_hint), None)
        if target_ev is None and latest_evals:
            target_ev = latest_evals[0]
        if target_ev is None:
            md = "No trained model evaluations are available yet to compare."
        else:
            ch = chart_algorithm_comparison(target_ev)
            if ch:
                charts.append(ch)
            lines = [
                f"### Algorithm Comparison — {target_ev['category_name']} (`{target_ev['version']}`)",
                f"Dataset: **{target_ev['dataset_source']}** · Split: `{target_ev['split_strategy']}`",
                "",
                "| Algorithm | Accuracy | Precision | Recall | F1-Score | ROC-AUC |",
                "|---|---|---|---|---|---|",
            ]
            for row in target_ev.get("comparison", []):
                auc = f"{float(row['roc_auc']):.3f}" if row.get("roc_auc") is not None else "N/A"
                lines.append(
                    f"| {row['model_name']} | {row['accuracy']*100:.1f}% | {row['precision']*100:.1f}% | "
                    f"{row['recall']*100:.1f}% | {row['f1_score']*100:.1f}% | {auc} |"
                )
            md = "\n".join(lines)

    elif low.startswith("/spectrum") or "spectrum" in low or "fft" in low or "frequency" in low:
        cmd = "/spectrum"
        wav_path, src_lbl = _locate_audio_for_analysis(cat_hint)
        if wav_path is None:
            md = "No retained uploaded audio recording or matching category reference WAV was found. Upload a WAV file on **Audio Upload** or specify a trained category such as `/spectrum electric_motors`."
        else:
            charts.append(chart_audio_spectrum(wav_path, src_lbl))
            md = f"### Acoustic Frequency Spectrum\nGenerated real FFT spectrum directly from **{src_lbl}** using the unified preprocessing pipeline."

    elif low.startswith("/waveform") or "waveform" in low or "spectrogram" in low:
        cmd = "/waveform"
        wav_path, src_lbl = _locate_audio_for_analysis(cat_hint)
        if wav_path is None:
            md = "No retained uploaded audio recording or matching category reference WAV was found. Try `/waveform pumps` or upload a WAV first."
        else:
            charts.append(chart_audio_waveform_spectrogram(wav_path, src_lbl))
            md = f"### Waveform & STFT Spectrogram\nGenerated high-resolution PNG analysis from **{src_lbl}**."

    elif low.startswith("/timeline") or "timeline" in low or "trend" in low:
        cmd = "/timeline"
        ch = chart_detection_timeline(metrics)
        if ch:
            charts.append(ch)
            md = f"### Detection Activity Timeline\nTotal stored detections: **{metrics['total_detections']}** (Normal: {metrics['prediction_distribution'].get('Normal', 0)}, Abnormal: {metrics['prediction_distribution'].get('Abnormal', 0)})."
        else:
            md = "No detections have been logged yet in the last 14 days. Run an audio upload analysis or live monitoring session to populate the timeline."

    elif low.startswith("/alerts") or "alert" in low or "fault" in low or "abnormal" in low:
        cmd = "/alerts"
        charts.append(chart_fleet_and_coverage(categories, metrics, alerts))
        open_alerts = [a for a in alerts if a["status"] == "Unresolved"]
        if not open_alerts:
            md = f"### Alerts Overview\nThere are currently **0 unresolved alerts** ({len(alerts)} total historical alerts recorded)."
        else:
            lines = [f"### Active Unresolved Alerts ({len(open_alerts)})", ""]
            for a in open_alerts[:8]:
                lines.append(f"- **`{a['alert_code']}`** [{a['severity']}] — **{a['machine_code']}**: {a['title']}")
            md = "\n".join(lines)

    elif low.startswith("/machines") or "machine" in low or "asset" in low:
        cmd = "/machines"
        charts.append(chart_fleet_and_coverage(categories, metrics, alerts))
        if not machines:
            md = "### Registered Machines\n**0 machines** are currently registered in SQLite. Open **Machine Management** to register your first asset."
        else:
            lines = [f"### Registered Machines ({len(machines)})", ""]
            for m in machines[:12]:
                lines.append(f"- **`{m['machine_code']}`** — {m['name']} ({m['category_name']}) · Health: **{m['health_status']}**")
            md = "\n".join(lines)

    else:
        cmd = "/summary"
        charts.append(chart_fleet_and_coverage(categories, metrics, alerts))
        if latest_evals:
            lb = chart_model_leaderboard(evaluations)
            if lb:
                charts.append(lb)
        top = latest_evals[0] if latest_evals else None
        top_txt = f"Top-performing category model: **{top['category_name']}** ({top['model_name']}, **{top['f1_score']*100:.1f}% F1**, **{(top['roc_auc'] or 0):.3f} ROC-AUC**)." if top else "No trained models registered yet."
        md = (
            f"### Fleet Operations Summary\n"
            f"- **Registered Machines:** {metrics['total_machines']} (Monitored live: {metrics['monitored_machines']})\n"
            f"- **Total Detections:** {metrics['total_detections']} (Abnormal machines: {metrics['abnormal_machines']})\n"
            f"- **Unresolved Alerts:** {metrics['unresolved_alerts']} / {metrics['total_alerts']} total\n"
            f"- **Models Ready:** {metrics['models_available']} / {metrics['total_categories']} categories\n"
            f"- {top_txt}\n\n"
            "Try slash commands like `/models`, `/compare valves`, `/spectrum electric_motors`, `/waveform pumps`, or `/timeline`."
        )

    # Optional user-supplied LLM enrichment (strictly grounded in real JSON telemetry)
    used_llm = False
    if llm_api_url and llm_api_key and llm_model:
        ctx = json.dumps(
            {
                "metrics": {k: v for k, v in metrics.items() if k != "recent_activity"},
                "registered_machine_count": len(machines),
                "open_alerts": len([a for a in alerts if a["status"] == "Unresolved"]),
                "top_models": [
                    {
                        "category": e["category_name"],
                        "model": e["model_name"],
                        "accuracy": round(float(e["accuracy"]), 3),
                        "f1": round(float(e["f1_score"]), 3),
                        "roc_auc": round(float(e["roc_auc"]), 3) if e.get("roc_auc") is not None else None,
                    }
                    for e in latest_evals
                ],
                "recent_detections_count": len(detections),
            },
            default=str,
        )
        llm_reply = _call_optional_llm(
            user_query=q,
            context_summary=ctx,
            api_url=llm_api_url,
            api_key=llm_api_key,
            model_name=llm_model,
        )
        if llm_reply:
            md = f"{llm_reply}\n\n---\n{md}"
            used_llm = True

    return CopilotResponse(markdown=md, charts=charts, used_llm=used_llm, command_matched=cmd)
