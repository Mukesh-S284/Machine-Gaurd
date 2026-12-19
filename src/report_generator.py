"""CSV and PDF diagnostic report generation from real MachineGuard AI database records."""

from __future__ import annotations

import csv
import io
import json
import zipfile
from datetime import datetime, timezone
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image as RLImage, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from src.config import config

_LOGO_FULL_PATH = config.assets_dir / "logo_full.png"


def _fmt_dt(val: Any) -> str:
    if isinstance(val, datetime):
        return val.strftime("%Y-%m-%d %H:%M:%S UTC")
    return str(val) if val else "N/A"


def generate_detections_csv(detections: list[dict[str, Any]]) -> bytes:
    """Export real detection records as UTF-8 CSV bytes."""
    buf = io.StringIO()
    fieldnames = [
        "detection_code",
        "timestamp",
        "machine_code",
        "machine_name",
        "category_name",
        "detection_mode",
        "prediction",
        "specific_fault_label",
        "confidence",
        "confidence_is_calibrated",
        "anomaly_score",
        "model_name",
        "model_version",
        "audio_duration_sec",
        "sample_rate",
        "analysis_latency_ms",
        "alert_status",
        "suggested_action",
    ]
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for d in detections:
        writer.writerow(
            {
                "detection_code": d.get("detection_code", ""),
                "timestamp": _fmt_dt(d.get("timestamp")),
                "machine_code": d.get("machine_code", ""),
                "machine_name": d.get("machine_name", ""),
                "category_name": d.get("category_name", ""),
                "detection_mode": d.get("detection_mode", ""),
                "prediction": d.get("prediction", ""),
                "specific_fault_label": d.get("specific_fault_label") or "",
                "confidence": f"{d['confidence']:.4f}" if d.get("confidence") is not None else "",
                "confidence_is_calibrated": d.get("confidence_is_calibrated", False),
                "anomaly_score": f"{d['anomaly_score']:.4f}" if d.get("anomaly_score") is not None else "",
                "model_name": d.get("model_name", ""),
                "model_version": d.get("model_version", ""),
                "audio_duration_sec": f"{d['audio_duration_sec']:.2f}" if d.get("audio_duration_sec") is not None else "",
                "sample_rate": d.get("sample_rate") or "",
                "analysis_latency_ms": f"{d['analysis_latency_ms']:.2f}" if d.get("analysis_latency_ms") is not None else "",
                "alert_status": d.get("alert_status", "None"),
                "suggested_action": d.get("suggested_action", ""),
            }
        )
    return buf.getvalue().encode("utf-8")


def generate_detection_pdf(detection: dict[str, Any]) -> bytes:
    """Generate a single-detection PDF report from an actual detection record."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=letter,
        rightMargin=0.6 * inch,
        leftMargin=0.6 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.6 * inch,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "MGTitle",
        parent=styles["Heading1"],
        fontSize=19,
        textColor=colors.HexColor("#062849"),
        spaceAfter=4,
    )
    sub_style = ParagraphStyle(
        "MGSub",
        parent=styles["Normal"],
        fontSize=9.5,
        textColor=colors.HexColor("#475569"),
        spaceAfter=14,
    )
    section_style = ParagraphStyle(
        "MGSection",
        parent=styles["Heading2"],
        fontSize=12,
        textColor=colors.HexColor("#0F172A"),
        spaceBefore=12,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "MGBody",
        parent=styles["Normal"],
        fontSize=9.5,
        textColor=colors.HexColor("#1E293B"),
        leading=14,
    )

    story: list[Any] = []
    if _LOGO_FULL_PATH.exists():
        story.append(RLImage(str(_LOGO_FULL_PATH), width=2.2 * inch, height=2.2 * inch * 0.72))
        story.append(Spacer(1, 6))
    story.extend([
        Paragraph("MachineGuard AI — Acoustic Detection Report", title_style),
        Paragraph("Intelligent Machine Monitoring. Early Fault Detection.", sub_style),
    ])

    pred = str(detection.get("prediction", "Unknown"))
    banner_color = (
        colors.HexColor("#059669")
        if pred == "Normal"
        else colors.HexColor("#DC2626")
        if pred == "Abnormal"
        else colors.HexColor("#D97706")
    )
    banner_tbl = Table([[f"RESULT: {pred.upper()}"]], colWidths=[7.3 * inch])
    banner_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), banner_color),
                ("TEXTCOLOR", (0, 0), (-1, -1), colors.white),
                ("FONTNAME", (0, 0), (-1, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 12),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.append(banner_tbl)
    story.append(Spacer(1, 12))

    conf = detection.get("confidence")
    if conf is not None:
        cal_label = "Calibrated" if detection.get("confidence_is_calibrated") else "Uncalibrated"
        conf_text = f"{conf * 100:.1f}% ({cal_label})"
    else:
        conf_text = "Not available"

    story.append(Paragraph("Detection & Asset Summary", section_style))
    meta_rows = [
        ["Detection ID", str(detection.get("detection_code", "N/A")), "Analysis Date", _fmt_dt(detection.get("timestamp"))],
        ["Machine Name", str(detection.get("machine_name", "N/A")), "Machine ID", str(detection.get("machine_code", "N/A"))],
        ["Category", str(detection.get("category_name", "N/A")), "Detection Mode", str(detection.get("detection_mode", "N/A")).title()],
        ["Model Name", str(detection.get("model_name", "Unavailable")), "Model Version", str(detection.get("model_version", "N/A"))],
        ["Confidence / Score", conf_text, "Specific Fault", str(detection.get("specific_fault_label") or "Not supported / N/A")],
        [
            "Audio Duration",
            f"{detection['audio_duration_sec']:.2f} s" if detection.get("audio_duration_sec") is not None else "N/A",
            "Sample Rate",
            f"{detection['sample_rate']} Hz" if detection.get("sample_rate") else "N/A",
        ],
        [
            "Latency",
            f"{detection['analysis_latency_ms']:.1f} ms" if detection.get("analysis_latency_ms") is not None else "N/A",
            "Alert Status",
            str(detection.get("alert_status", "None")),
        ],
    ]
    meta_tbl = Table(meta_rows, colWidths=[1.45 * inch, 2.2 * inch, 1.45 * inch, 2.2 * inch])
    meta_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F1F5F9")),
                ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#F1F5F9")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    story.append(meta_tbl)

    story.append(Paragraph("Acoustic Feature Summary", section_style))
    feat_summary = detection.get("feature_summary") or {}
    if isinstance(feat_summary, dict) and feat_summary:
        feat_rows = [["Descriptor", "Value"]]
        for k, v in feat_summary.items():
            if k == "_total_features":
                feat_rows.append(["Total Extracted Features", str(int(v))])
            else:
                feat_rows.append([k.replace("_", " ").title(), f"{float(v):.6f}"])
        feat_tbl = Table(feat_rows, colWidths=[4.2 * inch, 3.1 * inch])
        feat_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(feat_tbl)
    else:
        story.append(Paragraph("No feature summary recorded for this detection.", body_style))

    story.append(Paragraph("Recommended Inspection Action", section_style))
    story.append(Paragraph(str(detection.get("suggested_action") or "Follow standard site inspection procedures."), body_style))

    story.append(Spacer(1, 18))
    story.append(
        Paragraph(
            "<i>Disclaimer: MachineGuard AI is an acoustic screening and predictive-maintenance decision-support "
            "tool. Predictions and anomaly scores are not guaranteed fault diagnoses and do not replace qualified "
            "physical inspection or lockout/tagout safety procedures.</i>",
            ParagraphStyle("MGDisc", parent=styles["Normal"], fontSize=8, textColor=colors.HexColor("#64748B"), leading=11),
        )
    )

    doc.build(story)
    return buf.getvalue()


def generate_machines_csv(machines: list[dict[str, Any]]) -> bytes:
    """Export registered machines as UTF-8 CSV bytes."""
    buf = io.StringIO()
    fields = [
        "machine_code", "name", "category_name", "machine_type", "manufacturer",
        "model_number", "location", "department", "installation_date",
        "operational_status", "health_status", "notes", "created_at",
    ]
    writer = csv.DictWriter(buf, fieldnames=fields)
    writer.writeheader()
    for m in machines:
        writer.writerow({k: _fmt_dt(m.get(k)) if k == "created_at" else (m.get(k) or "") for k in fields})
    return buf.getvalue().encode("utf-8")


def generate_alerts_csv(alerts: list[dict[str, Any]]) -> bytes:
    """Export alerts as UTF-8 CSV bytes."""
    buf = io.StringIO()
    fields = [
        "alert_code", "created_at", "machine_code", "machine_name", "category_name",
        "severity", "status", "title", "description", "suggested_inspection",
        "resolved_at", "resolution_notes",
    ]
    writer = csv.DictWriter(buf, fieldnames=fields)
    writer.writeheader()
    for a in alerts:
        writer.writerow({k: _fmt_dt(a.get(k)) if k in {"created_at", "resolved_at"} else (a.get(k) or "") for k in fields})
    return buf.getvalue().encode("utf-8")


def generate_fleet_summary_pdf(
    *,
    metrics: dict[str, Any],
    machines: list[dict[str, Any]],
    alerts: list[dict[str, Any]],
    evaluations: list[dict[str, Any]],
    detections: list[dict[str, Any]],
) -> bytes:
    """Generate an executive Fleet Predictive-Maintenance PDF report from real database records."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=letter,
        rightMargin=0.55 * inch,
        leftMargin=0.55 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("MGFleetTitle", parent=styles["Heading1"], fontSize=20, textColor=colors.HexColor("#0F172A"), spaceAfter=4)
    sub_style = ParagraphStyle("MGFleetSub", parent=styles["Normal"], fontSize=9.5, textColor=colors.HexColor("#475569"), spaceAfter=12)
    h2_style = ParagraphStyle("MGFleetH2", parent=styles["Heading2"], fontSize=12, textColor=colors.HexColor("#0F172A"), spaceBefore=14, spaceAfter=6)
    body_style = ParagraphStyle("MGFleetBody", parent=styles["Normal"], fontSize=9, textColor=colors.HexColor("#334155"), leading=13)

    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    story: list[Any] = []
    if _LOGO_FULL_PATH.exists():
        story.append(RLImage(str(_LOGO_FULL_PATH), width=2.1 * inch, height=2.1 * inch * 0.72))
        story.append(Spacer(1, 6))
    story.extend([
        Paragraph("MachineGuard AI — Executive Fleet Health Report", title_style),
        Paragraph(f"Intelligent Machine Monitoring. Early Fault Detection. &nbsp;|&nbsp; Generated: {now_str}", sub_style),
    ])

    # KPI Summary strip
    kpi_rows = [
        ["Registered Machines", "Active Alerts", "Total Detections", "Models Ready"],
        [
            str(metrics.get("total_machines", 0)),
            str(metrics.get("unresolved_alerts", 0)),
            str(metrics.get("total_detections", 0)),
            f"{metrics.get('models_available', 0)} / {metrics.get('total_categories', 13)}",
        ],
    ]
    kpi_tbl = Table(kpi_rows, colWidths=[1.85 * inch] * 4)
    kpi_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#94A3B8")),
                ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#F1F5F9")),
                ("TEXTCOLOR", (0, 1), (-1, 1), colors.HexColor("#0F172A")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 8),
                ("FONTSIZE", (0, 1), (-1, 1), 15),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    story.append(kpi_tbl)

    # Model Registry & Real Held-Out Metrics
    story.append(Paragraph("Active Model Evaluation Summary", h2_style))
    if evaluations:
        ev_rows = [["Category", "Model", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]]
        seen_cats: set[str] = set()
        for e in evaluations:
            slug = str(e.get("category_slug", ""))
            if slug in seen_cats:
                continue
            seen_cats.add(slug)
            ev_rows.append([
                str(e.get("category_name", slug))[:22],
                str(e.get("model_name", ""))[:18],
                f"{float(e.get('accuracy', 0)) * 100:.1f}%",
                f"{float(e.get('precision', 0)) * 100:.1f}%",
                f"{float(e.get('recall', 0)) * 100:.1f}%",
                f"{float(e.get('f1_score', 0)) * 100:.1f}%",
                f"{float(e['roc_auc']):.3f}" if e.get("roc_auc") is not None else "N/A",
            ])
        ev_tbl = Table(ev_rows, colWidths=[1.65 * inch, 1.45 * inch, 0.85 * inch, 0.85 * inch, 0.8 * inch, 0.85 * inch, 0.9 * inch])
        ev_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#059669")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(ev_tbl)
    else:
        story.append(Paragraph("No trained model evaluations recorded yet.", body_style))

    # Registered Machines
    story.append(Paragraph("Registered Machines", h2_style))
    if machines:
        m_rows = [["Machine ID", "Name", "Category", "Location", "Status", "Health"]]
        for m in machines[:25]:
            m_rows.append([
                str(m.get("machine_code", "")),
                str(m.get("name", ""))[:22],
                str(m.get("category_name", ""))[:20],
                str(m.get("location", ""))[:16],
                str(m.get("operational_status", "")),
                str(m.get("health_status", "")),
            ])
        m_tbl = Table(m_rows, colWidths=[1.05 * inch, 1.55 * inch, 1.55 * inch, 1.2 * inch, 1.0 * inch, 1.0 * inch])
        m_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(m_tbl)
    else:
        story.append(Paragraph("No machines are currently registered in the database.", body_style))

    # Recent Alerts
    story.append(Paragraph("Recent Alerts", h2_style))
    if alerts:
        a_rows = [["Alert ID", "Machine", "Severity", "Status", "Title"]]
        for a in alerts[:20]:
            a_rows.append([
                str(a.get("alert_code", "")),
                str(a.get("machine_code", "")),
                str(a.get("severity", "")),
                str(a.get("status", "")),
                str(a.get("title", ""))[:46],
            ])
        a_tbl = Table(a_rows, colWidths=[1.05 * inch, 1.0 * inch, 0.85 * inch, 0.9 * inch, 3.55 * inch])
        a_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#B91C1C")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#FEF2F2")]),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(a_tbl)
    else:
        story.append(Paragraph("No alerts recorded.", body_style))

    # Recent Detections
    story.append(Paragraph(f"Recent Detections ({len(detections)} total)", h2_style))
    if detections:
        d_rows = [["Detection ID", "Machine", "Category", "Mode", "Result", "Date"]]
        for d in detections[:20]:
            d_rows.append([
                str(d.get("detection_code", "")),
                str(d.get("machine_code", "")),
                str(d.get("category_name", ""))[:20],
                str(d.get("detection_mode", "")).title(),
                str(d.get("prediction", "")),
                _fmt_dt(d.get("timestamp"))[:16],
            ])
        d_tbl = Table(d_rows, colWidths=[1.1 * inch, 1.0 * inch, 1.55 * inch, 0.8 * inch, 1.3 * inch, 1.6 * inch])
        d_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(d_tbl)
    else:
        story.append(Paragraph("No detections recorded yet.", body_style))

    story.append(Spacer(1, 14))
    story.append(
        Paragraph(
            "<i>Disclaimer: MachineGuard AI provides acoustic screening and predictive-maintenance decision support. "
            "Results are not guaranteed fault diagnoses and do not replace qualified inspection or LOTO safety procedures.</i>",
            ParagraphStyle("MGDisc2", parent=styles["Normal"], fontSize=7.5, textColor=colors.HexColor("#64748B"), leading=10),
        )
    )
    doc.build(story)
    return buf.getvalue()


def generate_project_bundle_zip(
    *,
    metrics: dict[str, Any],
    machines: list[dict[str, Any]],
    detections: list[dict[str, Any]],
    alerts: list[dict[str, Any]],
    evaluations: list[dict[str, Any]],
) -> bytes:
    """Bundle CSV exports, model evaluation JSON, manifest, and executive PDF into one ZIP."""
    buf = io.BytesIO()
    manifest = {
        "application": "MachineGuard AI",
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
        "counts": {
            "machines": len(machines),
            "detections": len(detections),
            "alerts": len(alerts),
            "model_evaluations": len(evaluations),
            "models_available": metrics.get("models_available", 0),
        },
        "files": [
            "fleet_summary_report.pdf",
            "machines.csv",
            "detections.csv",
            "alerts.csv",
            "model_evaluations.json",
            "bundle_manifest.json",
        ],
    }
    pdf_bytes = generate_fleet_summary_pdf(
        metrics=metrics, machines=machines, alerts=alerts, evaluations=evaluations, detections=detections
    )
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("bundle_manifest.json", json.dumps(manifest, indent=2))
        zf.writestr("fleet_summary_report.pdf", pdf_bytes)
        zf.writestr("machines.csv", generate_machines_csv(machines))
        zf.writestr("detections.csv", generate_detections_csv(detections))
        zf.writestr("alerts.csv", generate_alerts_csv(alerts))
        zf.writestr("model_evaluations.json", json.dumps(evaluations, indent=2, default=str))
    return buf.getvalue()
