"""CSV and PDF diagnostic report generation from real MachineGuard AI database records."""

from __future__ import annotations

import csv
import io
from datetime import datetime
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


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
        textColor=colors.HexColor("#0F172A"),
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

    story: list[Any] = [
        Paragraph("MachineGuard AI — Acoustic Detection Report", title_style),
        Paragraph("Intelligent Machine Monitoring. Early Fault Detection.", sub_style),
    ]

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
