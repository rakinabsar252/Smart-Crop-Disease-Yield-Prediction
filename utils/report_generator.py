"""
Shared report generator used by the "Download Report" button on every
module's prediction page, plus the Dashboard's overall summary report.

Produces:
    generate_prediction_pdf(...)  -> PDF bytes for a single prediction
    generate_prediction_csv(...)  -> CSV bytes for a single prediction
    generate_dashboard_pdf(...)   -> PDF bytes summarizing all 4 modules
"""

import io
import csv
from datetime import datetime

from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage
)

PRIMARY_COLOR = colors.HexColor("#2E7D32")
CARD_COLOR = colors.HexColor("#F5F5F5")


def _base_styles():
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="ReportTitle", parent=styles["Title"], textColor=PRIMARY_COLOR, fontSize=20,
    ))
    styles.add(ParagraphStyle(
        name="ReportSubtitle", parent=styles["Normal"], textColor=colors.grey, fontSize=11,
    ))
    return styles


def _header(story, styles, title, subtitle):
    story.append(Paragraph("Smart Crop Disease &amp; Yield Prediction", styles["ReportSubtitle"]))
    story.append(Paragraph(title, styles["ReportTitle"]))
    story.append(Paragraph(subtitle, styles["ReportSubtitle"]))
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}", styles["ReportSubtitle"]
    ))
    story.append(Spacer(1, 16))


def _kv_table(rows):
    table = Table(rows, colWidths=[2.2 * inch, 3.8 * inch])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), CARD_COLOR),
        ("TEXTCOLOR", (0, 0), (0, -1), colors.black),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (1, 0), (1, -1), "Helvetica"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#DDDDDD")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    return table


def generate_prediction_pdf(module_name, model_key, fields: dict, image_bytes=None):
    """
    module_name: e.g. "Crop Disease Detection"
    model_key: the model used, e.g. "MobileNetV2"
    fields: ordered dict of label -> value to render as a table
    image_bytes: optional uploaded image (PNG/JPEG bytes) to embed, e.g. the
                 leaf photo used for a disease prediction
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=letter,
        topMargin=0.7 * inch, bottomMargin=0.7 * inch,
        leftMargin=0.8 * inch, rightMargin=0.8 * inch,
    )
    styles = _base_styles()
    story = []

    _header(story, styles, module_name, f"Model used: {model_key}")

    if image_bytes is not None:
        try:
            img = RLImage(io.BytesIO(image_bytes), width=2.5 * inch, height=2.5 * inch)
            img.hAlign = "LEFT"
            story.append(img)
            story.append(Spacer(1, 12))
        except Exception:
            pass  # if the image can't be decoded, just skip embedding it

    rows = [[k, str(v)] for k, v in fields.items()]
    story.append(_kv_table(rows))
    story.append(Spacer(1, 20))
    story.append(Paragraph(
        "This report was generated automatically by the Smart Crop Disease & Yield "
        "Prediction decision-support system. Recommendations are model-based estimates "
        "and should be validated against local agricultural expertise where possible.",
        styles["ReportSubtitle"],
    ))

    doc.build(story)
    return buffer.getvalue()


def generate_prediction_csv(module_name, model_key, fields: dict):
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["Module", module_name])
    writer.writerow(["Model", model_key])
    writer.writerow(["Generated", datetime.now().strftime("%Y-%m-%d %H:%M")])
    writer.writerow([])
    writer.writerow(["Field", "Value"])
    for k, v in fields.items():
        writer.writerow([k, v])
    return buffer.getvalue().encode("utf-8")


def generate_dashboard_pdf(module_metrics: dict):
    """
    module_metrics: the dict returned by utils.dashboard_data.load_module_metrics()
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=letter,
        topMargin=0.7 * inch, bottomMargin=0.7 * inch,
        leftMargin=0.8 * inch, rightMargin=0.8 * inch,
    )
    styles = _base_styles()
    story = []
    _header(story, styles, "AI Dashboard Summary", "Best model and score per module")

    header_row = ["Module", "Best Model", "Metric", "Score"]
    rows = [header_row]
    for module_name, entry in module_metrics.items():
        if entry["available"]:
            rows.append([
                module_name,
                entry["best_model"],
                entry["primary_label"],
                f"{entry['best_value'] * 100:.1f}%",
            ])
        else:
            rows.append([module_name, "-", "-", "Not trained yet"])

    table = Table(rows, colWidths=[2.0 * inch, 1.6 * inch, 1.3 * inch, 1.1 * inch])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), PRIMARY_COLOR),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#DDDDDD")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, CARD_COLOR]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(table)

    doc.build(story)
    return buffer.getvalue()
