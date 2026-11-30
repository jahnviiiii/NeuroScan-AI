
import io
from datetime import datetime

from PIL import Image as PILImage

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image,
    HRFlowable
)
from xml.sax.saxutils import escape


# =========================================================
# 1. REPORT CONFIGURATION
# =========================================================

NAVY = colors.HexColor("#142D4E")
TEAL = colors.HexColor("#159B91")
LIGHT_BG = colors.HexColor("#F0F8F7")
LIGHT_GREY = colors.HexColor("#F3F6F9")
TEXT_GREY = colors.HexColor("#718096")


DISPLAY_NAMES = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "notumor": "No Tumour",
    "pituitary": "Pituitary"
}


# =========================================================
# 2. IMAGE PREPARATION
# =========================================================

def prepare_report_image(image_bytes):

    image = PILImage.open(
        io.BytesIO(image_bytes)
    )

    image = image.convert("RGB")

    image.thumbnail((500, 500))

    image_buffer = io.BytesIO()

    image.save(
        image_buffer,
        format="PNG"
    )

    image_buffer.seek(0)

    width, height = image.size

    max_width = 65 * mm
    max_height = 65 * mm

    scale = min(
        max_width / width,
        max_height / height
    )

    report_image = Image(
        image_buffer,
        width=width * scale,
        height=height * scale
    )

    return report_image


# =========================================================
# 3. GENERATE PDF REPORT
# =========================================================

def generate_pdf_report(image_bytes, result, filename):

    pdf_buffer = io.BytesIO()

    document = SimpleDocTemplate(
        pdf_buffer,
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title="NeuroScan AI - MRI Analysis Report",
        author="NeuroScan AI"
    )

    styles = getSampleStyleSheet()

    styles.add(ParagraphStyle(
        name="ReportTitle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=21,
        leading=26,
        textColor=NAVY,
        alignment=TA_CENTER,
        spaceAfter=5
    ))

    styles.add(ParagraphStyle(
        name="Subtitle",
        parent=styles["Normal"],
        fontSize=9,
        leading=13,
        textColor=TEXT_GREY,
        alignment=TA_CENTER
    ))

    styles.add(ParagraphStyle(
        name="SectionHeading",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=13,
        leading=17,
        textColor=NAVY,
        spaceBefore=12,
        spaceAfter=8
    ))

    styles.add(ParagraphStyle(
        name="BodyTextCustom",
        parent=styles["Normal"],
        fontSize=9,
        leading=14,
        textColor=NAVY
    ))

    styles.add(ParagraphStyle(
        name="Disclaimer",
        parent=styles["Normal"],
        fontSize=8,
        leading=12,
        textColor=colors.HexColor("#725B2D")
    ))

    story = []

    # -----------------------------------------------------
    # A. REPORT HEADER
    # -----------------------------------------------------

    story.append(
        Paragraph(
            "NEUROSCAN AI",
            styles["ReportTitle"]
        )
    )

    story.append(
        Paragraph(
            "BRAIN MRI ANALYSIS REPORT",
            styles["Subtitle"]
        )
    )

    story.append(Spacer(1, 5 * mm))

    story.append(HRFlowable(
        width="100%",
        thickness=1.5,
        color=TEAL
    ))

    story.append(Spacer(1, 4 * mm))

    generated_time = datetime.now().strftime(
        "%d %B %Y, %I:%M %p"
    )

    report_info = [
        [
            Paragraph("<b>Report generated:</b>", styles["BodyTextCustom"]),
            Paragraph(escape(generated_time), styles["BodyTextCustom"])
        ],
        [
            Paragraph("<b>Uploaded image:</b>", styles["BodyTextCustom"]),
            Paragraph(escape(filename), styles["BodyTextCustom"])
        ]
    ]

    info_table = Table(
        report_info,
        colWidths=[42 * mm, 120 * mm]
    )

    info_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), LIGHT_GREY),
        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#E3EBF2")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 9),
        ("RIGHTPADDING", (0, 0), (-1, -1), 9),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8)
    ]))

    story.append(info_table)

    # -----------------------------------------------------
    # B. UPLOADED MRI IMAGE
    # -----------------------------------------------------

    story.append(
        Paragraph(
            "1. Uploaded MRI Image",
            styles["SectionHeading"]
        )
    )

    report_image = prepare_report_image(image_bytes)

    image_table = Table(
        [[report_image]],
        colWidths=[165 * mm]
    )

    image_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), LIGHT_GREY),
        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#E3EBF2")),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8)
    ]))

    story.append(image_table)

    # -----------------------------------------------------
    # C. PREDICTION RESULT
    # -----------------------------------------------------

    story.append(
        Paragraph(
            "2. CNN Prediction Result",
            styles["SectionHeading"]
        )
    )

    predicted_class = result["predicted_class"]

    predicted_name = result["display_name"]

    confidence = result["confidence"]

    prediction_data = [
        [
            Paragraph(
                "<font color='#718096'>PREDICTED CATEGORY</font>",
                styles["BodyTextCustom"]
            )
        ],
        [
            Paragraph(
                f"<font color='#087D72'><b>{escape(predicted_name)}</b></font>",
                ParagraphStyle(
                    "PredictionValue",
                    parent=styles["BodyTextCustom"],
                    fontSize=19,
                    leading=24
                )
            )
        ],
        [
            Paragraph(
                f"Model prediction probability: <b>{confidence:.2f}%</b>",
                styles["BodyTextCustom"]
            )
        ]
    ]

    prediction_table = Table(
        prediction_data,
        colWidths=[165 * mm]
    )

    prediction_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
        ("BOX", (0, 0), (-1, -1), 0.8, TEAL),
        ("LEFTPADDING", (0, 0), (-1, -1), 12),
        ("RIGHTPADDING", (0, 0), (-1, -1), 12),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6)
    ]))

    story.append(prediction_table)

    # -----------------------------------------------------
    # D. CLASS-WISE PROBABILITIES
    # -----------------------------------------------------

    story.append(
        Paragraph(
            "3. Class-wise Prediction Scores",
            styles["SectionHeading"]
        )
    )

    probability_data = [
        ["Tumour Category", "Prediction Probability"]
    ]

    for class_name in [
        "glioma",
        "meningioma",
        "notumor",
        "pituitary"
    ]:

        display_name = DISPLAY_NAMES[class_name]

        probability = result["probabilities"][class_name]

        probability_data.append([
            display_name,
            f"{probability:.2f}%"
        ])

    probability_table = Table(
        probability_data,
        colWidths=[100 * mm, 65 * mm]
    )

    probability_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#DCE5EC")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_GREY]),
        ("ALIGN", (1, 0), (1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 9),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 9)
    ]))

    story.append(probability_table)

    # -----------------------------------------------------
    # E. MODEL INFORMATION
    # -----------------------------------------------------

    story.append(
        Paragraph(
            "4. Model Information",
            styles["SectionHeading"]
        )
    )

    model_data = [
        ["Model", "Convolutional Neural Network (CNN V2)"],
        ["Framework", "TensorFlow / Keras"],
        ["Input image size", "224 × 224 pixels"],
        ["Input channels", "RGB (3 channels)"],
        ["Classification classes", "4"]
    ]

    model_table = Table(
        model_data,
        colWidths=[48 * mm, 117 * mm]
    )

    model_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), LIGHT_GREY),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (1, 0), (1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#DCE5EC")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7)
    ]))

    story.append(model_table)

    # -----------------------------------------------------
    # F. MEDICAL DISCLAIMER
    # -----------------------------------------------------

    story.append(
        Paragraph(
            "5. Important Medical Disclaimer",
            styles["SectionHeading"]
        )
    )

    disclaimer_text = (
        "<b>Educational and research prototype:</b> This report "
        "contains predictions generated by an experimental deep "
        "learning model using the uploaded MRI image. The displayed "
        "probabilities are model outputs and do not represent "
        "medical certainty, a confirmed diagnosis, or a measure "
        "of clinical risk. This system is not clinically validated "
        "and must not be used as a substitute for professional "
        "medical evaluation. Please consult a qualified healthcare "
        "professional or radiologist for medical interpretation."
    )

    disclaimer_table = Table(
        [[Paragraph(disclaimer_text, styles["Disclaimer"])]],
        colWidths=[165 * mm]
    )

    disclaimer_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FFF9EB")),
        ("BOX", (0, 0), (-1, -1), 0.7, colors.HexColor("#F2E3BB")),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 10),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 10)
    ]))

    story.append(disclaimer_table)

    # -----------------------------------------------------
    # G. FOOTER
    # -----------------------------------------------------

    story.append(Spacer(1, 8 * mm))

    story.append(HRFlowable(
        width="100%",
        thickness=0.7,
        color=colors.HexColor("#DCE5EC")
    ))

    story.append(Spacer(1, 3 * mm))

    story.append(
        Paragraph(
            "NeuroScan AI | AI-Based Brain Tumour Detection "
            "and Classification System",
            styles["Subtitle"]
        )
    )

    # Build PDF
    document.build(story)

    pdf_buffer.seek(0)

    return pdf_buffer.getvalue()
