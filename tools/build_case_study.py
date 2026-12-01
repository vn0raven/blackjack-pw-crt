"""Render the Phase 10 manuscript and verified pilot example table as a two-column PDF."""

import argparse
import csv
from pathlib import Path
import re

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate, Frame, FrameBreak, KeepTogether, NextPageTemplate,
    PageTemplate, Paragraph, Table, TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs" / "phase10-case-study.md"
PAGE_WIDTH, PAGE_HEIGHT = letter
MARGIN, GUTTER, BOTTOM = 49, 19, 43
WIDTH = PAGE_WIDTH - 2 * MARGIN
COLUMN = (WIDTH - GUTTER) / 2
TOP = PAGE_HEIGHT - 46


def register_fonts():
    directory = Path("C:/Windows/Fonts")
    files = ("times.ttf", "timesbd.ttf", "timesi.ttf", "timesbi.ttf")
    if not all((directory / file).is_file() for file in files):
        return "Times-Roman", "Times-Bold"
    names = ("CaseStudy", "CaseStudy-Bold", "CaseStudy-Italic", "CaseStudy-BoldItalic")
    for name, file in zip(names, files, strict=True):
        pdfmetrics.registerFont(TTFont(name, str(directory / file)))
    pdfmetrics.registerFontFamily(names[0], normal=names[0], bold=names[1],
                                  italic=names[2], boldItalic=names[3])
    return names[:2]


ROMAN, BOLD = register_fonts()


def inline(text):
    text = text.translate(str.maketrans({"—": "-", "–": "-", "²": "2"}))
    text = text.replace("R2(", "R<sup>2</sup>(").replace("≤", "&lt;=")
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)


def footer(canvas, document):
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#a9aab0"))
    canvas.setLineWidth(.45)
    canvas.line(MARGIN, 34, PAGE_WIDTH - MARGIN, 34)
    canvas.setFillColor(colors.HexColor("#434650"))
    canvas.setFont(ROMAN, 8.5)
    canvas.drawString(MARGIN, 23, "CS 215 case study draft | Pilot and calibration evidence")
    canvas.drawRightString(PAGE_WIDTH - MARGIN, 23, str(document.page))
    canvas.restoreState()


def example_table(pilot_csv):
    with pilot_csv.open(newline="", encoding="utf-8") as handle:
        rows = {
            (int(r["N"]), r["regime"], float(r["nominal_rate"])): r
            for r in csv.DictReader(handle) if r["metric"] == "detection"
        }
    cases = [
        ("Targeted 10%, 100", 100, "high_impact", .10),
        ("Targeted 25%, 100", 100, "high_impact", .25),
        ("Uniform 25%, 200", 200, "uniform", .25),
    ]
    data = [["Regime, leak, N", "Binary", "PW", "Delta [95% CI]"]]
    for label, *key in cases:
        row = rows[tuple(key)]
        if row["evidence"] != "pilot":
            raise ValueError("The pilot-only manuscript expects an exploratory pilot table")
        binary, pw = (float(row[f"{method}_flag_rate"]) for method in ("binary", "pw"))
        diff, low, high = [float(row[k]) for k in (
            "pw_minus_binary_pp", "paired_95_low_pp", "paired_95_high_pp"
        )]
        data.append([label, f"{binary:.0%}", f"{pw:.0%}", f"{diff:+.0f} [{low:.0f}, {high:.0f}]"])
    table = Table(data, colWidths=[COLUMN*.36, COLUMN*.15, COLUMN*.13, COLUMN*.36])
    table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), ROMAN),
        ("FONTNAME", (0, 0), (-1, 0), BOLD),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LINEABOVE", (0, 0), (-1, 0), .6, colors.black),
        ("LINEBELOW", (0, 0), (-1, 0), .4, colors.black),
        ("LINEBELOW", (0, -1), (-1, -1), .6, colors.black),
    ]))
    return table


def build(pilot_csv, output):
    document = BaseDocTemplate(
        str(output), pagesize=letter, title="Payoff-Weighted Conditional Randomization for Auditing Simulated Blackjack Decisions",
        author="Bon Dingal and Mac Shimizu", subject="CS 215 | Exploratory pilot and development calibration",
    )
    header_height = 110
    header = Frame(MARGIN, TOP - header_height, WIDTH, header_height,
                   leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    for name, top, opening in (("opening", TOP - header_height, [header]), ("body", TOP, [])):
        columns = [
            Frame(MARGIN + i * (COLUMN + GUTTER), BOTTOM, COLUMN, top - BOTTOM,
                  leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
            for i in range(2)
        ]
        document.addPageTemplates(PageTemplate(id=name, frames=opening + columns, onPage=footer))

    body = ParagraphStyle("Body", fontName=ROMAN, fontSize=10, leading=11.5,
                          alignment=TA_LEFT, spaceAfter=5, allowWidows=0, allowOrphans=0)
    title = ParagraphStyle("Title", parent=body, fontName=BOLD, fontSize=21.5,
                           leading=25, alignment=TA_CENTER, spaceAfter=8)
    byline = ParagraphStyle("Byline", parent=body, alignment=TA_CENTER, spaceAfter=4)
    heading = ParagraphStyle("Heading", parent=body, fontName=BOLD, fontSize=10.8,
                             leading=13, spaceBefore=4, spaceAfter=4, keepWithNext=True)
    caption = ParagraphStyle("Caption", parent=body, fontSize=8.6, leading=10.2,
                             alignment=TA_CENTER, spaceBefore=5, spaceAfter=5)
    reference = ParagraphStyle("Reference", parent=body, fontSize=8.9, leading=10.6,
                               leftIndent=13, firstLineIndent=-13)

    blocks = SOURCE.read_text(encoding="utf-8").strip().split("\n\n")
    story = [Paragraph(inline(blocks[0][2:]), title)]
    story.extend(Paragraph(inline(block), byline) for block in blocks[1:4])
    story.extend([NextPageTemplate("body"), FrameBreak])
    for block in blocks[4:]:
        if block.startswith("## "):
            story.append(Paragraph(inline(block[3:]), heading))
        elif block == "@table":
            story.append(KeepTogether([
                Paragraph("TABLE I. EXPLORATORY PILOT DETECTION", caption),
                example_table(pilot_csv),
                Paragraph("Delta is PW minus Binary, in percentage points. Each cell has 100 sessions.", caption),
            ]))
        else:
            story.append(Paragraph(inline(block), reference if block.startswith("[") else body))

    output.parent.mkdir(parents=True, exist_ok=True)
    document.build(story)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-table", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.pilot_table, args.output)
