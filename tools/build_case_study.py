"""Render the Phase 10 final IEEE two-column PDF with verified tables and figures."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import re

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    FrameBreak,
    Image,
    KeepTogether,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs" / "phase10-case-study.md"
DEFAULT_FINAL_CSV = ROOT / "docs" / "hybrid-stealth-final-conditions.csv"
DEFAULT_FIGURES_DIR = ROOT / "results" / "phase10-final-figures"
DEFAULT_OUTPUT = ROOT / "output" / "pdf" / "CS215_Blackjack_PWCRT_Case_Study_Final.pdf"

PAGE_WIDTH, PAGE_HEIGHT = letter
MARGIN, GUTTER, BOTTOM = 45, 18, 38
WIDTH = PAGE_WIDTH - 2 * MARGIN
COLUMN = (WIDTH - GUTTER) / 2
TOP = PAGE_HEIGHT - 40


def register_fonts() -> tuple[str, str, str | None]:
    directory = Path("C:/Windows/Fonts")
    files = ("times.ttf", "timesbd.ttf", "timesi.ttf", "timesbi.ttf")
    if not all((directory / file).is_file() for file in files):
        return "Times-Roman", "Times-Bold", None
    names = ("CaseStudy", "CaseStudy-Bold", "CaseStudy-Italic", "CaseStudy-BoldItalic")
    for name, file in zip(names, files, strict=True):
        pdfmetrics.registerFont(TTFont(name, str(directory / file)))
    pdfmetrics.registerFontFamily(
        names[0],
        normal=names[0],
        bold=names[1],
        italic=names[2],
        boldItalic=names[3],
    )
    symbol_font: str | None = None
    symbol_path = directory / "seguisym.ttf"
    if symbol_path.is_file():
        pdfmetrics.registerFont(TTFont("CaseStudy-Symbol", str(symbol_path)))
        symbol_font = "CaseStudy-Symbol"
    return names[0], names[1], symbol_font


ROMAN, BOLD, SYMBOL = register_fonts()


def inline(text: str) -> str:
    text = text.replace("&", "&amp;")
    text = text.replace("<=", "&lt;=").replace(">=", "&gt;=")
    text = re.sub(r" < ", " &lt; ", text)
    text = re.sub(r" > ", " &gt; ", text)
    text = text.replace("R^2", 'R<super rise="3.0" size="6.2">2</super>')
    text = text.replace("10^-9", '10<super rise="3.0" size="6.2">−9</super>')
    text = re.sub(r"`([^`]+?)`", r'<font face="Courier" size="8.4">\1</font>', text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"\*([^*\n]+?)\*", r"<i>\1</i>", text)
    if SYMBOL:
        text = re.sub(r"([∈⊥⫫])", rf'<font face="{SYMBOL}">\1</font>', text)
    return text


def footer(canvas, document) -> None:
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#a9aab0"))
    canvas.setLineWidth(0.45)
    canvas.line(MARGIN, 33, PAGE_WIDTH - MARGIN, 33)
    canvas.setFillColor(colors.HexColor("#434650"))
    canvas.setFont(ROMAN, 8.2)
    canvas.drawString(
        MARGIN,
        22,
        "CS 215 Final Case Study | Held-Out Benchmark (seed 907303, 500 sessions, B = 1,999)",
    )
    canvas.drawRightString(PAGE_WIDTH - MARGIN, 22, str(document.page))
    canvas.restoreState()


def _base_table_style() -> TableStyle:
    return TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), ROMAN),
        ("FONTNAME", (0, 0), (-1, 0), BOLD),
        ("FONTSIZE", (0, 0), (-1, -1), 7.4),
        ("LEADING", (0, 0), (-1, -1), 8.8),
        ("LEFTPADDING", (0, 0), (-1, -1), 2.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2.5),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.8),
        ("LINEABOVE", (0, 0), (-1, 0), 0.65, colors.black),
        ("LINEBELOW", (0, 0), (-1, 0), 0.45, colors.black),
        ("LINEBELOW", (0, -1), (-1, -1), 0.65, colors.black),
    ])


def _load_final_rows(final_csv: Path) -> list[dict]:
    with final_csv.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def build_honest_table(rows: list[dict]) -> Table:
    """Table I: Honest false-alarm ranges across N = 25..200 and N = 100 spot values."""
    bots = [
        ("basic_strategy", "Basic Strategy"),
        ("hilo_counter", "Hi-Lo Counter"),
        ("exact_composition", "Exact Comp."),
    ]
    data = [["Honest Bot", "Bin", "Orig PW", "Filt PW", "Hybrid"]]
    for bot_key, label in bots:
        sub = [r for r in rows if r["bot"] == bot_key]
        row_100 = next(r for r in sub if int(r["N"]) == 100)
        cells = [label]
        for method in ("binary", "pw", "filtered", "hybrid"):
            vals = [float(r[f"{method}_pct"]) for r in sub]
            v100 = float(row_100[f"{method}_pct"])
            cells.append(f"{v100:.1f} ({min(vals):.1f}-{max(vals):.1f})")
        data.append(cells)
    col_w = [COLUMN * 0.28, COLUMN * 0.18, COLUMN * 0.18, COLUMN * 0.18, COLUMN * 0.18]
    table = Table(data, colWidths=col_w)
    table.setStyle(_base_table_style())
    return table


def build_detection_table(rows: list[dict]) -> Table:
    """Table II: Representative held-out detection rates & Hybrid-Binary 95% CIs."""
    lookup = {
        (int(r["N"]), r["bot"], r["regime"], float(r["param"])): r
        for r in rows
    }
    cases = [
        ("Unif. 25%, N=100", 100, "hidden_card", "uniform", 0.25),
        ("Unif. 25%, N=200", 200, "hidden_card", "uniform", 0.25),
        ("Unif. 50%, N=50", 50, "hidden_card", "uniform", 0.5),
        ("Targ. 10%, N=100", 100, "hidden_card", "high_impact", 0.1),
        ("Targ. 25%, N=25", 25, "hidden_card", "high_impact", 0.25),
        ("Targ. 25%, N=50", 50, "hidden_card", "high_impact", 0.25),
        ("Stealth d=.25, N=25", 25, "stealth_threshold", "delta_0.25", 0.25),
        ("Stealth d=.35, N=50", 50, "stealth_threshold", "delta_0.35", 0.35),
        ("Stealth d=.35, N=100", 100, "stealth_threshold", "delta_0.35", 0.35),
        ("Stealth d=.50, N=200", 200, "stealth_threshold", "delta_0.5", 0.5),
    ]
    data = [["Condition", "Bin", "OPW", "FPW", "Hyb", "Hyb-Bin [95% CI]"]]
    for label, *key in cases:
        r = lookup[tuple(key)]
        diff = float(r["hybrid_minus_binary_pp"])
        lo = float(r["hybrid_minus_binary_low_pp"])
        hi = float(r["hybrid_minus_binary_high_pp"])
        data.append([
            label,
            f"{float(r['binary_pct']):.1f}",
            f"{float(r['pw_pct']):.1f}",
            f"{float(r['filtered_pct']):.1f}",
            f"{float(r['hybrid_pct']):.1f}",
            f"{diff:+.1f} [{lo:+.1f},{hi:+.1f}]",
        ])
    col_w = [
        COLUMN * 0.30,
        COLUMN * 0.10,
        COLUMN * 0.10,
        COLUMN * 0.10,
        COLUMN * 0.10,
        COLUMN * 0.30,
    ]
    table = Table(data, colWidths=col_w)
    table.setStyle(_base_table_style())
    return table


def build_efficiency_table(rows: list[dict]) -> Table:
    """Table III: Smallest tested N reaching >= 80% detection."""
    regimes = [
        ("Uniform 25%", "hidden_card", "uniform", 0.25),
        ("Uniform 50%", "hidden_card", "uniform", 0.5),
        ("Targeted 25%", "hidden_card", "high_impact", 0.25),
        ("Targeted 50%", "hidden_card", "high_impact", 0.5),
        ("Stealth delta=0.15", "stealth_threshold", "delta_0.15", 0.15),
        ("Stealth delta=0.25", "stealth_threshold", "delta_0.25", 0.25),
        ("Stealth delta=0.35", "stealth_threshold", "delta_0.35", 0.35),
    ]
    data = [["Regime", "Bin", "Orig PW", "Filt PW", "Hybrid"]]
    for label, bot, regime, param in regimes:
        sub = sorted(
            [r for r in rows if r["bot"] == bot and r["regime"] == regime and float(r["param"]) == param],
            key=lambda r: int(r["N"]),
        )
        cells = [label]
        for method in ("binary", "pw", "filtered", "hybrid"):
            hit_n = next((str(int(r["N"])) for r in sub if float(r[f"{method}_pct"]) >= 80.0), ">200")
            cells.append(hit_n)
        data.append(cells)
    col_w = [COLUMN * 0.34, COLUMN * 0.15, COLUMN * 0.17, COLUMN * 0.17, COLUMN * 0.17]
    table = Table(data, colWidths=col_w)
    table.setStyle(_base_table_style())
    return table


def _scaled_image(path: Path, max_width: float) -> Image:
    with PILImage.open(path) as img:
        w, h = img.size
    return Image(str(path), width=max_width, height=max_width * (h / float(w)))


def build(final_csv: Path, figures_dir: Path, output: Path) -> None:
    rows = _load_final_rows(final_csv)
    document = BaseDocTemplate(
        str(output),
        pagesize=letter,
        title="Payoff-Weighted and Hybrid Conditional Randomization for Auditing Simulated Blackjack Decisions",
        author="Vhon Raven Dingal and Markrey Shimizu",
        subject="CS 215 Final Case Study | Held-Out Benchmark (seed 907303)",
    )
    header_height = 76
    header = Frame(
        MARGIN, TOP - header_height, WIDTH, header_height,
        leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0,
    )
    for name, top, opening in (("opening", TOP - header_height, [header]), ("body", TOP, [])):
        columns = [
            Frame(
                MARGIN + i * (COLUMN + GUTTER), BOTTOM, COLUMN, top - BOTTOM,
                leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0,
            )
            for i in range(2)
        ]
        document.addPageTemplates(PageTemplate(id=name, frames=opening + columns, onPage=footer))
    document.addPageTemplates(
        PageTemplate(
            id="full_width",
            frames=[
                Frame(
                    MARGIN, BOTTOM, WIDTH, TOP - BOTTOM,
                    leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0,
                )
            ],
            onPage=footer,
        )
    )

    body = ParagraphStyle(
        "Body", fontName=ROMAN, fontSize=9.1, leading=10.6,
        alignment=TA_LEFT, spaceAfter=3.6, allowWidows=0, allowOrphans=0,
    )
    title = ParagraphStyle(
        "Title", parent=body, fontName=BOLD, fontSize=18.0,
        leading=21, alignment=TA_CENTER, spaceAfter=5,
    )
    byline = ParagraphStyle("Byline", parent=body, alignment=TA_CENTER, spaceAfter=2.5)
    heading = ParagraphStyle(
        "Heading", parent=body, fontName=BOLD, fontSize=10.0,
        leading=12.0, spaceBefore=3.5, spaceAfter=2.5, keepWithNext=True,
    )
    caption = ParagraphStyle(
        "Caption", parent=body, fontSize=7.9, leading=9.4,
        alignment=TA_CENTER, spaceBefore=2.5, spaceAfter=3.5,
    )
    reference = ParagraphStyle(
        "Reference", parent=body, fontSize=8.3, leading=9.9,
        leftIndent=12, firstLineIndent=-12, spaceAfter=2.5,
    )

    blocks = SOURCE.read_text(encoding="utf-8").strip().split("\n\n")
    story = [Paragraph(inline(blocks[0][2:]), title)]
    story.extend(Paragraph(inline(block), byline) for block in blocks[1:3])
    story.extend([NextPageTemplate("body"), FrameBreak])

    for block in blocks[3:]:
        if block.startswith("## "):
            story.append(Paragraph(inline(block[3:]), heading))
        elif block == "@table_honest":
            story.append(KeepTogether([
                Paragraph("TABLE I. HELD-OUT HONEST FALSE ALARMS (%) AT N=100 (MIN–MAX OVER N=25–200)", caption),
                build_honest_table(rows),
                Paragraph("500 sessions per cell, seed 907303, B = 1,999, α = 0.05.", caption),
            ]))
        elif block == "@table_detection":
            story.append(KeepTogether([
                Paragraph("TABLE II. HELD-OUT DETECTION RATES (%) AND PAIRED DIFFERENCES (PP)", caption),
                build_detection_table(rows),
                Paragraph("500 sessions per cell. OPW = Original PW-CRT; FPW = Filtered PW-CRT. Intervals are pointwise 95% paired batch bootstrap CIs.", caption),
            ]))
        elif block == "@table_efficiency":
            story.append(KeepTogether([
                Paragraph("TABLE III. SAMPLE EFFICIENCY: MIN TESTED N FOR ≥ 80% DETECTION", caption),
                build_efficiency_table(rows),
                Paragraph("Evaluated over tested grid N ∈ {25, 50, 100, 200}." if not SYMBOL else 'Evaluated over tested grid N <font face="CaseStudy-Symbol">∈</font> {25, 50, 100, 200}.', caption),
            ]))
        elif block == "@fig1":
            story.append(KeepTogether([
                _scaled_image(figures_dir / "fig1_honest_false_alarms.png", COLUMN),
                Paragraph("Fig. 1. Honest-player false-alarm rates across all three honest bots (seed 907303, 500 sessions).", caption),
            ]))
        elif block == "@fig_wide_page":
            story.extend([
                NextPageTemplate("full_width"),
                PageBreak(),
                KeepTogether([
                    _scaled_image(figures_dir / "fig2_detection_power.png", WIDTH),
                    Paragraph("Fig. 2. Detection power across Uniform, Targeted, and Stealth EV-threshold cheating regimes.", caption),
                ]),
                Spacer(1, 8),
                KeepTogether([
                    _scaled_image(figures_dir / "fig3_paired_differences.png", WIDTH),
                    Paragraph("Fig. 3. Paired Exact Hybrid minus Binary CRT differences (pp) with 95% bootstrap CIs.", caption),
                ]),
                NextPageTemplate("body"),
                PageBreak(),
            ])
        elif block == "@fig2":
            story.append(KeepTogether([
                _scaled_image(figures_dir / "fig2_detection_power.png", COLUMN),
                Paragraph("Fig. 2. Detection power across Uniform, Targeted, and Stealth EV-threshold cheating regimes.", caption),
            ]))
        elif block == "@fig3":
            story.append(KeepTogether([
                _scaled_image(figures_dir / "fig3_paired_differences.png", COLUMN),
                Paragraph("Fig. 3. Paired Exact Hybrid minus Binary CRT differences (pp) with 95% bootstrap CIs.", caption),
            ]))
        else:
            story.append(Paragraph(inline(block), reference if block.startswith("[") else body))

    output.parent.mkdir(parents=True, exist_ok=True)
    document.build(story)
    print(f"Built PDF: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final-table", type=Path, default=DEFAULT_FINAL_CSV)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    build(args.final_table, args.figures_dir, args.output)
