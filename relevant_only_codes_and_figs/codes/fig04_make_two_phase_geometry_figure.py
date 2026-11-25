#!/usr/bin/env python3
"""Make the publication schematic for the two-phase transfer model.

The PDF is vector artwork drawn with ReportLab. The accompanying PNG is a
rendered preview generated from the PDF; the PDF remains the Overleaf source.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph


HERE = Path(__file__).resolve().parent
OUTDIR = HERE / "figures"  # good run: Smith rear at 46.4 deg (Claude, 2026-11-23)
OUTDIR.mkdir(parents=True, exist_ok=True)

PDF_PATH = OUTDIR / "two_phase_transfer_geometry.pdf"
PNG_PATH = OUTDIR / "two_phase_transfer_geometry.png"

WIDTH = 7.15 * inch
HEIGHT = 2.35 * inch

FONT_REGULAR = "/System/Library/Fonts/Supplemental/STIXTwoText.ttf"
FONT_ITALIC = "/System/Library/Fonts/Supplemental/STIXTwoText-Italic.ttf"
FONT_BOLD = "/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf"

# Restrained publication palette.  The hatch and line-style encodings remain
# legible when the figure is printed in grayscale.
INK = colors.HexColor("#20262B")
MUTED_INK = colors.HexColor("#4F5A61")
RARE_FILL = colors.HexColor("#EDF2F4")
DENSE_FILL = colors.HexColor("#607D8B")
DENSE_HATCH = colors.HexColor("#2F4752")
LOS_ACCENT = colors.HexColor("#7A4939")
RULE = colors.HexColor("#C9D0D4")


def register_fonts() -> None:
    pdfmetrics.registerFont(TTFont("PaperSerif", FONT_REGULAR))
    pdfmetrics.registerFont(TTFont("PaperSerifItalic", FONT_ITALIC))
    pdfmetrics.registerFont(TTFont("PaperSerifBold", FONT_BOLD))


def paragraph(c, html, x, y, width, height=28, *, size=8.2,
              align=TA_CENTER, leading=None, font="PaperSerif"):
    style = ParagraphStyle(
        "figure",
        fontName=font,
        fontSize=size,
        leading=leading or size * 1.18,
        alignment=align,
        textColor=INK,
        spaceAfter=0,
        spaceBefore=0,
    )
    p = Paragraph(html, style)
    p.wrapOn(c, width, height)
    p.drawOn(c, x, y)


def arrow(c, x1, y1, x2, y2, width=0.9):
    c.setStrokeColor(LOS_ACCENT)
    c.setFillColor(LOS_ACCENT)
    c.setLineWidth(width)
    c.line(x1, y1, x2, y2)
    direction = 1 if x2 >= x1 else -1
    head = 4.2
    path = c.beginPath()
    path.moveTo(x2, y2)
    path.lineTo(x2 - direction * head, y2 + 2.4)
    path.lineTo(x2 - direction * head, y2 - 2.4)
    path.close()
    c.drawPath(path, stroke=0, fill=1)


def hatched_box(c, x, y, w, h):
    c.setFillColor(DENSE_FILL)
    c.setStrokeColor(INK)
    c.setLineWidth(0.65)
    c.rect(x, y, w, h, stroke=1, fill=1)

    c.saveState()
    clip = c.beginPath()
    clip.rect(x, y, w, h)
    c.clipPath(clip, stroke=0, fill=0)
    c.setStrokeColor(DENSE_HATCH)
    c.setLineWidth(0.35)
    step = 6
    start = x - h
    while start < x + w:
        c.line(start, y, start + h, y + h)
        start += step
    c.restoreState()


def panel_heading(c, label, x, y, width):
    """Draw the only verbal label retained inside each panel."""
    paragraph(
        c,
        label,
        x,
        y,
        width,
        size=9.2,
        align=TA_LEFT,
        font="PaperSerifBold",
    )


def draw_area1(c, x0, y0, w, h):
    panel_heading(
        c,
        "<b>(a)</b> Area 1: mixed slab at |<i>&theta;</i>| = 60&deg;",
        x0 + 8,
        y0 + h - 21,
        w - 16,
    )

    slab_x, slab_y = x0 + 0.21 * w, y0 + 0.18 * h
    slab_w, slab_h = 0.60 * w, 0.52 * h
    c.setFillColor(RARE_FILL)
    c.setStrokeColor(INK)
    c.setLineWidth(0.8)
    c.rect(slab_x, slab_y, slab_w, slab_h, stroke=1, fill=1)

    boxes = [
        (0.08, 0.54, 0.20, 0.27),
        (0.37, 0.26, 0.22, 0.31),
        (0.68, 0.56, 0.20, 0.25),
    ]
    for bx, by, bw, bh in boxes:
        hatched_box(c, slab_x + bx * slab_w, slab_y + by * slab_h,
                    bw * slab_w, bh * slab_h)

    paragraph(c, "dense clumps", slab_x + 5, slab_y + slab_h + 4,
              slab_w - 10, size=7.7)
    paragraph(c, "rarefied material", slab_x + 15, slab_y + 5,
              slab_w - 30, size=7.4)

    los_y = slab_y + 0.50 * slab_h
    arrow(c, x0 + 0.89 * w, los_y, slab_x + slab_w + 4, los_y)
    arrow(c, slab_x - 4, los_y, x0 + 0.14 * w, los_y)
    paragraph(c, "observer", x0 + 1, los_y + 5, 0.16 * w, size=7.1)


def draw_area2(c, x0, y0, w, h):
    panel_heading(
        c,
        "<b>(b)</b> Area 2: two shell crossings",
        x0 + 8,
        y0 + h - 21,
        w - 16,
    )

    wall_y, wall_h, wall_w = y0 + 0.18 * h, 0.52 * h, 0.105 * w
    xf, xb = x0 + 0.32 * w, x0 + 0.72 * w
    for x in (xf, xb):
        c.setFillColor(RARE_FILL)
        c.setStrokeColor(INK)
        c.setLineWidth(0.8)
        c.rect(x, wall_y, wall_w, wall_h, stroke=1, fill=1)

    hatched_box(c, xf, wall_y + 0.52 * wall_h, wall_w, 0.34 * wall_h)
    hatched_box(c, xb, wall_y + 0.12 * wall_h, wall_w, 0.34 * wall_h)

    ray_y = wall_y + 0.50 * wall_h
    arrow(c, x0 + 0.89 * w, ray_y, xb + wall_w + 4, ray_y)
    arrow(c, xb - 4, ray_y, xf + wall_w + 4, ray_y)
    arrow(c, xf - 4, ray_y, x0 + 0.13 * w, ray_y)
    paragraph(c, "observer", x0, ray_y + 5, 0.16 * w, size=7.1)

    paragraph(c, "foreground, 80&deg;", xf - 0.085 * w,
              wall_y + wall_h + 4, 0.275 * w, size=7.4)
    paragraph(c, "rear, 46.4&deg;", xb - 0.085 * w,
              wall_y + wall_h + 4, 0.275 * w, size=7.4)


def main() -> None:
    register_fonts()
    c = canvas.Canvas(str(PDF_PATH), pagesize=(WIDTH, HEIGHT), pageCompression=1)
    c.setTitle("Two-phase radiative-transfer geometry")
    c.setAuthor("Eta Carinae Homunculus analysis")

    margin = 5
    gap = 7
    panel_w = (WIDTH - 2 * margin - gap) / 2
    panel_h = HEIGHT - 2 * margin
    draw_area1(c, margin, margin, panel_w, panel_h)
    draw_area2(c, margin + panel_w + gap, margin, panel_w, panel_h)

    c.setStrokeColor(RULE)
    c.setLineWidth(0.45)
    separator_x = WIDTH / 2
    c.line(separator_x, 12, separator_x, HEIGHT - 13)
    c.showPage()
    c.save()

    prefix = PNG_PATH.with_suffix("")
    subprocess.run(
        [
            "/Users/maggi/.cache/codex-runtimes/codex-primary-runtime/"
            "dependencies/bin/override/pdftoppm",
            "-png",
            "-singlefile",
            "-r",
            "220",
            str(PDF_PATH),
            str(prefix),
        ],
        check=True,
    )
    print(PDF_PATH)
    print(PNG_PATH)


if __name__ == "__main__":
    main()
