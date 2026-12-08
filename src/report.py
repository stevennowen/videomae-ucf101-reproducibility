"""Build report.pdf from report.md. Run with `python -m src.report`."""

import re
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.platypus import (
    Flowable,
    Image,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

PROJECT_DIR = Path(__file__).resolve().parent.parent
FIGURE_DPI = 220
TEXT_WIDTH = A4[0] - 136
TABLE_WIDTH = TEXT_WIDTH - 17
FRAME_PADDING = 6

BODY = ParagraphStyle(
    "body",
    fontName="Times-Roman",
    fontSize=10.5,
    leading=13.6,
    alignment=TA_JUSTIFY,
    spaceAfter=6,
)
TITLE = ParagraphStyle(
    "title",
    parent=BODY,
    fontName="Times-Bold",
    fontSize=15,
    leading=19,
    alignment=TA_CENTER,
    spaceAfter=0,
)
SUBTITLE = ParagraphStyle(
    "subtitle", parent=BODY, leading=14, alignment=TA_CENTER, spaceAfter=0
)
HEADING = ParagraphStyle(
    "heading",
    parent=BODY,
    fontName="Times-Bold",
    fontSize=12.5,
    leading=15,
    spaceBefore=8,
    spaceAfter=5,
    keepWithNext=True,
)
BULLET = ParagraphStyle("bullet", parent=BODY, leftIndent=14, bulletIndent=4, spaceAfter=3)
CAPTION = ParagraphStyle(
    "caption",
    parent=BODY,
    fontName="Times-Italic",
    fontSize=9,
    leading=11,
    alignment=TA_CENTER,
    spaceBefore=4,
    spaceAfter=8,
)
CELL = ParagraphStyle("cell", fontName="Times-Roman", fontSize=8.8, leading=10.5)
HEADER = ParagraphStyle("header", parent=CELL, fontName="Times-Bold")


def inline(text: str) -> str:
    """Translate bold, italic and code markers to ReportLab markup."""
    parts = escape(text).split("`")
    for i, part in enumerate(parts):
        if i % 2:
            parts[i] = f'<font face="Courier" size="9">{part}</font>'
        else:
            part = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", part)
            parts[i] = re.sub(r"\*(.+?)\*", r"<i>\1</i>", part)
    return "".join(parts)


def column_widths(rows: list[list[str]]) -> list[float]:
    """Share the table width by content, wrapping only the widest columns."""
    natural = [
        max(stringWidth(cell.replace("*", ""), HEADER.fontName, HEADER.fontSize) for cell in column)
        + 14
        for column in zip(*rows)
    ]
    if sum(natural) <= TABLE_WIDTH:
        return [width * TABLE_WIDTH / sum(natural) for width in natural]

    remaining, columns = TABLE_WIDTH, len(natural)
    for width in sorted(natural):
        if width * columns > remaining:
            break
        remaining -= width
        columns -= 1
    cap = remaining / columns
    return [min(width, cap) for width in natural]


def table(lines: list[str]) -> Table:
    rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in lines]
    del rows[1]  # the markdown separator
    cells = [
        [Paragraph(inline(cell), HEADER if i == 0 else CELL) for cell in row]
        for i, row in enumerate(rows)
    ]
    style = TableStyle(
        [
            ("LINEABOVE", (0, 0), (-1, 0), 0.9, "black"),
            ("LINEBELOW", (0, 0), (-1, 0), 0.6, "black"),
            ("LINEBELOW", (0, -1), (-1, -1), 0.9, "black"),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 2),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]
    )
    return Table(cells, colWidths=column_widths(rows), style=style, repeatRows=1)


def figure(block: str) -> Flowable:
    """One image, or several side by side, at their printed size."""
    images = []
    paths = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", block)
    for path in paths:
        width, height = ImageReader(str(PROJECT_DIR / path)).getSize()
        scale = min(72 / FIGURE_DPI, TEXT_WIDTH / len(paths) / width)
        images.append(Image(str(PROJECT_DIR / path), width * scale, height * scale))
    return images[0] if len(images) == 1 else Table([images])


def parse(text: str) -> list[Flowable]:
    header, *sections = re.split(r"^(?=## )", text, flags=re.M)
    story = [
        Paragraph(line[2:], TITLE) if line.startswith("# ") else Paragraph(line, SUBTITLE)
        for line in header.splitlines()
        if line
    ]
    story.append(Spacer(1, 12))

    for block in re.split(r"\n\s*\n", "".join(sections).strip()):
        lines = block.splitlines()
        if block.startswith("## "):
            story.append(Paragraph(inline(block[3:]), HEADING))
        elif block.startswith("|"):
            story.append(table(lines))
        elif block.startswith("!["):
            story.append(figure(block))
        elif block.startswith(("*Table ", "*Figure ")):
            story.append(KeepTogether([story.pop(), Paragraph(inline(block[1:-1]), CAPTION)]))
        elif block.startswith("- "):
            story += [Paragraph(inline(line[2:]), BULLET, bulletText="•") for line in lines]
        else:
            story.append(Paragraph(inline(" ".join(lines)), BODY))
    return story


def page_number(canvas, document) -> None:
    canvas.setFont("Times-Roman", 9)
    canvas.drawCentredString(A4[0] / 2, 34, str(document.page))


def main() -> None:
    document = SimpleDocTemplate(
        str(PROJECT_DIR / "report.pdf"),
        pagesize=A4,
        leftMargin=68 - FRAME_PADDING,
        rightMargin=68 - FRAME_PADDING,
        topMargin=62 - FRAME_PADDING,
        bottomMargin=56 - FRAME_PADDING,
        title="Reproducing VideoMAE on UCF101",
    )
    story = parse((PROJECT_DIR / "report.md").read_text(encoding="utf-8"))
    document.build(story, onFirstPage=page_number, onLaterPages=page_number)


if __name__ == "__main__":
    main()
