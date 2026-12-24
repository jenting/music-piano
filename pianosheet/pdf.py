"""Engrave MusicXML on A4 pages."""
import io
import unicodedata
from pathlib import Path

MARGIN = 42  # points
WIDE_FONTS = (  # for titles in Chinese, Japanese or Korean
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
)


def write(path: Path, xml: str, title: str, subtitle: str = "") -> int:
    """Returns the number of pages."""
    from reportlab.graphics import renderPDF
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfgen.canvas import Canvas
    from svglib.svglib import svg2rlg

    pages = _engrave(xml)
    width, height = A4
    canvas = Canvas(str(path), pagesize=A4)
    title = unicodedata.normalize("NFC", title)  # macOS file names may split accents off
    font = _title_font(title)
    if font is None:
        title, font = "Piano score", "Helvetica-Bold"
    canvas.setTitle(title)
    size = 20
    while size > 9 and pdfmetrics.stringWidth(title, font, size) > width - 2 * MARGIN:
        size -= 1
    for number, page in enumerate(pages, 1):
        drawing = svg2rlg(io.BytesIO(page.encode()))
        scale = width / drawing.width
        drawing.scale(scale, scale)
        renderPDF.draw(drawing, canvas, 0, height - drawing.height * scale)
        if number == 1:
            canvas.setFont(font, size)
            canvas.drawCentredString(width / 2, height - 44, title)
            canvas.setFont("Helvetica", 9)
            canvas.drawString(MARGIN, height - 62, subtitle)
        canvas.setFont("Helvetica", 8)
        canvas.drawCentredString(width / 2, 22, f"{number} / {len(pages)}")
        canvas.showPage()
    canvas.save()
    return len(pages)


def _engrave(xml: str) -> list[str]:
    import verovio

    verovio.enableLog(verovio.LOG_ERROR)
    toolkit = verovio.toolkit()
    toolkit.setOptions({
        "pageWidth": 2100, "pageHeight": 2970, "scale": 40, "svgViewBox": True,
        "pageMarginTop": 250, "pageMarginBottom": 120, "pageMarginLeft": 150, "pageMarginRight": 150,
        "header": "none", "footer": "none", "breaks": "auto", "justifyVertically": False,
    })
    if not toolkit.loadData(xml):
        raise ValueError("the score could not be engraved")
    return [toolkit.renderToSVG(n) for n in range(1, toolkit.getPageCount() + 1)]


def _title_font(title: str) -> str | None:
    """An embedded font that has every character of title; None if there is none."""
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFError, TTFont

    if title.isascii():
        return "Helvetica-Bold"
    for number, path in enumerate(WIDE_FONTS):
        if not Path(path).is_file():
            continue
        try:
            font = TTFont(f"Title{number}", path)
        except TTFError:
            continue
        if all(ord(c) in font.face.charToGlyph for c in title):
            pdfmetrics.registerFont(font)
            return font.fontName
    return None
