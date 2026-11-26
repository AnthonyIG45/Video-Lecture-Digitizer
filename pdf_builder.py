"""
Builds a study PDF from a storyboard.json (layout documented in storyboard.py).

Deliberately standalone: it reads only the JSON and the image files it points to, and imports nothing
from the video/audio pipeline. Each section shows what was said, followed by the board snapshot
taken at the end of that stretch of speech.
"""
import json
from collections import Counter
from pathlib import Path
from xml.sax.saxutils import escape

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import HRFlowable, Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer

MAX_SNAPSHOT_HEIGHT = 3.4 * inch


def _fmt_time(seconds: float) -> str:
    seconds = int(seconds)
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def _styles() -> dict:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("Title", parent=base["Title"], fontSize=22, spaceAfter=4),
        "subtitle": ParagraphStyle("Subtitle", parent=base["Normal"], fontSize=9, textColor=colors.grey, spaceAfter=10),
        "time": ParagraphStyle("Time", parent=base["Normal"], fontSize=8.5, textColor=colors.HexColor("#555555"),
                               fontName="Helvetica-Bold", spaceBefore=10, spaceAfter=2),
        "body": ParagraphStyle("Body", parent=base["Normal"], fontSize=10.5, leading=14.5, spaceAfter=6),
        "label": ParagraphStyle("Label", parent=base["Normal"], fontSize=8.5, textColor=colors.HexColor("#555555"),
                                spaceBefore=4, spaceAfter=3),
    }


def _snapshot_flowables(snapshot: dict, base_dir: Path, styles: dict, frame_w: float) -> list:
    flowables = [Paragraph(f"Board snapshot at {_fmt_time(snapshot['time'])}", styles["label"])]

    image_path = base_dir / snapshot["image"]
    if image_path.exists():
        with PILImage.open(image_path) as im:
            px_w, px_h = im.size
        scale = min(frame_w / px_w, MAX_SNAPSHOT_HEIGHT / px_h)
        flowables.append(Image(str(image_path), width=px_w * scale, height=px_h * scale, hAlign="LEFT"))
    else:
        flowables.append(Paragraph("(snapshot image not found)", styles["body"]))
    return flowables


def build_pdf(storyboard_path, output_path=None) -> Path:
    """Reads storyboard.json and writes the PDF. Returns the PDF path (default: next to the JSON)."""
    storyboard_path = Path(storyboard_path)
    data = json.loads(storyboard_path.read_text(encoding="utf-8"))
    base_dir = storyboard_path.parent
    output_path = Path(output_path) if output_path else storyboard_path.with_suffix(".pdf")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    title = data.get("title") or storyboard_path.stem
    doc = SimpleDocTemplate(
        str(output_path), pagesize=letter, title=title,
        leftMargin=0.8 * inch, rightMargin=0.8 * inch, topMargin=0.8 * inch, bottomMargin=0.8 * inch,
    )
    frame_w = doc.width
    styles = _styles()

    story = [Paragraph(escape(title), styles["title"])]
    if data.get("source"):
        story.append(Paragraph(f"Source: {escape(data['source'])}", styles["subtitle"]))
    story.append(HRFlowable(width="100%", color=colors.lightgrey, spaceAfter=4))

    sections = data.get("sections", [])
    if not sections:
        story.append(Paragraph("No transcript or board content was extracted from this video.", styles["body"]))

    # Only tag sections whose speaker differs from the dominant one; a label that applies to every
    # section (e.g. a lone lecturer the speaker heuristic mislabels) is noise
    speaker_counts = Counter(s.get("speaker") for s in sections)
    dominant_speaker = speaker_counts.most_common(1)[0][0] if speaker_counts else None

    for section in sections:
        header = [Paragraph(f"{_fmt_time(section['start'])} – {_fmt_time(section['end'])}", styles["time"])]
        speaker = section.get("speaker")
        text = escape(section.get("text", ""))
        if speaker and speaker != dominant_speaker:
            text = f"<i>[{escape(speaker)}]</i> {text}"
        if text:
            header.append(Paragraph(text, styles["body"]))
        else:
            header = []  # a snapshot with no speech of its own needs no time heading

        snapshots = [_snapshot_flowables(s, base_dir, styles, frame_w) for s in section.get("snapshots", [])]
        # Keep the speech on the same page as the board it leads up to
        story.append(KeepTogether(header + (snapshots[0] if snapshots else [])))
        for flowables in snapshots[1:]:
            story.append(KeepTogether(flowables))
        story.append(Spacer(1, 8))

    def footer(canvas, doc_):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.grey)
        canvas.drawCentredString(letter[0] / 2, 0.45 * inch, f"{title}  ·  page {doc_.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return output_path
