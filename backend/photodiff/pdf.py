"""Five-page comparison report, built from bytes already in memory."""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
from fpdf import FPDF

_FONT = Path(__file__).resolve().parent / "fonts" / "DejaVuSans.ttf"
_FONT_BOLD = Path(__file__).resolve().parent / "fonts" / "DejaVuSans-Bold.ttf"


def build_report(result: dict, images: dict[str, bytes], fields: dict[str, str], notes: list | None = None) -> bytes:
    pdf = FPDF(format="A4")
    pdf.add_font("DejaVu", "", str(_FONT))
    pdf.add_font("DejaVu", "B", str(_FONT_BOLD))
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("DejaVu", "B", 22)
    pdf.cell(0, 12, "Photo Comparison Results", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("DejaVu", size=12)
    pdf.ln(4)
    for line in _title_lines(result, fields):
        pdf.multi_cell(0, 8, line)
        pdf.ln(1)

    _image_page(pdf, "Original", images.get("original.webp"))
    _image_page(pdf, "Comparison", images.get("comparison.webp"))
    _image_page(pdf, "Highlighted changes", images.get("overlay.webp"))

    pdf.add_page()
    pdf.set_font("DejaVu", "B", 16)
    pdf.cell(0, 10, "List of changes", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("DejaVu", size=11)
    pdf.ln(2)
    pdf.multi_cell(0, 7, _change_list(result, notes or []))
    return bytes(pdf.output())


def _title_lines(result: dict, fields: dict[str, str]) -> list[str]:
    alignment = result.get("alignment") or {}
    method = alignment.get("method") or "none"
    confidence = alignment.get("confidence")
    confidence_text = f"{float(confidence):.0%}" if isinstance(confidence, (int, float)) else "n/a"
    return [
        f"Name: {_latin(fields.get('name', ''), 80)}",
        f"Image name: {_latin(fields.get('image_name', ''), 120)}",
        f"Summary: {_latin(fields.get('summary', ''), 600)}",
        f"Location: {_latin(fields.get('location', ''), 160)}",
        f"Compared: {_latin(fields.get('compared_at', ''), 40)}",
        f"Alignment: {method} ({confidence_text})",
        f"Working size: {result['working_size']['width']} x {result['working_size']['height']} px",
        f"Differences: {len(result.get('differences') or [])}",
        f"Changed area: {float(result.get('changed_percent') or 0):.1%}",
        f"Similarity: {float(result.get('ssim') or 0):.3f}",
        f"Transform: {alignment.get('transform') or 'n/a'}",
    ]


def _change_list(result: dict, notes: list) -> str:
    by_id = {int(note.get("id")): note for note in notes if "id" in note}
    rows = []
    for region in result.get("differences") or []:
        note = by_id.get(int(region["id"]), {})
        if note.get("status") == "ignore":
            continue
        comment = f" {note.get('comment')}" if note.get("comment") else ""
        status = f" [{note.get('status')}]" if note.get("status") and note.get("status") != "open" else ""
        rows.append(
            f"{region['id'] + 1}. x={region['x']}, y={region['y']}, "
            f"{region['width']} x {region['height']} px, score {region['score']:.2f}{status}{comment}"
        )
    if not rows:
        return "No differences found."
    if len(rows) > 200:
        extra = len(rows) - 200
        rows = rows[:200]
        rows.append(f"... and {extra} more.")
    return "\n".join(rows)


def _image_page(pdf: FPDF, title: str, webp: bytes | None) -> None:
    pdf.add_page()
    pdf.set_font("DejaVu", "B", 16)
    pdf.cell(0, 10, title, align="C", new_x="LMARGIN", new_y="NEXT")
    if not webp:
        pdf.set_font("DejaVu", size=12)
        pdf.cell(0, 10, "Image unavailable.", new_x="LMARGIN", new_y="NEXT")
        return
    png = _webp_to_png(webp)
    pdf.image(io.BytesIO(png), x=15, w=180)


def _webp_to_png(webp: bytes) -> bytes:
    decoded = cv2.imdecode(np.frombuffer(webp, np.uint8), cv2.IMREAD_COLOR)
    if decoded is None:
        raise RuntimeError("could not read image for the report")
    ok, encoded = cv2.imencode(".png", decoded)
    if not ok:
        raise RuntimeError("could not encode the report image")
    return encoded.tobytes()


def _latin(text: str, limit: int) -> str:
    cleaned = " ".join((text or "").split())[:limit]
    return cleaned or "Not provided"
