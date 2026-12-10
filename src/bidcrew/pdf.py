"""PDF text extraction that also reports text a human reader cannot see."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field

from pypdf import PdfReader
from pypdf.errors import PdfReadError

MAX_PDF_BYTES = 10 * 1024 * 1024
MAX_PAGES = 80
TINY_FONT_PT = 4.0


class PdfError(ValueError):
    """The upload is not a PDF we can safely read."""


@dataclass
class ExtractedPdf:
    text: str
    pages: int
    hidden_fragments: list[str] = field(default_factory=list)


def extract_pdf(data: bytes) -> ExtractedPdf:
    if len(data) > MAX_PDF_BYTES:
        raise PdfError(f"PDF is larger than {MAX_PDF_BYTES // (1024 * 1024)} MB")
    if not data.startswith(b"%PDF"):
        raise PdfError("file is not a PDF")
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise PdfError("encrypted PDFs are not supported")
        if len(reader.pages) > MAX_PAGES:
            raise PdfError(f"PDF has more than {MAX_PAGES} pages")
        hidden: list[str] = []

        def visitor(text, cm, tm, font_dict, font_size):  # noqa: ANN001
            scale = abs(tm[0] * cm[0]) or 1.0
            if text.strip() and font_size * scale < TINY_FONT_PT:
                hidden.append(text.strip())

        pages = [page.extract_text(visitor_text=visitor) or "" for page in reader.pages]
    except PdfReadError as exc:
        raise PdfError(f"unreadable PDF: {exc}") from exc
    text = "\n".join(pages)
    text = re.sub(r"[ \t]+\n", "\n", text)
    return ExtractedPdf(text=text, pages=len(pages), hidden_fragments=[h for h in hidden if len(h) >= 12])
