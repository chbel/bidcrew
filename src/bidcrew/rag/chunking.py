"""Split markdown company documents into citable chunks with stable ids (<doc>#c<n>)."""

from __future__ import annotations

import re
from pathlib import Path

from ..schemas import Chunk

MAX_CHARS = 900


def chunk_markdown(slug: str, text: str) -> list[Chunk]:
    title_match = re.search(r"^#\s+(.+)$", text, re.MULTILINE)
    doc_title = title_match.group(1).strip() if title_match else slug
    sections = re.split(r"^##\s+", text, flags=re.MULTILINE)
    chunks: list[Chunk] = []
    for section in sections[1:] or [text]:
        heading, _, body = section.partition("\n")
        body = re.sub(r"^#\s+.+$", "", body, flags=re.MULTILINE).strip()
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
        current = ""
        for para in paragraphs:
            if current and len(current) + len(para) > MAX_CHARS:
                chunks.append(_make(slug, doc_title, heading, current, len(chunks)))
                current = ""
            current = f"{current}\n\n{para}".strip()
        if current:
            chunks.append(_make(slug, doc_title, heading, current, len(chunks)))
    return chunks


def _make(slug: str, doc_title: str, heading: str, body: str, index: int) -> Chunk:
    return Chunk(
        id=f"{slug}#c{index + 1}",
        doc=slug,
        title=f"{doc_title} > {heading.strip()}",
        text=" ".join(body.split()),
    )


def load_corpus(docs_dir: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(docs_dir.glob("*.md")):
        if path.name.lower() == "readme.md":
            continue
        slug = re.sub(r"[^a-z0-9_\-]", "_", path.stem.lower())
        chunks += chunk_markdown(slug, path.read_text(encoding="utf-8"))
    return chunks
