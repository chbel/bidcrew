"""Small text helpers shared by agents, retrieval and evals."""

from __future__ import annotations

import re

STOPWORDS = frozenset(
    """a an and are as at be been by for from has have in into is it its of on or that the their this to
    was were will with within shall must should may can supplier tenderer authority provide any all each
    least at our we us per than which who also be being such these those""".split()
)

_WORD = re.compile(r"[a-z0-9][a-z0-9.\-/%]*[a-z0-9%]|[a-z0-9]")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
CITATION = re.compile(r"\[([a-z0-9_\-]+#c\d+)\]")


def words(text: str) -> list[str]:
    return [w.strip(".") for w in _WORD.findall(text.lower())]


def content_words(text: str) -> set[str]:
    return {w for w in words(text) if w not in STOPWORDS and len(w) > 1}


def numbers(text: str) -> set[str]:
    return {n.replace(",", ".") for n in _NUMBER.findall(text)}


def overlap(a: str, b: str) -> float:
    """Share of the content words of `a` that also appear in `b`."""
    wa = content_words(a)
    if not wa:
        return 0.0
    return len(wa & content_words(b)) / len(wa)


def jaccard(a: str, b: str) -> float:
    wa, wb = content_words(a), content_words(b)
    return len(wa & wb) / len(wa | wb) if wa and wb else 0.0


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\[])", text.strip())
    return [p.strip() for p in parts if p.strip()]
