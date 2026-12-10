"""Writer: drafts the proposal; every factual sentence must cite a retrieved passage."""

from __future__ import annotations

from typing import Any

from ..llm.fake import offline_responder
from ..runtime import Runtime
from ..textutil import CITATION, overlap, split_sentences
from .common import call_agent

SYSTEM = (
    "You are the Writer of a bid team. Draft our proposal answering the tender, following the outline. "
    "Use ONLY facts stated in the evidence passages, and end every sentence with the id(s) of the passage(s) "
    "that support it in square brackets, e.g. 'We hold ISO/IEC 27001 certification [security_and_certifications#c1].' "
    "Never overstate: if the evidence shows a weaker value than required, state our actual value. "
    "Put gaps, deviations and questions for the buyer in open_points (no citations needed there). "
    "If feedback lists unsupported sentences, fix or remove them. Return JSON: "
    '{"sections": [{"heading": "...", "paragraphs": ["..."]}], "open_points": ["..."]}'
)
TASK = "Write the proposal draft."

SECTION_CATEGORIES = [
    ("security", ("security", "data", "privacy")),
    ("service", ("service", "support", "management")),
    ("commercial", ("commercial", "price", "terms", "contract", "insurance")),
    ("technical", ("technical", "solution", "hosting", "architecture")),
    ("summary", ("summary", "introduction", "overview")),
]


def _section_category(heading: str) -> str:
    h = heading.lower()
    for cat, keys in SECTION_CATEGORIES:
        if any(k in h for k in keys):
            return cat
    return "general"


def _best_sentence(requirement: str, text: str) -> str:
    sentences = split_sentences(text)
    return max(sentences, key=lambda s: overlap(requirement, s)) if sentences else ""


def _cite(sentence: str, cid: str) -> str:
    sentence = sentence.strip()
    return f"{sentence[:-1]} [{cid}]." if sentence.endswith(".") else f"{sentence} [{cid}]"


@offline_responder("writer")
def write_offline(payload: dict[str, Any]) -> dict[str, Any]:
    unsupported = {f["sentence"] for f in payload.get("feedback") or []}
    if payload.get("previous_draft") and unsupported:
        prev = payload["previous_draft"]
        sections = [
            {
                "heading": s["heading"],
                "paragraphs": [
                    " ".join(x for x in split_sentences(p) if x not in unsupported) for p in s["paragraphs"]
                ],
            }
            for s in prev["sections"]
        ]
        return {"sections": sections, "open_points": prev.get("open_points", [])}
    passages = {p["id"]: p["text"] for p in payload.get("evidence", [])}
    rows = payload.get("matrix", [])
    used: set[str] = set()
    sections = []
    for heading in payload.get("outline", []):
        cat = _section_category(heading)
        picked = [r for r in rows if r["status"] in {"compliant", "partial"} and r["citations"]]
        if cat == "summary":
            picked = picked[:2]
        elif cat != "general":
            picked = [r for r in picked if r.get("category") == cat]
        sentences = []
        for row in picked:
            cid = row["citations"][0]
            sentence = _best_sentence(row["requirement"], passages.get(cid, ""))
            if sentence and (sentence not in used or cat == "summary"):
                used.add(sentence)
                sentences.append(_cite(sentence, cid))
        if sentences:
            sections.append({"heading": heading, "paragraphs": [" ".join(sentences)]})
    open_points = [
        f"Clause {r['clause'] or r['requirement_id']}: {r['justification']}"
        for r in rows
        if r["status"] in {"partial", "non_compliant"}
    ] + [
        f"Clause {r['clause'] or r['requirement_id']}: to be confirmed by the bid team."
        for r in rows
        if r["status"] == "unknown"
    ]
    return {"sections": sections, "open_points": open_points}


def _validate(data: Any) -> dict[str, Any]:
    if not isinstance(data, dict) or not isinstance(data.get("sections"), list):
        raise ValueError("expected {'sections': [...], 'open_points': [...]}")
    sections = []
    for s in data["sections"]:
        if not isinstance(s, dict):
            continue
        paragraphs = s.get("paragraphs")
        if isinstance(paragraphs, str):
            paragraphs = [paragraphs]
        paragraphs = [" ".join(str(p).split()) for p in paragraphs or [] if str(p).strip()]
        if paragraphs:
            sections.append({"heading": str(s.get("heading") or "Section")[:120], "paragraphs": paragraphs})
    if not sections:
        raise ValueError("draft has no content")
    return {"sections": sections, "open_points": [str(p)[:500] for p in data.get("open_points") or []][:40]}


def draft_sentences(draft: dict[str, Any]) -> list[str]:
    """Sentences of the body (open points excluded); a trailing citation-only piece is merged back."""
    out: list[str] = []
    for section in draft["sections"]:
        for para in section["paragraphs"]:
            for piece in split_sentences(para):
                if out and CITATION.sub("", piece).strip(" .") == "":
                    out[-1] = f"{out[-1]} {piece}"
                else:
                    out.append(piece)
    return out


def strip_sentences(draft: dict[str, Any], remove: set[str]) -> dict[str, Any]:
    sections = []
    for section in draft["sections"]:
        paragraphs = []
        for para in section["paragraphs"]:
            kept = [s for s in split_sentences(para) if s not in remove]
            if kept:
                paragraphs.append(" ".join(kept))
        if paragraphs:
            sections.append({"heading": section["heading"], "paragraphs": paragraphs})
    return {"sections": sections, "open_points": draft.get("open_points", [])}


def render_draft(draft: dict[str, Any], title: str = "Proposal") -> str:
    lines = [f"# {title}", ""]
    for section in draft.get("sections", []):
        lines += [f"## {section['heading']}", ""]
        for para in section["paragraphs"]:
            lines += [para, ""]
    if draft.get("open_points"):
        lines += ["## Clarifications and open points", ""]
        lines += [f"- {p}" for p in draft["open_points"]] + [""]
    return "\n".join(lines)


def run_writer(
    rt: Runtime,
    *,
    outline: list[str],
    matrix: list[dict],
    requirements: list[dict],
    evidence: dict[str, list[dict]],
    previous_draft: dict | None = None,
    feedback: list[dict] | None = None,
):
    category = {r["id"]: r.get("category", "general") for r in requirements}
    passages: dict[str, dict] = {}
    for chunks in evidence.values():
        for c in chunks:
            passages.setdefault(c["id"], {"id": c["id"], "text": c["text"][:600]})
    payload = {
        "outline": outline,
        "matrix": [
            {
                **{
                    k: r[k]
                    for k in (
                        "requirement_id",
                        "clause",
                        "requirement",
                        "status",
                        "justification",
                        "citations",
                    )
                },
                "category": category.get(r["requirement_id"], "general"),
            }
            for r in matrix
        ],
        "evidence": list(passages.values())[:60],
        "previous_draft": previous_draft,
        "feedback": feedback or [],
    }
    return call_agent(rt, "writer", system=SYSTEM, task=TASK, payload=payload, validate=_validate)
