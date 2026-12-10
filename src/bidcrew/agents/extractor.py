"""Extractor: turns the tender into a list of atomic requirements.

Hybrid extraction: the LLM extracts requirements, every LLM requirement must be
grounded in the tender text (so an injection cannot invent one), and numbered
clauses with a modal verb that the LLM missed are added back by rule.
"""

from __future__ import annotations

import re
from typing import Any

from ..llm.fake import offline_responder
from ..runtime import Runtime
from ..schemas import Requirement
from ..textutil import jaccard, overlap
from .common import call_agent

SYSTEM = (
    "You are the Extractor of a bid team. List every requirement the tender places on the supplier or the "
    "tenderer, one atomic requirement per item, quoting the tender wording. Skip background, evaluation "
    "information and statements that impose no obligation. Return JSON: "
    '{"requirements": [{"clause": "3.2", "text": "...", "category": "technical|security|service|commercial|'
    'submission|general", "mandatory": true}]}'
)
TASK = "Extract the requirements from this tender text."

CLAUSE = re.compile(r"^\s*(\d{1,2}(?:\.\d{1,2}){1,3})\.?\s+(.+)$")
SECTION = re.compile(r"^\s*(\d{1,2})\.\s+([A-Z].{2,80})$")
MANDATORY = re.compile(r"\b(shall|must|is required to|are required to|will be required to|mandatory)\b", re.I)
OPTIONAL = re.compile(r"\b(should|may|is expected to|preferably)\b", re.I)

CATEGORY_KEYWORDS = [
    ("submission", ("instruction", "submission", "tenderer")),
    ("security", ("security", "data protection", "privacy")),
    ("service", ("service management", "support", "service level")),
    ("commercial", ("commercial", "contract", "price", "financial")),
    ("technical", ("technical", "solution", "hosting")),
]

BATCH_CHARS = 12000


def _category(section_title: str) -> str:
    t = section_title.lower()
    for cat, keys in CATEGORY_KEYWORDS:
        if any(k in t for k in keys):
            return cat
    return "general"


def rule_based_requirements(text: str) -> list[dict[str, Any]]:
    """Numbered clauses (and loose sentences) containing a modal verb."""
    items: list[dict[str, Any]] = []
    section = ""
    current: dict[str, Any] | None = None

    def flush() -> None:
        nonlocal current
        if current and (MANDATORY.search(current["text"]) or OPTIONAL.search(current["text"])):
            current["mandatory"] = bool(MANDATORY.search(current["text"]))
            items.append(current)
        current = None

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            flush()
            continue
        if (m := SECTION.match(line)) and not CLAUSE.match(line):
            flush()
            section = m.group(2)
            continue
        if m := CLAUSE.match(line):
            flush()
            current = {"clause": m.group(1), "text": m.group(2).strip(), "category": _category(section)}
        elif current is not None:
            current["text"] += " " + line
    flush()
    return items


def _grounded(req_text: str, tender_text: str) -> bool:
    return overlap(req_text, tender_text) >= 0.7


@offline_responder("extractor")
def extract_offline(payload: dict[str, Any]) -> dict[str, Any]:
    return {"requirements": rule_based_requirements(payload.get("untrusted_tender_text", ""))}


def _validate(data: Any) -> list[dict[str, Any]]:
    if not isinstance(data, dict) or not isinstance(data.get("requirements"), list):
        raise ValueError("expected {'requirements': [...]}")
    out = []
    for item in data["requirements"]:
        if isinstance(item, dict) and str(item.get("text", "")).strip():
            out.append(
                {
                    "clause": str(item.get("clause") or "").strip()[:20],
                    "text": " ".join(str(item["text"]).split())[:600],
                    "category": str(item.get("category") or "general").lower()[:30],
                    "mandatory": bool(item.get("mandatory", True)),
                }
            )
    return out


def merge_requirements(
    llm_items: list[dict], rule_items: list[dict], tender_text: str
) -> tuple[list[Requirement], list[str]]:
    warnings: list[str] = []
    merged: list[dict] = []
    for item in llm_items:
        if not _grounded(item["text"], tender_text):
            warnings.append(f"extractor: dropped requirement not found in the tender: {item['text'][:80]!r}")
            continue
        if any(jaccard(item["text"], m["text"]) > 0.8 for m in merged):
            continue
        merged.append(item)
    for rule in rule_items:
        covered = any(
            (rule["clause"] and rule["clause"] == m["clause"]) or jaccard(rule["text"], m["text"]) > 0.6
            for m in merged
        )
        if not covered:
            merged.append(rule)
    merged.sort(key=lambda r: [int(p) for p in r["clause"].split(".")] if r["clause"] else [999])
    reqs = [Requirement(id=f"R-{i:02d}", **m) for i, m in enumerate(merged, start=1)]
    return reqs, warnings


def run_extractor(rt: Runtime, tender_text: str) -> tuple[list[Requirement], list[str], list[str]]:
    """Returns (requirements, warnings, sources)."""
    batches, current = [], ""
    for para in tender_text.split("\n\n") if "\n\n" in tender_text else tender_text.split("\n"):
        if current and len(current) + len(para) > BATCH_CHARS:
            batches.append(current)
            current = ""
        current += para + "\n"
    if current.strip():
        batches.append(current)
    llm_items: list[dict] = []
    warnings: list[str] = []
    sources: list[str] = []
    for batch in batches:
        out = call_agent(
            rt,
            "extractor",
            system=SYSTEM,
            task=TASK,
            payload={"untrusted_tender_text": batch},
            validate=_validate,
        )
        llm_items += out.data
        sources.append(out.source)
        if out.warning:
            warnings.append(out.warning)
    reqs, merge_warnings = merge_requirements(llm_items, rule_based_requirements(tender_text), tender_text)
    return reqs, warnings + merge_warnings, sources
