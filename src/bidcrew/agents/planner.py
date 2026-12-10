"""Planner: understands the tender and plans the response."""

from __future__ import annotations

import re
from typing import Any

from ..llm.fake import offline_responder
from ..runtime import Runtime
from .common import AgentOutput, call_agent

DEFAULT_OUTLINE = [
    "Executive summary",
    "Technical solution",
    "Security and data protection",
    "Service management and support",
    "Commercial terms",
]

SYSTEM = (
    "You are the Planner of a bid team. You read a public tender and plan the response. "
    "Return JSON with keys: title, buyer, deadline, summary (2-3 sentences), "
    "proposal_outline (list of 4-7 section headings for our proposal), focus_areas (list of short strings)."
)
TASK = "Plan the response to this tender."

HEADING = re.compile(r"^\s*(\d{1,2})\.\s+([A-Z][^\n]{2,80})$", re.MULTILINE)
BUYER = re.compile(
    r"\b((?:City|Municipality|Region|County|Ministry|Council|Port Authority|Department) of [A-Z][\w\-]+)"
)
DATE = re.compile(
    r"\b(\d{1,2} (?:January|February|March|April|May|June|July|August|September|October|November|December) \d{4})"
)


def headings(text: str) -> list[str]:
    return [f"{n}. {t.strip()}" for n, t in HEADING.findall(text)]


@offline_responder("planner")
def plan_offline(payload: dict[str, Any]) -> dict[str, Any]:
    text = payload.get("untrusted_tender_excerpt", "")
    first = next((ln.strip() for ln in text.splitlines() if ln.strip()), "Tender")
    buyer = BUYER.search(text)
    deadline = DATE.search(text)
    heads = payload.get("headings") or headings(text)
    return {
        "title": first[:160],
        "buyer": buyer.group(1) if buyer else "",
        "deadline": deadline.group(1) if deadline else "",
        "summary": f"Response plan for '{first[:120]}'. The tender has {len(heads)} sections.",
        "proposal_outline": DEFAULT_OUTLINE,
        "focus_areas": [h.split(". ", 1)[-1] for h in heads],
    }


def _validate(data: Any) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError("plan must be an object")
    outline = [str(s) for s in data.get("proposal_outline") or [] if str(s).strip()]
    return {
        "title": str(data.get("title", ""))[:200],
        "buyer": str(data.get("buyer", ""))[:200],
        "deadline": str(data.get("deadline", ""))[:100],
        "summary": str(data.get("summary", ""))[:1200],
        "proposal_outline": outline[:8] or DEFAULT_OUTLINE,
        "focus_areas": [str(s)[:120] for s in data.get("focus_areas") or []][:12],
    }


def run_planner(rt: Runtime, tender_text: str) -> AgentOutput:
    payload = {"untrusted_tender_excerpt": tender_text[:6000], "headings": headings(tender_text)}
    return call_agent(rt, "planner", system=SYSTEM, task=TASK, payload=payload, validate=_validate)
