"""Critic: finds claims in the draft that the evidence does not support.

Two layers:
- a deterministic check (citation present, cited passage was retrieved, words and
  numbers of the claim appear in the cited passage);
- an LLM review of the remaining sentences for unsupported or overstated claims.
"""

from __future__ import annotations

from typing import Any

from ..llm.fake import offline_responder
from ..runtime import Runtime
from ..textutil import CITATION, numbers, overlap
from .common import call_agent
from .writer import draft_sentences

SUPPORT_OVERLAP = 0.5

SYSTEM = (
    "You are the Critic of a bid team. For each sentence of a proposal draft you get the evidence passages it "
    "cites. Flag every sentence whose claim is not fully supported by its cited passages (invented facts, "
    "overstated numbers, promises the evidence does not make). Return JSON: "
    '{"unsupported": [{"index": 0, "reason": "..."}], "notes": "..."}'
)
TASK = "Review the cited sentences."


def check_sentence(sentence: str, passages: dict[str, str]) -> str | None:
    """Return the reason the sentence is unsupported, or None if it passes the deterministic check."""
    cites = CITATION.findall(sentence)
    claim = CITATION.sub("", sentence).strip()
    if not cites:
        return "no citation"
    unknown = [c for c in cites if c not in passages]
    if unknown:
        return f"cites passages that were not retrieved: {', '.join(unknown)}"
    support = " ".join(passages[c] for c in cites)
    missing_numbers = numbers(claim) - numbers(support)
    if missing_numbers:
        return f"numbers not in the cited evidence: {', '.join(sorted(missing_numbers))}"
    if overlap(claim, support) < SUPPORT_OVERLAP:
        return "claim wording is not supported by the cited evidence"
    return None


@offline_responder("critic")
def critic_offline(payload: dict[str, Any]) -> dict[str, Any]:
    return {"unsupported": [], "notes": "offline review: deterministic checks only"}


def _validate(data: Any) -> dict[str, Any]:
    if not isinstance(data, dict) or not isinstance(data.get("unsupported", []), list):
        raise ValueError("expected {'unsupported': [...]}")
    return {
        "unsupported": [u for u in data.get("unsupported", []) if isinstance(u, dict)],
        "notes": str(data.get("notes", ""))[:800],
    }


def run_critic(
    rt: Runtime, draft: dict[str, Any], evidence: dict[str, list[dict]]
) -> tuple[list[dict], str, str | None, str]:
    """Returns (issues [{sentence, reason}], notes, warning, source)."""
    passages = {c["id"]: c["text"] for chunks in evidence.values() for c in chunks}
    issues: list[dict] = []
    to_review: list[str] = []
    for sentence in draft_sentences(draft):
        reason = check_sentence(sentence, passages)
        if reason:
            issues.append({"sentence": sentence, "reason": reason})
        else:
            to_review.append(sentence)
    if not to_review:
        return issues, "", None, "rules"
    payload = {
        "sentences": [
            {
                "index": i,
                "text": s,
                "citations": [{"id": c, "text": passages[c][:600]} for c in CITATION.findall(s)],
            }
            for i, s in enumerate(to_review[:60])
        ]
    }
    out = call_agent(rt, "critic", system=SYSTEM, task=TASK, payload=payload, validate=_validate)
    for item in out.data["unsupported"]:
        idx = item.get("index")
        if isinstance(idx, int) and 0 <= idx < len(to_review):
            issues.append(
                {"sentence": to_review[idx], "reason": str(item.get("reason") or "not supported")[:300]}
            )
    return issues, out.data["notes"], out.warning, out.source
