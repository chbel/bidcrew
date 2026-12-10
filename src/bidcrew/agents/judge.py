"""Compliance Judge: decides a status per requirement from retrieved evidence, and lists risks.

Validation rules (enforced in code, whatever the model answers):
- a status other than "unknown" needs at least one citation taken from the evidence
  retrieved for that requirement, otherwise it is downgraded to "unknown";
- every requirement gets exactly one row;
- every mandatory requirement that is not compliant produces a risk.
"""

from __future__ import annotations

import re
from typing import Any

from ..llm.fake import offline_responder
from ..runtime import Runtime
from ..schemas import Chunk, MatrixRow, Requirement, Risk, SecurityFinding
from ..textutil import numbers, overlap, split_sentences
from .common import call_agent

STATUSES = {"compliant", "partial", "non_compliant", "unknown"}

SYSTEM = (
    "You are the Compliance Judge of a bid team. For each tender requirement decide whether our company "
    "complies, using ONLY the evidence passages given for that requirement (company documents). "
    "Statuses: compliant (evidence fully meets it), partial (meets part of it or a weaker value), "
    "non_compliant (evidence shows we do not meet it), unknown (no relevant evidence). "
    "Cite the evidence passage ids you relied on. Then list the main bid risks (gaps, onerous terms, "
    "penalties, liability). Return JSON: "
    '{"rows": [{"requirement_id": "R-01", "status": "...", "justification": "...", "citations": ["doc#c1"]}], '
    '"risks": [{"title": "...", "severity": "low|medium|high", "detail": "...", "requirement_id": "R-01", '
    '"mitigation": "..."}]}'
)
TASK = "Judge our compliance with each requirement and list the risks."

NEGATION = re.compile(r"\b(not|no|cannot|unable)\b", re.I)
ONEROUS = re.compile(
    r"\b(unlimited liability|liquidated damages|penalt(y|ies)|service credits?|on-site|exclusivity)\b", re.I
)
MIN_SCORE = 0.15


def _judge_one(req: dict[str, Any]) -> dict[str, Any]:
    evidence = [e for e in req.get("evidence", []) if e.get("score", 1.0) >= MIN_SCORE]
    rid = req["id"]
    if not evidence:
        return {
            "requirement_id": rid,
            "status": "unknown",
            "justification": "No supporting evidence found.",
            "citations": [],
        }
    text = req["text"]
    relevant = sorted(evidence, key=lambda e: overlap(text, e["text"]), reverse=True)
    if overlap(text, relevant[0]["text"]) < 0.2:
        return {
            "requirement_id": rid,
            "status": "unknown",
            "justification": "Retrieved passages are not specific enough.",
            "citations": [],
        }
    cites = [relevant[0]["id"]]
    for e in relevant:
        for sent in split_sentences(e["text"]):
            if NEGATION.search(sent) and overlap(text, sent) >= 0.25:
                return {
                    "requirement_id": rid,
                    "status": "non_compliant",
                    "justification": f"Evidence states: {sent}",
                    "citations": [e["id"]],
                }
    wanted = numbers(text)
    found = set().union(*(numbers(e["text"]) for e in relevant[:3]))
    if wanted and not wanted <= found:
        missing = ", ".join(sorted(wanted - found))
        return {
            "requirement_id": rid,
            "status": "partial",
            "justification": f"Evidence does not confirm: {missing}.",
            "citations": cites,
        }
    return {
        "requirement_id": rid,
        "status": "compliant",
        "justification": "Evidence covers the requirement.",
        "citations": cites,
    }


@offline_responder("judge")
def judge_offline(payload: dict[str, Any]) -> dict[str, Any]:
    return {"rows": [_judge_one(r) for r in payload.get("requirements", [])], "risks": []}


def _validate(data: Any) -> dict[str, Any]:
    if not isinstance(data, dict) or not isinstance(data.get("rows"), list):
        raise ValueError("expected {'rows': [...], 'risks': [...]}")
    return {
        "rows": [r for r in data["rows"] if isinstance(r, dict)],
        "risks": [r for r in data.get("risks") or [] if isinstance(r, dict)],
    }


def build_matrix(
    requirements: list[Requirement], evidence: dict[str, list[Chunk]], raw_rows: list[dict]
) -> tuple[list[MatrixRow], list[str]]:
    by_id = {str(r.get("requirement_id")): r for r in raw_rows}
    rows, warnings = [], []
    for req in requirements:
        raw = by_id.get(req.id, {})
        allowed = {c.id for c in evidence.get(req.id, [])}
        cites = [c for c in raw.get("citations") or [] if c in allowed]
        dropped = [c for c in raw.get("citations") or [] if c not in allowed]
        status = raw.get("status") if raw.get("status") in STATUSES else "unknown"
        justification = str(raw.get("justification") or "Not assessed.")[:600]
        if dropped:
            warnings.append(f"judge: removed citations not in retrieved evidence for {req.id}: {dropped}")
        if status != "unknown" and not cites:
            warnings.append(f"judge: {req.id} marked {status} without valid evidence; downgraded to unknown")
            status, justification = "unknown", "No valid supporting evidence; needs human review."
        rows.append(
            MatrixRow(
                requirement_id=req.id,
                clause=req.clause,
                requirement=req.text,
                status=status,
                justification=justification,
                citations=cites,
            )
        )
    return rows, warnings


def build_risks(
    requirements: list[Requirement],
    rows: list[MatrixRow],
    raw_risks: list[dict],
    findings: list[SecurityFinding],
) -> list[Risk]:
    reqs = {r.id: r for r in requirements}
    risks: dict[str, Risk] = {}
    for raw in raw_risks:
        try:
            risk = Risk(
                title=str(raw.get("title", ""))[:160] or "Risk",
                severity=raw.get("severity")
                if raw.get("severity") in {"low", "medium", "high"}
                else "medium",
                detail=str(raw.get("detail", ""))[:800],
                requirement_id=raw.get("requirement_id") if raw.get("requirement_id") in reqs else None,
                mitigation=str(raw.get("mitigation", ""))[:500],
            )
        except ValueError:
            continue
        risks[risk.requirement_id or f"llm-{len(risks)}"] = risk
    for row in rows:
        req = reqs[row.requirement_id]
        if row.requirement_id in risks:
            continue
        label = f"{req.clause} " if req.clause else ""
        if row.status == "non_compliant" and req.mandatory:
            risks[row.requirement_id] = Risk(
                title=f"Non-compliance with mandatory requirement {label}".strip(),
                severity="high",
                detail=f"{req.text} -- {row.justification}",
                requirement_id=row.requirement_id,
                mitigation="Decide whether to bid, propose an alternative, or raise a clarification question.",
            )
        elif row.status == "partial" and req.mandatory:
            risks[row.requirement_id] = Risk(
                title=f"Partial compliance with {label}".strip(),
                severity="medium",
                detail=f"{req.text} -- {row.justification}",
                requirement_id=row.requirement_id,
                mitigation="Close the gap (upgrade the offer) or state the deviation clearly.",
            )
        elif ONEROUS.search(req.text):
            risks[row.requirement_id] = Risk(
                title=f"Onerous term in {label}".strip(),
                severity="medium",
                detail=req.text,
                requirement_id=row.requirement_id,
                mitigation="Review with legal/commercial before submission.",
            )
        elif row.status == "unknown" and req.mandatory:
            risks[row.requirement_id] = Risk(
                title=f"Unconfirmed requirement {label}".strip(),
                severity="low",
                detail=f"{req.text} -- no company evidence found.",
                requirement_id=row.requirement_id,
                mitigation="Bid team to confirm and provide evidence.",
            )
    if any(f.kind in {"prompt_injection", "hidden_text"} for f in findings):
        risks["security"] = Risk(
            title="Tender document contained hidden or instruction-like text",
            severity="medium",
            detail="The guardrails removed text aimed at AI tools. Check the original PDF manually.",
            mitigation="Report to the buyer's procurement contact if confirmed.",
        )
    order = {"high": 0, "medium": 1, "low": 2}
    return sorted(risks.values(), key=lambda r: order[r.severity])


def run_judge(
    rt: Runtime,
    requirements: list[Requirement],
    evidence: dict[str, list[Chunk]],
    findings: list[SecurityFinding] | None = None,
) -> tuple[list[MatrixRow], list[Risk], list[str], str]:
    payload = {
        "requirements": [
            {
                "id": r.id,
                "clause": r.clause,
                "text": r.text,
                "mandatory": r.mandatory,
                "evidence": [
                    {"id": c.id, "text": c.text[:700], "score": round(c.score, 3)}
                    for c in evidence.get(r.id, [])[:4]
                ],
            }
            for r in requirements
        ]
    }
    out = call_agent(rt, "judge", system=SYSTEM, task=TASK, payload=payload, validate=_validate)
    rows, warnings = build_matrix(requirements, evidence, out.data["rows"])
    risks = build_risks(requirements, rows, out.data["risks"], findings or [])
    return rows, risks, ([out.warning] if out.warning else []) + warnings, out.source
