"""Retriever: agentic RAG over the company documents.

1. Search the knowledge base for every requirement.
2. One LLM call grades the passages (relevant? sufficient?) and proposes a better
   query when the evidence is insufficient.
3. Re-search with the rewritten queries and keep the passages that are relevant.
"""

from __future__ import annotations

from typing import Any

from ..llm.fake import offline_responder
from ..rag.search import DocSearch
from ..runtime import Runtime
from ..schemas import Chunk, Requirement
from ..textutil import content_words, overlap
from .common import call_agent

TOP_K = 4
MAX_EVIDENCE = 4
RELEVANT_OVERLAP = 0.2

SYSTEM = (
    "You are the Retriever of a bid team. For each tender requirement you get passages retrieved from our "
    "company documents. Decide which passages are relevant evidence for answering the requirement and whether "
    "they are sufficient. When they are not sufficient, write a better search query (keywords and synonyms "
    "our documents would use). Return JSON: "
    '{"results": [{"requirement_id": "R-01", "relevant": ["doc#c1"], "sufficient": true, "rewritten_query": ""}]}'
)
TASK = "Grade the retrieved passages and rewrite the queries that need it."

SYNONYMS = {
    "availability": "uptime service level agreement",
    "references": "public sector references clients case studies residents",
    "clients": "references case studies",
    "insurance": "professional indemnity insurance cover",
    "on-site": "offices locations visits client premises field team",
    "premises": "offices locations on-site visits",
    "liability": "liability cap standard terms",
    "backups": "backups retained recovery",
    "accessibility": "WCAG accessibility audit",
    "encrypted": "encryption AES-256 TLS keys",
    "incidents": "service desk priority incidents response breach notification",
    "english": "language documentation English",
    "sign-on": "single sign-on SAML OpenID Connect",
}


def rewrite_query(text: str) -> str:
    words = content_words(text)
    extra = [v for k, v in SYNONYMS.items() if k in words or k in text.lower()]
    return " ".join(sorted(words) + extra)


def _relevant(req_text: str, passage: dict[str, Any]) -> bool:
    return overlap(req_text, passage["text"]) >= RELEVANT_OVERLAP


@offline_responder("retriever")
def grade_offline(payload: dict[str, Any]) -> dict[str, Any]:
    results = []
    for item in payload.get("items", []):
        relevant = [p["id"] for p in item["passages"] if _relevant(item["requirement"], p)]
        sufficient = (
            bool(relevant) and max(overlap(item["requirement"], p["text"]) for p in item["passages"]) >= 0.35
        )
        results.append(
            {
                "requirement_id": item["requirement_id"],
                "relevant": relevant,
                "sufficient": sufficient,
                "rewritten_query": "" if sufficient else rewrite_query(item["requirement"]),
            }
        )
    return {"results": results}


def _validate(data: Any) -> dict[str, dict]:
    if not isinstance(data, dict) or not isinstance(data.get("results"), list):
        raise ValueError("expected {'results': [...]}")
    return {str(r.get("requirement_id")): r for r in data["results"] if isinstance(r, dict)}


def run_retriever(
    rt: Runtime, requirements: list[Requirement], search: DocSearch | None = None
) -> tuple[dict[str, list[Chunk]], list[str], dict[str, Any]]:
    search = search or rt.search
    if search is None:
        raise RuntimeError("no document search configured")
    first = {r.id: search.search(r.text, TOP_K) for r in requirements}
    payload = {
        "items": [
            {
                "requirement_id": r.id,
                "requirement": r.text,
                "passages": [{"id": c.id, "text": c.text[:500]} for c in first[r.id]],
            }
            for r in requirements
        ]
    }
    out = call_agent(rt, "retriever", system=SYSTEM, task=TASK, payload=payload, validate=_validate)
    evidence: dict[str, list[Chunk]] = {}
    rewrites = 0
    for req in requirements:
        grade = out.data.get(req.id, {})
        found = {c.id: c for c in first[req.id]}
        relevant_ids = [cid for cid in grade.get("relevant") or [] if cid in found]
        query = str(grade.get("rewritten_query") or "").strip()
        if not grade.get("sufficient") and query:
            rewrites += 1
            for c in search.search(query, TOP_K):
                if c.id not in found:
                    found[c.id] = c
                    if overlap(req.text, c.text) >= RELEVANT_OVERLAP or overlap(query, c.text) >= 0.3:
                        relevant_ids.append(c.id)
        ordered = [found[i] for i in dict.fromkeys(relevant_ids)]
        ordered += sorted(
            (c for c in found.values() if c.id not in relevant_ids), key=lambda c: c.score, reverse=True
        )
        evidence[req.id] = ordered[:MAX_EVIDENCE]
    stats = {"source": out.source, "rewrites": rewrites}
    return evidence, [out.warning] if out.warning else [], stats
