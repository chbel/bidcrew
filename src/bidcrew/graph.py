"""LangGraph workflow wiring the agents together."""

from __future__ import annotations

import operator
import time
from collections.abc import Callable
from typing import Annotated, Any, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from .agents.extractor import run_extractor
from .agents.judge import run_judge
from .agents.planner import run_planner
from .agents.retriever import run_retriever
from .guardrails import sanitize_document
from .runtime import Runtime
from .schemas import Chunk, Requirement, SecurityFinding


class BidState(TypedDict, total=False):
    run_id: str
    tender_name: str
    raw_text: str
    hidden_fragments: list[str]
    tender_text: str
    security_findings: list[dict]
    plan: dict
    requirements: list[dict]
    evidence: dict[str, list[dict]]
    matrix: list[dict]
    risks: list[dict]
    warnings: Annotated[list[str], operator.add]
    steps: Annotated[list[dict], operator.add]


def _summary(value: Any) -> Any:
    if isinstance(value, list):
        return {"items": len(value)}
    if isinstance(value, dict):
        return {k: _summary(v) if isinstance(v, (list, dict)) else v for k, v in list(value.items())[:12]}
    if isinstance(value, str) and len(value) > 300:
        return value[:300] + "..."
    return value


def traced(rt: Runtime, name: str, fn: Callable[[BidState], dict]) -> Callable[[BidState], dict]:
    """Wrap a node so each agent step is a Langfuse observation and is logged in state['steps']."""

    def node(state: BidState) -> dict:
        started = time.time()
        with rt.tracer.span(f"agent:{name}", as_type="agent", input={"run_id": state.get("run_id")}) as obs:
            update = fn(state)
            obs.update(output={k: _summary(v) for k, v in update.items() if k != "steps"})
        step = {"agent": name, "seconds": round(time.time() - started, 2), **update.pop("_step", {})}
        update["steps"] = [step]
        return update

    return node


def guard_node(state: BidState) -> dict:
    text, findings = sanitize_document(state["raw_text"], state.get("hidden_fragments"))
    return {
        "tender_text": text,
        "security_findings": [f.model_dump() for f in findings],
        "_step": {"findings": len(findings)},
    }


def make_nodes(rt: Runtime) -> dict[str, Callable[[BidState], dict]]:
    def planner(state: BidState) -> dict:
        out = run_planner(rt, state["tender_text"])
        return {
            "plan": out.data,
            "warnings": [out.warning] if out.warning else [],
            "_step": {"source": out.source},
        }

    def extractor(state: BidState) -> dict:
        reqs, warnings, sources = run_extractor(rt, state["tender_text"])
        return {
            "requirements": [r.model_dump() for r in reqs],
            "warnings": warnings,
            "_step": {"source": ",".join(sources), "requirements": len(reqs)},
        }

    def retriever(state: BidState) -> dict:
        reqs = [Requirement(**r) for r in state["requirements"]]
        evidence, warnings, stats = run_retriever(rt, reqs)
        return {
            "evidence": {k: [c.model_dump() for c in v] for k, v in evidence.items()},
            "warnings": warnings,
            "_step": stats,
        }

    def judge(state: BidState) -> dict:
        reqs = [Requirement(**r) for r in state["requirements"]]
        evidence = {k: [Chunk(**c) for c in v] for k, v in (state.get("evidence") or {}).items()}
        findings = [SecurityFinding(**f) for f in state.get("security_findings", [])]
        rows, risks, warnings, source = run_judge(rt, reqs, evidence, findings)
        return {
            "matrix": [r.model_dump() for r in rows],
            "risks": [r.model_dump() for r in risks],
            "warnings": warnings,
            "_step": {"source": source},
        }

    return {
        "guard": lambda s: guard_node(s),
        "planner": planner,
        "extractor": extractor,
        "retriever": retriever,
        "judge": judge,
    }


def build_graph(rt: Runtime, checkpointer: Any | None = None):
    nodes = make_nodes(rt)
    g = StateGraph(BidState)
    for name, fn in nodes.items():
        g.add_node(name, traced(rt, name, fn))
    g.add_edge(START, "guard")
    g.add_edge("guard", "planner")
    g.add_edge("planner", "extractor")
    g.add_edge("extractor", "retriever")
    g.add_edge("retriever", "judge")
    g.add_edge("judge", END)
    return g.compile(checkpointer=checkpointer or InMemorySaver())
