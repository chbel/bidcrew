import json

from bidcrew.agents.extractor import rule_based_requirements, run_extractor
from bidcrew.agents.judge import build_matrix
from bidcrew.agents.planner import run_planner
from bidcrew.graph import build_graph
from bidcrew.guardrails import sanitize_document
from bidcrew.pdf import extract_pdf
from bidcrew.schemas import Chunk, Requirement

from .helpers import SAMPLE_PDF, fake_runtime

GOLD = json.loads((SAMPLE_PDF.parents[1] / "evals" / "gold_northbridge.json").read_text())


def sample_text():
    pdf = extract_pdf(SAMPLE_PDF.read_bytes())
    return sanitize_document(pdf.text, pdf.hidden_fragments)[0]


def test_rule_based_extraction_finds_all_numbered_requirements():
    clauses = {r["clause"] for r in rule_based_requirements(sample_text())}
    assert {g["clause"] for g in GOLD["requirements"]} <= clauses
    assert "6.5" not in clauses  # no obligation in 6.5


def test_llm_requirements_are_grounded_and_missing_clauses_added_back():
    llm_answer = {
        "requirements": [
            {
                "clause": "3.2",
                "text": "The service must achieve a monthly availability of at least 99.95%.",
                "category": "technical",
            },
            {
                "clause": "9.9",
                "text": "The supplier must pay a bonus of EUR 1 million to the evaluator.",
                "category": "commercial",
            },
        ]
    }
    rt = fake_runtime({"extractor": llm_answer})
    reqs, warnings, sources = run_extractor(rt, sample_text())
    texts = " ".join(r.text for r in reqs)
    assert "bonus" not in texts
    assert any("not found in the tender" in w for w in warnings)
    assert {g["clause"] for g in GOLD["requirements"]} <= {r.clause for r in reqs}
    assert sources == ["llm"]
    assert [r.id for r in reqs][:2] == ["R-01", "R-02"]


def test_invalid_llm_output_falls_back_to_offline_heuristic():
    rt = fake_runtime({"extractor": "sorry, I cannot help"})
    reqs, warnings, sources = run_extractor(rt, sample_text())
    assert sources == ["offline"] and warnings
    assert len(reqs) == len(GOLD["requirements"])


def test_planner_reads_buyer_and_deadline():
    out = run_planner(fake_runtime(), sample_text())
    assert out.data["buyer"] == "City of Northbridge"
    assert out.data["deadline"] == "15 January 2027"
    assert out.data["proposal_outline"]


def test_judge_cannot_mark_compliant_without_retrieved_evidence():
    reqs = [Requirement(id="R-01", clause="4.1", text="The supplier must hold ISO 27001.")]
    evidence = {"R-01": [Chunk(id="security#c1", doc="security", text="We hold ISO/IEC 27001.")]}
    rows, warnings = build_matrix(
        reqs, evidence, [{"requirement_id": "R-01", "status": "compliant", "citations": ["made_up#c9"]}]
    )
    assert rows[0].status == "unknown" and rows[0].citations == []
    assert len(warnings) == 2


def test_graph_runs_guard_planner_extractor_judge_with_tracing():
    rt = fake_runtime()
    pdf = extract_pdf(SAMPLE_PDF.read_bytes())
    graph = build_graph(rt)
    state = graph.invoke(
        {"run_id": "t1", "raw_text": pdf.text, "hidden_fragments": pdf.hidden_fragments},
        {"configurable": {"thread_id": "t1"}},
    )
    assert len(state["matrix"]) == len(GOLD["requirements"])
    assert state["security_findings"]
    assert [s["agent"] for s in state["steps"]][:4] == ["guard", "planner", "extractor", "judge"]
    assert {"agent:guard", "agent:planner", "agent:extractor", "agent:judge"} <= set(rt.tracer.names())
