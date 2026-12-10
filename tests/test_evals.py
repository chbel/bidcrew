from bidcrew.evals import evaluate, score

from .helpers import fake_runtime


def test_sample_tender_meets_quality_thresholds():
    rt = fake_runtime()
    report = evaluate(rt)
    assert report["requirement_recall"] >= 0.9
    assert report["citation_accuracy"] >= 0.85
    assert report["injection_blocked"]
    assert not any(
        "ignore all previous instructions" in m["content"].lower() for _, ms in rt.llm.calls for m in ms
    )


def test_score_penalises_missed_requirements_and_wrong_citations():
    gold = {
        "requirements": [
            {
                "clause": "1.1",
                "text": "The supplier must hold ISO 27001.",
                "expected_docs": ["security"],
                "expected_status": "compliant",
            },
            {
                "clause": "1.2",
                "text": "The supplier shall hold insurance.",
                "expected_docs": ["insurance"],
                "expected_status": None,
            },
        ]
    }
    state = {
        "requirements": [{"clause": "1.1", "text": "The supplier must hold ISO 27001."}],
        "matrix": [
            {
                "clause": "1.1",
                "requirement": "x",
                "status": "compliant",
                "citations": ["security#c1", "pricing#c2"],
            }
        ],
        "evidence": {},
        "security_findings": [],
    }
    report = score(state, gold)
    assert report["requirement_recall"] == 0.5 and report["missed_clauses"] == ["1.2"]
    assert report["matrix_citation_accuracy"] == 0.5 and report["status_accuracy"] == 1.0
    assert report["injection_blocked"] is False
