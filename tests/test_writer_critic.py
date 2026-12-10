import pytest

from bidcrew.agents.critic import check_sentence
from bidcrew.agents.writer import draft_sentences, render_draft
from bidcrew.graph import build_graph
from bidcrew.pdf import extract_pdf

from .helpers import SAMPLE_PDF, fake_runtime

GOOD = (
    "Our standard service level agreement guarantees a monthly availability of 99.9% for managed hosting "
    "[service_levels#c1]."
)
INVENTED = "We guarantee 99.99% availability with zero downtime [service_levels#c1]."
UNCITED = "We are the market leader in Europe."


def draft(*sentences):
    return {
        "sections": [{"heading": "Technical solution", "paragraphs": [" ".join(sentences)]}],
        "open_points": ["Clause 5.4: gap."],
    }


def run(script):
    rt = fake_runtime(script)
    pdf = extract_pdf(SAMPLE_PDF.read_bytes())
    state = build_graph(rt).invoke(
        {"run_id": "w", "raw_text": pdf.text, "hidden_fragments": pdf.hidden_fragments},
        {"configurable": {"thread_id": "w"}},
    )
    return rt, state


def test_offline_draft_cites_every_sentence_and_passes_critic():
    rt, state = run(None)
    sentences = draft_sentences(state["draft"])
    assert len(sentences) >= 8
    assert state["revisions"] == 0 and not state.get("removed_claims")
    evidence = {c["id"]: c["text"] for v in state["evidence"].values() for c in v}
    assert all(check_sentence(s, evidence) is None for s in sentences)
    assert "agent:writer" in rt.tracer.names() and "agent:critic" in rt.tracer.names()


def test_critic_sends_unsupported_claim_back_to_writer():
    rt, state = run({"writer": [draft(GOOD, INVENTED), draft(GOOD)]})
    assert state["revisions"] == 1
    assert len(rt.llm.calls_for("writer")) == 2
    feedback_prompt = rt.llm.calls_for("writer")[1][-1]["content"]
    assert "99.99" in feedback_prompt  # the flagged sentence is sent back
    assert draft_sentences(state["draft"]) == [GOOD]


def test_loop_stops_after_two_revisions_and_strips_unsupported_claims():
    rt, state = run({"writer": draft(GOOD, INVENTED, UNCITED)})
    assert len(rt.llm.calls_for("writer")) == 3  # first draft + 2 revisions
    assert state["revisions"] == 2
    assert draft_sentences(state["draft"]) == [GOOD]
    assert {c["sentence"] for c in state["removed_claims"]} == {INVENTED, UNCITED}
    assert "Clause 5.4: gap." in render_draft(state["draft"])


def test_llm_critic_can_flag_a_semantic_problem():
    critic = [{"unsupported": [{"index": 0, "reason": "overstated"}]}, {"unsupported": []}]
    second = "Daily backups are performed for all managed environments and retained for 30 days [service_levels#c3]."
    rt, state = run({"writer": [draft(GOOD), draft(second)], "critic": critic})
    assert state["revisions"] == 1
    assert draft_sentences(state["draft"]) == [second]


@pytest.mark.parametrize(
    ("sentence", "reason"),
    [
        (UNCITED, "no citation"),
        ("We hold ISO 27001 [made_up#c1].", "not retrieved"),
        (INVENTED, "numbers"),
        ("Our pizza is delicious and hot [service_levels#c1].", "wording"),
        (GOOD, None),
    ],
)
def test_deterministic_citation_check(sentence, reason):
    passages = {
        "service_levels#c1": "Our standard service level agreement guarantees a monthly availability of 99.9% for "
        "managed hosting. Availability is measured at the load balancer and reported monthly."
    }
    result = check_sentence(sentence, passages)
    assert (result is None) if reason is None else (reason in result)
