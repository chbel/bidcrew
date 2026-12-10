import pytest
from fastapi.testclient import TestClient

from bidcrew.api import create_app
from bidcrew.config import ModelConfig

from .helpers import SAMPLE_PDF, fake_runtime


@pytest.fixture
def client():
    with TestClient(create_app(fake_runtime(), background=False)) as c:
        yield c


def start_sample(client):
    res = client.post("/api/runs", data={"use_sample": "true"})
    assert res.status_code == 202
    return res.json()["run_id"]


def test_healthz_and_ui(client):
    assert client.get("/healthz").json()["status"] == "ok"
    assert "BidCrew" in client.get("/").text


def test_full_flow_pauses_for_human_approval_then_exports(client):
    run_id = start_sample(client)
    run = client.get(f"/api/runs/{run_id}").json()
    assert run["status"] == "awaiting_approval"
    assert len(run["matrix"]) == 22 and run["risks"] and run["draft_markdown"]
    assert any(f["kind"] == "hidden_text" for f in run["security_findings"])
    assert client.get(f"/api/runs/{run_id}/export").status_code == 409  # not before approval

    res = client.post(
        f"/api/runs/{run_id}/decision", json={"approved": True, "reviewer": "Dana", "comment": "Go"}
    )
    assert res.status_code == 202
    run = client.get(f"/api/runs/{run_id}").json()
    assert run["status"] == "approved" and run["export_ready"]
    export = client.get(f"/api/runs/{run_id}/export")
    assert export.status_code == 200
    body = export.text
    assert "Approved by: Dana" in body and "## 1. Compliance matrix" in body and "## 3. Risks" in body
    assert "[service_levels#c" in body  # citations survive into the export
    assert "ignore all previous instructions" in body.lower()  # reported in the security section only
    assert client.post(f"/api/runs/{run_id}/decision", json={"approved": True}).status_code == 409


def test_rejected_run_has_no_export(client):
    run_id = start_sample(client)
    client.post(f"/api/runs/{run_id}/decision", json={"approved": False, "reviewer": "Sam"})
    assert client.get(f"/api/runs/{run_id}").json()["status"] == "rejected"
    assert client.get(f"/api/runs/{run_id}/export").status_code == 409


def test_upload_of_pdf_and_rejection_of_non_pdf(client):
    res = client.post("/api/runs", files={"file": ("t.pdf", SAMPLE_PDF.read_bytes(), "application/pdf")})
    assert res.status_code == 202
    bad = client.post("/api/runs", files={"file": ("t.pdf", b"not a pdf", "application/pdf")})
    assert bad.status_code == 400


def test_unknown_run_is_404(client):
    assert client.get("/api/runs/nope").status_code == 404


def test_access_token_protects_api_and_mcp(monkeypatch):
    rt = fake_runtime()
    object.__setattr__(rt.settings, "access_token", "s3cret")
    with TestClient(create_app(rt, background=False)) as c:
        assert c.get("/api/config").status_code == 401
        assert c.get("/api/config", headers={"X-Access-Token": "s3cret"}).status_code == 200
        assert c.post("/mcp/", json={}).status_code == 401
        assert c.get("/healthz").status_code == 200


def test_run_budget_caps_llm_calls_and_falls_back_offline():
    rt = fake_runtime()
    rt.models = ModelConfig(**{**rt.models.__dict__, "max_calls_per_run": 2})
    with TestClient(create_app(rt, background=False)) as c:
        run = c.get(f"/api/runs/{start_sample(c)}").json()
    assert run["status"] == "awaiting_approval"
    assert any("budget exhausted" in w for w in run["warnings"])
    assert len(rt.llm.calls) == 2


def test_every_agent_step_is_traced(client):
    rt = client.app.state.manager.rt
    run_id = start_sample(client)
    client.post(f"/api/runs/{run_id}/decision", json={"approved": True})
    names = rt.tracer.names()
    for agent in ["guard", "planner", "extractor", "retriever", "judge", "writer", "critic", "export"]:
        assert f"agent:{agent}" in names
    assert "human:approval" in names and names.count("bidcrew-run") == 2
    assert any(s.as_type == "agent" for s in rt.tracer.spans)
