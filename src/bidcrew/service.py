"""Run manager: executes the graph in the background, pauses for approval, resumes on decision."""

from __future__ import annotations

import logging
import threading
import uuid
from collections import OrderedDict
from typing import Any

from langgraph.types import Command

from .agents.writer import render_draft
from .graph import build_graph
from .llm import call_budget
from .pdf import extract_pdf
from .runtime import Runtime

log = logging.getLogger(__name__)

MAX_RUNS_KEPT = 50


class RunNotFound(KeyError):
    pass


class InvalidRunState(RuntimeError):
    pass


class RunManager:
    def __init__(self, rt: Runtime) -> None:
        self.rt = rt
        self.graph = build_graph(rt)
        self._runs: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._lock = threading.Lock()
        self._one_at_a_time = threading.Semaphore(1)  # protects the free-tier rate limits

    # ---- lifecycle -------------------------------------------------------------------------
    def start(self, pdf_bytes: bytes, name: str, *, background: bool = True) -> str:
        pdf = extract_pdf(pdf_bytes)  # raises PdfError for bad uploads
        run_id = uuid.uuid4().hex[:12]
        with self._lock:
            self._runs[run_id] = {"status": "queued", "tender_name": name, "error": None, "trace_url": None}
            while len(self._runs) > MAX_RUNS_KEPT:
                self._runs.popitem(last=False)
        initial = {
            "run_id": run_id,
            "tender_name": name,
            "raw_text": pdf.text,
            "hidden_fragments": pdf.hidden_fragments,
        }
        self._launch(run_id, initial, background)
        return run_id

    def decide(
        self, run_id: str, approved: bool, reviewer: str = "", comment: str = "", *, background: bool = True
    ) -> None:
        run = self._get(run_id)
        if run["status"] != "awaiting_approval":
            raise InvalidRunState(f"run is {run['status']}, not awaiting approval")
        run["status"] = "finalising"
        self._launch(
            run_id,
            Command(resume={"approved": approved, "reviewer": reviewer, "comment": comment}),
            background,
        )

    def _launch(self, run_id: str, graph_input: Any, background: bool) -> None:
        if background:
            threading.Thread(target=self._execute, args=(run_id, graph_input), daemon=True).start()
        else:
            self._execute(run_id, graph_input)

    def _execute(self, run_id: str, graph_input: Any) -> None:
        config = {"configurable": {"thread_id": run_id}}
        run = self._get(run_id)
        with self._one_at_a_time:
            run["status"] = "running" if run["status"] == "queued" else run["status"]
            try:
                with call_budget(self.rt.models.max_calls_per_run):
                    with self.rt.tracer.run_span(
                        run_id, "bidcrew-run", input={"tender": run["tender_name"]}
                    ) as obs:
                        self.graph.invoke(graph_input, config)
                        snapshot = self.graph.get_state(config)
                        obs.update(output={"next": list(snapshot.next)})
                if snapshot.next:
                    run["status"] = "awaiting_approval"
                else:
                    run["status"] = (
                        "approved" if (snapshot.values.get("approval") or {}).get("approved") else "rejected"
                    )
            except Exception as exc:  # noqa: BLE001
                log.exception("run %s failed", run_id)
                run["status"], run["error"] = "failed", str(exc)[:500]
            finally:
                run["trace_url"] = self.rt.tracer.trace_url() or run["trace_url"]
                self.rt.tracer.flush()

    # ---- reading ---------------------------------------------------------------------------
    def _get(self, run_id: str) -> dict[str, Any]:
        with self._lock:
            if run_id not in self._runs:
                raise RunNotFound(run_id)
            return self._runs[run_id]

    def state(self, run_id: str) -> dict[str, Any]:
        self._get(run_id)
        return dict(self.graph.get_state({"configurable": {"thread_id": run_id}}).values)

    def view(self, run_id: str) -> dict[str, Any]:
        run = self._get(run_id)
        st = self.state(run_id)
        plan = st.get("plan") or {}
        draft = st.get("draft")
        return {
            "run_id": run_id,
            "status": run["status"],
            "error": run["error"],
            "tender_name": run["tender_name"],
            "trace_url": run["trace_url"],
            "plan": plan,
            "requirements": st.get("requirements") or [],
            "matrix": st.get("matrix") or [],
            "risks": st.get("risks") or [],
            "draft_markdown": render_draft(draft, plan.get("title") or "Proposal") if draft else "",
            "security_findings": st.get("security_findings") or [],
            "removed_claims": st.get("removed_claims") or [],
            "revisions": st.get("revisions", 0),
            "warnings": st.get("warnings") or [],
            "steps": st.get("steps") or [],
            "approval": st.get("approval"),
            "export_ready": bool(st.get("export_markdown")),
        }

    def export(self, run_id: str) -> str:
        run = self._get(run_id)
        markdown = self.state(run_id).get("export_markdown")
        if run["status"] != "approved" or not markdown:
            raise InvalidRunState("export is only available after human approval")
        return markdown
