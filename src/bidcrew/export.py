"""Final export (Markdown) produced only after human approval."""

from __future__ import annotations

from typing import Any

from .agents.writer import render_draft

STATUS_LABEL = {
    "compliant": "Compliant",
    "partial": "Partial",
    "non_compliant": "Non-compliant",
    "unknown": "To confirm",
}


def _cell(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def matrix_markdown(rows: list[dict]) -> str:
    lines = ["| ID | Clause | Requirement | Status | Justification | Evidence |", "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(
            f"| {r['requirement_id']} | {_cell(r.get('clause', ''))} | {_cell(r['requirement'])} | "
            f"{STATUS_LABEL.get(r['status'], r['status'])} | {_cell(r['justification'])} | "
            f"{_cell(', '.join(r.get('citations') or []))} |"
        )
    return "\n".join(lines)


def build_export(state: dict[str, Any]) -> str:
    plan = state.get("plan") or {}
    approval = state.get("approval") or {}
    title = plan.get("title") or state.get("tender_name") or "Tender"
    parts = [
        f"# Bid pack: {title}",
        "",
        f"- Buyer: {plan.get('buyer') or 'n/a'}",
        f"- Deadline: {plan.get('deadline') or 'n/a'}",
        f"- Approved by: {approval.get('reviewer') or 'n/a'} on {approval.get('decided_at', 'n/a')}",
        f"- Reviewer comment: {approval.get('comment') or '-'}",
        "",
        "## 1. Compliance matrix",
        "",
        matrix_markdown(state.get("matrix") or []),
        "",
        "## 2. Draft proposal",
        "",
        render_draft(state.get("draft") or {"sections": []}, title="Proposal")
        .replace("\n# ", "\n### ")
        .replace("\n## ", "\n### "),
        "## 3. Risks",
        "",
    ]
    for risk in state.get("risks") or []:
        parts.append(
            f"- **[{risk['severity'].upper()}] {risk['title']}** - {risk['detail']}"
            + (f" Mitigation: {risk['mitigation']}" if risk.get("mitigation") else "")
        )
    findings = state.get("security_findings") or []
    if findings:
        parts += ["", "## 4. Security findings in the tender document", ""]
        parts += [f'- {f["kind"]}: {f["detail"]} - "{f["excerpt"][:160]}"' for f in findings]
    removed = state.get("removed_claims") or []
    if removed:
        parts += ["", "## 5. Claims removed by the Critic (unsupported)", ""]
        parts += [f"- {c['sentence']} ({c['reason']})" for c in removed]
    parts += ["", "## Evidence index", ""]
    seen: set[str] = set()
    for chunks in (state.get("evidence") or {}).values():
        for c in chunks:
            if c["id"] not in seen:
                seen.add(c["id"])
                parts.append(f"- `{c['id']}` ({c.get('title', '')}): {c['text'][:200]}")
    return "\n".join(parts) + "\n"
