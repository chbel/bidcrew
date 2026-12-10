"""Shared plumbing for agents: prompt layout, tracing, JSON validation and offline fallback."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from typing import Any

from ..guardrails import SECURITY_RULES
from ..llm import BudgetExceeded, LLMError, parse_json
from ..llm.fake import INPUT_MARKER, OFFLINE_RESPONDERS
from ..runtime import Runtime

log = logging.getLogger(__name__)


class AgentOutput:
    def __init__(
        self, data: Any, *, source: str, model: str | None = None, warning: str | None = None
    ) -> None:
        self.data = data
        self.source = source  # "llm" | "cache" | "offline"
        self.model = model
        self.warning = warning


def build_messages(system: str, task: str, payload: Any) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": f"{system}\n\n{SECURITY_RULES}\n\nAnswer with a single JSON object only.",
        },
        {"role": "user", "content": f"{task}\n\n{INPUT_MARKER}\n{json.dumps(payload, ensure_ascii=False)}"},
    ]


def call_agent(
    rt: Runtime,
    agent: str,
    *,
    system: str,
    task: str,
    payload: Any,
    validate: Callable[[Any], Any],
) -> AgentOutput:
    """Ask the LLM; validate the JSON; on any failure fall back to the agent's offline heuristic."""
    messages = build_messages(system, task, payload)
    try:
        result = rt.llm.complete(messages, agent=agent, json_mode=True)
        data = validate(parse_json(result.text))
        source = "cache" if result.cached else ("fake" if result.model.startswith("fake/") else "llm")
        return AgentOutput(data, source=source, model=result.model)
    except BudgetExceeded as exc:
        warning = f"{agent}: LLM budget exhausted ({exc}); used offline heuristic"
    except LLMError as exc:
        warning = f"{agent}: LLM unavailable ({exc}); used offline heuristic"
    except (ValueError, TypeError, KeyError) as exc:
        warning = f"{agent}: invalid LLM output ({exc}); used offline heuristic"
    log.warning(warning)
    heuristic = OFFLINE_RESPONDERS[agent]
    return AgentOutput(validate(heuristic(payload)), source="offline", warning=warning)
