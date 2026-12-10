"""Deterministic fake LLM used by tests, CI evals and the offline demo. Makes no network calls."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from .base import LLMResult, Message, take_from_run_budget

Responder = Callable[[str, Any, list[Message]], Any]

INPUT_MARKER = "INPUT_JSON:"

# agent name -> responder(agent, payload, messages) registered by the agents' offline heuristics
OFFLINE_RESPONDERS: dict[str, Callable[[Any], Any]] = {}


def offline_responder(agent: str) -> Callable[[Callable[[Any], Any]], Callable[[Any], Any]]:
    """Register a deterministic heuristic used by FakeLLM (and as the agent's fallback)."""

    def deco(fn: Callable[[Any], Any]) -> Callable[[Any], Any]:
        OFFLINE_RESPONDERS[agent] = fn
        return fn

    return deco


def extract_payload(messages: list[Message]) -> Any:
    """Return the JSON payload that agents put after INPUT_JSON: in the last user message."""
    for msg in reversed(messages):
        content = msg.get("content", "")
        if msg.get("role") == "user" and INPUT_MARKER in content:
            raw = content.split(INPUT_MARKER, 1)[1].strip()
            if raw.startswith("```"):
                raw = raw.strip("`").removeprefix("json").strip()
            return json.loads(raw)
    return None


class FakeLLM:
    """Scriptable fake.

    script maps an agent name to: a fixed answer, a list of answers consumed in order,
    or a callable(payload, messages) -> answer. Agents without a script use the offline
    heuristic registered for them. Answers that are not strings are JSON-encoded.
    """

    def __init__(self, script: dict[str, Any] | None = None, model: str = "fake/model:free") -> None:
        self.script = dict(script or {})
        self.model = model
        self.calls: list[tuple[str, list[Message]]] = []

    def complete(self, messages: list[Message], *, agent: str, json_mode: bool = True) -> LLMResult:
        take_from_run_budget()
        self.calls.append((agent, messages))
        answer = self._answer(agent, messages)
        text = answer if isinstance(answer, str) else json.dumps(answer)
        return LLMResult(text=text, model=self.model)

    def calls_for(self, agent: str) -> list[list[Message]]:
        return [m for a, m in self.calls if a == agent]

    def _answer(self, agent: str, messages: list[Message]) -> Any:
        if agent in self.script:
            entry = self.script[agent]
            if isinstance(entry, list):
                if not entry:
                    raise AssertionError(f"FakeLLM script for {agent!r} exhausted")
                return entry.pop(0) if len(entry) > 1 else entry[0]
            if callable(entry):
                return entry(extract_payload(messages), messages)
            return entry
        if agent in OFFLINE_RESPONDERS:
            return OFFLINE_RESPONDERS[agent](extract_payload(messages))
        return {}
