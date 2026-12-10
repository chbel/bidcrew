"""Shared LLM types, errors, per-run call budget and JSON parsing."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Protocol

Message = dict[str, str]


class LLMError(RuntimeError):
    """Base class for LLM failures."""


class LLMUnavailable(LLMError):
    """Every model in the fallback chain failed."""


class BudgetExceeded(LLMError):
    """A request budget is exhausted."""


class DailyBudgetExceeded(BudgetExceeded):
    """The free-tier daily request quota is used up."""


class RunBudgetExceeded(BudgetExceeded):
    """This pipeline run used all the calls it is allowed."""


@dataclass
class LLMResult:
    text: str
    model: str
    cached: bool = False


class LLM(Protocol):
    def complete(self, messages: list[Message], *, agent: str, json_mode: bool = True) -> LLMResult: ...


class _Budget:
    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.used = 0

    def take(self) -> None:
        if self.used >= self.limit:
            raise RunBudgetExceeded(f"run budget of {self.limit} LLM calls exhausted")
        self.used += 1


_current_budget: ContextVar[_Budget | None] = ContextVar("bidcrew_call_budget", default=None)


@contextmanager
def call_budget(limit: int) -> Iterator[_Budget]:
    """Limit the number of non-cached LLM calls made inside this block."""
    budget = _Budget(limit)
    token = _current_budget.set(budget)
    try:
        yield budget
    finally:
        _current_budget.reset(token)


def take_from_run_budget() -> None:
    budget = _current_budget.get()
    if budget is not None:
        budget.take()


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def parse_json(text: str) -> Any:
    """Parse JSON from a model answer, tolerating code fences and surrounding prose."""
    text = text.strip()
    candidates = [text]
    candidates += [m.group(1).strip() for m in _FENCE.finditer(text)]
    for opener, closer in (("{", "}"), ("[", "]")):
        start, end = text.find(opener), text.rfind(closer)
        if 0 <= start < end:
            candidates.append(text[start : end + 1])
    for cand in candidates:
        try:
            return json.loads(cand)
        except (json.JSONDecodeError, ValueError):
            continue
    raise ValueError("no valid JSON found in model output")
