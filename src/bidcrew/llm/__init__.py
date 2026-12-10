"""LLM access: OpenRouter client (cache, rate limits, retries, fallback) and a fake LLM for tests."""

from .base import (
    LLM,
    BudgetExceeded,
    DailyBudgetExceeded,
    LLMError,
    LLMResult,
    LLMUnavailable,
    RunBudgetExceeded,
    call_budget,
    parse_json,
)
from .fake import FakeLLM

__all__ = [
    "LLM",
    "BudgetExceeded",
    "DailyBudgetExceeded",
    "FakeLLM",
    "LLMError",
    "LLMResult",
    "LLMUnavailable",
    "RunBudgetExceeded",
    "call_budget",
    "parse_json",
]
