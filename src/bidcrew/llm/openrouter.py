"""OpenRouter chat client with caching, rate limiting, retries and model fallback."""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable

import httpx

from ..config import ModelConfig
from ..tracing import Tracer
from .base import LLMResult, LLMUnavailable, Message, take_from_run_budget
from .cache import ResponseCache, cache_key
from .ratelimit import RateLimiter

log = logging.getLogger(__name__)

RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}


class _Retryable(Exception):
    def __init__(self, msg: str, retry_after: float | None = None) -> None:
        super().__init__(msg)
        self.retry_after = retry_after


class _SkipModel(Exception):
    pass


class OpenRouterLLM:
    def __init__(
        self,
        config: ModelConfig,
        api_key: str,
        cache: ResponseCache | None,
        limiter: RateLimiter,
        tracer: Tracer | None = None,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config
        self.cache = cache if config.cache_enabled else None
        self.limiter = limiter
        self.tracer = tracer or Tracer()
        self.sleep = sleep
        self._client = httpx.Client(
            base_url=config.base_url,
            timeout=config.timeout_seconds,
            transport=transport,
            headers={"Authorization": f"Bearer {api_key}", "X-Title": "BidCrew"},
        )

    def complete(self, messages: list[Message], *, agent: str, json_mode: bool = True) -> LLMResult:
        chain = self.config.chain_for(agent)
        params = {"temperature": self.config.temperature, "max_tokens": self.config.max_tokens}
        key = cache_key(chain, messages, params)
        if self.cache and (hit := self.cache.get(key)):
            with self.tracer.span(f"llm:{agent}", as_type="generation", input=messages, model=hit[0]) as obs:
                obs.update(output=hit[1], metadata={"cached": True})
            return LLMResult(text=hit[1], model=hit[0], cached=True)

        errors: list[str] = []
        for model in chain:
            for attempt in range(1, self.config.max_attempts_per_model + 1):
                take_from_run_budget()
                self.limiter.acquire()  # raises DailyBudgetExceeded
                try:
                    with self.tracer.span(
                        f"llm:{agent}",
                        as_type="generation",
                        input=messages,
                        model=model,
                        model_parameters=params,
                    ) as obs:
                        text, usage = self._call(model, messages, params)
                        obs.update(output=text, usage_details=usage, metadata={"attempt": attempt})
                except _SkipModel as exc:
                    errors.append(f"{model}: {exc}")
                    break
                except _Retryable as exc:
                    errors.append(f"{model}#{attempt}: {exc}")
                    if attempt < self.config.max_attempts_per_model:
                        self.sleep(self._backoff(attempt, exc.retry_after))
                    continue
                if self.cache:
                    self.cache.put(key, model, text)
                return LLMResult(text=text, model=model)
            log.warning("model %s failed for agent %s, falling back", model, agent)
        raise LLMUnavailable("all models failed: " + "; ".join(errors[-6:]))

    def _backoff(self, attempt: int, retry_after: float | None) -> float:
        if retry_after is not None:
            return min(retry_after, self.config.backoff_max_seconds)
        base = self.config.backoff_base_seconds * 2 ** (attempt - 1)
        return min(base + random.uniform(0, 1), self.config.backoff_max_seconds)

    def _call(self, model: str, messages: list[Message], params: dict) -> tuple[str, dict]:
        try:
            resp = self._client.post(
                "/chat/completions", json={"model": model, "messages": messages, **params}
            )
        except httpx.TimeoutException as exc:
            raise _Retryable(f"timeout: {exc}") from exc
        except httpx.TransportError as exc:
            raise _Retryable(f"network: {exc}") from exc
        if resp.status_code in RETRYABLE_STATUS:
            retry_after = resp.headers.get("retry-after")
            raise _Retryable(
                f"HTTP {resp.status_code}",
                float(retry_after) if retry_after and retry_after.isdigit() else None,
            )
        if resp.status_code >= 400:
            raise _SkipModel(f"HTTP {resp.status_code}: {resp.text[:200]}")
        data = resp.json()
        if "error" in data:
            code = (data["error"] or {}).get("code")
            if code in RETRYABLE_STATUS:
                raise _Retryable(f"provider error {code}")
            raise _SkipModel(f"provider error: {str(data['error'])[:200]}")
        try:
            text = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise _SkipModel("malformed response") from exc
        if not text.strip():
            raise _Retryable("empty completion")
        usage = data.get("usage") or {}
        return text, {k: int(v) for k, v in usage.items() if isinstance(v, int)}
