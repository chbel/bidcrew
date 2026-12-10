"""Builds the shared dependencies (LLM, tracer, store, embedder) from the settings."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .config import ModelConfig, Settings, get_model_config, get_settings
from .llm import LLM, FakeLLM
from .llm.cache import ResponseCache
from .llm.openrouter import OpenRouterLLM
from .llm.ratelimit import RateLimiter
from .rag.embeddings import build_embedder
from .rag.search import DocSearch, LocalDocSearch, ensure_index
from .rag.store import InMemoryStore, SupabaseStore
from .tracing import Tracer, build_tracer


@dataclass
class Runtime:
    settings: Settings
    models: ModelConfig
    llm: LLM
    tracer: Tracer
    search: DocSearch | None = None
    limiter: RateLimiter | None = None
    extras: dict[str, Any] = field(default_factory=dict)

    def usage(self) -> dict[str, Any]:
        if self.limiter is None:
            return {"provider": self.settings.llm_provider, "used_today": 0, "limit_per_day": None}
        return {
            "provider": self.settings.llm_provider,
            "used_today": self.limiter.used_today(),
            "limit_per_day": self.limiter.per_day,
        }


def build_runtime(settings: Settings | None = None, models: ModelConfig | None = None) -> Runtime:
    settings = settings or get_settings()
    models = models or get_model_config(str(settings.models_config))
    tracer = build_tracer(
        settings.langfuse_public_key, settings.langfuse_secret_key, settings.langfuse_base_url
    )
    limiter = None
    if settings.llm_provider == "openrouter":
        settings.cache_dir.mkdir(parents=True, exist_ok=True)
        limiter = RateLimiter(
            settings.cache_dir / "usage.sqlite3", models.requests_per_minute, models.requests_per_day
        )
        cache = ResponseCache(settings.cache_dir / "llm_cache.sqlite3", models.cache_ttl_days)
        llm: LLM = OpenRouterLLM(models, settings.openrouter_api_key or "", cache, limiter, tracer)
    else:
        llm = FakeLLM()
    return Runtime(
        settings=settings,
        models=models,
        llm=llm,
        tracer=tracer,
        limiter=limiter,
        search=build_search(settings),
    )


def build_search(settings: Settings, index: bool = True) -> LocalDocSearch:
    """Vector store + embedder; indexes the company documents (idempotent upsert)."""
    embedder = build_embedder(settings.embedder, str(settings.cache_dir / "models"))
    if settings.vector_store == "supabase":
        store = SupabaseStore(settings.supabase_url or "", settings.supabase_key or "")
    else:
        store = InMemoryStore()
    if index:
        ensure_index(store, embedder)
    return LocalDocSearch(store, embedder)
