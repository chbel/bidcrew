"""Runtime settings (environment variables) and model configuration (YAML)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"


class ConfigError(ValueError):
    """Raised when the configuration is invalid."""


@dataclass(frozen=True)
class ModelConfig:
    base_url: str
    fallback_chain: list[str]
    agents: dict[str, str] = field(default_factory=dict)
    temperature: float = 0.1
    max_tokens: int = 2500
    timeout_seconds: float = 90
    requests_per_minute: int = 18
    requests_per_day: int = 45
    max_calls_per_run: int = 15
    max_attempts_per_model: int = 3
    backoff_base_seconds: float = 2
    backoff_max_seconds: float = 30
    cache_enabled: bool = True
    cache_ttl_days: int = 30

    def chain_for(self, agent: str) -> list[str]:
        """Models to try for an agent: its preferred model first, then the fallback chain."""
        preferred = self.agents.get(agent)
        chain = [preferred] if preferred else []
        chain += [m for m in self.fallback_chain if m != preferred]
        return chain

    @classmethod
    def load(cls, path: str | Path) -> ModelConfig:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        gen = raw.get("generation", {})
        lim = raw.get("limits", {})
        ret = raw.get("retries", {})
        cache = raw.get("cache", {})
        cfg = cls(
            base_url=raw.get("base_url", "https://openrouter.ai/api/v1"),
            fallback_chain=list(raw.get("fallback_chain", [])),
            agents=dict(raw.get("agents", {}) or {}),
            temperature=float(gen.get("temperature", 0.1)),
            max_tokens=int(gen.get("max_tokens", 2500)),
            timeout_seconds=float(gen.get("timeout_seconds", 90)),
            requests_per_minute=int(lim.get("requests_per_minute", 18)),
            requests_per_day=int(lim.get("requests_per_day", 45)),
            max_calls_per_run=int(lim.get("max_calls_per_run", 15)),
            max_attempts_per_model=int(ret.get("max_attempts_per_model", 3)),
            backoff_base_seconds=float(ret.get("backoff_base_seconds", 2)),
            backoff_max_seconds=float(ret.get("backoff_max_seconds", 30)),
            cache_enabled=bool(cache.get("enabled", True)),
            cache_ttl_days=int(cache.get("ttl_days", 30)),
        )
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if not self.fallback_chain:
            raise ConfigError("fallback_chain must list at least one model")
        for model in [*self.fallback_chain, *self.agents.values()]:
            if not model.endswith(":free"):
                raise ConfigError(f"Only free models are allowed, got {model!r} (must end with ':free')")
        if self.requests_per_minute > 20 or self.requests_per_day > 50:
            raise ConfigError("Limits must stay within the free tier (20/minute, 50/day)")


@dataclass(frozen=True)
class Settings:
    llm_provider: str
    openrouter_api_key: str | None
    models_config: Path
    cache_dir: Path
    model_cache_dir: Path
    vector_store: str
    supabase_url: str | None
    supabase_key: str | None
    embedder: str
    langfuse_public_key: str | None
    langfuse_secret_key: str | None
    langfuse_base_url: str | None
    access_token: str | None

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> Settings:
        env = dict(os.environ if env is None else env)
        key = env.get("OPENROUTER_API_KEY") or None
        provider = env.get("LLM_PROVIDER") or ("openrouter" if key else "fake")
        if provider not in {"openrouter", "fake"}:
            raise ConfigError(f"LLM_PROVIDER must be 'openrouter' or 'fake', got {provider!r}")
        if provider == "openrouter" and not key:
            raise ConfigError("LLM_PROVIDER=openrouter requires OPENROUTER_API_KEY")
        store = env.get("VECTOR_STORE", "memory")
        if store not in {"memory", "supabase"}:
            raise ConfigError(f"VECTOR_STORE must be 'memory' or 'supabase', got {store!r}")
        if store == "supabase" and not (env.get("SUPABASE_URL") and env.get("SUPABASE_SERVICE_ROLE_KEY")):
            raise ConfigError("VECTOR_STORE=supabase requires SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY")
        return cls(
            llm_provider=provider,
            openrouter_api_key=key,
            models_config=Path(env.get("MODELS_CONFIG") or ROOT / "config" / "models.yaml"),
            cache_dir=Path(env.get("CACHE_DIR") or ROOT / ".cache"),
            model_cache_dir=Path(
                env.get("MODEL_CACHE_DIR") or Path(env.get("CACHE_DIR") or ROOT / ".cache") / "models"
            ),
            vector_store=store,
            supabase_url=env.get("SUPABASE_URL") or None,
            supabase_key=env.get("SUPABASE_SERVICE_ROLE_KEY") or None,
            embedder=env.get("EMBEDDER", "hashing"),
            langfuse_public_key=env.get("LANGFUSE_PUBLIC_KEY") or None,
            langfuse_secret_key=env.get("LANGFUSE_SECRET_KEY") or None,
            langfuse_base_url=env.get("LANGFUSE_BASE_URL") or env.get("LANGFUSE_HOST") or None,
            access_token=env.get("APP_ACCESS_TOKEN") or None,
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings.from_env()


@lru_cache(maxsize=4)
def get_model_config(path: str | None = None) -> ModelConfig:
    return ModelConfig.load(path or get_settings().models_config)
