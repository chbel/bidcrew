import pytest

from bidcrew.config import ROOT, ConfigError, ModelConfig, Settings


def test_shipped_model_config_uses_only_free_models():
    cfg = ModelConfig.load(ROOT / "config" / "models.yaml")
    assert cfg.fallback_chain
    assert all(m.endswith(":free") for m in cfg.fallback_chain + list(cfg.agents.values()))
    assert cfg.requests_per_minute <= 20 and cfg.requests_per_day <= 50


def test_agent_chain_puts_preferred_model_first_without_duplicates():
    cfg = ModelConfig(base_url="x", fallback_chain=["a:free", "b:free"], agents={"writer": "b:free"})
    assert cfg.chain_for("writer") == ["b:free", "a:free"]
    assert cfg.chain_for("planner") == ["a:free", "b:free"]


def test_paid_model_is_rejected(tmp_path):
    path = tmp_path / "m.yaml"
    path.write_text("fallback_chain: [openai/gpt-4o]\n")
    with pytest.raises(ConfigError, match="free"):
        ModelConfig.load(path)


def test_limits_above_free_tier_are_rejected(tmp_path):
    path = tmp_path / "m.yaml"
    path.write_text("fallback_chain: [a:free]\nlimits: {requests_per_day: 200}\n")
    with pytest.raises(ConfigError):
        ModelConfig.load(path)


def test_settings_default_to_fake_without_key():
    s = Settings.from_env({})
    assert s.llm_provider == "fake" and s.vector_store == "memory"


def test_settings_require_secrets_for_real_services():
    with pytest.raises(ConfigError):
        Settings.from_env({"LLM_PROVIDER": "openrouter"})
    with pytest.raises(ConfigError):
        Settings.from_env({"VECTOR_STORE": "supabase"})
