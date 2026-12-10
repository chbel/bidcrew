from pathlib import Path

from bidcrew.config import ROOT, ModelConfig, Settings
from bidcrew.llm import FakeLLM
from bidcrew.runtime import Runtime, build_search
from bidcrew.tracing import RecordingTracer

SAMPLE_PDF = ROOT / "data" / "sample_tender" / "northbridge_rft_2026_014.pdf"


def fake_runtime(script=None, tmp: Path | None = None) -> Runtime:
    settings = Settings.from_env({"LLM_PROVIDER": "fake", "CACHE_DIR": str(tmp or ROOT / ".cache")})
    models = ModelConfig.load(ROOT / "config" / "models.yaml")
    return Runtime(
        settings=settings,
        models=models,
        llm=FakeLLM(script),
        tracer=RecordingTracer(),
        search=build_search(settings),
    )
