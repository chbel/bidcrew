import json

import httpx
import pytest

from bidcrew.config import ModelConfig
from bidcrew.llm import (
    DailyBudgetExceeded,
    FakeLLM,
    LLMUnavailable,
    RunBudgetExceeded,
    call_budget,
    parse_json,
)
from bidcrew.llm.cache import ResponseCache
from bidcrew.llm.openrouter import OpenRouterLLM
from bidcrew.llm.ratelimit import RateLimiter
from bidcrew.tracing import RecordingTracer


class Clock:
    def __init__(self):
        self.t = 1_800_000_000.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


def cfg(**kw):
    base = dict(
        base_url="https://openrouter.test/api/v1",
        fallback_chain=["m1:free", "m2:free"],
        max_attempts_per_model=2,
        backoff_base_seconds=0.01,
        requests_per_minute=20,
        requests_per_day=50,
    )
    base.update(kw)
    return ModelConfig(**base)


def ok(text):
    return httpx.Response(
        200, json={"choices": [{"message": {"content": text}}], "usage": {"total_tokens": 5}}
    )


def make_client(tmp_path, handler, clock=None, **kw):
    clock = clock or Clock()
    limiter = RateLimiter(
        tmp_path / "u.db", kw.pop("rpm", 20), kw.pop("rpd", 50), clock=clock, sleep=clock.sleep
    )
    tracer = RecordingTracer()
    llm = OpenRouterLLM(
        cfg(**kw),
        "test-key",
        ResponseCache(tmp_path / "c.db"),
        limiter,
        tracer,
        transport=httpx.MockTransport(handler),
        sleep=lambda s: None,
    )
    return llm, limiter, tracer


MSG = [{"role": "user", "content": "hi"}]


def test_cache_hit_makes_no_second_request(tmp_path):
    calls = []

    def handler(req):
        calls.append(json.loads(req.content)["model"])
        return ok('{"a": 1}')

    llm, limiter, tracer = make_client(tmp_path, handler)
    first = llm.complete(MSG, agent="planner")
    second = llm.complete(MSG, agent="planner")
    assert first.text == second.text and second.cached and not first.cached
    assert calls == ["m1:free"]
    assert limiter.used_today() == 1
    assert [s.as_type for s in tracer.spans] == ["generation", "generation"]


def test_retries_on_429_then_falls_back_to_next_model(tmp_path):
    calls = []

    def handler(req):
        model = json.loads(req.content)["model"]
        calls.append(model)
        return httpx.Response(429, headers={"retry-after": "1"}) if model == "m1:free" else ok("fine")

    llm, *_ = make_client(tmp_path, handler)
    res = llm.complete(MSG, agent="writer")
    assert res.model == "m2:free" and res.text == "fine"
    assert calls == ["m1:free", "m1:free", "m2:free"]


def test_unknown_model_is_skipped_without_retry(tmp_path):
    calls = []

    def handler(req):
        model = json.loads(req.content)["model"]
        calls.append(model)
        return httpx.Response(404, text="no such model") if model == "m1:free" else ok("x")

    llm, *_ = make_client(tmp_path, handler)
    assert llm.complete(MSG, agent="a").model == "m2:free"
    assert calls == ["m1:free", "m2:free"]


def test_all_models_failing_raises(tmp_path):
    llm, *_ = make_client(tmp_path, lambda req: httpx.Response(503))
    with pytest.raises(LLMUnavailable):
        llm.complete(MSG, agent="a")


def test_daily_budget_is_enforced(tmp_path):
    llm, limiter, _ = make_client(tmp_path, lambda req: ok("x"), rpd=2)
    llm.complete([{"role": "user", "content": "1"}], agent="a")
    llm.complete([{"role": "user", "content": "2"}], agent="a")
    with pytest.raises(DailyBudgetExceeded):
        llm.complete([{"role": "user", "content": "3"}], agent="a")
    # cached prompts are still served when the budget is exhausted
    assert llm.complete([{"role": "user", "content": "1"}], agent="a").cached


def test_minute_limit_waits_instead_of_failing(tmp_path):
    clock = Clock()
    limiter = RateLimiter(tmp_path / "u.db", per_minute=2, per_day=50, clock=clock, sleep=clock.sleep)
    start = clock.t
    for _ in range(3):
        limiter.acquire()
    assert clock.t - start >= 60


def test_run_budget_limits_calls():
    llm = FakeLLM({"a": "x"})
    with call_budget(2):
        llm.complete(MSG, agent="a")
        llm.complete(MSG, agent="a")
        with pytest.raises(RunBudgetExceeded):
            llm.complete(MSG, agent="a")


def test_fake_llm_scripts_and_records():
    llm = FakeLLM({"critic": [{"approved": False}, {"approved": True}]})
    assert parse_json(llm.complete(MSG, agent="critic").text) == {"approved": False}
    assert parse_json(llm.complete(MSG, agent="critic").text) == {"approved": True}
    assert parse_json(llm.complete(MSG, agent="critic").text) == {"approved": True}
    assert len(llm.calls_for("critic")) == 3


@pytest.mark.parametrize(
    "text", ['{"a": 1}', '```json\n{"a": 1}\n```', 'Sure! Here it is: {"a": 1} hope it helps']
)
def test_parse_json_tolerates_wrappers(text):
    assert parse_json(text) == {"a": 1}
