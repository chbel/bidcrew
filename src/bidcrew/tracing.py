"""Tracing of every agent step and LLM call.

Uses Langfuse Cloud when LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY are set,
otherwise a no-op tracer. Tracing failures never break a run.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger(__name__)


class Observation:
    """Handle yielded by Tracer.span; call update() to attach output/metadata."""

    def update(self, **kwargs: Any) -> None:  # pragma: no cover - interface
        pass


class Tracer:
    """No-op tracer (default when Langfuse is not configured)."""

    enabled = False

    @contextmanager
    def span(
        self, name: str, *, as_type: str = "span", input: Any = None, **kwargs: Any
    ) -> Iterator[Observation]:
        yield Observation()

    def run_span(self, run_id: str, name: str, input: Any = None) -> Any:
        """Root observation of one graph invocation; all invocations of a run share one trace."""
        return self.span(name, as_type="chain", input=input, metadata={"run_id": run_id})

    def trace_url(self) -> str | None:
        return None

    def flush(self) -> None:
        pass


@dataclass
class RecordedSpan:
    name: str
    as_type: str
    input: Any
    attrs: dict[str, Any] = field(default_factory=dict)
    updates: dict[str, Any] = field(default_factory=dict)


class _RecordedObservation(Observation):
    def __init__(self, span: RecordedSpan) -> None:
        self._span = span

    def update(self, **kwargs: Any) -> None:
        self._span.updates.update(kwargs)


class RecordingTracer(Tracer):
    """In-memory tracer used by tests to assert every step is traced."""

    enabled = True

    def __init__(self) -> None:
        self.spans: list[RecordedSpan] = []

    @contextmanager
    def span(
        self, name: str, *, as_type: str = "span", input: Any = None, **kwargs: Any
    ) -> Iterator[Observation]:
        rec = RecordedSpan(name=name, as_type=as_type, input=input, attrs=kwargs)
        self.spans.append(rec)
        yield _RecordedObservation(rec)

    def names(self) -> list[str]:
        return [s.name for s in self.spans]


class _LangfuseObservation(Observation):
    def __init__(self, obs: Any) -> None:
        self._obs = obs

    def update(self, **kwargs: Any) -> None:
        try:
            self._obs.update(**kwargs)
        except Exception as exc:  # noqa: BLE001
            log.debug("langfuse update failed: %s", exc)


class LangfuseTracer(Tracer):
    enabled = True

    def __init__(self, public_key: str, secret_key: str, base_url: str | None = None) -> None:
        from langfuse import Langfuse

        kwargs: dict[str, Any] = {"public_key": public_key, "secret_key": secret_key}
        if base_url:
            kwargs["base_url"] = base_url
        self._client = Langfuse(**kwargs)
        self._last_trace_id: str | None = None

    @contextmanager
    def span(
        self, name: str, *, as_type: str = "span", input: Any = None, **kwargs: Any
    ) -> Iterator[Observation]:
        try:
            cm = self._client.start_as_current_observation(name=name, as_type=as_type, input=input, **kwargs)
            obs = cm.__enter__()
        except Exception as exc:  # noqa: BLE001
            log.warning("langfuse span start failed: %s", exc)
            yield Observation()
            return
        try:
            try:
                self._last_trace_id = self._client.get_current_trace_id() or self._last_trace_id
            except Exception:  # noqa: BLE001
                pass
            yield _LangfuseObservation(obs)
        except BaseException as exc:
            try:
                obs.update(level="ERROR", status_message=str(exc)[:500])
            except Exception:  # noqa: BLE001
                pass
            cm.__exit__(type(exc), exc, exc.__traceback__)
            raise
        else:
            cm.__exit__(None, None, None)

    def run_span(self, run_id: str, name: str, input: Any = None) -> Any:
        try:
            trace_id = self._client.create_trace_id(seed=run_id)
        except Exception:  # noqa: BLE001
            return self.span(name, as_type="chain", input=input, metadata={"run_id": run_id})
        self._last_trace_id = trace_id
        return self.span(
            name,
            as_type="chain",
            input=input,
            metadata={"run_id": run_id},
            trace_context={"trace_id": trace_id},
        )

    def trace_url(self) -> str | None:
        try:
            return self._client.get_trace_url(trace_id=self._last_trace_id) if self._last_trace_id else None
        except Exception:  # noqa: BLE001
            return None

    def flush(self) -> None:
        try:
            self._client.flush()
        except Exception as exc:  # noqa: BLE001
            log.debug("langfuse flush failed: %s", exc)


def build_tracer(public_key: str | None, secret_key: str | None, base_url: str | None = None) -> Tracer:
    if public_key and secret_key:
        try:
            return LangfuseTracer(public_key, secret_key, base_url)
        except Exception as exc:  # noqa: BLE001
            log.warning("Langfuse disabled: %s", exc)
    return Tracer()
