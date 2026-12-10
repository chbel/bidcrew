from bidcrew.tracing import RecordingTracer, Tracer, build_tracer


def test_no_keys_gives_noop_tracer():
    tracer = build_tracer(None, None)
    assert type(tracer) is Tracer and not tracer.enabled
    with tracer.span("x") as obs:
        obs.update(output=1)


def test_recording_tracer_keeps_updates():
    tracer = RecordingTracer()
    with tracer.span("agent:planner", as_type="agent", input={"a": 1}) as obs:
        obs.update(output={"b": 2})
    assert tracer.spans[0].updates["output"] == {"b": 2}
