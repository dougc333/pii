from __future__ import annotations

import pytest

from pii_guard.tracing import TracingConfig, TracingRuntime, _create_provider, trace_workflow

opentelemetry = pytest.importorskip("opentelemetry.sdk")


def test_tracing_defaults_do_not_capture_content() -> None:
    config = TracingConfig()

    assert config.capture_content is False
    assert config.otlp_endpoint == "http://localhost:4318/v1/traces"


def test_workflow_span_uses_safe_attributes() -> None:
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    provider = _create_provider(TracingConfig(), exporter=exporter)
    runtime = TracingRuntime(provider=provider, owns_provider=True)

    with trace_workflow(
        "test.workflow",
        attributes={"app.request.id": "opaque-id", "app.retry.count": 1},
        runtime=runtime,
    ):
        pass

    runtime.shutdown()
    [span] = exporter.get_finished_spans()
    assert span.name == "test.workflow"
    assert span.attributes["app.request.id"] == "opaque-id"
    assert span.attributes["app.retry.count"] == 1


def test_langchain_content_is_omitted_and_spans_share_trace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from langchain_core.language_models.fake import FakeListLLM
    from opentelemetry.instrumentation.langchain import LangchainInstrumentor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    secret = "SYNTHETIC-PATIENT-SECRET-123"
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")
    exporter = InMemorySpanExporter()
    provider = _create_provider(TracingConfig(), exporter=exporter)
    runtime = TracingRuntime(provider=provider, owns_provider=True)
    instrumentor = LangchainInstrumentor()
    instrumentor.instrument(tracer_provider=provider)

    try:
        model = FakeListLLM(responses=["safe synthetic response"])
        with trace_workflow(
            "test.workflow",
            attributes={"app.request.id": "opaque-id"},
            runtime=runtime,
        ):
            model.invoke(secret)
    finally:
        instrumentor.uninstrument()
        runtime.shutdown()

    spans = exporter.get_finished_spans()
    assert len(spans) == 2
    assert len({span.context.trace_id for span in spans}) == 1
    assert all(secret not in repr(dict(span.attributes)) for span in spans)


@pytest.mark.parametrize("key", ["request.id", "app.patient.id", "app.prompt.text"])
def test_workflow_rejects_unsafe_attribute_names(key: str) -> None:
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    provider = _create_provider(TracingConfig(), exporter=InMemorySpanExporter())
    runtime = TracingRuntime(provider=provider, owns_provider=True)

    with (
        pytest.raises(ValueError),
        trace_workflow("test.workflow", attributes={key: "value"}, runtime=runtime),
    ):
        pass

    runtime.shutdown()
