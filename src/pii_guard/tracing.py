"""Local OpenTelemetry tracing for LangChain, with safe defaults for PHI workloads."""

from __future__ import annotations

import os
import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SpanExporter

_LOCK = threading.Lock()
_RUNTIME: TracingRuntime | None = None
_FORBIDDEN_ATTRIBUTE_PARTS = frozenset(
    {
        "content",
        "email",
        "input",
        "member",
        "message",
        "name",
        "output",
        "patient",
        "phone",
        "prompt",
        "response",
        "ssn",
    }
)


@dataclass(frozen=True, slots=True)
class TracingConfig:
    """Configuration for the local OTLP exporter.

    Prompt and completion capture is disabled by default. Enabling it can put
    PHI/PII into trace storage and should only happen in an approved synthetic
    environment.
    """

    service_name: str = "pii-guard"
    environment: str = "local"
    otlp_endpoint: str = "http://localhost:4318/v1/traces"
    capture_content: bool = False

    def __post_init__(self) -> None:
        if not self.service_name.strip():
            raise ValueError("service_name must not be empty")
        if not self.environment.strip():
            raise ValueError("environment must not be empty")
        if not self.otlp_endpoint.startswith(("http://", "https://")):
            raise ValueError("otlp_endpoint must be an HTTP(S) URL")


@dataclass(slots=True)
class TracingRuntime:
    """Configured tracer provider and ownership information."""

    provider: TracerProvider
    owns_provider: bool
    config: TracingConfig = TracingConfig()

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        """Flush queued spans before process exit."""

        return bool(self.provider.force_flush(timeout_millis=timeout_millis))

    def shutdown(self) -> None:
        """Flush and stop a provider created by this module."""

        self.force_flush()
        if self.owns_provider:
            self.provider.shutdown()


def _prepare_environment(config: TracingConfig) -> None:
    os.environ["TRACELOOP_TRACE_CONTENT"] = "true" if config.capture_content else "false"
    # Prevent accidentally running both exporters when this local implementation is selected.
    os.environ["LANGSMITH_TRACING"] = "false"
    os.environ["LANGCHAIN_TRACING_V2"] = "false"


def _create_provider(
    config: TracingConfig,
    *,
    exporter: SpanExporter | None = None,
) -> TracerProvider:
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    resource = Resource.create(
        {
            "service.name": config.service_name,
            "deployment.environment.name": config.environment,
        }
    )
    provider = TracerProvider(resource=resource)
    span_exporter = exporter if exporter is not None else OTLPSpanExporter(
        endpoint=config.otlp_endpoint
    )
    provider.add_span_processor(BatchSpanProcessor(span_exporter))
    return provider


def configure_tracing(
    config: TracingConfig | None = None,
    *,
    exporter: SpanExporter | None = None,
    instrument_langchain: bool = True,
) -> TracingRuntime:
    """Configure process-wide OpenTelemetry and optional LangChain instrumentation.

    Call this once during application startup, before constructing LangChain
    models or chains. Repeated calls return the existing runtime.
    """

    global _RUNTIME

    selected = config or TracingConfig()
    with _LOCK:
        if _RUNTIME is not None:
            if selected != _RUNTIME.config:
                raise RuntimeError("tracing is already configured with different settings")
            return _RUNTIME

        _prepare_environment(selected)

        from opentelemetry import trace
        from opentelemetry.sdk.trace import TracerProvider

        current = trace.get_tracer_provider()
        if isinstance(current, TracerProvider):
            provider = current
            owns_provider = False
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
            from opentelemetry.sdk.trace.export import BatchSpanProcessor

            span_exporter = exporter if exporter is not None else OTLPSpanExporter(
                endpoint=selected.otlp_endpoint
            )
            provider.add_span_processor(BatchSpanProcessor(span_exporter))
        else:
            provider = _create_provider(selected, exporter=exporter)
            trace.set_tracer_provider(provider)
            owns_provider = True

        if instrument_langchain:
            from opentelemetry.instrumentation.langchain import LangchainInstrumentor

            LangchainInstrumentor().instrument(tracer_provider=provider)

        _RUNTIME = TracingRuntime(
            provider=provider,
            owns_provider=owns_provider,
            config=selected,
        )
        return _RUNTIME


def _validated_attributes(attributes: Mapping[str, str | bool | int | float]) -> dict[str, object]:
    validated: dict[str, object] = {}
    for key, value in attributes.items():
        normalized_key = key.casefold()
        if not key.startswith("app."):
            raise ValueError(f"span attribute must use the 'app.' namespace: {key!r}")
        if any(part in normalized_key for part in _FORBIDDEN_ATTRIBUTE_PARTS):
            raise ValueError(f"potentially sensitive span attribute is not allowed: {key!r}")
        if not isinstance(value, str | bool | int | float):
            raise TypeError(f"span attribute {key!r} must be a scalar")
        validated[key] = value
    return validated


@contextmanager
def trace_workflow(
    name: str,
    *,
    attributes: Mapping[str, str | bool | int | float] | None = None,
    runtime: TracingRuntime | None = None,
) -> Iterator[object]:
    """Create one parent span so all LangChain calls share a trace.

    Attribute names must use the ``app.`` namespace. Never include raw request
    content or direct patient/member identifiers; use an opaque random request ID.
    """

    active_runtime = runtime or _RUNTIME
    if active_runtime is None:
        raise RuntimeError("configure_tracing() must be called before trace_workflow()")
    safe_attributes = _validated_attributes(attributes or {})
    tracer = active_runtime.provider.get_tracer("pii_guard.workflow")
    with tracer.start_as_current_span(name, attributes=safe_attributes) as span:
        yield span
