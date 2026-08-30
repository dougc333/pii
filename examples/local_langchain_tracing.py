"""Trace a local Ollama-backed LangChain request to a local Jaeger instance."""

from __future__ import annotations

from uuid import uuid4

from langchain_ollama import ChatOllama

from pii_guard import TracingConfig, configure_tracing, trace_workflow


def main() -> None:
    runtime = configure_tracing(
        TracingConfig(
            service_name="pii-guard-local-demo",
            capture_content=False,
        )
    )
    model = ChatOllama(model="llama3.1:8b", temperature=0)

    try:
        with trace_workflow(
            "claims-assistant.request",
            attributes={
                "app.request.id": str(uuid4()),
                "app.data.classification": "synthetic",
            },
            runtime=runtime,
        ):
            response = model.invoke("In one sentence, explain what a deductible is.")
        print(response.content)
    finally:
        runtime.shutdown()


if __name__ == "__main__":
    main()
