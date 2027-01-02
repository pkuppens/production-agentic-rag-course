"""Checks against the installed Langfuse SDK, not a mock.

Tracing and eval logging call the SDK by method name. Mocks accept any name, so only the
real SDK shows that an upgrade removed or renamed one (see ADR-0009).
"""

from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langfuse import Langfuse
from src.services.agents.agentic_rag import AgenticRAGService
from src.services.agents.config import GraphConfig
from src.services.langfuse.client import LangfuseTracer


@pytest.fixture
def tracer():
    """A LangfuseTracer holding a real SDK client that sends nothing."""
    tracer = LangfuseTracer(Mock(langfuse=Mock(enabled=False)))
    tracer.client = Langfuse(public_key="pk-contract", secret_key="sk-contract", host="http://127.0.0.1:1", tracing_enabled=False)
    return tracer


@pytest.mark.asyncio
async def test_agentic_ask_runs_with_tracing_on(tracer):
    service = AgenticRAGService(
        opensearch_client=Mock(),
        ollama_client=Mock(),
        embeddings_client=Mock(),
        langfuse_tracer=tracer,
        graph_config=GraphConfig(),
    )
    service.graph.ainvoke = AsyncMock(return_value={"messages": [HumanMessage(content="q"), AIMessage(content="a")]})

    result = await service.ask(query="q")

    assert result["answer"] == "a"


def test_rag_request_span_is_created(tracer):
    with tracer.trace_rag_request(query="q") as span:
        assert span is not None
        assert tracer.create_span(trace=span, name="child") is not None


def test_eval_logging_methods_exist():
    from langfuse._client.datasets import DatasetItemClient

    for name in ("create_dataset", "create_dataset_item", "get_dataset", "create_score", "flush"):
        assert hasattr(Langfuse, name), name
    assert hasattr(DatasetItemClient, "run")
