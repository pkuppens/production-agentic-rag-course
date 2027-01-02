"""Tests for AgenticRAGService using LangGraph 2.0 Runtime pattern."""

from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from src.services.agents.agentic_rag import AgenticRAGService
from src.services.agents.config import GraphConfig
from src.services.agents.models import GradeDocuments, GuardrailScoring
from src.services.agents.nodes.rewrite_query_node import QueryRewriteOutput


@pytest.fixture
def test_service(mock_opensearch_client, mock_ollama_client, mock_embeddings_client):
    """Create AgenticRAGService with mocked dependencies."""
    config = GraphConfig(
        model="llama3.2:1b",
        temperature=0.0,
        top_k=3,
        use_hybrid=True,
        max_retrieval_attempts=2,
        guardrail_threshold=60,
    )
    return AgenticRAGService(
        opensearch_client=mock_opensearch_client,
        ollama_client=mock_ollama_client,
        embeddings_client=mock_embeddings_client,
        langfuse_tracer=None,
        graph_config=config,
    )


class TestAgenticRAGServiceInitialization:
    """Tests for service initialization."""

    def test_service_initialization(self, test_service):
        """Test that service initializes correctly."""
        assert test_service.opensearch is not None
        assert test_service.ollama is not None
        assert test_service.embeddings is not None
        assert test_service.graph is not None
        assert test_service.graph_config is not None

    def test_graph_config_values(self, test_service):
        """Test graph configuration values."""
        assert test_service.graph_config.model == "llama3.2:1b"
        assert test_service.graph_config.top_k == 3
        assert test_service.graph_config.use_hybrid is True
        assert test_service.graph_config.max_retrieval_attempts == 2
        assert test_service.graph_config.guardrail_threshold == 60


class TestAgenticRAGAskMethod:
    """Tests for the ask() method."""

    @pytest.mark.asyncio
    async def test_ask_empty_query_validation(self, test_service):
        """Test that empty query raises ValueError."""
        with pytest.raises(ValueError, match="Query cannot be empty"):
            await test_service.ask(query="")

        with pytest.raises(ValueError, match="Query cannot be empty"):
            await test_service.ask(query="   ")

    @pytest.mark.asyncio
    async def test_ask_with_model_override(self, test_service):
        """Test ask method with model parameter override."""
        mock_final_state = {
            "messages": [
                HumanMessage(content="Test query"),
                AIMessage(content="Test answer"),
            ],
            "retrieval_attempts": 0,
            "guardrail_result": GuardrailScoring(score=85, reason="Relevant"),
            "sources": [],
            "relevant_sources": [],
            "grading_results": [],
            "metadata": {},
            "original_query": "Test query",
            "rewritten_query": None,
            "routing_decision": "generate_answer",
            "relevant_tool_artefacts": None,
        }

        test_service.graph.ainvoke = AsyncMock(return_value=mock_final_state)

        result = await test_service.ask(query="Test query", model="llama3.2:3b")

        assert result is not None
        # Verify graph was called
        test_service.graph.ainvoke.assert_called_once()


class TestAgenticRAGGraphVisualization:
    """Tests for graph visualization methods."""

    def test_get_graph_mermaid(self, test_service):
        """Test Mermaid diagram generation."""
        mermaid = test_service.get_graph_mermaid()

        assert isinstance(mermaid, str)
        assert len(mermaid) > 0
        assert "graph" in mermaid.lower() or "flowchart" in mermaid.lower()


class TestAgenticRAGErrorHandling:
    """Tests for error handling scenarios."""

    @pytest.mark.asyncio
    async def test_ask_with_graph_execution_error(self, test_service):
        """Test error handling when graph execution fails."""
        # Mock graph to raise an exception
        test_service.graph.ainvoke = AsyncMock(side_effect=Exception("Graph execution failed"))

        with pytest.raises(Exception, match="Graph execution failed"):
            await test_service.ask(query="Test query")


class TestAgenticRAGContexts:
    """Tests for the retrieved context returned by ask()."""

    @pytest.mark.asyncio
    async def test_ask_returns_latest_retrieved_context(self, test_service):
        """The eval judge needs the context the answer was generated from."""
        test_service.graph.ainvoke = AsyncMock(
            return_value={
                "messages": [
                    HumanMessage(content="Test query"),
                    ToolMessage(content="stale chunk", tool_call_id="retrieve_1"),
                    ToolMessage(content="fresh chunk", tool_call_id="retrieve_2"),
                    AIMessage(content="Test answer"),
                ],
            }
        )

        result = await test_service.ask(query="Test query")

        assert result["contexts"] == ["fresh chunk"]

    @pytest.mark.asyncio
    async def test_ask_returns_page_content_per_chunk_from_retrieval_artifact(self, test_service):
        """Judge contexts must be plain chunk text, without Document metadata, scores or URLs."""
        docs = [
            Document(page_content="chunk one", metadata={"source": "https://arxiv.org/pdf/1.pdf", "score": 0.9}),
            Document(page_content="chunk two", metadata={"source": "https://arxiv.org/pdf/2.pdf", "score": 0.8}),
        ]
        test_service.graph.ainvoke = AsyncMock(
            return_value={
                "messages": [
                    HumanMessage(content="Test query"),
                    ToolMessage(content=str(docs), tool_call_id="retrieve_1", artifact=docs),
                    AIMessage(content="Test answer"),
                ],
            }
        )

        result = await test_service.ask(query="Test query")

        assert result["contexts"] == ["chunk one", "chunk two"]


def _llm_returning(guardrail_score: int, grade: str) -> Mock:
    """Fake chat model: fixed guardrail score and document grade, so the real graph picks the route."""
    replies = {
        GuardrailScoring: GuardrailScoring(score=guardrail_score, reason="test"),
        GradeDocuments: GradeDocuments(binary_score=grade, reasoning="test"),
        QueryRewriteOutput: QueryRewriteOutput(rewritten_query="better query", reasoning="test"),
    }

    def structured(schema):
        return Mock(ainvoke=AsyncMock(return_value=replies[schema]))

    return Mock(with_structured_output=structured, ainvoke=AsyncMock(return_value=AIMessage(content="Test answer")))


class TestAgenticRAGOutcome:
    """The outcome tells the eval whether the pipeline answered or refused."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "guardrail_score,grade,outcome",
        [(90, "yes", "answered"), (60, "yes", "answered"), (10, "yes", "refused_guardrail"), (90, "no", "refused_grading")],
    )
    async def test_ask_reports_outcome(self, test_service, guardrail_score, grade, outcome):
        test_service.ollama.get_langchain_chat_model = Mock(return_value=_llm_returning(guardrail_score, grade))

        result = await test_service.ask(query="Test query")

        assert result["outcome"] == outcome
