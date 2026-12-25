"""Factories, the indexing service and the Airflow tasks that reach OpenSearch."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from arxiv_ingestion import common, indexing, reporting, setup
from langchain_core.messages import AIMessage
from src.dependencies import get_agentic_rag_service
from src.evaluation.runner import _build_agentic_rag_service
from src.services.agents.agentic_rag import AgenticRAGService
from src.services.indexing.factory import make_hybrid_indexing_service
from src.services.indexing.hybrid_indexer import HybridIndexingService


def test_factories_pass_the_opensearch_client_through(opensearch):
    with patch("src.services.indexing.factory.make_opensearch_client_fresh", return_value=opensearch):
        with patch("src.services.indexing.factory.make_embeddings_client"):
            assert make_hybrid_indexing_service().opensearch_client is opensearch

    assert (
        get_agentic_rag_service(opensearch, MagicMock(), MagicMock(), MagicMock(), MagicMock(ollama_model="m")).opensearch
        is opensearch
    )

    with patch("src.evaluation.runner.make_opensearch_client", return_value=opensearch):
        with patch.multiple(
            "src.evaluation.runner",
            make_ollama_client=MagicMock(),
            make_embeddings_service=MagicMock(),
            make_langfuse_tracer=MagicMock(),
        ):
            assert _build_agentic_rag_service().opensearch is opensearch


class TestIndexingService:
    def service(self, opensearch, embeddings, chunks: int) -> HybridIndexingService:
        chunker = MagicMock()
        chunker.chunk_paper.return_value = [MagicMock(text="t") for _ in range(chunks)]
        return HybridIndexingService(chunker, embeddings, opensearch)

    @pytest.mark.parametrize(
        "paper,chunks,errors",
        [({}, 1, 1), ({"arxiv_id": "1"}, 0, 0), ({"arxiv_id": "1"}, 2, 1)],
        ids=["no id", "no chunks", "embedding count mismatch"],
    )
    async def test_papers_that_cannot_be_indexed(self, opensearch, embeddings, paper, chunks, errors):
        stats = await self.service(opensearch, embeddings, chunks).index_paper(paper)

        assert (stats["chunks_indexed"], stats["errors"]) == (0, errors)
        opensearch.bulk_index_chunks.assert_not_called()

    async def test_a_failing_bulk_request_counts_as_an_error(self, opensearch, embeddings):
        opensearch.bulk_index_chunks.side_effect = ConnectionError("down")

        assert (await self.service(opensearch, embeddings, 1).index_paper({"arxiv_id": "1"}))["errors"] == 1


@pytest.fixture
def services(opensearch):
    database = MagicMock()
    database.get_session.return_value.__enter__.return_value.query.return_value.scalar.return_value = 5
    opensearch.client.cluster.health.return_value = {"status": "green"}
    opensearch.client.indices.stats.return_value = {
        "indices": {"papers-chunks": {"total": {"store": {"size_in_bytes": 2 * 1024 * 1024}}}}
    }
    opensearch.client.count.return_value = {"count": 10}
    opensearch.client.search.return_value = {"aggregations": {"unique_papers": {"value": 5}}}
    bundle = (MagicMock(base_url="url"), MagicMock(), database, MagicMock(), opensearch)
    with patch.object(setup, "get_cached_services", return_value=bundle):
        with patch.object(reporting, "get_cached_services", return_value=bundle):
            yield opensearch


def test_cached_services_include_the_opensearch_client(opensearch):
    factories = ("make_arxiv_client", "make_pdf_parser_service", "make_database", "make_metadata_fetcher")
    common.get_cached_services.cache_clear()
    with patch.multiple(common, **{name: MagicMock() for name in factories}):
        with patch.object(common, "make_opensearch_client", return_value=opensearch):
            assert common.get_cached_services()[4] is opensearch
    common.get_cached_services.cache_clear()


@pytest.mark.parametrize("created", [True, False])
def test_setup_task_creates_the_index(services, created):
    services.setup_indices.return_value = {"hybrid_index": created, "rrf_pipeline": created}

    assert setup.setup_environment()["status"] == "success"
    services.setup_indices.assert_called_once_with(force=False)


@pytest.mark.parametrize("health", [{"status": "purple"}, RuntimeError("down")])
def test_setup_task_fails_on_an_unhealthy_cluster(services, health):
    services.client.cluster.health.side_effect = [health]

    with pytest.raises(Exception, match="Environment setup failed"):
        setup.setup_environment()


def test_verify_task_reports_index_statistics(services):
    with patch.object(indexing, "make_opensearch_client_fresh", return_value=services):
        result = indexing.verify_hybrid_index()

        assert (result["total_chunks"], result["avg_chunks_per_paper"], result["index_size_mb"]) == (10, 2.0, 2.0)

        services.client.count.side_effect = RuntimeError("down")
        with pytest.raises(RuntimeError):
            indexing.verify_hybrid_index()


class TestDailyReport:
    def report(self):
        ti = MagicMock()
        ti.xcom_pull.return_value = {}
        return reporting.generate_daily_report(ti=ti)

    def test_includes_opensearch_statistics(self, services):
        assert self.report()["opensearch_statistics"] == {
            "index_name": "papers-chunks",
            "document_count": 10,
            "index_size_mb": 2.0,
        }

    def test_records_failures_without_failing_the_task(self, services):
        services.client.count.side_effect = RuntimeError("no stats")
        assert self.report()["opensearch_statistics"]["error"] == "no stats"

        services.health_check.side_effect = RuntimeError("down")
        assert self.report()["error"] == "down"

    def test_without_a_task_instance(self):
        assert reporting.generate_daily_report()["status"] == "basic_report"


@pytest.mark.parametrize("workflow_fails", [False, True])
async def test_the_agent_workflow_hands_opensearch_to_the_graph_and_traces_it(opensearch, workflow_fails):
    tracer = MagicMock()
    service = AgenticRAGService(opensearch, MagicMock(), MagicMock(), langfuse_tracer=tracer)
    service.graph = MagicMock()
    service.graph.ainvoke = AsyncMock(
        side_effect=RuntimeError("boom") if workflow_fails else None,
        return_value={"messages": [AIMessage(content="An answer")]},
    )
    trace = MagicMock()

    with patch("src.services.agents.agentic_rag.CallbackHandler", side_effect=[RuntimeError("no langfuse")]):
        if workflow_fails:
            with pytest.raises(RuntimeError, match="boom"):
                await service._run_workflow("q", "m", "user", trace)
        else:
            assert (await service._run_workflow("q", "m", "user", trace))["answer"] == "An answer"

    assert service.graph.ainvoke.call_args.kwargs["context"].opensearch_client is opensearch
    trace.end.assert_called_once()
