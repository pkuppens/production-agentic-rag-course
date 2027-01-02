"""The API endpoints that search, with OpenSearch mocked."""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from asgi_lifespan import LifespanManager
from fastapi import HTTPException
from src import main
from src.routers.ask import ask_question, ask_question_stream
from src.routers.hybrid_search import hybrid_search
from src.routers.ping import health_check
from src.schemas.api.ask import AskRequest, AskResponse
from src.schemas.api.search import HybridSearchRequest

CACHED = AskResponse(query="q", answer="from cache", sources=[], chunks_used=1, search_mode="hybrid")


@pytest.fixture
def tracer() -> MagicMock:
    with patch("src.routers.ask.RAGTracer") as rag_tracer:
        yield rag_tracer.return_value


@pytest.fixture
def ollama() -> MagicMock:
    client = MagicMock()
    client.generate_rag_answer = AsyncMock(return_value={"answer": "An answer"})

    async def stream(**_):
        yield {"response": "An "}
        yield {"response": "answer", "done": True}

    client.generate_rag_answer_stream = stream
    return client


@pytest.fixture
def cache() -> AsyncMock:
    client = AsyncMock()
    client.find_cached_response.return_value = None
    return client


async def ask(opensearch, embeddings, ollama, cache, **request):
    return await ask_question(AskRequest(query="q", **request), opensearch, embeddings, ollama, MagicMock(), cache)


async def stream(opensearch, embeddings, ollama, cache, **request) -> list[dict]:
    response = await ask_question_stream(AskRequest(query="q", **request), opensearch, embeddings, ollama, MagicMock(), cache)
    return [json.loads(line.removeprefix("data: ")) async for line in response.body_iterator]


class TestAsk:
    async def test_answers_from_search_hits_and_caches(self, tracer, opensearch, embeddings, ollama, cache):
        response = await ask(opensearch, embeddings, ollama, cache)

        assert (response.answer, response.chunks_used) == ("An answer", 1)
        assert response.sources == ["https://arxiv.org/pdf/2501.00001.pdf"]
        assert opensearch.search_unified.call_args.kwargs["use_hybrid"] is True
        cache.store_response.assert_awaited_once()

    async def test_falls_back_to_bm25_when_embedding_and_cache_fail(self, tracer, opensearch, embeddings, ollama, cache):
        embeddings.embed_query.side_effect = RuntimeError("ollama down")
        cache.find_cached_response.side_effect = RuntimeError("redis down")
        cache.store_response.side_effect = RuntimeError("redis down")

        assert (await ask(opensearch, embeddings, ollama, cache)).answer == "An answer"
        assert opensearch.search_unified.call_args.kwargs["use_hybrid"] is False

    async def test_cache_hit_does_not_search(self, tracer, opensearch, embeddings, ollama, cache):
        cache.find_cached_response.return_value = CACHED

        assert await ask(opensearch, embeddings, ollama, cache) == CACHED
        opensearch.search_unified.assert_not_called()

    async def test_no_hits_and_errors(self, tracer, opensearch, embeddings, ollama, cache):
        opensearch.search_unified.return_value = {"hits": []}
        response = await ask(opensearch, embeddings, ollama, cache, use_hybrid=False)
        assert (response.chunks_used, response.search_mode) == (0, "bm25")

        opensearch.search_unified.side_effect = RuntimeError("boom")
        with pytest.raises(HTTPException, match="boom"):
            await ask(opensearch, embeddings, ollama, cache)


class TestStream:
    async def test_streams_metadata_tokens_and_the_final_answer(self, tracer, opensearch, embeddings, ollama, cache):
        events = await stream(opensearch, embeddings, ollama, cache)

        assert events[0] == {"sources": ["https://arxiv.org/pdf/2501.00001.pdf"], "chunks_used": 1, "search_mode": "hybrid"}
        assert events[-1] == {"answer": "An answer", "done": True}
        cache.store_response.assert_awaited_once()

    async def test_replays_a_cache_hit(self, tracer, opensearch, embeddings, ollama, cache):
        cache.find_cached_response.return_value = CACHED

        events = await stream(opensearch, embeddings, ollama, cache)

        assert events[-1] == {"answer": "from cache", "done": True}
        opensearch.search_unified.assert_not_called()

    async def test_survives_cache_failures(self, tracer, opensearch, embeddings, ollama, cache):
        cache.find_cached_response.side_effect = RuntimeError("redis down")
        cache.store_response.side_effect = RuntimeError("redis down")

        assert (await stream(opensearch, embeddings, ollama, cache))[-1]["done"] is True

    async def test_no_hits_and_errors(self, tracer, opensearch, embeddings, ollama, cache):
        opensearch.search_unified.return_value = {"hits": []}
        assert (await stream(opensearch, embeddings, ollama, cache))[0]["answer"] == "No relevant information found."

        opensearch.search_unified.side_effect = RuntimeError("boom")
        assert await stream(opensearch, embeddings, ollama, cache) == [{"error": "boom"}]


class TestHybridSearchEndpoint:
    async def test_returns_hits_in_hybrid_mode(self, opensearch, embeddings):
        response = await hybrid_search(HybridSearchRequest(query="q", use_hybrid=True), opensearch, embeddings)

        assert (response.search_mode, response.total, response.hits[0].chunk_id) == ("hybrid", 1, "c1")

    async def test_reports_bm25_when_embedding_fails(self, opensearch, embeddings):
        embeddings.embed_query.side_effect = RuntimeError("ollama down")

        response = await hybrid_search(HybridSearchRequest(query="q", use_hybrid=True), opensearch, embeddings)

        assert response.search_mode == "bm25"

    async def test_unavailable_and_failing_search(self, opensearch, embeddings):
        opensearch.search_unified.side_effect = RuntimeError("boom")
        with pytest.raises(HTTPException) as failed:
            await hybrid_search(HybridSearchRequest(query="q"), opensearch, embeddings)
        assert failed.value.status_code == 500

        opensearch.health_check.return_value = False
        with pytest.raises(HTTPException) as unavailable:
            await hybrid_search(HybridSearchRequest(query="q"), opensearch, embeddings)
        assert unavailable.value.status_code == 503


@pytest.mark.parametrize("healthy,expected", [(True, "healthy"), (False, "unhealthy")])
async def test_health_endpoint_reports_opensearch(opensearch, healthy, expected):
    opensearch.health_check.return_value = healthy
    opensearch.get_index_stats.return_value = {"index_name": "papers-chunks", "document_count": 3}
    with patch("src.routers.ping.OllamaClient") as ollama_class:
        ollama_class.return_value.health_check = AsyncMock(return_value={"status": "healthy", "message": "ok"})
        response = await health_check(MagicMock(app_version="1", environment="test", service_name="api"), MagicMock(), opensearch)

    assert response.services["opensearch"].status == expected


async def test_health_endpoint_is_degraded_when_checks_raise(opensearch):
    opensearch.health_check.side_effect = RuntimeError("search down")
    with patch("src.routers.ping.OllamaClient", side_effect=RuntimeError("ollama down")):
        response = await health_check(MagicMock(app_version="1", environment="test", service_name="api"), MagicMock(), opensearch)

    assert response.status == "degraded"
    assert response.services["opensearch"].message == "search down"


@pytest.mark.parametrize("healthy,created,count_fails", [(True, True, False), (True, False, True), (False, False, False)])
async def test_startup_prepares_the_index_only_when_opensearch_answers(opensearch, healthy, created, count_fails):
    opensearch.health_check.return_value = healthy
    opensearch.setup_indices.return_value = {"hybrid_index": created}
    opensearch.client.count.side_effect = RuntimeError("no stats") if count_fails else None
    factories = (
        "make_database",
        "make_arxiv_client",
        "make_pdf_parser_service",
        "make_ollama_client",
        "make_langfuse_tracer",
        "make_cache_client",
        "make_embeddings_service",
    )
    with patch.multiple(main, **{name: MagicMock() for name in factories}):
        with (
            patch.object(main, "make_opensearch_client", return_value=opensearch),
            patch.object(main, "make_telegram_service", return_value=None),
            patch.object(main, "make_slack_service", return_value=None),
        ):
            async with LifespanManager(main.app):
                pass

    assert opensearch.setup_indices.called is healthy
    assert opensearch.validate_embedding_model_consistency.called is healthy


@pytest.mark.parametrize("bot_fails", [False, True])
async def test_startup_hands_opensearch_to_the_bots(opensearch, bot_fails):
    opensearch.setup_indices.return_value = {"hybrid_index": False}
    bot = AsyncMock()
    bot.start.side_effect = RuntimeError("bad token") if bot_fails else None
    factories = (
        "make_database",
        "make_arxiv_client",
        "make_pdf_parser_service",
        "make_ollama_client",
        "make_langfuse_tracer",
        "make_embeddings_service",
    )
    with patch.multiple(main, **{name: MagicMock() for name in factories}):
        with (
            patch.object(main, "make_opensearch_client", return_value=opensearch),
            patch.object(main, "make_cache_client", side_effect=RuntimeError("no redis")),
            patch.object(main, "make_telegram_service", return_value=bot) as telegram,
            patch.object(main, "make_slack_service", return_value=bot),
        ):
            async with LifespanManager(main.app):
                pass
    main.app.state.telegram_service = main.app.state.slack_service = None

    assert telegram.call_args.kwargs["opensearch_client"] is opensearch
    assert bot.stop.await_count == 2
