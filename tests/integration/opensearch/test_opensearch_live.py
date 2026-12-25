"""OpenSearchClient and HybridIndexingService against a real OpenSearch."""

import pytest
from src.exceptions import ConfigurationError
from src.services.indexing.hybrid_indexer import HybridIndexingService
from src.services.indexing.text_chunker import TextChunker
from src.services.opensearch.index_config_hybrid import HYBRID_RRF_PIPELINE

DIMENSION = 1024
MODEL = "fake:one-hot"


def vector(axis: int) -> list[float]:
    """A unit vector: cosine similarity is 1 to itself and 0 to any other axis."""
    values = [0.0] * DIMENSION
    values[axis] = 1.0
    return values


def chunk(arxiv_id: str, index: int, text: str, axis: int, category: str = "cs.AI", published: str = "2025-01-01"):
    return {
        "chunk_data": {
            "arxiv_id": arxiv_id,
            "chunk_index": index,
            "chunk_text": text,
            "title": f"Paper {arxiv_id}",
            "abstract": "",
            "categories": [category],
            "published_date": published,
            "embedding_model": MODEL,
        },
        "embedding": vector(axis),
    }


@pytest.fixture
def indexed(live_client):
    live_client.setup_indices()
    live_client.bulk_index_chunks(
        [
            chunk("2501.00001", 1, "Transformers use self attention.", axis=0),
            chunk("2501.00001", 0, "Attention is the core of transformers.", axis=1),
            chunk("2501.00002", 0, "Reinforcement learning maximises reward.", axis=2, category="cs.LG", published="2025-06-01"),
        ]
    )
    return live_client


def ids(results: dict) -> list[str]:
    return [hit["arxiv_id"] for hit in results["hits"]]


class TestSetup:
    def test_creates_once_then_reports_existing(self, live_client):
        live_client.setup_indices(force=True)

        assert live_client.setup_indices() == {"hybrid_index": False, "rrf_pipeline": False}

    def test_force_recreates_index_and_pipeline(self, indexed):
        assert indexed.setup_indices(force=True) == {"hybrid_index": True, "rrf_pipeline": True}
        assert indexed.get_chunks_by_paper("2501.00001") == []

    def test_pipeline_is_the_rrf_search_pipeline(self, live_client):
        live_client.setup_indices()

        stored = live_client.client.transport.perform_request("GET", f"/_search/pipeline/{HYBRID_RRF_PIPELINE['id']}")

        assert "score-ranker-processor" in stored[HYBRID_RRF_PIPELINE["id"]]["phase_results_processors"][0]

    def test_unknown_field_is_rejected_by_the_strict_mapping(self, indexed):
        assert indexed.index_chunk({"arxiv_id": "x", "surprise": 1}, vector(0)) is False


class TestSearch:
    def test_bm25_matches_text_and_highlights(self, indexed):
        results = indexed.search_papers("reward", latest=False)

        assert ids(results) == ["2501.00002"]
        assert "<mark>reward</mark>" in results["hits"][0]["highlights"]["chunk_text"][0]
        assert "embedding" not in results["hits"][0]

    def test_bm25_category_filter_and_latest_order(self, indexed):
        assert set(ids(indexed.search_papers("", categories=["cs.AI"]))) == {"2501.00001"}
        assert ids(indexed.search_unified("", latest=True))[0] == "2501.00002"

    def test_vector_search_returns_nearest_first(self, indexed):
        results = indexed.search_chunks_vector(vector(2), size=3)

        assert results["hits"][0]["arxiv_id"] == "2501.00002"
        assert results["hits"][0]["score"] > results["hits"][1]["score"]

    def test_vector_search_with_category_filter(self, indexed):
        assert set(ids(indexed.search_chunks_vector(vector(2), size=3, categories=["cs.AI"]))) == {"2501.00001"}

    def test_hybrid_ranks_the_chunk_both_sides_agree_on(self, indexed):
        results = indexed.search_unified("reinforcement reward", query_embedding=vector(2), size=3)

        assert results["hits"][0]["arxiv_id"] == "2501.00002"
        # RRF scores are sums of 1/(60+rank), so the pipeline ran if the top score is small.
        assert results["hits"][0]["score"] < 0.1
        assert results["total"] == len(results["hits"])

    def test_hybrid_min_score_drops_weak_hits(self, indexed):
        results = indexed.search_chunks_hybrid("reinforcement reward", vector(2), size=3, min_score=1.0)

        assert results == {"total": 0, "hits": []}


class TestDocuments:
    def test_chunks_of_a_paper_come_back_in_order_and_can_be_deleted(self, indexed):
        assert [c["chunk_index"] for c in indexed.get_chunks_by_paper("2501.00001")] == [0, 1]
        assert indexed.delete_paper_chunks("2501.00001") is True
        assert indexed.get_chunks_by_paper("2501.00001") == []
        assert indexed.delete_paper_chunks("2501.00001") is False

    def test_index_single_chunk(self, live_client):
        live_client.setup_indices()

        assert live_client.index_chunk({"arxiv_id": "2501.00003", "chunk_index": 0}, vector(3)) is True
        assert live_client.get_index_stats()["document_count"] == 1

    def test_stats_and_health(self, indexed):
        assert indexed.health_check() is True
        stats = indexed.get_index_stats()
        assert stats["exists"] is True
        assert stats["document_count"] == 3

    def test_embedding_model_consistency(self, indexed):
        assert indexed.get_indexed_embedding_models() == {MODEL: 3}
        indexed.validate_embedding_model_consistency(MODEL)
        with pytest.raises(ConfigurationError, match=MODEL):
            indexed.validate_embedding_model_consistency("ollama:bge-m3")


class FakeEmbeddings:
    model_label = MODEL

    async def embed_passages(self, texts, batch_size=50):
        return [vector(i) for i in range(len(texts))]


async def test_indexing_service_indexes_and_replaces_a_paper(live_client):
    live_client.setup_indices()
    service = HybridIndexingService(
        TextChunker(chunk_size=100, overlap_size=10, min_chunk_size=10), FakeEmbeddings(), live_client
    )
    paper = {
        "id": 7,
        "arxiv_id": "2501.00004",
        "title": "Graphs",
        "authors": ["A", "B"],
        "abstract": "About graphs.",
        "categories": ["cs.AI"],
        "published_date": "2025-02-02",
        "raw_text": "graph neural networks " * 150,
    }

    first = await service.index_papers_batch([paper], replace_existing=True)
    second = await service.reindex_paper("2501.00004", paper)

    assert first["total_errors"] == 0
    assert first["total_chunks_indexed"] > 1
    assert len(live_client.get_chunks_by_paper("2501.00004")) == second["chunks_indexed"]
    assert live_client.get_chunks_by_paper("2501.00004")[0]["authors"] == "A, B"
