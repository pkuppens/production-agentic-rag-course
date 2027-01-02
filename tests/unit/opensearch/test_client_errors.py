"""How OpenSearchClient behaves when the cluster misbehaves, which a live test cannot force."""

from unittest.mock import MagicMock, patch

import pytest
from opensearchpy import NotFoundError
from src.config import Settings
from src.services.opensearch.client import OpenSearchClient
from src.services.opensearch.factory import make_opensearch_client_fresh


@pytest.fixture
def client() -> OpenSearchClient:
    client = OpenSearchClient(host="http://127.0.0.1:9200", settings=Settings())
    client.client = MagicMock()
    return client


def broken(client: OpenSearchClient) -> OpenSearchClient:
    """Make every call to the cluster fail."""
    error = ConnectionError("cluster unavailable")
    for call in (
        client.client.cluster.health,
        client.client.indices.exists,
        client.client.search,
        client.client.index,
        client.client.delete_by_query,
        client.client.transport.perform_request,
    ):
        call.side_effect = error
    return client


@pytest.mark.parametrize("status,healthy", [("green", True), ("yellow", True), ("red", False)])
def test_health_follows_cluster_status(client, status, healthy):
    client.client.cluster.health.return_value = {"status": status}

    assert client.health_check() is healthy


def test_reads_and_writes_degrade_to_empty_results(client):
    broken(client)

    assert client.health_check() is False
    assert client.get_index_stats()["error"] == "cluster unavailable"
    assert client.search_chunks_vector([0.1]) == {"total": 0, "hits": []}
    assert client.search_unified("q") == {"total": 0, "hits": []}
    assert client.index_chunk({}, [0.1]) is False
    assert client.delete_paper_chunks("x") is False
    assert client.get_chunks_by_paper("x") == []


def test_stats_of_a_missing_index(client):
    client.client.indices.exists.return_value = False

    assert client.get_index_stats() == {"index_name": client.index_name, "exists": False, "document_count": 0}


def test_setup_and_bulk_errors_are_raised(client):
    broken(client)

    with pytest.raises(ConnectionError):
        client._create_hybrid_index()
    with pytest.raises(ConnectionError):
        client._create_rrf_pipeline()
    with patch("opensearchpy.helpers.bulk", side_effect=ConnectionError("down")), pytest.raises(ConnectionError):
        client.bulk_index_chunks([{"chunk_data": {}, "embedding": [0.1]}])


def test_losing_the_index_creation_race_is_not_an_error(client):
    client.client.indices.exists.return_value = False
    client.client.indices.create.side_effect = Exception("resource_already_exists_exception")

    assert client._create_hybrid_index() is False


def test_missing_pipeline_is_created(client):
    client.client.transport.perform_request.side_effect = [NotFoundError(404, "missing"), {}]

    assert client._create_rrf_pipeline() is True
    assert client.client.transport.perform_request.call_args_list[1].args[0] == "PUT"


def test_fresh_factory_uses_the_host_override_or_the_settings():
    assert make_opensearch_client_fresh(host="http://other:9200").host == "http://other:9200"
    assert make_opensearch_client_fresh().host == Settings().opensearch.host
