"""Rebuilding a pre-3.x index, against a real OpenSearch."""

import copy
from unittest.mock import patch

import pytest
from src.services.opensearch import migrate
from src.services.opensearch.index_config_hybrid import ARXIV_PAPERS_CHUNKS_MAPPING

# nmslib can no longer be created on 3.x, so faiss stands in for "an older engine".
OLD_MAPPING = copy.deepcopy(ARXIV_PAPERS_CHUNKS_MAPPING)
OLD_MAPPING["mappings"]["properties"]["embedding"]["method"]["engine"] = "faiss"

VECTOR = [1.0] + [0.0] * 1023


def engine(client) -> str:
    mapping = client.client.indices.get_mapping(index=client.index_name)[client.index_name]["mappings"]
    return mapping["properties"]["embedding"]["method"]["engine"]


@pytest.fixture
def old_index(live_client):
    live_client.client.indices.create(index=live_client.index_name, body=OLD_MAPPING)
    for i in range(3):
        live_client.index_chunk({"arxiv_id": "2501.00001", "chunk_index": i}, VECTOR)
    yield live_client
    live_client.client.indices.delete(index=f"{live_client.index_name}-migration", ignore=[404])


def assert_migrated(client):
    assert engine(client) == "lucene"
    assert [c["chunk_index"] for c in client.get_chunks_by_paper("2501.00001")] == [0, 1, 2]
    assert client.search_chunks_vector(VECTOR, size=3)["total"] == 3
    assert not client.client.indices.exists(index=f"{client.index_name}-migration")


def test_migrates_engine_and_keeps_every_chunk_then_is_a_no_op(old_index):
    assert migrate.migrate_index(old_index) == "migrated"
    assert_migrated(old_index)
    assert migrate.migrate_index(old_index) == "up_to_date"


def test_no_index_to_migrate(live_client):
    assert migrate.migrate_index(live_client) == "no_index"


def test_resumes_when_interrupted_after_the_old_index_was_removed(old_index):
    real_copy = migrate._copy

    def fail_on_the_way_back(client, source, destination):
        if source.endswith("-migration"):
            raise ConnectionError("interrupted")
        real_copy(client, source, destination)

    with patch.object(migrate, "_copy", fail_on_the_way_back), pytest.raises(ConnectionError):
        migrate.migrate_index(old_index)

    assert migrate.migrate_index(old_index) == "migrated"
    assert_migrated(old_index)


def test_discards_an_incomplete_backup(old_index):
    old_index.client.indices.create(index=f"{old_index.index_name}-migration", body=ARXIV_PAPERS_CHUNKS_MAPPING)

    assert migrate.migrate_index(old_index) == "migrated"
    assert_migrated(old_index)


def test_keeps_the_source_when_a_copy_is_short(old_index):
    with patch.object(migrate, "_count", side_effect=[3, 2]), pytest.raises(RuntimeError, match="2 of 3"):
        migrate.migrate_index(old_index)

    assert engine(old_index) == "faiss"


def test_command_line_entry_point(old_index):
    with patch.object(migrate, "make_opensearch_client_fresh", return_value=old_index):
        migrate.main()

    assert_migrated(old_index)
