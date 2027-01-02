"""Rebuild an index created before the move to OpenSearch 3.x with the current mapping.

Usage: ``uv run python -m src.services.opensearch.migrate``

The stored vectors are copied as they are, so nothing is embedded again. The index
keeps its name. Safe to run again after an interruption: the copy is only removed
once the rebuilt index holds every document.
"""

import logging

from .client import OpenSearchClient
from .factory import make_opensearch_client_fresh
from .index_config_hybrid import ARXIV_PAPERS_CHUNKS_MAPPING

logger = logging.getLogger(__name__)

TARGET_ENGINE = ARXIV_PAPERS_CHUNKS_MAPPING["mappings"]["properties"]["embedding"]["method"]["engine"]


def migrate_index(opensearch_client: OpenSearchClient) -> str:
    """Move the hybrid index to the current vector engine.

    :param opensearch_client: Client for the cluster that holds the index
    :returns: "migrated", "up_to_date" or "no_index"
    :raises RuntimeError: If a copy does not hold every document; the source is then kept
    """
    client = opensearch_client.client
    name = opensearch_client.index_name
    backup = f"{name}-migration"

    if client.indices.exists(index=backup):
        # An earlier run stopped half way. The backup is complete only if it holds at
        # least as many documents as the index, which may be gone or partly rebuilt.
        if not client.indices.exists(index=name) or _count(client, backup) >= _count(client, name):
            _restore(opensearch_client, backup)
            return "migrated"
        client.indices.delete(index=backup)

    if not client.indices.exists(index=name):
        return "no_index"

    mapping = client.indices.get_mapping(index=name)[name]["mappings"]
    if mapping["properties"]["embedding"]["method"]["engine"] == TARGET_ENGINE:
        return "up_to_date"

    client.indices.create(index=backup, body=ARXIV_PAPERS_CHUNKS_MAPPING)
    _copy(client, name, backup)
    _restore(opensearch_client, backup)
    return "migrated"


def _restore(opensearch_client: OpenSearchClient, backup: str) -> None:
    client = opensearch_client.client
    name = opensearch_client.index_name

    if client.indices.exists(index=name):
        client.indices.delete(index=name)
    client.indices.create(index=name, body=ARXIV_PAPERS_CHUNKS_MAPPING)
    _copy(client, backup, name)
    client.indices.delete(index=backup)


def _count(client, index: str) -> int:
    client.indices.refresh(index=index)
    return client.count(index=index)["count"]


def _copy(client, source: str, destination: str) -> None:
    client.reindex(
        body={"source": {"index": source}, "dest": {"index": destination}},
        refresh=True,
        wait_for_completion=True,
        request_timeout=3600,
    )
    expected, actual = _count(client, source), _count(client, destination)
    if actual != expected:
        raise RuntimeError(f"Copy {source} -> {destination} has {actual} of {expected} documents; {source} is kept")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    opensearch_client = make_opensearch_client_fresh()
    logger.info(f"Index '{opensearch_client.index_name}': {migrate_index(opensearch_client)}")


if __name__ == "__main__":
    main()
