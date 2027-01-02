import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

# The DAG task modules import as the `arxiv_ingestion` package, as they do inside Airflow.
sys.path.append(str(Path(__file__).parents[3] / "airflow" / "dags"))

HIT = {"arxiv_id": "2501.00001v2", "title": "A paper", "chunk_text": "Attention.", "score": 1.0, "chunk_id": "c1"}


@pytest.fixture
def opensearch() -> MagicMock:
    client = MagicMock()
    client.index_name = "papers-chunks"
    client.health_check.return_value = True
    client.search_unified.return_value = {"total": 1, "hits": [HIT]}
    return client


@pytest.fixture
def embeddings() -> AsyncMock:
    client = AsyncMock()
    client.model_label = "ollama:bge-m3"
    client.embed_query.return_value = [0.1] * 1024
    client.embed_passages.return_value = [[0.1] * 1024]
    return client
