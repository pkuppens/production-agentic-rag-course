"""A throwaway OpenSearch container for the live tests.

The image is read from compose.yml, so an image bump there is tested by CI without
further changes. OPENSEARCH_IMAGE overrides it, e.g. to compare two versions.
The container has no volume: the developer's `opensearch_data` is never touched.
"""

import os
import time
import uuid
from pathlib import Path

import pytest
import yaml
from src.config import Settings
from src.services.opensearch.client import OpenSearchClient
from testcontainers.core.container import DockerContainer

COMPOSE_FILE = Path(__file__).parents[3] / "compose.yml"
STARTUP_TIMEOUT_SECONDS = 180


def compose_image() -> str:
    return yaml.safe_load(COMPOSE_FILE.read_text(encoding="utf-8"))["services"]["opensearch"]["image"]


@pytest.fixture(scope="session")
def opensearch_url():
    container = (
        DockerContainer(os.getenv("OPENSEARCH_IMAGE") or compose_image())
        .with_env("discovery.type", "single-node")
        .with_env("DISABLE_SECURITY_PLUGIN", "true")
        .with_env("OPENSEARCH_JAVA_OPTS", "-Xms512m -Xmx512m")
        .with_exposed_ports(9200)
    )
    try:
        container.start()
    except Exception as e:
        # A developer without Docker can still run the other tests; CI must not skip silently.
        if os.getenv("CI"):
            raise
        pytest.skip(f"Docker is not available: {e}")

    try:
        url = f"http://{container.get_container_host_ip()}:{container.get_exposed_port(9200)}"
        probe = OpenSearchClient(host=url, settings=Settings())
        deadline = time.monotonic() + STARTUP_TIMEOUT_SECONDS
        while not _is_up(probe):
            if time.monotonic() > deadline:
                raise TimeoutError(f"OpenSearch did not start:\n{container.get_logs()[0][-3000:]!r}")
            time.sleep(2)
        yield url
    finally:
        container.stop()


def _is_up(client: OpenSearchClient) -> bool:
    try:
        return client.client.cluster.health()["status"] in ("green", "yellow")
    except Exception:
        return False


@pytest.fixture
def settings() -> Settings:
    """Settings with an index of its own, so tests cannot see each other's documents."""
    base = Settings()
    opensearch = base.opensearch.model_copy(update={"index_name": f"it-{uuid.uuid4().hex[:8]}"})
    return base.model_copy(update={"opensearch": opensearch})


@pytest.fixture
def live_client(opensearch_url, settings):
    client = OpenSearchClient(host=opensearch_url, settings=settings)
    yield client
    client.client.indices.delete(index=client.index_name, ignore=[404])
