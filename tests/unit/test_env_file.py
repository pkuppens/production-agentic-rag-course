import os


def test_env_test_file_is_loaded():
    """pytest-env must load .env.test; ARXIV__MAX_RESULTS=15 is set only there."""
    assert os.environ["ARXIV__MAX_RESULTS"] == "15"
