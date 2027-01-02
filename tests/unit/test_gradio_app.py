"""The Gradio UI must build and start on the installed Gradio version."""

import warnings

import httpx
from src.gradio_app import create_gradio_interface


def test_interface_builds_and_serves():
    with warnings.catch_warnings():
        warnings.filterwarnings("error", category=UserWarning, module="gradio|src")
        interface = create_gradio_interface()
    try:
        interface.launch(prevent_thread_lock=True, server_name="127.0.0.1", quiet=True)
        assert httpx.get(interface.local_url, timeout=10, trust_env=False).status_code == 200
    finally:
        interface.close()
