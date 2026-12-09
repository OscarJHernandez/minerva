"""deploy/ollama/host_load.py reports numbers only, on one path."""

import importlib.util
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "deploy" / "ollama" / "host_load.py"


def load_module():  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location("host_load", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_snapshot_holds_numbers_only() -> None:
    data = load_module().snapshot()
    assert set(data) <= {"cpus", "load1", "mem_total", "mem_available", "gpu_busy_percent"}
    assert all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in data.values())
    assert data["cpus"] >= 1


def test_the_server_answers_load_and_nothing_else() -> None:
    module = load_module()
    server = ThreadingHTTPServer(("127.0.0.1", 0), module.Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with urllib.request.urlopen(f"{base}/load", timeout=5) as reply:  # noqa: S310
            assert "cpus" in json.loads(reply.read())
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(f"{base}/", timeout=5)  # noqa: S310
    finally:
        server.shutdown()
