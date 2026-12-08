from __future__ import annotations

import os
import socket
import subprocess
import sys
import threading
import time

import pytest
import urllib3

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
sys.path.insert(0, os.path.join(HERE, ".."))

from catgw import config as config_mod  # noqa: E402
from catgw.server import Gateway  # noqa: E402


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_http(url: str, timeout_s: float = 10) -> None:
    http = urllib3.PoolManager(retries=False)
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        try:
            if http.request("GET", url, timeout=1).status == 200:
                return
        except Exception:  # noqa: BLE001
            pass
        time.sleep(0.05)
    raise TimeoutError(url)


class RunningGateway:
    def __init__(self, cfg):
        self.gw = Gateway(cfg)
        self.endpoint = cfg.listen
        self.http = f"http://127.0.0.1:{cfg.http_port}"
        self.thread = threading.Thread(target=self.gw.run, daemon=True)
        self.thread.start()
        assert self.gw.bound.wait(5)
        wait_http(self.http + "/readyz")

    def stop(self):
        self.gw.stop()
        self.thread.join(timeout=5)


@pytest.fixture
def start_gateway():
    running: list[RunningGateway] = []

    def _start(backends: list[dict], **overrides) -> RunningGateway:
        d = {
            "listen": f"tcp://127.0.0.1:{free_port()}",
            "http_host": "127.0.0.1",
            "http_port": free_port(),
            "backends": backends,
            "workers": 4,
        }
        d.update(overrides)
        g = RunningGateway(config_mod.from_dict(d))
        running.append(g)
        return g

    yield _start
    for g in running:
        g.stop()


@pytest.fixture
def fake_phone():
    import fake_phone as fp

    servers = []

    def _start(port: int | None = None, latency_ms: float = 0):
        port = port or free_port()
        httpd, state = fp.serve(port, latency_ms)
        servers.append(httpd)
        return httpd, state, f"http://127.0.0.1:{port}"

    yield _start
    for s in servers:
        try:
            s.shutdown()
            s.server_close()
        except Exception:  # noqa: BLE001
            pass


@pytest.fixture
def cpp_server():
    """The real phone-npu server built for the host with --fake engine (CI)."""
    binary = os.environ.get("CAT_NPU_SERVER_BIN")
    if not binary:
        pytest.skip("CAT_NPU_SERVER_BIN not set")
    port = free_port()
    p = subprocess.Popen([binary, "--fake", "--host", "127.0.0.1", "--port", str(port)])
    try:
        wait_http(f"http://127.0.0.1:{port}/healthz", 15)
        yield f"http://127.0.0.1:{port}"
    finally:
        p.terminate()
        p.wait(timeout=10)
