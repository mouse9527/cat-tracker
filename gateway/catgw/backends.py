"""Inference backends: phone NPU services (HTTP) and the CPU fallback (ORT)."""
from __future__ import annotations

import json
import threading
from typing import Any

import numpy as np
import urllib3

from .protocol import decode_detections
from .yolo import postprocess


class BackendError(RuntimeError):
    pass


class PhoneBackend:
    """Client for phone-npu's cat-npu-server (POST /infer, GET /healthz)."""

    kind = "phone"

    def __init__(self, name: str, url: str, token: str = "", pool_size: int = 4):
        self.name = name
        self.url = url.rstrip("/")
        self.headers = {"Content-Type": "application/octet-stream"}
        if token:
            self.headers["X-Cat-Npu-Token"] = token
        # Keep-alive connections; retries off - the pool decides what to retry.
        self.http = urllib3.PoolManager(num_pools=2, maxsize=pool_size, block=False, retries=False)

    def infer(self, payload: bytes, timeout_s: float) -> np.ndarray:
        try:
            r = self.http.request(
                "POST",
                self.url + "/infer",
                body=payload,
                headers=self.headers,
                timeout=urllib3.Timeout(total=timeout_s),
                preload_content=True,
            )
        except (urllib3.exceptions.HTTPError, OSError) as exc:
            raise BackendError(f"{type(exc).__name__}: {exc}") from exc
        if r.status != 200:
            raise BackendError(f"HTTP {r.status}: {r.data[:200]!r}")
        try:
            return decode_detections(r.data)
        except ValueError as exc:
            raise BackendError(str(exc)) from exc

    def health(self, timeout_s: float) -> dict[str, Any]:
        try:
            r = self.http.request(
                "GET",
                self.url + "/healthz",
                headers=self.headers,
                timeout=urllib3.Timeout(total=timeout_s),
            )
        except (urllib3.exceptions.HTTPError, OSError) as exc:
            raise BackendError(f"{type(exc).__name__}: {exc}") from exc
        try:
            info = json.loads(r.data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise BackendError(f"bad /healthz body (HTTP {r.status})") from exc
        if r.status != 200 or not info.get("ok"):
            raise BackendError(f"unhealthy (HTTP {r.status}): {info.get('last_error', '')}")
        return info


class CpuBackend:
    """ONNX Runtime CPU fallback.

    maintainer decision 2026-12-08: CPU fallback has lower priority.  The interface
    is wired into the pool; enabling it needs an ONNX export of the same model
    (cpu_fallback.model_path) and a CPU benchmark that has not been done yet.
    """

    kind = "cpu"

    def __init__(self, model_path: str, threads: int, width: int, height: int):
        import onnxruntime as ort  # optional dependency: pip install .[cpu]

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(model_path, so, providers=["CPUExecutionProvider"])
        inp = self.sess.get_inputs()[0]
        self.input_name = inp.name
        self.nchw = len(inp.shape) == 4 and inp.shape[1] == 3
        self.width, self.height = width, height
        self.name = "cpu"
        self._lock = threading.Lock()

    def infer(self, payload: bytes, timeout_s: float) -> np.ndarray:  # noqa: ARG002
        img = np.frombuffer(payload, np.uint8).reshape(self.height, self.width, 3)
        x = img.astype(np.float32) / 255.0
        if self.nchw:
            x = np.transpose(x, (2, 0, 1))
        with self._lock:
            outs = self.sess.run(None, {self.input_name: x[None]})
        return postprocess(outs, self.width, self.height)

    def health(self, timeout_s: float) -> dict[str, Any]:
        self.infer(bytes(self.width * self.height * 3), timeout_s)
        return {"ok": True}
