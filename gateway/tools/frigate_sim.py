#!/usr/bin/env python3
"""Protocol conformance client: behaves like Frigate's zmq detector.

Re-implements the client side of frigate/detectors/plugins/zmq_ipc.py
(v0.18.4): REQ socket, RCVTIMEO/SNDTIMEO = request_timeout_ms (200),
LINGER 0, model handshake with a 30 s timeout, [header, tensor] requests,
and on any timeout / ZMQ error: count it, recreate the socket and
re-handshake - exactly what Frigate does (and what costs it detections).

Exit status 0 only if there were no timeouts, no protocol errors and (with
--expect-class) every reply contained that class.

  python tools/frigate_sim.py --endpoint tcp://127.0.0.1:5555 -n 1000 --expect-class 15
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import zmq


@dataclass
class SimStats:
    requests: int = 0
    ok: int = 0
    empty: int = 0
    timeouts: int = 0
    protocol_errors: int = 0
    missing_class: int = 0
    handshakes: int = 0
    handshake_failures: int = 0
    latencies_ms: list[float] = field(default_factory=list)
    error_samples: list[str] = field(default_factory=list)

    def percentile(self, p: float) -> float | None:
        if not self.latencies_ms:
            return None
        return float(np.percentile(np.array(self.latencies_ms), p))

    def summary(self) -> dict:
        d = asdict(self)
        d.pop("latencies_ms")
        for p in (50, 95, 99):
            v = self.percentile(p)
            d[f"p{p}_ms"] = None if v is None else round(v, 2)
        d["max_ms"] = round(max(self.latencies_ms), 2) if self.latencies_ms else None
        return d

    def passed(self, expect_class: int | None) -> bool:
        if self.timeouts or self.protocol_errors or self.handshake_failures:
            return False
        if expect_class is not None and self.missing_class:
            return False
        return self.requests > 0


class FrigateLikeClient:
    def __init__(self, endpoint: str, model_name: str, timeout_ms: int = 200):
        self.endpoint = endpoint
        self.model_name = model_name
        self.timeout_ms = timeout_ms
        self.ctx = zmq.Context()
        self.sock: zmq.Socket | None = None
        self.model_ready = False
        self._create_socket()

    def _create_socket(self) -> None:
        if self.sock is not None:
            try:
                self.sock.close(linger=0)
            except Exception:  # noqa: BLE001
                pass
        self.sock = self.ctx.socket(zmq.REQ)
        self.sock.setsockopt(zmq.RCVTIMEO, self.timeout_ms)
        self.sock.setsockopt(zmq.SNDTIMEO, self.timeout_ms)
        self.sock.setsockopt(zmq.LINGER, 0)
        self.sock.connect(self.endpoint)

    def handshake(self) -> bool:
        assert self.sock is not None
        try:
            self.sock.send_multipart([json.dumps(
                {"model_request": True, "model_name": self.model_name}).encode()])
            self.sock.setsockopt(zmq.RCVTIMEO, 30000)
            try:
                frames = self.sock.recv_multipart()
            finally:
                self.sock.setsockopt(zmq.RCVTIMEO, self.timeout_ms)
            if len(frames) != 1:
                return False
            resp = json.loads(frames[0].decode())
            self.model_ready = bool(resp.get("model_available") and resp.get("model_loaded"))
            return self.model_ready
        except Exception:  # noqa: BLE001
            self.model_ready = False
            return False

    def reset(self) -> None:
        self._create_socket()

    def close(self) -> None:
        if self.sock is not None:
            self.sock.close(linger=0)
        self.ctx.term()


def validate(frames: list[bytes]) -> np.ndarray:
    """Same decoding as Frigate, plus the invariants Frigate silently relies on."""
    if len(frames) == 1:
        if len(frames[0]) != 480:
            raise ValueError(f"single frame of {len(frames[0])} bytes (Frigate wants 480)")
        det = np.frombuffer(frames[0], dtype=np.float32).reshape(20, 6)
    elif len(frames) >= 2:
        header = json.loads(frames[0].decode())
        det = np.frombuffer(frames[1], dtype=np.dtype(header.get("dtype", "float32"))).reshape(
            tuple(header.get("shape", [])))
        if det.shape != (20, 6):
            raise ValueError(f"shape {det.shape}")
    else:
        raise ValueError("empty reply")
    if not np.all(np.isfinite(det)):
        raise ValueError("non-finite values")
    live = det[det[:, 1] > 0]
    if len(live):
        if np.any(np.diff(det[: len(live), 1]) > 1e-6):
            raise ValueError("scores not sorted descending")
        if np.any(det[len(live):, 1] > 0):
            raise ValueError("non-zero rows after a zero row")
        cls = live[:, 0]
        if np.any(cls != np.round(cls)) or np.any(cls < 0) or np.any(cls >= 80):
            raise ValueError(f"bad class ids {cls}")
        box = live[:, 2:]
        if np.any(box < 0) or np.any(box > 1):
            raise ValueError("box coordinates outside 0..1")
        if np.any(box[:, 0] > box[:, 2]) or np.any(box[:, 1] > box[:, 3]):
            raise ValueError("inverted box")
    return det


def make_tensor(width: int, height: int, dtype: str, layout: str, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    t = img if layout == "nhwc" else np.transpose(img, (2, 0, 1))
    t = t[None]
    if dtype == "float32":
        t = t.astype(np.float32) / 255.0
    return np.ascontiguousarray(t)


def run_sim(endpoint: str, n: int | None = 1000, duration_s: float | None = None,
            width: int = 640, height: int = 640, dtype: str = "uint8", layout: str = "nhwc",
            timeout_ms: int = 200, interval_ms: float = 0, expect_class: int | None = None,
            model_name: str = "yolov8n.onnx", on_result=None) -> SimStats:
    st = SimStats()
    client = FrigateLikeClient(endpoint, model_name, timeout_ms)
    st.handshakes += 1
    if not client.handshake():
        st.handshake_failures += 1
    tensor = make_tensor(width, height, dtype, layout)
    header = json.dumps({"shape": list(tensor.shape), "dtype": tensor.dtype.name,
                         "model_type": "yologeneric"}).encode()
    payload = tensor.tobytes(order="C")
    t_end = time.monotonic() + duration_s if duration_s else None
    try:
        while True:
            if n is not None and st.requests >= n:
                break
            if t_end is not None and time.monotonic() >= t_end:
                break
            st.requests += 1
            t0 = time.monotonic()
            result = "ok"
            try:
                if not client.model_ready:
                    raise RuntimeError("model not ready")
                client.sock.send_multipart([header, payload])
                frames = client.sock.recv_multipart()
                ms = (time.monotonic() - t0) * 1000
                st.latencies_ms.append(ms)
                det = validate(frames)
                if not np.any(det[:, 1] > 0):
                    st.empty += 1
                    result = "empty"
                else:
                    st.ok += 1
                if expect_class is not None and not np.any(
                        (det[:, 0] == expect_class) & (det[:, 1] > 0)):
                    st.missing_class += 1
            except zmq.Again:
                st.timeouts += 1
                result = "timeout"
                client.reset()
                st.handshakes += 1
                if not client.handshake():
                    st.handshake_failures += 1
            except zmq.ZMQError as exc:
                st.protocol_errors += 1
                result = "error"
                st.error_samples = (st.error_samples + [f"zmq: {exc}"])[-10:]
                client.reset()
                st.handshakes += 1
                if not client.handshake():
                    st.handshake_failures += 1
            except Exception as exc:  # noqa: BLE001
                st.protocol_errors += 1
                result = "error"
                st.error_samples = (st.error_samples + [str(exc)])[-10:]
            if on_result:
                on_result(st.requests, result, (time.monotonic() - t0) * 1000)
            if interval_ms:
                time.sleep(max(0.0, interval_ms / 1000 - (time.monotonic() - t0)))
    finally:
        client.close()
    return st


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--endpoint", default="tcp://127.0.0.1:5555")
    ap.add_argument("-n", "--requests", type=int, default=1000)
    ap.add_argument("--duration-s", type=float, help="run for this long instead of -n requests")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=640)
    ap.add_argument("--dtype", choices=["uint8", "float32"], default="uint8")
    ap.add_argument("--layout", choices=["nhwc", "nchw"], default="nhwc")
    ap.add_argument("--timeout-ms", type=int, default=200, help="Frigate request_timeout_ms")
    ap.add_argument("--interval-ms", type=float, default=0, help="e.g. 200 for 5 fps")
    ap.add_argument("--expect-class", type=int, help="require this class id in every reply")
    ap.add_argument("--json", help="write the summary here")
    args = ap.parse_args()

    st = run_sim(args.endpoint, None if args.duration_s else args.requests, args.duration_s,
                 args.width, args.height, args.dtype, args.layout, args.timeout_ms,
                 args.interval_ms, args.expect_class)
    summary = st.summary()
    summary["passed"] = st.passed(args.expect_class)
    print(json.dumps(summary, indent=2))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
