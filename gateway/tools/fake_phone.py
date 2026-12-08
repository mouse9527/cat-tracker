#!/usr/bin/env python3
"""Stand-in for cat-npu-server, for gateway tests.

Speaks the same HTTP API (POST /infer, GET /healthz).  Behaviour can be
changed at runtime: POST /control?mode=ok|down|slow|error&latency_ms=N
  ok     normal (cat 0.9 + person 0.6)
  slow   sleep latency_ms before answering
  error  HTTP 500
  down   close the connection without answering

Like a real model, it can be told to see the cat only in one known frame:
State.cat_frame_sha = sha256 of that frame's RGB bytes -> every other input
gets an all-zero (empty) reply.  The last input's hash is kept in
State.last_input_sha so tests can check what actually reached the phone.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

ROWS = [[15, 0.9, 0.375, 0.34375, 0.625, 0.65625], [0, 0.6, 0.078, 0.117, 0.234, 0.195]]


def detections_bytes(rows=ROWS) -> bytes:
    flat = []
    for i in range(20):
        flat.extend(rows[i] if i < len(rows) else [0.0] * 6)
    return struct.pack("<120f", *flat)


class State:
    def __init__(self, latency_ms: float, width: int, height: int):
        self.mode = "ok"
        self.latency_ms = latency_ms
        self.requests = 0
        self.width, self.height = width, height
        self.cat_frame_sha: str | None = None
        self.last_input_sha: str | None = None
        self.lock = threading.Lock()


def make_handler(state: State):
    reply = detections_bytes()
    empty = detections_bytes([])

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def _send(self, code, body: bytes, ctype="application/octet-stream"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _behave(self) -> bool:
            if state.mode == "down":
                self.close_connection = True
                try:
                    self.connection.shutdown(2)
                except OSError:
                    pass
                return False
            if state.mode == "slow" or state.latency_ms:
                time.sleep(state.latency_ms / 1000)
            if state.mode == "error":
                self._send(500, b"injected error\n", "text/plain")
                return False
            return True

        def do_POST(self):  # noqa: N802
            u = urlparse(self.path)
            n = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(n) if n else b""
            if u.path == "/control":
                q = parse_qs(u.query)
                with state.lock:
                    state.mode = q.get("mode", [state.mode])[0]
                    if "latency_ms" in q:
                        state.latency_ms = float(q["latency_ms"][0])
                self._send(200, b"ok\n", "text/plain")
                return
            if u.path != "/infer":
                self._send(404, b"")
                return
            with state.lock:
                state.requests += 1
            if not self._behave():
                return
            if len(body) != state.width * state.height * 3:
                self._send(400, b"bad size\n", "text/plain")
                return
            sha = hashlib.sha256(body).hexdigest()
            state.last_input_sha = sha
            seen = state.cat_frame_sha is None or sha == state.cat_frame_sha
            self._send(200, reply if seen else empty)

        def do_GET(self):  # noqa: N802
            if self.path.startswith("/healthz"):
                if not self._behave():
                    return
                info = {"ok": True, "version": "fake", "infer_ms": 1.0, "npu_p95_ms": 1.0,
                        "requests": state.requests, "battery_level": 80, "cpu_temp_max_c": 40.0}
                self._send(200, json.dumps(info).encode(), "application/json")
            elif self.path.startswith("/stats"):
                self._send(200, json.dumps({"requests": state.requests, "mode": state.mode}).encode(),
                           "application/json")
            else:
                self._send(404, b"")

    return Handler


def serve(port: int, latency_ms: float = 0, width: int = 640, height: int = 640,
          host: str = "127.0.0.1") -> tuple[ThreadingHTTPServer, State]:
    state = State(latency_ms, width, height)
    httpd = ThreadingHTTPServer((host, port), make_handler(state))
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, state


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--latency-ms", type=float, default=0)
    args = ap.parse_args()
    serve(args.port, args.latency_ms, host=args.host)
    print(f"fake phone on {args.host}:{args.port}", flush=True)
    while True:
        time.sleep(3600)


if __name__ == "__main__":
    main()
