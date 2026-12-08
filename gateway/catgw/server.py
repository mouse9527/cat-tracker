"""The gateway process: Frigate-facing ZMQ ROUTER, worker threads, deadline
enforcement, status HTTP server and alert monitor.

Why ROUTER and not REP: Frigate abandons its REQ socket after a timeout and
connects a new one (new identity).  A ROUTER can keep serving the new socket
while a late reply for the old one is silently dropped, and it allows several
Frigate detectors to share one gateway.
"""
from __future__ import annotations

import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import zmq
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from .alerts import Alerter
from .backends import CpuBackend, PhoneBackend
from .config import Config
from .metrics import Metrics
from .pool import CLOSED, OPEN, Pool
from .protocol import (
    EMPTY_DETECTIONS,
    InferRequest,
    ModelData,
    ModelRequest,
    ProtocolError,
    encode_detections,
    model_available_reply,
    model_saved_reply,
    parse_request,
    to_model_input,
)

log = logging.getLogger("catgw")

EMPTY_REPLY = encode_detections(EMPTY_DETECTIONS)
REPLY_ENDPOINT = "inproc://catgw-replies"


# Frigate's zmq detector only (re)handshakes inside a request that timed out
# or failed.  If its very first handshake fails - Frigate (or its detector
# process) started while the gateway was not reachable - it returns zero
# detections for every frame without sending anything, and never recovers by
# itself.  See gateway/README.md "Start order and recovery".
FRIGATE_RESTART_HINT = ("If Frigate (or its detector) started while the gateway was down, it "
                        "stays at zero detections without sending requests: restart Frigate "
                        "now that the gateway is up. Otherwise check Frigate's zmq endpoint "
                        "and the cameras.")


class Gateway:
    def __init__(self, cfg: Config, pool: Pool | None = None):
        self.cfg = cfg
        self.metrics = Metrics()
        self.alerter = Alerter(cfg.alerts.bark_url, cfg.alerts.repeat_s, cfg.alerts.group,
                               self.metrics)
        if pool is None:
            pool = self._build_pool()
        self.pool = pool
        self.pool.on_state_change = self._on_backend_change
        self.ctx = zmq.Context()
        self._stop = threading.Event()
        self._tls = threading.local()
        self._seq = 0
        self.heartbeat = time.monotonic()
        self.last_frigate_request = 0.0      # wall clock, 0 = never
        self.ready_at = 0.0                  # wall clock when the ZMQ endpoint was bound
        self.monitor_interval_s = 5.0
        self._silent_alerted = False
        self.frigate_handshakes = 0
        self.bound = threading.Event()
        self._httpd: ThreadingHTTPServer | None = None
        self._open_since: dict[str, float] = {}

    def _build_pool(self) -> Pool:
        backends = [(PhoneBackend(b.name, b.url, b.token, pool_size=b.max_inflight + 2), b)
                    for b in self.cfg.backends]
        cpu = None
        if self.cfg.cpu_fallback.enabled:
            cpu = CpuBackend(self.cfg.cpu_fallback.model_path, self.cfg.cpu_fallback.threads,
                             self.cfg.model_width, self.cfg.model_height)
        return Pool(backends, self.cfg.breaker, self.metrics, cpu=cpu,
                    cpu_min_budget_ms=self.cfg.cpu_fallback.min_budget_ms,
                    min_attempt_ms=self.cfg.min_attempt_ms)

    # ------------------------------------------------------------ zmq loop
    def _reply_socket(self) -> zmq.Socket:
        s = getattr(self._tls, "push", None)
        if s is None:
            s = self.ctx.socket(zmq.PUSH)
            s.setsockopt(zmq.LINGER, 0)
            s.connect(REPLY_ENDPOINT)
            self._tls.push = s
        return s

    def _work(self, req_id: bytes, req: InferRequest, deadline: float, t_recv: float) -> None:
        try:
            payload = to_model_input(req.tensor, self.cfg.model_width, self.cfg.model_height)
        except ProtocolError as exc:
            log.error("bad inference tensor: %s", exc)
            self.metrics.frigate_requests.labels("bad_request").inc()
            self._reply_socket().send_multipart([req_id, EMPTY_REPLY])
            return
        try:
            res = self.pool.infer(payload, deadline)
            reply = encode_detections(res.detections)
            outcome = "ok" if res.backend else "empty_fallback"
        except Exception:  # noqa: BLE001 - never leave Frigate without a reply
            log.exception("inference failed")
            reply, outcome = EMPTY_REPLY, "empty_fallback"
        if time.monotonic() <= deadline:
            self.metrics.frigate_requests.labels(outcome).inc()
            self.metrics.request_seconds.observe(time.monotonic() - t_recv)
        self._reply_socket().send_multipart([req_id, reply])

    def serve_forever(self) -> None:
        front = self.ctx.socket(zmq.ROUTER)
        front.setsockopt(zmq.LINGER, 0)
        front.bind(self.cfg.listen)
        replies = self.ctx.socket(zmq.PULL)
        replies.setsockopt(zmq.LINGER, 0)
        replies.bind(REPLY_ENDPOINT)
        self.ready_at = time.time()
        self.bound.set()
        poller = zmq.Poller()
        poller.register(front, zmq.POLLIN)
        poller.register(replies, zmq.POLLIN)
        pending: dict[bytes, tuple[bytes, float]] = {}  # req_id -> (identity, deadline)
        executor = ThreadPoolExecutor(self.cfg.workers, thread_name_prefix="infer")
        budget_s = self.cfg.budget_ms / 1000
        log.info("listening for Frigate on %s (budget %d ms)", self.cfg.listen, self.cfg.budget_ms)
        try:
            while not self._stop.is_set():
                now = time.monotonic()
                self.heartbeat = now
                wait_ms = 100
                if pending:
                    nearest = min(d for _, d in pending.values())
                    wait_ms = max(0, min(wait_ms, int((nearest - now) * 1000) + 1))
                events = dict(poller.poll(wait_ms))

                if front in events:
                    while True:
                        try:
                            frames = front.recv_multipart(zmq.NOBLOCK, copy=True)
                        except zmq.Again:
                            break
                        t_recv = time.monotonic()
                        self._on_frame(front, frames, pending, executor, t_recv + budget_s, t_recv)

                if replies in events:
                    while True:
                        try:
                            req_id, body = replies.recv_multipart(zmq.NOBLOCK)
                        except zmq.Again:
                            break
                        entry = pending.pop(req_id, None)
                        if entry is not None:
                            front.send_multipart([entry[0], b"", body])

                # Deadline guard: whatever the backends are doing, Frigate gets
                # an (empty) answer before its own timeout.
                now = time.monotonic()
                for req_id in [k for k, (_, d) in pending.items() if d <= now]:
                    ident, _ = pending.pop(req_id)
                    front.send_multipart([ident, b"", EMPTY_REPLY])
                    self.metrics.frigate_requests.labels("deadline").inc()
                    self.metrics.request_seconds.observe(budget_s)
                    log.warning("request %s hit the %d ms budget; sent empty detections",
                                req_id.hex(), self.cfg.budget_ms)
        finally:
            executor.shutdown(wait=False, cancel_futures=True)
            front.close(0)
            replies.close(0)

    def _on_frame(self, front, frames, pending, executor, deadline, t_recv) -> None:
        if len(frames) < 3 or frames[1] != b"":
            log.warning("ignoring message without REQ envelope (%d frames)", len(frames))
            return
        ident, body = frames[0], frames[2:]
        try:
            req = parse_request(body)
        except ProtocolError as exc:
            log.error("bad request from Frigate: %s", exc)
            self.metrics.frigate_requests.labels("bad_request").inc()
            front.send_multipart([ident, b"", EMPTY_REPLY])
            return
        if isinstance(req, ModelRequest):
            self.frigate_handshakes += 1
            self.metrics.handshakes.labels("model_request").inc()
            log.info("Frigate handshake (model %r)", req.model_name)
            front.send_multipart([ident, b"", model_available_reply()])
            return
        if isinstance(req, ModelData):
            self.metrics.handshakes.labels("model_data").inc()
            log.info("Frigate sent model %r (%d bytes); ignored, backends own the model",
                     req.model_name, req.size)
            front.send_multipart([ident, b"", model_saved_reply()])
            return
        self.last_frigate_request = time.time()
        self.metrics.last_frigate_request.set(self.last_frigate_request)
        self._seq += 1
        req_id = self._seq.to_bytes(8, "big")
        pending[req_id] = (ident, deadline)
        executor.submit(self._work, req_id, req, deadline, t_recv)

    # ------------------------------------------------------------ monitoring
    def _on_backend_change(self, name: str, old: str, new: str, reason: str) -> None:
        now = time.monotonic()
        if new == OPEN:
            self._open_since.setdefault(name, now)
            if self.pool.phones_available() == 0:
                fallback = "CPU" if self.pool.cpu is not None else "empty detections"
                self.alerter.notify("all-phones-down", "cat-tracker: all phone backends down",
                                    f"{name} failed ({reason}); serving {fallback}")
        elif new == CLOSED:
            since = self._open_since.pop(name, None)
            if since is not None and self.alerter.fired(f"backend-down:{name}"):
                self.alerter.notify(f"backend-up:{name}", f"cat-tracker: {name} recovered",
                                    f"down for {now - since:.0f}s", force=True)
                self.alerter.reset(f"backend-down:{name}")
            self.alerter.reset("all-phones-down")

    def check_frigate_silence(self, now: float | None = None) -> None:
        """Alert when no inference request arrived for frigate_silence_s.

        The clock starts when the gateway is ready, not at the first request:
        a Frigate pointed at the wrong endpoint, or one that only completes the
        model handshake, never sends an inference request and must alert too.
        """
        if not self.ready_at:
            return
        now = time.time() if now is None else now
        limit = self.cfg.alerts.frigate_silence_s
        last = self.last_frigate_request
        age = now - (last or self.ready_at)
        if age >= limit and not self._silent_alerted:
            if last:
                body = f"last detection request {age:.0f}s ago. "
            else:
                body = (f"no detection request since the gateway started {age:.0f}s ago "
                        f"(model handshakes: {self.frigate_handshakes}). ")
            body += FRIGATE_RESTART_HINT
            self._silent_alerted = self.alerter.notify(
                "frigate-silent", "cat-tracker: no requests from Frigate", body)
        elif age < limit and self._silent_alerted:
            self._silent_alerted = False
            self.alerter.reset("frigate-silent")
            self.alerter.notify("frigate-resumed", "cat-tracker: Frigate requests resumed",
                                "detection requests are arriving again", force=True)

    def _monitor_loop(self) -> None:
        a = self.cfg.alerts
        while not self._stop.wait(self.monitor_interval_s):
            now = time.monotonic()
            for name, since in list(self._open_since.items()):
                if now - since >= a.backend_down_s:
                    self.alerter.notify(f"backend-down:{name}", f"cat-tracker: {name} down",
                                        f"backend open for {now - since:.0f}s; "
                                        f"other backends serving")
            self.check_frigate_silence()

    def status(self) -> dict:
        last = self.last_frigate_request
        return {
            "listen": self.cfg.listen,
            "budget_ms": self.cfg.budget_ms,
            "serving": self.pool.last_served,
            "last_frigate_request_age_s": None if not last else round(time.time() - last, 1),
            "ready_age_s": None if not self.ready_at else round(time.time() - self.ready_at, 1),
            "frigate_handshakes": self.frigate_handshakes,
            "backends": self.pool.snapshot(),
            "cpu_fallback": self.pool.cpu is not None,
            "recent_alerts": [{"key": k, "title": t} for k, t, _ in self.alerter.sent[-10:]],
        }

    def _start_http(self) -> None:
        gw = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # quiet
                pass

            def _send(self, code: int, body: bytes, ctype: str) -> None:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):  # noqa: N802
                if self.path == "/metrics":
                    self._send(200, generate_latest(gw.metrics.registry), CONTENT_TYPE_LATEST)
                elif self.path == "/livez":
                    # Liveness of the gateway itself only; Frigate silence is
                    # alerted, not a reason to restart the gateway.
                    ok = time.monotonic() - gw.heartbeat < 5
                    self._send(200 if ok else 500, b"ok\n" if ok else b"stuck\n", "text/plain")
                elif self.path == "/readyz":
                    ok = gw.bound.is_set()
                    self._send(200 if ok else 503, b"ready\n" if ok else b"starting\n",
                               "text/plain")
                elif self.path == "/status":
                    self._send(200, json.dumps(gw.status(), indent=2).encode(), "application/json")
                else:
                    self._send(404, b"not found\n", "text/plain")

        self._httpd = ThreadingHTTPServer((self.cfg.http_host, self.cfg.http_port), Handler)
        self._httpd.daemon_threads = True
        threading.Thread(target=self._httpd.serve_forever, name="http", daemon=True).start()
        log.info("status/metrics on http://%s:%d", self.cfg.http_host, self.cfg.http_port)

    def run(self) -> None:
        self._start_http()
        self.pool.start()
        threading.Thread(target=self._monitor_loop, name="monitor", daemon=True).start()
        self.serve_forever()

    def stop(self) -> None:
        self._stop.set()
        self.pool.stop()
        if self._httpd:
            self._httpd.shutdown()
