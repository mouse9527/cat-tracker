"""Backend pool: weighted least-in-flight routing, circuit breakers, health
probes and the CPU fallback, all inside one deadline.

Routing cost (lower wins) for each healthy backend:
    max(latency, timeout_ms * FAST_FRACTION) * (1 + inflight) * (1 + 5 * error_rate) / weight
latency = smoothed latency of recent successes (ewma), or 0 if unknown/stale.

Intent: weight is the preference (phone-a 1.0 > phone-b 0.4, because another adb client
also uses phone-b - maintainer decision 2026-12-08); breakers handle dead phones;
latency only matters once a phone gets genuinely slow, and in-flight load
spreads overflow.  Hence:
  * Latency below half the attempt timeout (40 ms of 80) counts as "fast
    enough" and is treated as equal.  Smaller differences are jitter (Wi-Fi,
    loopback, coarse clocks), and letting them decide made routing flip to
    the low-weight phone and stay there.  A phone only loses its weight
    advantage when its latency approaches its timeout.
  * A latency estimate older than STALE_ESTIMATE_S is forgotten.  A backend
    that is not chosen never gets a fresh measurement, so a single slow spike
    would otherwise keep the preferred phone sidelined forever; forgetting
    makes it get retried within seconds (and re-measured).
  * When a breaker closes again the old estimate is dropped too, so the
    preferred phone takes traffic back at once after an outage.

Breaker per backend:
    closed --(failure_threshold consecutive failures, requests or probes)--> open
    open   --(open_seconds passed and a /healthz probe succeeds)--> half_open
    half_open --(half_open_successes probes in a row)--> closed
    half_open --(probe fails)--> open
Real traffic only goes to closed backends; while a phone is open its requests
go straight to the other phone (or the CPU), without paying a timeout first.
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from .config import BackendConfig, BreakerConfig
from .metrics import Metrics
from .protocol import EMPTY_DETECTIONS

log = logging.getLogger("catgw.pool")

CLOSED, HALF_OPEN, OPEN = "closed", "half_open", "open"
_STATE_VALUE = {CLOSED: 0, HALF_OPEN: 1, OPEN: 2}
FAST_FRACTION = 0.5        # latency below timeout_ms * this counts as equal
STALE_ESTIMATE_S = 5.0     # forget latency not refreshed by a success for this long


class Backend(Protocol):
    name: str

    def infer(self, payload: bytes, timeout_s: float) -> np.ndarray: ...

    def health(self, timeout_s: float) -> dict[str, Any]: ...


@dataclass
class Result:
    detections: np.ndarray
    backend: str | None      # None = nobody answered in time (empty reply)
    attempts: int
    errors: list[str]


class BackendState:
    def __init__(self, backend: Backend, cfg: BackendConfig):
        self.backend = backend
        self.cfg = cfg
        self.name = cfg.name
        self.state = CLOSED
        self.consecutive_failures = 0
        self.opened_at = 0.0
        self.half_open_ok = 0
        self.inflight = 0
        self.ewma_ms: float | None = None
        self.err_rate = 0.0
        self.last_error = ""
        self.last_ok = 0.0
        self.last_health: dict[str, Any] = {}
        self.last_probe = 0.0

    def cost(self, now: float | None = None) -> float:
        now = time.monotonic() if now is None else now
        lat = self.ewma_ms
        if lat is None or now - self.last_ok > STALE_ESTIMATE_S:
            lat = 0.0
        base = max(lat, self.cfg.timeout_ms * FAST_FRACTION)
        return base * (1 + self.inflight) * (1 + 5 * self.err_rate) / max(self.cfg.weight, 1e-3)

    def snapshot(self) -> dict[str, Any]:
        h = self.last_health
        return {
            "name": self.name,
            "url": getattr(self.backend, "url", ""),
            "state": self.state,
            "weight": self.cfg.weight,
            "inflight": self.inflight,
            "ewma_ms": None if self.ewma_ms is None else round(self.ewma_ms, 2),
            "cost": round(self.cost(), 2),
            "error_rate": round(self.err_rate, 3),
            "consecutive_failures": self.consecutive_failures,
            "last_error": self.last_error,
            "last_ok_age_s": None if not self.last_ok else round(time.monotonic() - self.last_ok, 1),
            "health": {k: h.get(k) for k in (
                "version", "uptime_s", "npu_p95_ms", "cpu_temp_max_c", "battery_temp_c",
                "battery_level", "plugged", "wakefulness", "deep_idle") if k in h},
        }


class Pool:
    def __init__(
        self,
        backends: list[tuple[Backend, BackendConfig]],
        breaker: BreakerConfig,
        metrics: Metrics,
        cpu: Backend | None = None,
        cpu_min_budget_ms: int = 100,
        min_attempt_ms: int = 15,
    ):
        self.states = [BackendState(b, c) for b, c in backends]
        self.breaker = breaker
        self.metrics = metrics
        self.cpu = cpu
        self.cpu_min_budget_ms = cpu_min_budget_ms
        self.min_attempt_ms = min_attempt_ms
        self._lock = threading.Lock()
        self._last_served: str | None = None
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self.on_state_change = None  # callback(name, old, new, reason)
        for s in self.states:
            self._publish(s)

    # ---------------------------------------------------------------- routing
    def infer(self, payload: bytes, deadline: float) -> Result:
        tried: set[str] = set()
        errors: list[str] = []
        attempts = 0
        while True:
            remaining_ms = (deadline - time.monotonic()) * 1000
            if remaining_ms < self.min_attempt_ms:
                break
            with self._lock:
                cands = [s for s in self.states
                         if s.state == CLOSED and s.name not in tried
                         and s.inflight < s.cfg.max_inflight]
                if not cands:
                    break
                now = time.monotonic()
                s = min(cands, key=lambda x: x.cost(now))
                s.inflight += 1
            tried.add(s.name)
            attempts += 1
            timeout_s = min(s.cfg.timeout_ms, remaining_ms - 2) / 1000
            self.metrics.backend_inflight.labels(s.name).set(s.inflight)
            t0 = time.perf_counter()
            try:
                det = s.backend.infer(payload, timeout_s)
            except Exception as exc:  # noqa: BLE001 - any failure fails over
                err = f"{type(exc).__name__}: {exc}"
                errors.append(f"{s.name}: {err}")
                self._failure(s, err, source="request")
                continue
            else:
                self._success(s, (time.perf_counter() - t0) * 1000)
                self._served(s.name, errors)
                return Result(det, s.name, attempts, errors)
            finally:
                with self._lock:
                    s.inflight -= 1
                self.metrics.backend_inflight.labels(s.name).set(s.inflight)

        if self.cpu is not None:
            remaining_ms = (deadline - time.monotonic()) * 1000
            if remaining_ms >= self.cpu_min_budget_ms:
                attempts += 1
                t0 = time.monotonic()
                try:
                    det = self.cpu.infer(payload, remaining_ms / 1000)
                    self.metrics.backend_requests.labels("cpu", "ok").inc()
                    self.metrics.backend_seconds.labels("cpu").observe(time.monotonic() - t0)
                    self._served("cpu", errors)
                    return Result(det, "cpu", attempts, errors)
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"cpu: {exc}")
                    self.metrics.backend_requests.labels("cpu", "error").inc()
        self._served(None, errors)
        return Result(EMPTY_DETECTIONS, None, attempts, errors)

    def _served(self, name: str | None, errors: list[str]) -> None:
        with self._lock:
            prev, self._last_served = self._last_served, name
        if prev != name:
            if prev is not None or name is not None:
                self.metrics.backend_switches.inc()
            reason = "; ".join(errors) if errors else "routing"
            log.warning("serving backend switch: %s -> %s (%s)", prev or "none", name or "none",
                        reason)

    @property
    def last_served(self) -> str | None:
        return self._last_served

    # ---------------------------------------------------------------- breaker
    def _success(self, s: BackendState, ms: float) -> None:
        with self._lock:
            s.consecutive_failures = 0
            s.err_rate *= 0.9
            s.ewma_ms = ms if s.ewma_ms is None else 0.8 * s.ewma_ms + 0.2 * ms
            s.last_ok = time.monotonic()
        self.metrics.backend_requests.labels(s.name, "ok").inc()
        self.metrics.backend_seconds.labels(s.name).observe(ms / 1000)
        self.metrics.backend_ewma_ms.labels(s.name).set(s.ewma_ms or 0)

    def _failure(self, s: BackendState, err: str, source: str) -> None:
        change = None
        with self._lock:
            s.consecutive_failures += 1
            s.err_rate = 0.9 * s.err_rate + 0.1
            s.last_error = f"{source}: {err}"
            if s.state == CLOSED and s.consecutive_failures >= self.breaker.failure_threshold:
                change = (s.state, OPEN)
                s.state, s.opened_at, s.half_open_ok = OPEN, time.monotonic(), 0
            elif s.state == HALF_OPEN:
                change = (s.state, OPEN)
                s.state, s.opened_at, s.half_open_ok = OPEN, time.monotonic(), 0
        if source == "request":
            self.metrics.backend_requests.labels(s.name, "error").inc()
        if change:
            self._changed(s, change[0], change[1], s.last_error)

    def _changed(self, s: BackendState, old: str, new: str, reason: str) -> None:
        log.warning("backend %s: %s -> %s (%s)", s.name, old, new, reason)
        self._publish(s)
        cb = self.on_state_change
        if cb:
            try:
                cb(s.name, old, new, reason)
            except Exception:  # noqa: BLE001
                log.exception("state change callback failed")

    def _publish(self, s: BackendState) -> None:
        self.metrics.backend_state.labels(s.name).set(_STATE_VALUE[s.state])

    # ---------------------------------------------------------------- probes
    def probe_once(self, s: BackendState) -> None:
        """One /healthz probe and the breaker transition it implies."""
        s.last_probe = time.monotonic()
        try:
            info = s.backend.health(self.breaker.health_timeout_ms / 1000)
        except Exception as exc:  # noqa: BLE001
            self._failure(s, f"{type(exc).__name__}: {exc}", source="probe")
            return
        s.last_health = info
        for gauge, key in ((self.metrics.backend_temp, "cpu_temp_max_c"),
                           (self.metrics.backend_battery_temp, "battery_temp_c"),
                           (self.metrics.backend_battery, "battery_level"),
                           (self.metrics.backend_npu_ms, "npu_p95_ms")):
            v = info.get(key)
            if isinstance(v, (int, float)):
                gauge.labels(s.name).set(v)
        change = None
        with self._lock:
            if s.state == OPEN:
                s.half_open_ok = 1
                change = (OPEN, HALF_OPEN)
                s.state = HALF_OPEN
            elif s.state == HALF_OPEN:
                s.half_open_ok += 1
            if s.state == HALF_OPEN and s.half_open_ok >= self.breaker.half_open_successes:
                change = (change[0] if change else HALF_OPEN, CLOSED)
                s.state = CLOSED
                s.consecutive_failures = 0
                s.err_rate = 0.0
                s.ewma_ms = None  # forget pre-outage latency; see module docstring
        if change:
            self._changed(s, change[0], change[1], "health probe ok")

    def _due(self, s: BackendState, now: float) -> bool:
        if s.state == CLOSED:
            return now - s.last_probe >= self.breaker.health_interval_s
        if s.state == OPEN and now - s.opened_at < self.breaker.open_seconds:
            return False
        return now - s.last_probe >= self.breaker.probe_interval_s

    def _probe_loop(self, s: BackendState) -> None:
        while not self._stop.is_set():
            if self._due(s, time.monotonic()):
                self.probe_once(s)
            self._stop.wait(0.1)

    def start(self) -> None:
        for s in self.states:
            t = threading.Thread(target=self._probe_loop, args=(s,), name=f"probe-{s.name}",
                                 daemon=True)
            t.start()
            self._threads.append(t)

    def stop(self) -> None:
        self._stop.set()
        for t in self._threads:
            t.join(timeout=2)

    def snapshot(self) -> list[dict[str, Any]]:
        with self._lock:
            return [s.snapshot() for s in self.states]

    def phones_available(self) -> int:
        with self._lock:
            return sum(1 for s in self.states if s.state == CLOSED)
