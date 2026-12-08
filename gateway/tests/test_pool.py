import time

import numpy as np

from catgw.config import BackendConfig, BreakerConfig
from catgw.metrics import Metrics
from catgw.pool import CLOSED, HALF_OPEN, OPEN, Pool

DET = np.zeros((20, 6), np.float32)
DET[0] = [15, 0.9, 0.1, 0.1, 0.5, 0.5]


class Stub:
    def __init__(self, name, latency_s=0.0, fail=False):
        self.name = name
        self.latency_s = latency_s
        self.fail = fail
        self.healthy = True
        self.calls = 0

    def infer(self, payload, timeout_s):
        self.calls += 1
        if self.latency_s:
            time.sleep(min(self.latency_s, timeout_s))
            if self.latency_s > timeout_s:
                raise TimeoutError("timed out")
        if self.fail:
            raise ConnectionRefusedError("refused")
        return DET

    def health(self, timeout_s):
        if not self.healthy:
            raise ConnectionRefusedError("down")
        return {"ok": True, "cpu_temp_max_c": 40.0}


def make_pool(stubs, weights=None, cpu=None, **breaker):
    weights = weights or [1.0] * len(stubs)
    cfgs = [BackendConfig(name=s.name, url="", weight=w, timeout_ms=80)
            for s, w in zip(stubs, weights)]
    b = BreakerConfig(**breaker)
    return Pool(list(zip(stubs, cfgs)), b, Metrics(), cpu=cpu, cpu_min_budget_ms=50)


def deadline(ms=180):
    return time.monotonic() + ms / 1000


def test_prefers_higher_weight():
    a, b = Stub("phone-a"), Stub("phone-b")
    pool = make_pool([a, b], [1.0, 0.4])
    for _ in range(20):
        assert pool.infer(b"x", deadline()).backend == "phone-a"
    assert b.calls == 0


def test_failover_within_one_request_and_breaker_opens():
    a, b = Stub("phone-a", fail=True), Stub("phone-b")
    pool = make_pool([a, b], [1.0, 0.4], failure_threshold=2)
    r = pool.infer(b"x", deadline())
    assert r.backend == "phone-b" and r.attempts == 2 and r.errors
    pool.infer(b"x", deadline())
    assert pool.states[0].state == OPEN
    calls = a.calls
    for _ in range(5):
        assert pool.infer(b"x", deadline()).backend == "phone-b"
    assert a.calls == calls  # open backend gets no traffic


def test_hanging_backend_stays_within_budget():
    a, b = Stub("phone-a", latency_s=1.0), Stub("phone-b")
    pool = make_pool([a, b], [1.0, 0.4])
    t0 = time.monotonic()
    r = pool.infer(b"x", deadline(180))
    took = time.monotonic() - t0
    assert r.backend == "phone-b"
    assert took < 0.18


def test_all_down_returns_empty_before_deadline():
    a = Stub("phone-a", fail=True)
    pool = make_pool([a])
    t0 = time.monotonic()
    r = pool.infer(b"x", deadline())
    assert r.backend is None and not r.detections.any()
    assert time.monotonic() - t0 < 0.18


def test_cpu_fallback_used_when_phones_unavailable():
    a = Stub("phone-a", fail=True)
    cpu = Stub("cpu")
    pool = make_pool([a], cpu=cpu)
    r = pool.infer(b"x", deadline())
    assert r.backend == "cpu"


def test_probe_recovery_open_half_open_closed():
    a = Stub("phone-a", fail=True)
    pool = make_pool([a], failure_threshold=2, open_seconds=0.0, half_open_successes=2)
    s = pool.states[0]
    pool.infer(b"x", deadline())
    pool.infer(b"x", deadline())
    assert s.state == OPEN
    a.healthy = False
    pool.probe_once(s)
    assert s.state == OPEN
    a.healthy, a.fail = True, False
    pool.probe_once(s)
    assert s.state == HALF_OPEN
    pool.probe_once(s)
    assert s.state == CLOSED
    assert pool.infer(b"x", deadline()).backend == "phone-a"


def test_half_open_failure_reopens():
    a = Stub("phone-a", fail=True)
    pool = make_pool([a], failure_threshold=1, open_seconds=0.0, half_open_successes=3)
    s = pool.states[0]
    pool.infer(b"x", deadline())
    pool.probe_once(s)
    assert s.state == HALF_OPEN
    a.healthy = False
    pool.probe_once(s)
    assert s.state == OPEN


def test_closed_probe_failures_open_without_traffic():
    a, b = Stub("phone-a"), Stub("phone-b")
    pool = make_pool([a, b], failure_threshold=2)
    a.healthy = False
    pool.probe_once(pool.states[0])
    pool.probe_once(pool.states[0])
    assert pool.states[0].state == OPEN


def test_least_inflight_spreads_load():
    a, b = Stub("phone-a"), Stub("phone-b")
    pool = make_pool([a, b], [1.0, 1.0])
    pool.states[0].ewma_ms = pool.states[1].ewma_ms = 10.0
    pool.states[0].inflight = 1
    assert pool.infer(b"x", deadline()).backend == "phone-b"


def test_near_zero_latency_does_not_override_weight():
    """Regression (task): a backend measured at ~0 ms (loopback / coarse
    clock) used to win against an unmeasured higher-weight one forever."""
    a, b = Stub("phone-a"), Stub("phone-b")
    pool = make_pool([a, b], [1.0, 0.4])
    pool.states[1].ewma_ms = 0.0
    assert pool.infer(b"x", deadline()).backend == "phone-a"


def test_recovered_backend_takes_traffic_back():
    """Regression (task): after open -> half_open -> closed the preferred
    phone must get traffic again, even if it was slower before the outage."""
    a, b = Stub("phone-a", fail=True), Stub("phone-b")
    pool = make_pool([a, b], [1.0, 0.4], failure_threshold=2, open_seconds=0.0,
                     half_open_successes=2)
    sa = pool.states[0]
    pool.infer(b"x", deadline())
    pool.infer(b"x", deadline())
    assert sa.state == OPEN
    sa.ewma_ms = 60.0                     # pretend it was slow before the outage
    for _ in range(10):
        assert pool.infer(b"x", deadline()).backend == "phone-b"
    pool.states[1].ewma_ms = 5.0
    a.fail = False
    pool.probe_once(sa)
    pool.probe_once(sa)
    assert sa.state == CLOSED and sa.err_rate == 0.0 and sa.ewma_ms is None
    assert pool.infer(b"x", deadline()).backend == "phone-a"


def test_jitter_below_half_timeout_keeps_preferred_phone():
    """Regression (task, a build PC): phone-a ~43 ms vs phone-b ~20 ms on a slow
    loopback flipped routing to phone-b.  Both are 'fast enough' (< 40 ms of an
    80 ms timeout band), so weight decides - even with one request in flight."""
    a, b = Stub("phone-a"), Stub("phone-b")
    pool = make_pool([a, b], [1.0, 0.4])
    now = time.monotonic()
    sa, sb = pool.states
    sa.ewma_ms, sa.last_ok = 43.0, now
    sb.ewma_ms, sb.last_ok = 20.0, now
    assert sa.cost(now) < sb.cost(now)
    sa.inflight = 1
    assert sa.cost(now) < sb.cost(now)
    sa.inflight = 0
    assert pool.infer(b"x", deadline()).backend == "phone-a"


def test_genuinely_slow_preferred_phone_yields_while_fresh():
    a, b = Stub("phone-a"), Stub("phone-b")
    pool = make_pool([a, b], [1.0, 0.4])
    now = time.monotonic()
    sa, sb = pool.states
    sa.ewma_ms, sa.last_ok = 120.0, now   # slow, freshly measured
    sb.ewma_ms, sb.last_ok = 20.0, now
    assert sb.cost(now) < sa.cost(now)


def test_stale_latency_estimate_is_forgotten():
    a, b = Stub("phone-a"), Stub("phone-b")
    pool = make_pool([a, b], [1.0, 0.4])
    sa, sb = pool.states
    now = time.monotonic()
    sa.ewma_ms, sa.last_ok = 120.0, now - 10   # slow spike long ago, never re-measured
    sb.ewma_ms, sb.last_ok = 20.0, now
    assert pool.infer(b"x", deadline()).backend == "phone-a"
