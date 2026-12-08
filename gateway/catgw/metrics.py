"""Prometheus metrics (one registry per gateway instance, so tests can run
several gateways in one process)."""
from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

LATENCY_BUCKETS = (0.005, 0.01, 0.02, 0.03, 0.045, 0.06, 0.08, 0.1, 0.13, 0.16, 0.18, 0.2, 0.3)


class Metrics:
    def __init__(self) -> None:
        r = self.registry = CollectorRegistry()
        self.frigate_requests = Counter(
            "catgw_frigate_requests", "Inference requests from Frigate by outcome",
            ["result"], registry=r)  # ok | empty_fallback | deadline | bad_request
        self.handshakes = Counter(
            "catgw_handshakes", "Frigate model handshakes", ["kind"], registry=r)
        self.request_seconds = Histogram(
            "catgw_request_seconds", "Gateway time from request to reply",
            buckets=LATENCY_BUCKETS, registry=r)
        self.last_frigate_request = Gauge(
            "catgw_last_frigate_request_timestamp_seconds",
            "Unix time of the last inference request from Frigate", registry=r)
        self.backend_requests = Counter(
            "catgw_backend_requests", "Backend attempts by outcome",
            ["backend", "result"], registry=r)  # ok | error
        self.backend_seconds = Histogram(
            "catgw_backend_seconds", "Backend attempt latency (successful)",
            ["backend"], buckets=LATENCY_BUCKETS, registry=r)
        self.backend_state = Gauge(
            "catgw_backend_state", "0 closed (healthy), 1 half-open, 2 open",
            ["backend"], registry=r)
        self.backend_inflight = Gauge(
            "catgw_backend_inflight", "In-flight requests", ["backend"], registry=r)
        self.backend_ewma_ms = Gauge(
            "catgw_backend_latency_ewma_ms", "Smoothed latency used for routing",
            ["backend"], registry=r)
        self.backend_switches = Counter(
            "catgw_backend_switches", "Times the serving backend changed", registry=r)
        self.backend_temp = Gauge(
            "catgw_backend_cpu_temp_celsius", "Max CPU zone temperature reported by /healthz",
            ["backend"], registry=r)
        self.backend_battery_temp = Gauge(
            "catgw_backend_battery_temp_celsius", "Battery temperature from /healthz",
            ["backend"], registry=r)
        self.backend_battery = Gauge(
            "catgw_backend_battery_level", "Battery level from /healthz", ["backend"], registry=r)
        self.backend_npu_ms = Gauge(
            "catgw_backend_npu_p95_ms", "On-phone NPU p95 from /healthz", ["backend"], registry=r)
        self.alerts_sent = Counter(
            "catgw_alerts", "Alerts sent", ["key", "result"], registry=r)
