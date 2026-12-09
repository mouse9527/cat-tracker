"""Gateway configuration (YAML file + a few environment overrides)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

import yaml


@dataclass
class BackendConfig:
    name: str
    url: str
    weight: float = 1.0
    timeout_ms: int = 80
    max_inflight: int = 2
    token: str = ""


@dataclass
class CpuFallbackConfig:
    enabled: bool = False
    model_path: str = ""
    threads: int = 4
    # Only try the CPU when at least this much of the budget is left
    # (fp32 with 4 threads measured ~88 ms on an ARM64 SBC).
    min_budget_ms: int = 100


@dataclass
class BreakerConfig:
    failure_threshold: int = 2       # consecutive failures that open a backend
    open_seconds: float = 5.0        # cool-down before probing an open backend
    half_open_successes: int = 2     # healthy probes needed to close again
    health_interval_s: float = 2.0   # probe period while closed
    probe_interval_s: float = 1.0    # probe period while open / half-open
    health_timeout_ms: int = 1000


@dataclass
class AlertConfig:
    bark_url: str = ""               # e.g. https://api.day.app/<key>; empty = off
    frigate_silence_s: float = 60.0  # alert if Frigate stops sending requests
    backend_down_s: float = 30.0     # alert if a backend stays open this long
    repeat_s: float = 1800.0         # minimum gap between repeats of one alert
    group: str = "cat-tracker"


@dataclass
class Config:
    listen: str = "tcp://0.0.0.0:5555"
    http_host: str = "0.0.0.0"
    http_port: int = 9100
    model_width: int = 640
    model_height: int = 640
    # Frigate's zmq detector times out after request_timeout_ms (default 200)
    # and then drops the socket and re-handshakes; reply before that, always.
    budget_ms: int = 180
    min_attempt_ms: int = 15         # don't start a backend attempt with less left
    workers: int = 8
    backends: list[BackendConfig] = field(default_factory=list)
    cpu_fallback: CpuFallbackConfig = field(default_factory=CpuFallbackConfig)
    breaker: BreakerConfig = field(default_factory=BreakerConfig)
    alerts: AlertConfig = field(default_factory=AlertConfig)
    log_level: str = "INFO"


def _build(cls, data: dict[str, Any] | None):
    if data is not None and not isinstance(data, dict):
        raise ValueError(f"{cls.__name__}: expected a mapping")
    data = dict(data or {})
    known = tuple(cls.__dataclass_fields__)  # type: ignore[attr-defined]
    # Count unknown keys, never print them: a key is configured text too and
    # may be a misplaced secret (e.g. a token pasted as a key).
    unknown = sum(1 for k in data if k not in known)
    if unknown:
        raise ValueError(f"{cls.__name__}: {unknown} unknown key(s); allowed: {', '.join(known)}")
    return cls(**data)


def from_dict(d: dict[str, Any]) -> Config:
    d = dict(d or {})
    raw_backends = d.pop("backends", None)
    if raw_backends is None:
        raw_backends = []
    if not isinstance(raw_backends, list):
        raise ValueError("backends must be a list")
    backends = [_build(BackendConfig, b) for b in raw_backends]
    cpu = _build(CpuFallbackConfig, d.pop("cpu_fallback", None))
    breaker = _build(BreakerConfig, d.pop("breaker", None))
    alerts = _build(AlertConfig, d.pop("alerts", None))
    cfg = _build(Config, d)
    cfg.backends, cfg.cpu_fallback, cfg.breaker, cfg.alerts = backends, cpu, breaker, alerts
    names = [b.name for b in backends]
    if len(set(names)) != len(names):
        raise ValueError("backend names must be unique")
    if "cpu" in names:
        raise ValueError("backend name 'cpu' is reserved for the CPU fallback")
    return cfg


def load(path: str | None) -> Config:
    data: dict[str, Any] = {}
    if path:
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
    cfg = from_dict(data)
    # Secrets come from the environment (k8s Secret), never from the ConfigMap.
    if os.environ.get("BARK_URL"):
        cfg.alerts.bark_url = os.environ["BARK_URL"]
    token = os.environ.get("CAT_NPU_TOKEN")
    if token:
        for b in cfg.backends:
            b.token = b.token or token
    return cfg
