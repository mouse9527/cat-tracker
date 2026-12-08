"""Bark push alerts, rate limited, sent from a background thread.

Only short status text is sent (backend names, durations) - never images or
camera data.  The Bark URL (contains the device key) comes from the BARK_URL
environment variable.
"""
from __future__ import annotations

import logging
import queue
import threading
import time
import urllib.parse

import urllib3

from .metrics import Metrics

log = logging.getLogger("catgw.alerts")


class Alerter:
    def __init__(self, bark_url: str, repeat_s: float, group: str, metrics: Metrics | None = None):
        self.bark_url = bark_url.rstrip("/")
        self.repeat_s = repeat_s
        self.group = group
        self.metrics = metrics
        self._last: dict[str, float] = {}
        self._lock = threading.Lock()
        self._q: queue.Queue[tuple[str, str, str]] = queue.Queue(maxsize=100)
        self._http = urllib3.PoolManager(retries=urllib3.Retry(2, backoff_factor=1))
        self.sent: list[tuple[str, str, str]] = []  # for tests / status
        if self.bark_url:
            threading.Thread(target=self._worker, name="bark", daemon=True).start()

    def notify(self, key: str, title: str, body: str, force: bool = False) -> bool:
        """Queue an alert unless the same key fired within repeat_s."""
        now = time.monotonic()
        with self._lock:
            last = self._last.get(key)
            if not force and last is not None and now - last < self.repeat_s:
                return False
            self._last[key] = now
            self.sent.append((key, title, body))
            del self.sent[:-50]
        log.warning("ALERT [%s] %s: %s", key, title, body)
        if self.bark_url:
            try:
                self._q.put_nowait((key, title, body))
            except queue.Full:
                log.error("alert queue full, dropping %s", key)
        return True

    def fired(self, key: str) -> bool:
        with self._lock:
            return key in self._last

    def reset(self, key: str) -> None:
        with self._lock:
            self._last.pop(key, None)

    def _worker(self) -> None:
        while True:
            key, title, body = self._q.get()
            url = "{}/{}/{}?group={}".format(
                self.bark_url,
                urllib.parse.quote(title, safe=""),
                urllib.parse.quote(body, safe=""),
                urllib.parse.quote(self.group, safe=""),
            )
            result = "ok"
            try:
                r = self._http.request("GET", url, timeout=urllib3.Timeout(total=10))
                if r.status != 200:
                    result = "error"
                    log.error("bark returned HTTP %s for %s", r.status, key)
            except Exception as exc:  # noqa: BLE001
                result = "error"
                log.error("bark send failed for %s: %s", key, exc)
            if self.metrics:
                self.metrics.alerts_sent.labels(key, result).inc()
