"""python -m catgw --config gateway.yaml"""
from __future__ import annotations

import argparse
import logging
import signal
import sys
import threading

from . import config as config_mod
from .server import Gateway


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="catgw", description="Frigate zmq detector gateway")
    ap.add_argument("--config", "-c", help="YAML config file")
    ap.add_argument("--listen", help="override listen endpoint, e.g. tcp://0.0.0.0:5555")
    ap.add_argument("--http-port", type=int, help="override status/metrics port")
    args = ap.parse_args(argv)

    cfg = config_mod.load(args.config)
    if args.listen:
        cfg.listen = args.listen
    if args.http_port is not None:
        cfg.http_port = args.http_port
    logging.basicConfig(
        level=getattr(logging, cfg.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if not cfg.backends and not cfg.cpu_fallback.enabled:
        logging.warning("no backends configured: every request will get empty detections")

    gw = Gateway(cfg)

    def _stop(signum, _frame):
        logging.info("signal %s, stopping", signum)
        threading.Thread(target=gw.stop, daemon=True).start()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    gw.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
