"""Phone service supervisor: deploy / start / stop / watch cat-npu-server on
the phones through the adb connections that the `<namespace>/adb-*` pods already
hold (`kubectl exec ... -- adb -s <serial> ...`).

Scope (maintainer authorisation, task decisions 4/5/7): files only under
/data/local/tmp/cat-npu/, shell user, and only this service's own process is
ever signalled - identified by its pidfile AND /proc/<pid>/exe pointing at our
binary.  No su, no settings, no pkill by name.

  python -m catgw.supervisor -c supervisor.yaml deploy  --phone phone-a --bundle dist/cat-npu-bundle --model yolov8n.bin
  python -m catgw.supervisor -c supervisor.yaml start   --phone phone-a
  python -m catgw.supervisor -c supervisor.yaml status
  python -m catgw.supervisor -c supervisor.yaml watch            # long-running
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass, field
from typing import Any

import urllib3
import yaml

from .alerts import Alerter

log = logging.getLogger("catgw.supervisor")

BINARY = "cat-npu-server"
SAFE_NAME = re.compile(r"^[A-Za-z0-9._-]+$")


@dataclass
class PhoneConfig:
    name: str
    target: str                 # e.g. deploy/adb-phone-a
    adb_serial: str             # e.g. phone-a.example:7001
    url: str                    # e.g. http://phone-a.example:8080
    namespace: str = "phones"


@dataclass
class WatchConfig:
    interval_s: float = 10.0
    failures_before_restart: int = 3
    min_restart_gap_s: float = 60.0


@dataclass
class SupervisorConfig:
    phones: list[PhoneConfig]
    kubectl: list[str] = field(default_factory=lambda: ["kubectl"])
    remote_dir: str = "/data/local/tmp/cat-npu"
    port: int = 18080
    model_file: str = "model.bin"
    server_args: list[str] = field(default_factory=list)
    bundle_dir: str = ""        # used by `watch` to redeploy missing files
    watch: WatchConfig = field(default_factory=WatchConfig)
    bark_url: str = ""
    command_timeout_s: float = 60.0


def load_config(path: str) -> SupervisorConfig:
    with open(path, encoding="utf-8") as f:
        d = yaml.safe_load(f) or {}
    phones = [PhoneConfig(**p) for p in d.pop("phones", [])]
    watch = WatchConfig(**(d.pop("watch", None) or {}))
    cfg = SupervisorConfig(phones=phones, watch=watch, **d)
    if os.environ.get("BARK_URL"):
        cfg.bark_url = os.environ["BARK_URL"]
    if not cfg.remote_dir.startswith("/data/local/tmp/") or ".." in cfg.remote_dir:
        raise ValueError("remote_dir must stay under /data/local/tmp/")
    if not SAFE_NAME.match(cfg.model_file):
        raise ValueError("model_file must be a plain file name")
    return cfg


class AdbError(RuntimeError):
    pass


class Phone:
    def __init__(self, cfg: SupervisorConfig, pc: PhoneConfig):
        self.cfg = cfg
        self.pc = pc
        self.dir = cfg.remote_dir.rstrip("/")
        self.http = urllib3.PoolManager(retries=False)

    # ------------------------------------------------------------- adb plumbing
    def _adb(self, *adb_args: str, stdin: bytes | None = None, timeout: float | None = None) -> str:
        cmd = [*self.cfg.kubectl, "-n", self.pc.namespace, "exec", "-i", self.pc.target, "--",
               "adb", "-s", self.pc.adb_serial, *adb_args]
        log.info("[%s] adb %s", self.pc.name, " ".join(adb_args)[:300])
        try:
            p = subprocess.run(cmd, input=stdin, capture_output=True,
                               timeout=timeout or self.cfg.command_timeout_s)
        except subprocess.TimeoutExpired as exc:
            raise AdbError(f"adb command timed out: {adb_args[:2]}") from exc
        out = p.stdout.decode("utf-8", "replace")
        if p.returncode != 0:
            raise AdbError(f"adb failed rc={p.returncode}: {p.stderr.decode('utf-8', 'replace')[-500:]}")
        return out

    def shell(self, script: str, timeout: float | None = None) -> str:
        return self._adb("shell", script, timeout=timeout)

    def path(self, name: str) -> str:
        if not SAFE_NAME.match(name):
            raise ValueError(f"unsafe remote file name {name!r}")
        return f"{self.dir}/{name}"

    # ------------------------------------------------------------- operations
    def remote_sha256(self) -> dict[str, str]:
        out = self.shell(f"mkdir -p {shlex.quote(self.dir)} && cd {shlex.quote(self.dir)} && "
                         "for f in *; do [ -f \"$f\" ] && sha256sum \"$f\"; done; true")
        sums: dict[str, str] = {}
        for line in out.splitlines():
            parts = line.split()
            if len(parts) == 2:
                sums[os.path.basename(parts[1])] = parts[0]
        return sums

    def deploy(self, files: dict[str, str]) -> list[str]:
        """files: remote name -> local path.  Pushes only changed files."""
        remote = self.remote_sha256()
        pushed = []
        for name, local in sorted(files.items()):
            with open(local, "rb") as f:
                data = f.read()
            digest = hashlib.sha256(data).hexdigest()
            if remote.get(name) == digest:
                log.info("[%s] %s up to date", self.pc.name, name)
                continue
            tmp = self.path(f".{name}.tmp")
            self._adb("exec-in", f"cat > {shlex.quote(tmp)}", stdin=data, timeout=600)
            got = self.shell(f"sha256sum {shlex.quote(tmp)}").split()
            if not got or got[0] != digest:
                self.shell(f"rm -f {shlex.quote(tmp)}")
                raise AdbError(f"checksum mismatch after pushing {name}")
            mode = "755" if name == BINARY else "644"
            self.shell(f"chmod {mode} {shlex.quote(tmp)} && mv -f {shlex.quote(tmp)} "
                       f"{shlex.quote(self.path(name))}")
            pushed.append(name)
            log.info("[%s] pushed %s (%d bytes, sha256 %s)", self.pc.name, name, len(data),
                     digest[:12])
        return pushed

    def _pid_check_script(self) -> str:
        exe = shlex.quote(self.path(BINARY))
        pidfile = shlex.quote(self.path("server.pid"))
        return (f"pid=$(cat {pidfile} 2>/dev/null); "
                f"if [ -n \"$pid\" ] && [ \"$(readlink /proc/$pid/exe 2>/dev/null)\" = {exe} ]; "
                "then echo running $pid; else echo stopped; fi")

    def process(self) -> int | None:
        out = self.shell(self._pid_check_script()).strip().split()
        if len(out) == 2 and out[0] == "running" and out[1].isdigit():
            return int(out[1])
        return None

    def files_present(self) -> bool:
        names = [BINARY, self.cfg.model_file, "libQnnHtp.so", "libQnnSystem.so"]
        script = " && ".join(f"[ -f {shlex.quote(self.path(n))} ]" for n in names)
        return self.shell(f"{script} && echo yes || echo no").strip() == "yes"

    def start(self) -> int | None:
        pid = self.process()
        if pid:
            log.info("[%s] already running (pid %d)", self.pc.name, pid)
            return pid
        d = shlex.quote(self.dir)
        adsp = shlex.quote(f"{self.dir};/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/odm/lib/rfsa/adsp")
        args = [
            self.path(BINARY),
            "--model", self.path(self.cfg.model_file),
            "--port", str(self.cfg.port),
            "--log", self.path("server.log"),
            "--pidfile", self.path("server.pid"),
            "--backend-lib", self.path("libQnnHtp.so"),
            "--system-lib", self.path("libQnnSystem.so"),
            *self.cfg.server_args,
        ]
        cmd = " ".join(shlex.quote(a) for a in args)
        # setsid + nohup + redirected stdio: detached from the adb session, so
        # `adb disconnect` or the pod's adb server going away does not kill it.
        script = (f"cd {d} && LD_LIBRARY_PATH={d} ADSP_LIBRARY_PATH={adsp} "
                  f"setsid nohup {cmd} > {shlex.quote(self.path('nohup.out'))} 2>&1 < /dev/null &")
        self.shell(script)
        for _ in range(40):  # model load + warm-up take well under 10 s
            time.sleep(0.5)
            pid = self.process()
            if pid and self.healthy():
                log.info("[%s] started, pid %d", self.pc.name, pid)
                return pid
        tail = self.shell(f"tail -n 20 {shlex.quote(self.path('server.log'))} 2>/dev/null; "
                          f"tail -n 5 {shlex.quote(self.path('nohup.out'))} 2>/dev/null; true")
        raise AdbError(f"service did not become healthy; log tail:\n{tail}")

    def stop(self) -> bool:
        pid = self.process()
        if not pid:
            return False
        exe = shlex.quote(self.path(BINARY))
        # Re-verify the pid right before each signal.
        self.shell(
            f"pid={pid}; [ \"$(readlink /proc/$pid/exe 2>/dev/null)\" = {exe} ] && kill $pid; "
            "for i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do "
            "[ -d /proc/$pid ] || break; sleep 0.25; done; "
            f"[ -d /proc/$pid ] && [ \"$(readlink /proc/$pid/exe 2>/dev/null)\" = {exe} ] "
            "&& kill -9 $pid; true")
        log.info("[%s] stopped pid %d", self.pc.name, pid)
        return True

    def healthy(self, timeout_s: float = 2.0) -> dict[str, Any] | None:
        try:
            r = self.http.request("GET", self.pc.url.rstrip("/") + "/healthz",
                                  timeout=urllib3.Timeout(total=timeout_s))
            info = json.loads(r.data.decode("utf-8"))
            return info if r.status == 200 and info.get("ok") else None
        except Exception:  # noqa: BLE001
            return None


def bundle_files(cfg: SupervisorConfig, bundle: str, model: str | None) -> dict[str, str]:
    files = {}
    for name in sorted(os.listdir(bundle)):
        p = os.path.join(bundle, name)
        if os.path.isfile(p) and SAFE_NAME.match(name):
            files[name] = p
    if BINARY not in files:
        raise SystemExit(f"{bundle} has no {BINARY}")
    if model:
        files[cfg.model_file] = model
    return files


def watch(cfg: SupervisorConfig, phones: list[Phone]) -> None:
    alerter = Alerter(cfg.bark_url, repeat_s=1800, group="cat-tracker")
    failures = {p.pc.name: 0 for p in phones}
    last_restart = {p.pc.name: 0.0 for p in phones}
    log.info("watching %s every %.0fs", ", ".join(failures), cfg.watch.interval_s)
    while True:
        for p in phones:
            name = p.pc.name
            if p.healthy():
                if failures[name] >= cfg.watch.failures_before_restart:
                    alerter.notify(f"phone-ok:{name}", f"cat-npu: {name} healthy again", "",
                                   force=True)
                failures[name] = 0
                alerter.reset(f"phone-unreachable:{name}")
                continue
            failures[name] += 1
            if failures[name] < cfg.watch.failures_before_restart:
                continue
            if time.monotonic() - last_restart[name] < cfg.watch.min_restart_gap_s:
                continue
            try:
                if not p.files_present():
                    if not cfg.bundle_dir:
                        alerter.notify(f"phone-files:{name}", f"cat-npu: {name} files missing",
                                       "no bundle_dir configured; deploy manually")
                        continue
                    p.deploy(bundle_files(cfg, cfg.bundle_dir,
                                          os.path.join(cfg.bundle_dir, cfg.model_file)))
                last_restart[name] = time.monotonic()
                if p.process():
                    p.stop()
                p.start()
                alerter.notify(f"phone-restart:{name}", f"cat-npu: restarted {name}",
                               f"after {failures[name]} failed health checks", force=True)
                failures[name] = 0
            except AdbError as exc:
                # Phone off the network, rebooting or locked: nothing safe to do.
                log.error("[%s] cannot act via adb: %s", name, exc)
                alerter.notify(f"phone-unreachable:{name}", f"cat-npu: {name} unreachable",
                               str(exc)[:200])
        time.sleep(cfg.watch.interval_s)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="catgw.supervisor")
    ap.add_argument("--config", "-c", required=True)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("start", "stop", "restart", "status", "logs"):
        sp = sub.add_parser(c)
        sp.add_argument("--phone", action="append", help="phone name (default: all)")
    dp = sub.add_parser("deploy")
    dp.add_argument("--phone", action="append")
    dp.add_argument("--bundle", required=True, help="directory from the Actions artifact")
    dp.add_argument("--model", help="HTP context binary to push as model_file")
    sub.add_parser("watch")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    cfg = load_config(args.config)
    wanted = getattr(args, "phone", None)
    phones = [Phone(cfg, pc) for pc in cfg.phones if not wanted or pc.name in wanted]
    if not phones:
        print("no matching phones", file=sys.stderr)
        return 2

    if args.cmd == "watch":
        watch(cfg, phones)
        return 0
    rc = 0
    for p in phones:
        try:
            if args.cmd == "deploy":
                pushed = p.deploy(bundle_files(cfg, args.bundle, args.model))
                print(f"{p.pc.name}: pushed {pushed or 'nothing (up to date)'}")
            elif args.cmd == "start":
                print(f"{p.pc.name}: running pid {p.start()}")
            elif args.cmd == "stop":
                print(f"{p.pc.name}: {'stopped' if p.stop() else 'was not running'}")
            elif args.cmd == "restart":
                p.stop()
                print(f"{p.pc.name}: running pid {p.start()}")
            elif args.cmd == "status":
                pid = p.process()
                info = p.healthy()
                print(json.dumps({"phone": p.pc.name, "pid": pid, "health": info}, indent=2))
            elif args.cmd == "logs":
                print(p.shell(f"tail -n 50 {shlex.quote(p.path('server.log'))} 2>/dev/null; true"))
        except (AdbError, OSError) as exc:
            print(f"{p.pc.name}: {exc}", file=sys.stderr)
            rc = 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
