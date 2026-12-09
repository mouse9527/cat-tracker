"""Phone service supervisor: deploy / start / stop / watch cat-npu-server on
the phones through the adb connections that existing adb pods already hold
(`kubectl -n <namespace> exec <target> -- adb -s <serial> ...`; namespace,
target, serial and URL of every phone come from the config file).

Scope: files only under
/data/local/tmp/cat-npu/, shell user, and only this service's own process is
ever signalled - identified by its pidfile AND /proc/<pid>/exe pointing at our
binary.  No su, no settings, no pkill by name.

  python -m catgw.supervisor -c supervisor.yaml deploy  --phone phone-a --bundle dist/cat-npu-bundle --model yolov8n.bin
  python -m catgw.supervisor -c supervisor.yaml start   --phone phone-a
  python -m catgw.supervisor -c supervisor.yaml status
  python -m catgw.supervisor -c supervisor.yaml watch            # long-running

Control modes (`control:` in the config):

  inline (default)  every action is a shell script sent through
                    `adb shell` - simple, but whoever holds the kubectl
                    credentials can run anything as the phone's shell user.
  ctl               `deploy` / `install-ctl` (operator, admin credentials)
                    put a generated control script `ctl.sh` and the token
                    file on the phone; afterwards the supervisor only runs
                    `adb -s <serial> features` and
                    `adb -s <serial> shell -T sh <remote_dir>/ctl.sh <verb>`
                    with verb in CTL_VERBS, without stdin.  That fixed argv
                    can be enforced on the cluster side (e.g. an admission
                    policy on pods/exec), so stolen supervisor credentials
                    can only check, start and stop this service.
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
# Runtime libraries the service needs to start on the HTP (v75 = Snapdragon
# 8 Gen 3).  The skel is loaded by the DSP via ADSP_LIBRARY_PATH: without it
# the server starts and then fails, so it counts as required like the rest.
RUNTIME_LIBS = ("libQnnHtp.so", "libQnnSystem.so", "libQnnHtpV75Stub.so", "libQnnHtpV75Skel.so")
SAFE_NAME = re.compile(r"^[A-Za-z0-9._-]+$")
# The only phone directory the supervisor may write to.
AUTHORIZED_DIR = "/data/local/tmp/cat-npu"
# Options `server_args` may set, each followed by exactly one value.  Paths
# (--model, --log, --pidfile, --backend-lib, --system-lib), --port, --token,
# --daemon and --fake are owned by the supervisor: overriding them would write
# outside the authorised directory or lose track of the process.
SERVER_ARGS_ALLOWED = frozenset({
    "--graph", "--perf", "--threads", "--score-threshold", "--iou", "--classes",
    "--log-max-mb", "--log-level", "--cpus", "--sysinfo-interval", "--host",
})


@dataclass
class PhoneConfig:
    name: str
    namespace: str              # k8s namespace of the adb pod (no default: set it per phone)
    target: str                 # e.g. deploy/adb-phone-a
    adb_serial: str             # e.g. phone-a.example:7001
    url: str                    # e.g. http://phone-a.example:8080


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
    token: str = ""             # shared secret for the phone API; env CAT_NPU_TOKEN wins
    control: str = "inline"     # inline | ctl (see module docstring)


LAUNCH_MARKER = "cat-npu-launched"
CONTROL_MODES = ("inline", "ctl")
CTL_SCRIPT = "ctl.sh"
TOKEN_FILE = "token"
# The only arguments ctl.sh accepts, i.e. everything a supervisor in ctl mode
# ever asks the phone to do.
CTL_VERBS = ("status", "missing", "start", "stop", "logs")


def load_config(path: str) -> SupervisorConfig:
    """Config errors name the field and the expected format but never echo a
    configured value: a misplaced token must not end up in a traceback."""
    with open(path, encoding="utf-8") as f:
        try:
            d = yaml.safe_load(f) or {}
        except yaml.YAMLError as exc:
            mark = getattr(exc, "problem_mark", None)
            where = f" at line {mark.line + 1}" if mark is not None else ""
            raise ValueError(f"{path}: invalid YAML{where}") from None
    if not isinstance(d, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")
    _check_keys("top level", d, _fields(SupervisorConfig))
    # Absent or empty (`phones:`) means none; any other non-list - "", false,
    # 0, a mapping - is a config error rather than silently "no phones".
    raw_phones = d.pop("phones", None)
    if raw_phones is None:
        raw_phones = []
    if not isinstance(raw_phones, list):
        raise ValueError("phones must be a list")
    phones = [_phone_config(i, p) for i, p in enumerate(raw_phones)]
    raw_watch = d.pop("watch", None)
    if raw_watch is None:
        raw_watch = {}
    if not isinstance(raw_watch, dict):
        raise ValueError("watch must be a mapping")
    _check_keys("watch", raw_watch, _fields(WatchConfig))
    watch = WatchConfig(**raw_watch)
    cfg = SupervisorConfig(phones=phones, watch=watch, **d)
    if os.environ.get("BARK_URL"):
        cfg.bark_url = os.environ["BARK_URL"]
    if os.environ.get("CAT_NPU_TOKEN"):
        cfg.token = os.environ["CAT_NPU_TOKEN"]
    validate(cfg)
    return cfg


PHONE_FIELDS = ("name", "namespace", "target", "adb_serial", "url")


def _fields(cls: Any) -> tuple[str, ...]:
    return tuple(cls.__dataclass_fields__)  # type: ignore[attr-defined]


def _check_keys(where: str, data: dict, allowed: tuple[str, ...]) -> None:
    """Unknown keys are reported by position only, with the allowed names:
    a key is configured text too, and a value pasted one line off (e.g. a
    token as a key) must not reach stderr, a log or a traceback."""
    unknown = sum(1 for k in data if k not in allowed)
    if unknown:
        raise ValueError(f"{where}: {unknown} unknown field(s); allowed: {', '.join(allowed)}")


def _phone_config(i: int, p: Any) -> PhoneConfig:
    """Every phone needs all of PHONE_FIELDS (no built-in host names or
    namespaces: they come from the deployment config).  Errors name the
    field, never its value."""
    if not isinstance(p, dict):
        raise ValueError(f"phones[{i}] must be a mapping")
    _check_keys(f"phones[{i}]", p, PHONE_FIELDS)
    for k in PHONE_FIELDS:
        if not isinstance(p.get(k), str) or not p[k]:
            raise ValueError(f"phones[{i}].{k} is required (non-empty string)")
    return PhoneConfig(**p)


def validate(cfg: SupervisorConfig) -> None:
    d = cfg.remote_dir.rstrip("/")
    parts = d.split("/")
    if ".." in parts or "." in parts or "//" in cfg.remote_dir or not (
            d == AUTHORIZED_DIR or d.startswith(AUTHORIZED_DIR + "/")):
        raise ValueError(f"remote_dir must be {AUTHORIZED_DIR} or a directory below it "
                         "(no '.', '..' or '//')")
    cfg.remote_dir = d
    if not SAFE_NAME.match(cfg.model_file):
        raise ValueError("model_file must be a plain file name")
    if cfg.model_file in (CTL_SCRIPT, TOKEN_FILE):
        raise ValueError(f"model_file may not be {CTL_SCRIPT} or {TOKEN_FILE}")
    validate_server_args(cfg.server_args)
    if cfg.control not in CONTROL_MODES:
        raise ValueError(f"control must be one of: {', '.join(CONTROL_MODES)}")
    if cfg.control == "ctl" and not cfg.token:
        raise ValueError("control: ctl needs a token (token: or env CAT_NPU_TOKEN): ctl.sh "
                         "starts the service with the token file next to it")
    if cfg.control == "ctl" and cfg.bundle_dir:
        raise ValueError("control: ctl can not redeploy files from watch; leave bundle_dir "
                         "empty and run `deploy` with operator credentials")


def validate_server_args(args: list[str]) -> None:
    """Errors give positions, never the items: any item may be a secret."""
    allowed = ", ".join(sorted(SERVER_ARGS_ALLOWED))
    if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
        raise ValueError("server_args must be a list of strings")
    if "--token" in args[::2]:
        raise ValueError("server_args may not contain --token: set `token:` or CAT_NPU_TOKEN, "
                         "so health checks use it too and it stays out of argv")
    if len(args) % 2:
        raise ValueError(f"server_args must be option/value pairs (got {len(args)} items); "
                         f"allowed options: {allowed}")
    for i in range(0, len(args), 2):
        if args[i] not in SERVER_ARGS_ALLOWED:
            raise ValueError(f"server_args item {i + 1} is not an allowed option (allowed: "
                             f"{allowed}); paths, port, pidfile, log and token are managed "
                             f"by the supervisor")
        if args[i + 1].startswith("-"):
            raise ValueError(f"server_args item {i + 2} should be the value for item {i + 1}")


class AdbError(RuntimeError):
    pass


class BundleError(RuntimeError):
    """The local bundle can not provide what has to be pushed."""


class Phone:
    def __init__(self, cfg: SupervisorConfig, pc: PhoneConfig):
        validate(cfg)
        self.cfg = cfg
        self.pc = pc
        self.dir = cfg.remote_dir.rstrip("/")
        self.http = urllib3.PoolManager(retries=False)
        self.headers = {"X-Cat-Npu-Token": cfg.token} if cfg.token else {}
        self._shell_v2: bool | None = None

    # ------------------------------------------------------------- adb plumbing
    def _adb(self, *adb_args: str, stdin: bytes | None = None, timeout: float | None = None) -> str:
        # ctl mode never feeds stdin to supervision commands, so it does not
        # ask for it either (a cluster policy can then require stdin=false).
        interactive = ["-i"] if stdin is not None or self.cfg.control == "inline" else []
        cmd = [*self.cfg.kubectl, "-n", self.pc.namespace, "exec", *interactive, self.pc.target,
               "--", "adb", "-s", self.pc.adb_serial, *adb_args]
        log.info("[%s] adb %s", self.pc.name, self._redact(" ".join(adb_args))[:300])
        try:
            p = subprocess.run(cmd, input=stdin, capture_output=True,
                               timeout=timeout or self.cfg.command_timeout_s)
        except subprocess.TimeoutExpired as exc:
            raise AdbError(self._redact(f"adb command timed out: {adb_args[:2]}")) from None
        out = p.stdout.decode("utf-8", "replace")
        if p.returncode != 0:
            err = p.stderr.decode("utf-8", "replace")[-500:]
            raise AdbError(self._redact(f"adb failed rc={p.returncode}: {err}"))
        return out

    def _redact(self, text: str) -> str:
        """Defence in depth: the token is never put in argv, but make sure it
        can not reach a log line or an exception either."""
        return text.replace(self.cfg.token, "***") if self.cfg.token else text

    def shell_stdin(self, script: str, timeout: float | None = None) -> str:
        """Run a script fed through stdin, so its text - e.g. the token - is
        neither in the kubectl/adb argv nor logged.

        Uses `adb shell -T sh` over the shell protocol (v2): no PTY, so no
        SIGHUP when the connection ends; stdin is closed on its own while the
        remote sh runs to the end; and adb (and kubectl exec) return the
        remote exit code.  `adb exec-in` has none of that - on both phones
        `exit 7` through it returned 0 and no output - so it is
        not used for anything whose outcome matters.
        """
        self._require_shell_v2()
        return self._adb("shell", "-T", "sh", stdin=script.encode("utf-8"), timeout=timeout)

    def _require_shell_v2(self) -> None:
        if self._shell_v2 is None:
            self._shell_v2 = "shell_v2" in self._adb("features").split()
        if not self._shell_v2:
            raise AdbError("adbd on the phone lacks shell_v2: cannot run the launch script "
                           "with a verified exit code; not starting")

    def shell(self, script: str, timeout: float | None = None) -> str:
        return self._adb("shell", script, timeout=timeout)

    @property
    def ctl(self) -> bool:
        return self.cfg.control == "ctl"

    def ctl_args(self, verb: str) -> tuple[str, ...]:
        """adb arguments of one ctl.sh call - the complete set a cluster
        policy has to allow is these for every verb in CTL_VERBS, plus
        ("features",)."""
        if verb not in CTL_VERBS:
            raise ValueError(f"unknown ctl verb {verb!r}")
        return ("shell", "-T", "sh", self.path(CTL_SCRIPT), verb)

    def run_ctl(self, verb: str, timeout: float | None = None) -> str:
        """Run `sh ctl.sh <verb>` over the shell protocol (exit code comes
        back, no PTY), with no stdin."""
        self._require_shell_v2()
        return self._adb(*self.ctl_args(verb), timeout=timeout)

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
            self._push(name, data, "755" if name == BINARY else "644")
            pushed.append(name)
            log.info("[%s] pushed %s (%d bytes, sha256 %s)", self.pc.name, name, len(data),
                     digest[:12])
        if self.ctl:
            pushed += self.install_ctl(remote)
        if pushed:
            pid = self.process()
            if pid:
                log.warning("[%s] pid %d keeps running the old files until `restart`",
                            self.pc.name, pid)
        return pushed

    def _push(self, name: str, data: bytes, mode: str) -> None:
        """Write one file under the remote dir: data over stdin to a temp
        file, verify its sha256, then chmod + rename into place."""
        digest = hashlib.sha256(data).hexdigest()
        tmp = self.path(f".{name}.tmp")
        self._adb("exec-in", f"cat > {shlex.quote(tmp)}", stdin=data, timeout=600)
        got = self.shell(f"sha256sum {shlex.quote(tmp)}").split()
        if not got or got[0] != digest:
            self.shell(f"rm -f {shlex.quote(tmp)}")
            raise AdbError(f"checksum mismatch after pushing {name}")
        self.shell(f"chmod {mode} {shlex.quote(tmp)} && mv -f {shlex.quote(tmp)} "
                   f"{shlex.quote(self.path(name))}")

    def install_ctl(self, remote: dict[str, str] | None = None) -> list[str]:
        """Put ctl.sh and the token file on the phone (operator action: needs
        credentials that may write files, which a ctl-mode supervisor's do
        not).  The token travels over stdin only and is never logged."""
        if not self.cfg.token:
            raise ValueError("control: ctl needs a token (token: or env CAT_NPU_TOKEN)")
        remote = self.remote_sha256() if remote is None else remote
        pushed = []
        for name, data, mode in ((CTL_SCRIPT, render_ctl(self.cfg).encode(), "644"),
                                 (TOKEN_FILE, self.cfg.token.encode(), "600")):
            if remote.get(name) == hashlib.sha256(data).hexdigest():
                continue
            self._push(name, data, mode)
            pushed.append(name)
            log.info("[%s] installed %s", self.pc.name, name)
        return pushed

    def _is_ours(self, pid_expr: str) -> str:
        """Shell test: /proc/<pid>/exe is our binary.  After `deploy` replaced
        the file under a running instance the kernel reports it as
        '<path> (deleted)'; that is still our process and must stay stoppable."""
        exe = self.path(BINARY)
        return (f"{{ e=$(readlink /proc/{pid_expr}/exe 2>/dev/null); "
                f"[ \"$e\" = {shlex.quote(exe)} ] || [ \"$e\" = {shlex.quote(exe + ' (deleted)')} ]; }}")

    def _pid_check_script(self) -> str:
        pidfile = shlex.quote(self.path("server.pid"))
        exe = shlex.quote(self.path(BINARY))
        return (f"pid=$(cat {pidfile} 2>/dev/null); "
                f"if [ -n \"$pid\" ] && {self._is_ours('$pid')}; then "
                f"if [ \"$(readlink /proc/$pid/exe 2>/dev/null)\" = {exe} ]; "
                "then echo running $pid; else echo outdated $pid; fi; "
                "else echo stopped; fi")

    def process_info(self) -> tuple[int | None, bool]:
        """(pid, outdated): outdated = running an old binary replaced by deploy."""
        out = (self.run_ctl("status") if self.ctl
               else self.shell(self._pid_check_script())).strip().split()
        if len(out) == 2 and out[0] in ("running", "outdated") and out[1].isdigit():
            return int(out[1]), out[0] == "outdated"
        return None, False

    def process(self) -> int | None:
        return self.process_info()[0]

    def required_files(self) -> list[str]:
        return required_files(self.cfg)

    def missing_files(self) -> list[str]:
        """Files needed to start that are not on the phone (empty = complete)."""
        if self.ctl:
            out = self.run_ctl("missing")
        else:
            script = "; ".join(f"[ -s {shlex.quote(self.path(n))} ] || echo missing {n}"
                               for n in self.required_files())
            out = self.shell(f"{script}; true")
        return [line.split(None, 1)[1] for line in out.splitlines()
                if line.startswith("missing ") and len(line.split(None, 1)) == 2]

    def files_present(self) -> bool:
        return not self.missing_files()

    def start(self) -> int | None:
        pid, outdated = self.process_info()
        if pid:
            if outdated:
                log.warning("[%s] pid %d runs a binary that deploy has replaced; "
                            "use `restart` to switch", self.pc.name, pid)
            else:
                log.info("[%s] already running (pid %d)", self.pc.name, pid)
            return pid
        if self.ctl:
            out = self.run_ctl("start")
        else:
            out = self.shell_stdin(self._launch_script())
        if LAUNCH_MARKER not in out:
            raise AdbError("launch script did not confirm the launch (no marker in its output)")
        for _ in range(40):  # model load + warm-up take well under 10 s
            time.sleep(0.5)
            pid = self.process()
            if pid and self.healthy():
                log.info("[%s] started, pid %d", self.pc.name, pid)
                return pid
        raise AdbError(self._redact(f"service did not become healthy; log tail:\n{self.log_tail()}"))

    def log_tail(self) -> str:
        if self.ctl:
            return self.run_ctl("logs")
        return self.shell(f"tail -n 50 {shlex.quote(self.path('server.log'))} 2>/dev/null; "
                          f"tail -n 5 {shlex.quote(self.path('nohup.out'))} 2>/dev/null; true")

    def _launch_script(self) -> str:
        d = shlex.quote(self.dir)
        adsp = shlex.quote(_adsp_path(self.dir))
        cmd = _server_command(self.cfg)
        # setsid + nohup + redirected stdio: detached from the adb session, so
        # `adb disconnect` or the pod's adb server going away does not kill it.
        # The token goes to the server's environment (not its argv, so not in
        # `ps`), and the launch script travels over stdin (not in the
        # kubectl/adb argv, not in our logs).
        # `trap '' HUP` first: even before setsid the launching shell (and,
        # inherited, the server) ignores hang-ups.  Every step that can fail
        # exits non-zero, which shell_stdin turns into AdbError; the marker
        # line proves the script ran to the end.
        token_env = f"CAT_NPU_TOKEN={shlex.quote(self.cfg.token)} " if self.cfg.token else ""
        return (
            "trap '' HUP\n"
            f"cd {d} || exit 10\n"
            f"[ -x {shlex.quote(self.path(BINARY))} ] || exit 11\n"
            f"{token_env}LD_LIBRARY_PATH={d} ADSP_LIBRARY_PATH={adsp} "
            f"setsid nohup {cmd} > {shlex.quote(self.path('nohup.out'))} 2>&1 < /dev/null &\n"
            f"echo {LAUNCH_MARKER} $!\n"
            "exit 0\n")

    def stop(self) -> bool:
        pid = self.process()
        if not pid:
            return False
        if self.ctl:
            self.run_ctl("stop")
            if self.process() == pid:
                raise AdbError(f"pid {pid} is still running after ctl.sh stop")
            log.info("[%s] stopped pid %d", self.pc.name, pid)
            return True
        ours = self._is_ours("$pid")
        # Re-verify the pid right before each signal.
        self.shell(
            f"pid={pid}; {ours} && kill $pid; "
            "for i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do "
            "[ -d /proc/$pid ] || break; sleep 0.25; done; "
            f"[ -d /proc/$pid ] && {ours} && kill -9 $pid; true")
        if self.process() == pid:
            raise AdbError(f"pid {pid} is still running after SIGKILL")
        log.info("[%s] stopped pid %d", self.pc.name, pid)
        return True

    def healthy(self, timeout_s: float = 2.0) -> dict[str, Any] | None:
        try:
            r = self.http.request("GET", self.pc.url.rstrip("/") + "/healthz",
                                  headers=self.headers, timeout=urllib3.Timeout(total=timeout_s))
            info = json.loads(r.data.decode("utf-8"))
            return info if r.status == 200 and info.get("ok") else None
        except Exception:  # noqa: BLE001
            return None


def required_files(cfg: SupervisorConfig) -> list[str]:
    """Files the service needs to start (ctl mode: plus the token file)."""
    extra = [TOKEN_FILE] if cfg.control == "ctl" else []
    return [BINARY, cfg.model_file, *RUNTIME_LIBS, *extra]


def _adsp_path(remote_dir: str) -> str:
    return f"{remote_dir};/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/odm/lib/rfsa/adsp"


def _server_command(cfg: SupervisorConfig) -> str:
    """The server's command line, shell-quoted (no token: that goes via env)."""
    d = cfg.remote_dir.rstrip("/")
    args = [
        f"{d}/{BINARY}",
        "--model", f"{d}/{cfg.model_file}",
        "--port", str(cfg.port),
        "--log", f"{d}/server.log",
        "--pidfile", f"{d}/server.pid",
        "--backend-lib", f"{d}/libQnnHtp.so",
        "--system-lib", f"{d}/libQnnSystem.so",
        *cfg.server_args,
    ]
    return " ".join(shlex.quote(a) for a in args)


CTL_TEMPLATE = r"""# cat-npu control script - generated by `python -m catgw.supervisor render-ctl`.
# Do not edit on the phone: re-run `install-ctl` / `deploy` instead.
# Usage: sh @CTL@ status|missing|start|stop|logs
# Only this service is touched: files under @DIR_TEXT@, and only the
# process whose pidfile AND /proc/<pid>/exe both point at our binary.
trap '' HUP
D=@DIR@
EXE=@EXE@
PIDFILE=@PIDFILE@
ours() {
  e=$(readlink "/proc/$1/exe" 2>/dev/null)
  [ "$e" = "$EXE" ] || [ "$e" = "$EXE (deleted)" ]
}
cur_pid() {
  p=$(cat "$PIDFILE" 2>/dev/null)
  case "$p" in ''|*[!0-9]*) return 1 ;; esac
  ours "$p" || return 1
  echo "$p"
}
case "${1:-}" in
status)
  if p=$(cur_pid); then
    if [ "$(readlink "/proc/$p/exe" 2>/dev/null)" = "$EXE" ]; then
      echo "running $p"
    else
      echo "outdated $p"
    fi
  else
    echo stopped
  fi
  ;;
missing)
  for f in @REQUIRED@; do
    [ -s "$D/$f" ] || echo "missing $f"
  done
  ;;
start)
  if p=$(cur_pid); then
    echo "@MARKER@ $p already running"
    exit 0
  fi
  cd "$D" || exit 10
  [ -x "$EXE" ] || exit 11
  [ -s "$D/@TOKEN_FILE@" ] || exit 12
  CAT_NPU_TOKEN=$(cat "$D/@TOKEN_FILE@") || exit 13
  export CAT_NPU_TOKEN
  LD_LIBRARY_PATH="$D" ADSP_LIBRARY_PATH=@ADSP@     setsid nohup @CMD@ > "$D/nohup.out" 2>&1 < /dev/null &
  echo "@MARKER@ $!"
  exit 0
  ;;
stop)
  p=$(cur_pid) || { echo stopped; exit 0; }
  kill "$p"
  i=0
  while [ "$i" -lt 20 ] && [ -d "/proc/$p" ]; do
    sleep 0.25
    i=$((i + 1))
  done
  if [ -d "/proc/$p" ] && ours "$p"; then
    kill -9 "$p"
  fi
  echo "stopped $p"
  ;;
logs)
  tail -n 50 "$D/server.log" 2>/dev/null
  tail -n 5 "$D/nohup.out" 2>/dev/null
  exit 0
  ;;
*)
  echo "usage: sh @CTL@ status|missing|start|stop|logs" >&2
  exit 2
  ;;
esac
"""


def render_ctl(cfg: SupervisorConfig) -> str:
    """ctl.sh for this config.  Contains paths, port and tuning options -
    never the token (start reads it from the token file next to it)."""
    validate(cfg)
    d = cfg.remote_dir.rstrip("/")
    q = shlex.quote
    subst = {
        "@CTL@": q(f"{d}/{CTL_SCRIPT}"),
        "@DIR_TEXT@": d,
        "@DIR@": q(d),
        "@EXE@": q(f"{d}/{BINARY}"),
        "@PIDFILE@": q(f"{d}/server.pid"),
        "@REQUIRED@": " ".join(q(n) for n in required_files(cfg)),
        "@TOKEN_FILE@": TOKEN_FILE,
        "@ADSP@": q(_adsp_path(d)),
        "@CMD@": _server_command(cfg),
        "@MARKER@": LAUNCH_MARKER,
    }
    out = CTL_TEMPLATE
    for k, v in subst.items():
        out = out.replace(k, v)
    return out


def bundle_files(cfg: SupervisorConfig, bundle: str, model: str | None) -> dict[str, str]:
    """remote name -> local path for a bundle directory (the Actions artifact)
    plus, optionally, the model.  Raises BundleError naming what is missing,
    so a half-filled bundle is never pushed as if it were complete."""
    if not os.path.isdir(bundle):
        raise BundleError(f"bundle directory {bundle} does not exist")
    files = {}
    for name in sorted(os.listdir(bundle)):
        p = os.path.join(bundle, name)
        if os.path.isfile(p) and SAFE_NAME.match(name):
            files[name] = p
    missing = [n for n in (BINARY, *RUNTIME_LIBS) if n not in files]
    if model:
        if os.path.isfile(model):
            files[cfg.model_file] = model
        else:
            missing.append(f"model {model}")
    if missing:
        raise BundleError(f"bundle is missing {', '.join(missing)} (bundle dir {bundle})")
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
                missing = p.missing_files()
                if missing:
                    if not cfg.bundle_dir:
                        alerter.notify(f"phone-files:{name}", f"cat-npu: {name} files missing",
                                       f"missing on phone: {', '.join(missing)}; "
                                       "no bundle_dir configured, deploy manually")
                        continue
                    model = os.path.join(cfg.bundle_dir, cfg.model_file)
                    if cfg.model_file not in missing and not os.path.isfile(model):
                        model = None  # the phone has it; bundle_dir need not
                    p.deploy(bundle_files(cfg, cfg.bundle_dir, model))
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
            except BundleError as exc:
                # Nothing to redeploy from (e.g. the model is not in bundle_dir
                # yet): alert and keep watching the other phones.
                log.error("[%s] cannot redeploy: %s", name, exc)
                alerter.notify(f"phone-files:{name}", f"cat-npu: {name} files missing",
                               f"{exc}"[:200])
            except Exception as exc:  # noqa: BLE001
                # Never let one phone's problem stop the watch for the others.
                log.exception("[%s] recovery failed", name)
                alerter.notify(f"phone-error:{name}", f"cat-npu: {name} recovery failed",
                               p._redact(f"{type(exc).__name__}: {exc}")[:200])
        time.sleep(cfg.watch.interval_s)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="catgw.supervisor")
    ap.add_argument("--config", "-c", required=True)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("start", "stop", "restart", "status", "logs", "install-ctl"):
        sp = sub.add_parser(c)
        sp.add_argument("--phone", action="append", help="phone name (default: all)")
    dp = sub.add_parser("deploy")
    dp.add_argument("--phone", action="append")
    dp.add_argument("--bundle", required=True, help="directory from the Actions artifact")
    dp.add_argument("--model", help="HTP context binary to push as model_file")
    sub.add_parser("watch")
    sub.add_parser("render-ctl", help="print the ctl.sh for this config (no adb, no token)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    try:
        cfg = load_config(args.config)
    except (ValueError, TypeError) as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    if args.cmd == "render-ctl":
        sys.stdout.write(render_ctl(cfg))
        return 0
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
                pid, outdated = p.process_info()
                info = p.healthy()
                print(json.dumps({"phone": p.pc.name, "pid": pid, "outdated_binary": outdated,
                                  "health": info}, indent=2))
            elif args.cmd == "logs":
                print(p.log_tail())
            elif args.cmd == "install-ctl":
                print(f"{p.pc.name}: installed {p.install_ctl() or 'nothing (up to date)'}")
        except (AdbError, BundleError, OSError, ValueError) as exc:
            print(f"{p.pc.name}: {exc}", file=sys.stderr)
            rc = 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
