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

With `fixed_entry: true`, `deploy` also pushes a generated control script
(<remote_dir>/ctl.sh) and the token file (<remote_dir>/token, mode 600), and
every other command - in particular everything `watch` does - only ever runs
`adb -s <serial> shell sh <remote_dir>/ctl.sh <check|status|start|stop|logs>`
(no stdin, no pid or other variable argument), so an admission policy can
allow exactly that list (`allowlist` prints it).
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
# Use with fullmatch: `$` alone would let a trailing newline through.
SAFE_NAME = re.compile(r"[A-Za-z0-9._-]+")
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
# Fixed-entry mode: the control script on the phone, the token file it reads,
# and its sub-commands - the complete set of commands the supervisor runs on a
# phone outside `deploy`.
CTL_SCRIPT = "ctl.sh"
TOKEN_FILE = "token"
CTL_COMMANDS = ("check", "status", "start", "stop", "logs")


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
    fixed_entry: bool = False   # run only `sh <remote_dir>/ctl.sh <sub-command>` (see above)


LAUNCH_MARKER = "cat-npu-launched"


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
    if not isinstance(cfg.fixed_entry, bool):
        raise ValueError("fixed_entry must be true or false")
    d = cfg.remote_dir.rstrip("/")
    parts = d.split("/")
    if ".." in parts or "." in parts or "//" in cfg.remote_dir or not (
            d == AUTHORIZED_DIR or d.startswith(AUTHORIZED_DIR + "/")):
        raise ValueError(f"remote_dir must be {AUTHORIZED_DIR} or a directory below it "
                         "(no '.', '..' or '//')")
    # Fixed entry: every component below the authorised directory is a plain
    # name ([A-Za-z0-9._-], whole string - no trailing newline either): adb
    # joins its arguments into a remote shell command line, so the
    # fixed-entry commands carry the path unquoted and it must mean the same
    # to the phone's shell as to an exec allowlist.  The default mode quotes
    # every remote path itself and keeps accepting other names.
    below = d[len(AUTHORIZED_DIR) + 1:].split("/") if d != AUTHORIZED_DIR else []
    if cfg.fixed_entry and not all(SAFE_NAME.fullmatch(c) for c in below):
        raise ValueError(f"with fixed_entry, remote_dir below {AUTHORIZED_DIR} may only use "
                         "names of A-Z a-z 0-9 . _ -")
    cfg.remote_dir = d
    if not SAFE_NAME.fullmatch(cfg.model_file):
        raise ValueError("model_file must be a plain file name")
    validate_server_args(cfg.server_args)
    if cfg.fixed_entry and cfg.bundle_dir:
        raise ValueError("bundle_dir can not be used with fixed_entry: watch only runs "
                         f"{CTL_SCRIPT} and never pushes files; redeploy with `deploy`")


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


def server_argv(cfg: SupervisorConfig, d: str, extra: tuple[str, ...] = ()) -> list[str]:
    """The service's command line; every path is under the phone directory d."""
    return [
        f"{d}/{BINARY}",
        "--model", f"{d}/{cfg.model_file}",
        "--port", str(cfg.port),
        "--log", f"{d}/server.log",
        "--pidfile", f"{d}/server.pid",
        "--backend-lib", f"{d}/libQnnHtp.so",
        "--system-lib", f"{d}/libQnnSystem.so",
        *cfg.server_args,
        *extra,
    ]


def adsp_library_path(d: str) -> str:
    return f"{d};/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/odm/lib/rfsa/adsp"


CTL_VERSION = re.compile(r"^ctl-version ([0-9a-f]{16})$", re.M)


def ctl_script(cfg: SupervisorConfig, *, remote_dir: str | None = None,
               extra_args: tuple[str, ...] = ()) -> str:
    """The fixed-entry control script for the phone.

    Everything that varies (directory, port, model, server options, whether a
    token is required) is baked in here at `deploy` time, so the commands run
    later carry no argument but the sub-command.  The token itself is not in
    the script: `start` reads it from <dir>/token (mode 600) into the
    server's environment, so it is in no argv, no stdin and no log.
    `remote_dir` / `extra_args` exist for tests that run the script on a host.

    The script's own version (a hash of its text) is printed by `check`, so a
    supervisor whose config changed since the last `deploy` notices that the
    phone runs an outdated script."""
    d = (remote_dir or cfg.remote_dir).rstrip("/")
    q = shlex.quote
    files = " ".join(q(n) for n in (BINARY, cfg.model_file, *RUNTIME_LIBS))
    cmd = " ".join(q(a) for a in server_argv(cfg, d, extra_args))
    usage = f"usage: sh {d}/{CTL_SCRIPT} {'|'.join(CTL_COMMANDS)}"
    body = f"""\
# cat-npu control script, generated by `catgw.supervisor deploy`; do not edit.
# {usage}
# Only this service's own process is ever signalled: the pid comes from the
# pidfile and /proc/<pid>/exe must be our binary (or, after deploy replaced
# it under a running instance, '<binary> (deleted)').
trap '' HUP
CTL_VERSION=@
D={q(d)}
EXE="$D/{BINARY}"
PIDFILE="$D/server.pid"
NEED_TOKEN={1 if cfg.token else 0}

fail() {{ echo "ctl-error $1" >&2; exit "$2"; }}

ours() {{
  e=$(readlink "/proc/$1/exe" 2>/dev/null)
  [ "$e" = "$EXE" ] || [ "$e" = "$EXE (deleted)" ]
}}

# Sets $pid to our running instance; fails if there is none.
current() {{
  pid=$(cat "$PIDFILE" 2>/dev/null)
  case "$pid" in ''|*[!0-9]*) return 1 ;; esac
  ours "$pid"
}}

do_check() {{
  for f in {files}; do [ -s "$D/$f" ] || echo "missing $f"; done
  if [ "$NEED_TOKEN" = 1 ] && [ ! -s "$D/{TOKEN_FILE}" ]; then echo "missing {TOKEN_FILE}"; fi
  echo "ctl-version $CTL_VERSION"
}}

do_status() {{
  if current; then
    if [ "$(readlink "/proc/$pid/exe" 2>/dev/null)" = "$EXE" ]; then echo "running $pid"
    else echo "outdated $pid"; fi
  else
    echo stopped
  fi
}}

do_start() {{
  if current; then echo "already $pid"; return 0; fi
  cd "$D" || fail "cannot enter the service directory" 10
  [ -x "$EXE" ] || fail "binary missing or not executable" 11
  unset CAT_NPU_TOKEN
  if [ "$NEED_TOKEN" = 1 ]; then
    CAT_NPU_TOKEN=$(cat "$D/{TOKEN_FILE}" 2>/dev/null)
    [ -n "$CAT_NPU_TOKEN" ] || fail "token file missing or empty" 12
    export CAT_NPU_TOKEN
  fi
  # setsid + nohup + redirected stdio: detached from the adb session, so the
  # connection or the adb server going away does not take the service along.
  LD_LIBRARY_PATH="$D" ADSP_LIBRARY_PATH={q(adsp_library_path(d))} \\
    setsid nohup {cmd} > "$D/nohup.out" 2>&1 < /dev/null &
  echo "{LAUNCH_MARKER} $!"
}}

do_stop() {{
  if ! current; then echo not-running; return 0; fi
  kill "$pid" 2>/dev/null
  i=0
  while [ "$i" -lt 20 ] && ours "$pid"; do sleep 0.25; i=$((i + 1)); done
  if ours "$pid"; then kill -9 "$pid" 2>/dev/null; sleep 0.5; fi
  if ours "$pid"; then echo "still-running $pid"; fail "pid $pid survived SIGKILL" 13; fi
  echo "stopped $pid"
}}

do_logs() {{
  tail -n 50 "$D/server.log" 2>/dev/null
  tail -n 5 "$D/nohup.out" 2>/dev/null
  return 0
}}

[ "$#" -eq 1 ] || fail {q(usage)} 2
case "$1" in
  check) do_check ;;
  status) do_status ;;
  start) do_start ;;
  stop) do_stop ;;
  logs) do_logs ;;
  *) fail {q(usage)} 2 ;;
esac
"""
    version = hashlib.sha256(body.encode("utf-8")).hexdigest()[:16]
    return body.replace("CTL_VERSION=@", f"CTL_VERSION={version}", 1)


def ctl_version(script: str) -> str:
    return re.search(r"^CTL_VERSION=([0-9a-f]{16})$", script, re.M).group(1)  # type: ignore[union-attr]


def exec_allowlist(cfg: SupervisorConfig) -> list[dict[str, Any]]:
    """Per phone, every command the fixed-entry supervisor execs in the adb
    pod outside `deploy` - verbatim, as the pod exec `command` list (stdin
    and tty are off).  This is the whole set: tests assert `watch` never
    leaves it."""
    return [{"phone": pc.name, "namespace": pc.namespace, "target": pc.target,
             "commands": [["adb", "-s", pc.adb_serial, "shell", "sh",
                           f"{cfg.remote_dir.rstrip('/')}/{CTL_SCRIPT}", sub]
                          for sub in CTL_COMMANDS]}
            for pc in cfg.phones]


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
        # Fixed-entry mode attaches stdin only when there is something to send
        # (deploy), so the control commands are exec'd with stdin off.
        interactive = ["-i"] if stdin is not None or not self.cfg.fixed_entry else []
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

    def ctl(self, sub: str, timeout: float | None = None) -> str:
        """Fixed-entry mode: run one sub-command of the control script.  The
        argv is one of exec_allowlist()'s; nothing else is ever appended."""
        if sub not in CTL_COMMANDS:
            raise ValueError(f"unknown control sub-command {sub!r}")
        return self._adb("shell", "sh", self.path(CTL_SCRIPT), sub, timeout=timeout)

    def _ctl_error(self, sub: str, out: str) -> AdbError:
        """The remote exit code may be lost (adbd without shell_v2), so every
        sub-command's answer is checked by its output; this is the error for
        an answer that is missing or not understood."""
        tail = " | ".join(out.strip().splitlines()[-3:])[:300]
        return AdbError(self._redact(f"{CTL_SCRIPT} {sub}: no valid answer (phone unreachable "
                                     f"or {CTL_SCRIPT} not deployed?): {tail!r}"))

    def path(self, name: str) -> str:
        if not SAFE_NAME.fullmatch(name):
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
        """files: remote name -> local path.  Pushes only changed files.  In
        fixed-entry mode also the control script and, with a token, the token
        file (mode 600; its content and digest are never logged)."""
        items: list[tuple[str, bytes, str, bool]] = []   # name, data, mode, secret
        for name, local in sorted(files.items()):
            if self.cfg.fixed_entry and name in (CTL_SCRIPT, TOKEN_FILE):
                raise BundleError(f"bundle may not contain {name}: deploy generates it")
            with open(local, "rb") as f:
                items.append((name, f.read(), "755" if name == BINARY else "644", False))
        if self.cfg.fixed_entry:
            items.append((CTL_SCRIPT, ctl_script(self.cfg).encode("utf-8"), "644", False))
            if self.cfg.token:
                items.append((TOKEN_FILE, self.cfg.token.encode("utf-8"), "600", True))
        remote = self.remote_sha256()
        pushed = []
        for name, data, mode, secret in items:
            digest = hashlib.sha256(data).hexdigest()
            if remote.get(name) == digest:
                log.info("[%s] %s up to date", self.pc.name, name)
                if secret:
                    self._ensure_private(name, mode)    # same content, maybe wrong mode
                continue
            tmp = self.path(f".{name}.tmp")
            q = shlex.quote(tmp)
            # A secret goes into a file this command creates itself (any
            # leftover is removed first; noclobber fails rather than reuse
            # one that reappeared), so it is unreadable for others from the
            # first byte.  umask alone would not narrow a reused file.
            write = (f"umask 077 && rm -f {q} && set -C && cat > {q}" if secret
                     else f"cat > {q}")
            self._adb("exec-in", write, stdin=data, timeout=600)
            got = self.shell(f"sha256sum {shlex.quote(tmp)}").split()
            if not got or got[0] != digest:
                self.shell(f"rm -f {shlex.quote(tmp)}")
                raise AdbError(f"checksum mismatch after pushing {name}")
            self.shell(f"chmod {mode} {shlex.quote(tmp)} && mv -f {shlex.quote(tmp)} "
                       f"{shlex.quote(self.path(name))}")
            pushed.append(name)
            if secret:
                self._ensure_private(name, mode)
                log.info("[%s] pushed %s (mode %s)", self.pc.name, name, mode)
            else:
                log.info("[%s] pushed %s (%d bytes, sha256 %s)", self.pc.name, name, len(data),
                         digest[:12])
        if pushed:
            pid = self.process()
            if pid:
                log.warning("[%s] pid %d keeps running the old files until `restart`",
                            self.pc.name, pid)
        return pushed

    def _ensure_private(self, name: str, mode: str) -> None:
        """Set and verify the final mode of a secret file on the phone."""
        f = shlex.quote(self.path(name))
        got = self.shell(f"chmod {mode} {f} && stat -c %a {f}").strip()
        if got != mode:
            raise AdbError(f"{name} on the phone has mode {got[:8]!r}, expected {mode}")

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
        if self.cfg.fixed_entry:
            raw = self.ctl("status")
            out = raw.strip().split()
            if out != ["stopped"] and not (len(out) == 2 and out[0] in ("running", "outdated")
                                           and out[1].isdigit()):
                raise self._ctl_error("status", raw)
        else:
            out = self.shell(self._pid_check_script()).strip().split()
        if len(out) == 2 and out[0] in ("running", "outdated") and out[1].isdigit():
            return int(out[1]), out[0] == "outdated"
        return None, False

    def process(self) -> int | None:
        return self.process_info()[0]

    def required_files(self) -> list[str]:
        return [BINARY, self.cfg.model_file, *RUNTIME_LIBS]

    def missing_files(self) -> list[str]:
        """Files needed to start that are not on the phone (empty = complete)."""
        if self.cfg.fixed_entry:
            return self._ctl_missing_files()
        script = "; ".join(f"[ -s {shlex.quote(self.path(n))} ] || echo missing {n}"
                           for n in self.required_files())
        out = self.shell(f"{script}; true")
        return [line.split(None, 1)[1] for line in out.splitlines()
                if line.startswith("missing ") and len(line.split(None, 1)) == 2]

    def _ctl_missing_files(self) -> list[str]:
        """`ctl.sh check`: what is missing, plus the control script itself as
        outdated when it was generated from a different config than ours (e.g.
        port or model changed since the last `deploy`)."""
        out = self.ctl("check")
        m = CTL_VERSION.search(out)
        if not m:
            raise self._ctl_error("check", out)
        missing = [line.split(None, 1)[1] for line in out.splitlines()
                   if line.startswith("missing ") and len(line.split(None, 1)) == 2]
        if m.group(1) != ctl_version(ctl_script(self.cfg)):
            missing.append(f"{CTL_SCRIPT} (outdated: generated from another config, "
                           "run deploy)")
        return missing

    def files_present(self) -> bool:
        return not self.missing_files()

    def _wait_healthy(self, read_log) -> int:
        for _ in range(40):  # model load + warm-up take well under 10 s
            time.sleep(0.5)
            pid = self.process()
            if pid and self.healthy():
                log.info("[%s] started, pid %d", self.pc.name, pid)
                return pid
        raise AdbError(self._redact(f"service did not become healthy; log tail:\n{read_log()}"))

    def _ctl_start(self) -> int:
        out = self.ctl("start")
        words = out.strip().split()
        if len(words) == 2 and words[0] == "already" and words[1].isdigit():
            return int(words[1])       # started by someone else since our status call
        if LAUNCH_MARKER not in out:
            raise self._ctl_error("start", out)
        return self._wait_healthy(lambda: self.ctl("logs"))

    def _ctl_stop(self) -> None:
        out = self.ctl("stop")
        words = out.strip().split()
        if not (words == ["not-running"] or (len(words) == 2 and words[0] == "stopped")):
            raise self._ctl_error("stop", out)

    def start(self) -> int | None:
        pid, outdated = self.process_info()
        if pid:
            if outdated:
                log.warning("[%s] pid %d runs a binary that deploy has replaced; "
                            "use `restart` to switch", self.pc.name, pid)
            else:
                log.info("[%s] already running (pid %d)", self.pc.name, pid)
            return pid
        if self.cfg.fixed_entry:
            return self._ctl_start()
        d = shlex.quote(self.dir)
        adsp = shlex.quote(adsp_library_path(self.dir))
        cmd = " ".join(shlex.quote(a) for a in server_argv(self.cfg, self.dir))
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
        script = (
            "trap '' HUP\n"
            f"cd {d} || exit 10\n"
            f"[ -x {shlex.quote(self.path(BINARY))} ] || exit 11\n"
            f"{token_env}LD_LIBRARY_PATH={d} ADSP_LIBRARY_PATH={adsp} "
            f"setsid nohup {cmd} > {shlex.quote(self.path('nohup.out'))} 2>&1 < /dev/null &\n"
            f"echo {LAUNCH_MARKER} $!\n"
            "exit 0\n")
        out = self.shell_stdin(script)
        if LAUNCH_MARKER not in out:
            raise AdbError("launch script did not confirm the launch (no marker in its output)")
        return self._wait_healthy(lambda: self.shell(
            f"tail -n 20 {shlex.quote(self.path('server.log'))} 2>/dev/null; "
            f"tail -n 5 {shlex.quote(self.path('nohup.out'))} 2>/dev/null; true"))

    def stop(self) -> bool:
        pid = self.process()
        if not pid:
            return False
        if self.cfg.fixed_entry:
            # The script reads and re-verifies the pid itself: no pid in argv.
            self._ctl_stop()
        else:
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


def bundle_files(cfg: SupervisorConfig, bundle: str, model: str | None) -> dict[str, str]:
    """remote name -> local path for a bundle directory (the Actions artifact)
    plus, optionally, the model.  Raises BundleError naming what is missing,
    so a half-filled bundle is never pushed as if it were complete."""
    if not os.path.isdir(bundle):
        raise BundleError(f"bundle directory {bundle} does not exist")
    files = {}
    for name in sorted(os.listdir(bundle)):
        p = os.path.join(bundle, name)
        if os.path.isfile(p) and SAFE_NAME.fullmatch(name):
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
    for c in ("start", "stop", "restart", "status", "logs"):
        sp = sub.add_parser(c)
        sp.add_argument("--phone", action="append", help="phone name (default: all)")
    dp = sub.add_parser("deploy")
    dp.add_argument("--phone", action="append")
    dp.add_argument("--bundle", required=True, help="directory from the Actions artifact")
    dp.add_argument("--model", help="HTP context binary to push as model_file")
    sub.add_parser("watch")
    sub.add_parser("allowlist", help="print, per phone, every command a fixed-entry "
                   "supervisor execs in the adb pod outside deploy (JSON)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    try:
        cfg = load_config(args.config)
    except (ValueError, TypeError) as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    if args.cmd == "allowlist":
        if not cfg.fixed_entry:
            print("allowlist needs fixed_entry: true (otherwise commands are not fixed)",
                  file=sys.stderr)
            return 2
        print(json.dumps(exec_allowlist(cfg), indent=2))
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
                if cfg.fixed_entry:
                    print(p.ctl("logs"))
                else:
                    print(p.shell(f"tail -n 50 {shlex.quote(p.path('server.log'))} 2>/dev/null; "
                                  "true"))
        except (AdbError, BundleError, OSError) as exc:
            print(f"{p.pc.name}: {exc}", file=sys.stderr)
            rc = 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
