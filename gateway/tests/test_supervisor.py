import hashlib
import json
import logging
import os
import re
import shlex
import shutil
import subprocess
import time
import traceback

import pytest

from catgw import supervisor as sv

EXE = "/data/local/tmp/cat-npu/cat-npu-server"


def cfg(**kw):
    base = dict(phones=[sv.PhoneConfig(name="phone-a", namespace="phones",
                                       target="deploy/adb-phone-a",
                                       adb_serial="phone-a.example:7001",
                                       url="http://127.0.0.1:1")],
                model_file="model.bin")
    base.update(kw)
    return sv.SupervisorConfig(**base)


def make_bundle(d, binary=b"bin-v1", skip=(), model=b"model"):
    """An Actions-style bundle directory; returns the model path (or None)."""
    d.mkdir(parents=True, exist_ok=True)
    for name, data in [(sv.BINARY, binary)] + [(n, n.encode()) for n in sv.RUNTIME_LIBS]:
        if name not in skip:
            (d / name).write_bytes(data)
    if model is None:
        return None
    (d / "model.bin").write_bytes(model)
    return str(d / "model.bin")


def put_all(remote, skip=()):
    for n in [sv.BINARY, "model.bin", *sv.RUNTIME_LIBS]:
        if n not in skip:
            remote.files[f"/data/local/tmp/cat-npu/{n}"] = n.encode()


class FakeRemote:
    """Just enough of the phone's shell to exercise the supervisor's commands.

    Models the one kernel behaviour that matters for upgrades: once the
    binary file is replaced under a running process, /proc/<pid>/exe reads
    '<path> (deleted)', so only a check that accepts that suffix finds it.
    """

    def __init__(self):
        self.files: dict[str, bytes] = {}
        self.pid = None
        self.next_pid = 4242
        self.exe_deleted = False
        self.calls: list[tuple] = []
        self.started_with: list[str] = []
        self.features = "shell_v2\ncmd\nstat_v2\n"
        self.launch_lost = False   # transport drops the script/output (what exec-in did)
        self.ctl_calls: list[str] = []

    def adb(self, *args, stdin=None, timeout=None):
        self.calls.append((args, stdin is not None))
        if args[0] == "features":
            return self.features
        if args[:3] == ("shell", "-T", "sh") and stdin is None:
            assert args[3] == "/data/local/tmp/cat-npu/ctl.sh" and len(args) == 5
            return self.ctl(args[4])
        if args[:3] == ("shell", "-T", "sh"):
            script = stdin.decode()                   # launch script fed via stdin
        elif args[0] == "exec-in":
            path = re.match(r"cat > (\S+)", args[1]).group(1)
            self.files[shlex.split(path)[0]] = stdin
            return ""
        else:
            script = args[1]
        if script.startswith("mkdir -p"):
            return "".join(f"{hashlib.sha256(v).hexdigest()}  {k.rsplit('/', 1)[1]}\n"
                           for k, v in self.files.items())
        if script.startswith("sha256sum"):
            p = shlex.split(script)[1]
            return f"{hashlib.sha256(self.files[p]).hexdigest()}  {p}\n"
        if script.startswith("chmod"):
            parts = shlex.split(script)
            self.files[parts[-1]] = self.files.pop(parts[-2])
            if parts[-1] == EXE and self.pid:
                self.exe_deleted = True
            return ""
        if script.startswith("pid=$(cat"):
            if not self.pid:
                return "stopped\n"
            if self.exe_deleted:
                return f"outdated {self.pid}\n" if f"{EXE} (deleted)" in script else "stopped\n"
            return f"running {self.pid}\n"
        if "setsid nohup" in script:
            if self.launch_lost:
                return ""
            self.started_with.append(script)
            self.pid, self.next_pid, self.exe_deleted = self.next_pid, self.next_pid + 1, False
            return f"{sv.LAUNCH_MARKER} {self.pid}\n"
        if "|| echo missing" in script:
            return "".join(f"missing {name}\n" for path, name in
                           re.findall(r"\[ -s ([^;\s]+) \] \|\| echo missing ([^;\s]+)", script)
                           if path not in self.files)
        if self.pid and script.startswith(f"pid={self.pid};"):
            if not self.exe_deleted or f"{EXE} (deleted)" in script:
                self.pid = None
            return ""
        return ""


    def ctl(self, verb):
        """What the generated ctl.sh answers (its real behaviour is tested
        with sh in test_ctl_script_*)."""
        self.ctl_calls.append(verb)
        if verb == "status":
            if not self.pid:
                return "stopped\n"
            return f"{'outdated' if self.exe_deleted else 'running'} {self.pid}\n"
        if verb == "missing":
            return "".join(f"missing {n}\n" for n in
                           [sv.BINARY, "model.bin", *sv.RUNTIME_LIBS, sv.TOKEN_FILE]
                           if f"/data/local/tmp/cat-npu/{n}" not in self.files)
        if verb == "start":
            if self.launch_lost:
                return ""
            self.started_with.append("ctl start")
            self.pid, self.next_pid, self.exe_deleted = self.next_pid, self.next_pid + 1, False
            return f"{sv.LAUNCH_MARKER} {self.pid}\n"
        if verb == "stop":
            self.pid = None
            return "stopped\n"
        if verb == "logs":
            return "log tail\n"
        raise AssertionError(verb)


@pytest.fixture
def phone(monkeypatch):
    remote = FakeRemote()
    p = sv.Phone(cfg(), cfg().phones[0])
    monkeypatch.setattr(p, "_adb", remote.adb)
    monkeypatch.setattr(p, "healthy", lambda timeout_s=2.0: {"ok": True})
    monkeypatch.setattr(sv.time, "sleep", lambda s: None)
    return p, remote


@pytest.mark.parametrize("remote_dir", [
    "/data/local/tmp",               # shared directory: not authorised
    "/data/local/tmp/",
    "/data/local/tmp/other",
    "/data/local/tmp/cat-npu2",
    "/data/local/tmp/cat-npu/../x",
    "/data/local/cat-npu",
])
def test_remote_dir_restricted_to_authorised_dir(tmp_path, remote_dir):
    f = tmp_path / "s.yaml"
    f.write_text(f"remote_dir: {remote_dir}\nphones: []\n")
    with pytest.raises(ValueError):
        sv.load_config(str(f))
    with pytest.raises(ValueError):
        sv.Phone(cfg(remote_dir=remote_dir), cfg().phones[0])


@pytest.mark.parametrize("remote_dir", ["/data/local/tmp/cat-npu", "/data/local/tmp/cat-npu/",
                                        "/data/local/tmp/cat-npu/v2"])
def test_remote_dir_accepted(tmp_path, remote_dir):
    f = tmp_path / "s.yaml"
    f.write_text(f"remote_dir: {remote_dir}\nphones: []\n")
    assert sv.load_config(str(f)).remote_dir == remote_dir.rstrip("/")


def test_token_not_allowed_in_server_args():
    with pytest.raises(ValueError):
        sv.validate(cfg(server_args=["--token", "x"]))


@pytest.mark.parametrize("args", [
    ["--pidfile", "/data/local/tmp/server.pid"],   # outside the authorised dir
    ["--log", "/sdcard/server.log"],
    ["--model", "/data/local/tmp/other.bin"],
    ["--backend-lib", "/data/local/tmp/libQnnHtp.so"],
    ["--system-lib", "/data/local/tmp/libQnnSystem.so"],
    ["--port", "1"],
    ["--perf", "high", "--daemon"],
    ["--fake", "1"],
    ["--threads"],
    ["--perf", "--pidfile"],
    ["--unknown", "x"],
])
def test_server_args_may_not_override_managed_options(args):
    with pytest.raises(ValueError):
        sv.validate(cfg(server_args=args))
    with pytest.raises(ValueError):
        sv.Phone(cfg(server_args=args), cfg().phones[0])


def test_allowed_server_args_and_example_config():
    sv.validate(cfg(server_args=["--perf", "high", "--threads", "4", "--classes", "0,15",
                                 "--log-level", "debug"]))
    here = os.path.dirname(os.path.abspath(__file__))
    c = sv.load_config(os.path.join(here, "..", "examples", "supervisor.yaml"))
    assert c.remote_dir == sv.AUTHORIZED_DIR and c.server_args
    assert [p.name for p in c.phones] == ["phone-a", "phone-b"]


def test_phone_values_come_from_config(tmp_path, monkeypatch):
    """Namespace, pod target, adb serial and URL are read from the config
    file and used as given - nothing deployment-specific is built in."""
    f = tmp_path / "s.yaml"
    f.write_text("phones:\n"
                 "  - name: p1\n"
                 "    namespace: ns-x\n"
                 "    target: deploy/pod-x\n"
                 "    adb_serial: host-x.test:7001\n"
                 "    url: http://host-x.test:8080\n")
    c = sv.load_config(str(f))
    pc = c.phones[0]
    assert (pc.namespace, pc.target, pc.adb_serial, pc.url) == \
        ("ns-x", "deploy/pod-x", "host-x.test:7001", "http://host-x.test:8080")
    p = sv.Phone(c, pc)
    seen = []

    def run(cmd, **kw):
        seen.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b"")

    monkeypatch.setattr(sv.subprocess, "run", run)
    p._adb("features")
    assert seen[0][:7] == ["kubectl", "-n", "ns-x", "exec", "-i", "deploy/pod-x", "--"]
    assert seen[0][7:10] == ["adb", "-s", "host-x.test:7001"]


@pytest.mark.parametrize("missing", sv.PHONE_FIELDS)
def test_phone_fields_required(tmp_path, missing):
    fields = {"name": "p1", "namespace": "ns", "target": "deploy/x",
              "adb_serial": "h.test:7001", "url": "http://h.test:8080"}
    del fields[missing]
    f = tmp_path / "s.yaml"
    f.write_text("phones:\n  - " + "\n    ".join(f"{k}: {v}" for k, v in fields.items()) + "\n")
    with pytest.raises(ValueError, match=rf"phones\[0\]\.{missing} is required"):
        sv.load_config(str(f))


def test_deploy_pushes_only_changed_files(phone, tmp_path):
    p, remote = phone
    model = make_bundle(tmp_path / "b", model=None)
    m = tmp_path / "yolo.bin"
    m.write_bytes(b"model")
    files = sv.bundle_files(p.cfg, str(tmp_path / "b"), str(m))
    assert set(files) == {"cat-npu-server", "model.bin", *sv.RUNTIME_LIBS}
    assert p.missing_files() == ["cat-npu-server", "model.bin", *sv.RUNTIME_LIBS]
    pushed = p.deploy(files)
    assert "cat-npu-server" in pushed and "model.bin" in pushed
    assert "libQnnHtpV75Skel.so" in pushed
    assert remote.files[EXE] == b"bin-v1"
    assert all(k.startswith("/data/local/tmp/cat-npu/") for k in remote.files)
    assert p.files_present()
    assert p.deploy(files) == []
    (tmp_path / "b" / "cat-npu-server").write_bytes(b"bin-v2")
    assert p.deploy(files) == ["cat-npu-server"]
    assert model is None


def test_files_present_requires_v75_runtime(phone):
    """A phone missing only the v75 skel is not complete."""
    p, remote = phone
    put_all(remote, skip=("libQnnHtpV75Skel.so",))
    assert p.missing_files() == ["libQnnHtpV75Skel.so"]
    assert not p.files_present()
    put_all(remote)
    assert p.files_present()


@pytest.mark.parametrize("skip,model,what", [
    (("libQnnHtpV75Skel.so",), b"m", "libQnnHtpV75Skel.so"),
    ((sv.BINARY,), b"m", sv.BINARY),
    ((), None, "model"),
])
def test_bundle_files_reports_what_is_missing(tmp_path, skip, model, what):
    make_bundle(tmp_path, skip=skip, model=model)
    with pytest.raises(sv.BundleError, match=what):
        sv.bundle_files(cfg(), str(tmp_path), str(tmp_path / "model.bin"))
    with pytest.raises(sv.BundleError):
        sv.bundle_files(cfg(), str(tmp_path / "nope"), None)


def test_start_is_detached_and_stop_verifies_exe(phone):
    p, remote = phone
    assert p.start() == 4242
    start = remote.started_with[0]
    launch = [a for a, has_stdin in remote.calls if has_stdin and a[0] != "exec-in"]
    assert launch == [("shell", "-T", "sh")]        # shell protocol: exit code comes back
    assert ("features",) in [a for a, _ in remote.calls]
    assert start.startswith("trap '' HUP\n")        # ignores hang-up even before setsid
    assert "|| exit 10" in start and "|| exit 11" in start
    assert f"setsid nohup {EXE}" in start
    assert "< /dev/null &" in start
    assert "ADSP_LIBRARY_PATH=" in start and "LD_LIBRARY_PATH=" in start
    assert "CAT_NPU_TOKEN" not in start
    assert p.start() == 4242  # already running: no second launch
    assert len(remote.started_with) == 1
    assert p.stop()
    stop = [a[1] for a, _ in remote.calls if a[0] == "shell" and a[1].startswith("pid=4242;")][0]
    assert "readlink /proc/$pid/exe" in stop and "pkill" not in stop and "killall" not in stop
    assert not p.stop()


def test_start_refuses_without_shell_v2(phone):
    """Without the shell protocol the remote exit code is lost,
    so the supervisor does not launch at all."""
    p, remote = phone
    remote.features = "cmd\nstat_v2\n"
    with pytest.raises(sv.AdbError, match="shell_v2"):
        p.start()
    assert remote.started_with == []
    assert not any(a[0] == "exec-in" for a, _ in remote.calls)


def test_start_fails_fast_when_launch_is_not_confirmed(phone):
    """A launch whose script output never came back (what
    `adb exec-in` did on the phones) is an error right away, not a silent
    wait for health checks."""
    p, remote = phone
    remote.launch_lost = True
    with pytest.raises(sv.AdbError, match="did not confirm"):
        p.start()


def test_auto_recovery_restarts_via_verified_launch(phone, monkeypatch):
    """The watch loop's restart goes through the same launch."""
    p, remote = phone
    put_all(remote)
    p.cfg.watch.failures_before_restart = 1
    p.cfg.watch.min_restart_gap_s = 0
    health = iter([None])                           # first check fails, then healthy
    monkeypatch.setattr(p, "healthy", lambda timeout_s=2.0: next(health, {"ok": True}))

    class Done(Exception):
        pass

    def sleep(s):
        if s == p.cfg.watch.interval_s:
            raise Done
    monkeypatch.setattr(sv.time, "sleep", sleep)
    with pytest.raises(Done):
        sv.watch(p.cfg, [p])
    assert len(remote.started_with) == 1 and remote.pid == 4242
    assert ("shell", "-T", "sh") in [a for a, _ in remote.calls]


class Done(Exception):
    pass


def two_phones(monkeypatch, bundle_dir=""):
    """phone-a and phone-b, each on its own fake phone, both failing health
    once; returns (phones, remotes, alerts)."""
    c = cfg(bundle_dir=bundle_dir, phones=[
        sv.PhoneConfig(name=n, namespace="phones", target=f"deploy/adb-{n}",
                       adb_serial=f"{n}.example:7001",
                       url="http://127.0.0.1:1") for n in ("phone-a", "phone-b")])
    c.watch.failures_before_restart = 1
    c.watch.min_restart_gap_s = 0
    phones, remotes = [], {}
    for pc in c.phones:
        r = FakeRemote()
        ph = sv.Phone(c, pc)
        health = iter([None])
        monkeypatch.setattr(ph, "_adb", r.adb)
        monkeypatch.setattr(ph, "healthy", lambda timeout_s=2.0, h=health: next(h, {"ok": True}))
        phones.append(ph)
        remotes[pc.name] = r
    alerts = []

    class RecordingAlerter:
        def __init__(self, *a, **kw):
            pass

        def notify(self, key, title, body, force=False):
            alerts.append((key, body))
            return True

        def reset(self, key):
            pass

    def sleep(s):
        if s == c.watch.interval_s:
            raise Done
    monkeypatch.setattr(sv, "Alerter", RecordingAlerter)
    monkeypatch.setattr(sv.time, "sleep", sleep)
    return c, phones, remotes, alerts


@pytest.mark.parametrize("skip,model,what", [
    ((), None, "model"),                       # model not in bundle_dir yet
    ((sv.BINARY,), b"m", sv.BINARY),
])
def test_watch_survives_incomplete_bundle_and_keeps_other_phone(monkeypatch, tmp_path,
                                                                 skip, model, what):
    """Phone-a needs files but the bundle can not provide them:
    alert for phone-a, and phone-b is still restarted in the same pass."""
    make_bundle(tmp_path, skip=skip, model=model)
    c, phones, remotes, alerts = two_phones(monkeypatch, str(tmp_path))
    put_all(remotes["phone-b"])                  # phone-b only needs a restart
    with pytest.raises(Done):                  # i.e. the loop went on to sleep
        sv.watch(c, phones)
    assert [k for k, _ in alerts] == ["phone-files:phone-a", "phone-restart:phone-b"]
    assert what in alerts[0][1]
    assert remotes["phone-a"].started_with == []
    assert remotes["phone-b"].pid == 4242


def test_watch_redeploys_missing_skel_then_starts(monkeypatch, tmp_path):
    """Only the skel is missing on the phone -> it is pushed
    from the bundle (no model needed in bundle_dir) and the service started."""
    make_bundle(tmp_path, model=None)
    c, phones, remotes, alerts = two_phones(monkeypatch, str(tmp_path))
    put_all(remotes["phone-a"], skip=("libQnnHtpV75Skel.so",))
    put_all(remotes["phone-b"])
    with pytest.raises(Done):
        sv.watch(c, phones)
    assert remotes["phone-a"].files["/data/local/tmp/cat-npu/libQnnHtpV75Skel.so"] == \
        b"libQnnHtpV75Skel.so"
    assert remotes["phone-a"].pid == 4242 and remotes["phone-b"].pid == 4242
    assert [k for k, _ in alerts] == ["phone-restart:phone-a", "phone-restart:phone-b"]


def test_watch_unexpected_error_on_one_phone_does_not_stop_watch(monkeypatch):
    c, phones, remotes, alerts = two_phones(monkeypatch)
    for r in remotes.values():
        put_all(r)

    def boom(*a, **kw):
        raise RuntimeError("unexpected")
    monkeypatch.setattr(phones[0], "start", boom)
    with pytest.raises(Done):
        sv.watch(c, phones)
    assert [k for k, _ in alerts] == ["phone-error:phone-a", "phone-restart:phone-b"]
    assert remotes["phone-b"].pid == 4242


def test_upgrade_while_running_then_restart(phone, tmp_path):
    """Deploy replaces the binary under a running instance; the
    old instance must still be found, reported as outdated and stopped by
    restart, so the new one can bind the port."""
    p, remote = phone
    make_bundle(tmp_path, model=None)
    p.deploy(sv.bundle_files(p.cfg, str(tmp_path), None))
    assert p.start() == 4242
    (tmp_path / "cat-npu-server").write_bytes(b"bin-v2")
    assert p.deploy(sv.bundle_files(p.cfg, str(tmp_path), None)) == ["cat-npu-server"]
    assert p.process_info() == (4242, True)
    assert p.start() == 4242          # start alone does not launch a second instance
    assert len(remote.started_with) == 1
    assert p.stop()                   # restart = stop + start
    assert remote.pid is None
    assert p.start() == 4243
    assert p.process_info() == (4243, False)


def test_token_used_for_launch_and_health(monkeypatch):
    """With a token the service is launched with it (via env,
    not argv) and the supervisor's own health checks send it."""
    remote = FakeRemote()
    c = cfg(token="s3cret")
    p = sv.Phone(c, c.phones[0])
    monkeypatch.setattr(p, "_adb", remote.adb)
    monkeypatch.setattr(sv.time, "sleep", lambda s: None)
    seen = []

    class Resp:
        status = 200
        data = json.dumps({"ok": True}).encode()

    def request(method, url, headers=None, timeout=None):
        seen.append(headers or {})
        return Resp() if (headers or {}).get("X-Cat-Npu-Token") == "s3cret" else type(
            "R", (), {"status": 401, "data": b"unauthorized"})()

    monkeypatch.setattr(p.http, "request", request)
    assert p.start() == 4242
    assert "CAT_NPU_TOKEN=s3cret " in remote.started_with[0]
    assert "--token" not in remote.started_with[0]
    assert seen and all(h.get("X-Cat-Npu-Token") == "s3cret" for h in seen)


def test_token_never_in_argv_logs_or_errors(monkeypatch, caplog):
    """The token reaches the phone only through stdin; the
    kubectl/adb argv, the supervisor's log lines and its exceptions never
    contain it - also when a command fails or times out."""
    secret = "s3cret-token-123"
    remote = FakeRemote()
    c = cfg(token=secret)
    p = sv.Phone(c, c.phones[0])
    argvs, stdins = [], []
    mode = {"fail": None}

    def run(cmd, input=None, capture_output=None, timeout=None):
        argvs.append(cmd)
        if input is not None:
            stdins.append(input)
        if mode["fail"] == "timeout":
            raise subprocess.TimeoutExpired(cmd, timeout)
        if mode["fail"] == "rc":
            return subprocess.CompletedProcess(cmd, 1, b"", f"sh: bad CAT_NPU_TOKEN={secret}".encode())
        adb_args = cmd[cmd.index("-s") + 2:]
        out = remote.adb(*adb_args, stdin=input)
        return subprocess.CompletedProcess(cmd, 0, out.encode(), b"")

    monkeypatch.setattr(sv.subprocess, "run", run)
    monkeypatch.setattr(p, "healthy", lambda timeout_s=2.0: {"ok": True})
    monkeypatch.setattr(sv.time, "sleep", lambda s: None)
    caplog.set_level(logging.DEBUG, logger="catgw.supervisor")

    assert p.start() == 4242
    assert f"CAT_NPU_TOKEN={secret}" in remote.started_with[0]      # it did reach the phone
    assert any(secret.encode() in i for i in stdins)
    assert all(secret not in " ".join(a) for a in argvs)
    remote.pid = None
    for fail in ("rc", "timeout"):
        mode["fail"] = fail
        with pytest.raises(sv.AdbError) as exc:
            p.start()
        assert secret not in str(exc.value)
    assert all(secret not in " ".join(a) for a in argvs)
    assert secret not in caplog.text


@pytest.mark.parametrize("yaml_text", [
    "server_args: [--token, SECRET-123, --daemon]\n",          # odd length
    "server_args: [--token, SECRET-123]\n",
    "server_args: [SECRET-123, x]\n",                          # misaligned
    "server_args: [--perf, --x, SECRET-123]\n",
    "token: SECRET-123\nremote_dir: /data/local/tmp\n",
    "token: 'SECRET-123\nphones: []\n",                       # broken YAML
])
def test_config_errors_never_echo_values(tmp_path, capsys, yaml_text):
    """Config errors describe the format, never the values."""
    f = tmp_path / "s.yaml"
    f.write_text(yaml_text)
    with pytest.raises(ValueError) as exc:
        sv.load_config(str(f))
    assert "SECRET" not in "".join(traceback.format_exception(exc.value))
    assert sv.main(["-c", str(f), "status"]) == 2
    err = capsys.readouterr().err
    assert "config error" in err and "SECRET" not in err


@pytest.mark.parametrize("yaml_text", [
    # a value pasted where a key belongs, in each section that takes keys
    "SECRET-123: x\nphones: []\n",
    "watch:\n  SECRET-123: 1\nphones: []\n",
    "phones:\n  - name: p1\n    namespace: ns\n    target: deploy/x\n"
    "    adb_serial: h.test:7001\n    url: http://h.test:8080\n    SECRET-123: x\n",
    "phones:\n  - SECRET-123\n",
    "phones: SECRET-123\n",
    "watch: SECRET-123\nphones: []\n",
])
def test_unknown_keys_never_echoed(tmp_path, capsys, yaml_text):
    """Unknown keys are counted, not printed: neither the exception, its
    traceback nor the CLI's stderr contains them."""
    f = tmp_path / "s.yaml"
    f.write_text(yaml_text)
    with pytest.raises(ValueError) as exc:
        sv.load_config(str(f))
    assert "SECRET" not in "".join(traceback.format_exception(exc.value))
    assert sv.main(["-c", str(f), "status"]) == 2
    err = capsys.readouterr().err
    assert "config error" in err and "SECRET" not in err


@pytest.mark.parametrize("yaml_text, what", [
    ("phones: ''\n", "phones must be a list"),
    ("phones: false\n", "phones must be a list"),
    ("phones: 0\n", "phones must be a list"),
    ("phones: {}\n", "phones must be a list"),
    ("watch: 0\nphones: []\n", "watch must be a mapping"),
    ("watch: ''\nphones: []\n", "watch must be a mapping"),
    ("watch: []\nphones: []\n", "watch must be a mapping"),
])
def test_wrong_type_is_a_config_error_not_empty(tmp_path, yaml_text, what):
    """A falsy value of the wrong type (e.g. a mis-indented list) is reported,
    not silently treated as "no phones" / default watch settings."""
    f = tmp_path / "s.yaml"
    f.write_text(yaml_text)
    with pytest.raises(ValueError, match=what):
        sv.load_config(str(f))


def test_absent_or_null_sections_mean_empty(tmp_path):
    f = tmp_path / "s.yaml"
    f.write_text("phones:\nwatch:\n")
    c = sv.load_config(str(f))
    assert c.phones == [] and c.watch == sv.WatchConfig()


def test_unknown_phone_key_reports_position_and_allowed_fields(tmp_path):
    f = tmp_path / "s.yaml"
    f.write_text("phones:\n  - name: p1\n    namespace: ns\n    target: deploy/x\n"
                 "    adb_serial: h.test:7001\n    url: http://h.test:8080\n    tokn: x\n")
    with pytest.raises(ValueError, match=r"phones\[0\]: 1 unknown field\(s\); allowed: name, "
                                         r"namespace, target, adb_serial, url"):
        sv.load_config(str(f))


def test_token_from_env(tmp_path, monkeypatch):
    f = tmp_path / "s.yaml"
    f.write_text("phones: []\n")
    monkeypatch.setenv("CAT_NPU_TOKEN", "abc")
    assert sv.load_config(str(f)).token == "abc"


def test_unsafe_names_rejected(phone):
    p, _ = phone
    with pytest.raises(ValueError):
        p.path("../etc/passwd")
    with pytest.raises(ValueError):
        p.path("a b")


# ----------------------------------------------------------------- ctl mode
CTL = "/data/local/tmp/cat-npu/ctl.sh"
ALLOWED_CTL_ADB = {("features",)} | {("shell", "-T", "sh", CTL, v) for v in sv.CTL_VERBS}


def ctl_phone(monkeypatch, token="s3cret-ctl", **kw):
    """A ctl-mode phone whose kubectl calls go through subprocess.run, so the
    full argv is visible; returns (phone, remote, argvs, stdins)."""
    remote = FakeRemote()
    c = cfg(control="ctl", token=token, **kw)
    p = sv.Phone(c, c.phones[0])
    argvs, stdins = [], []

    def run(cmd, input=None, capture_output=None, timeout=None):
        argvs.append(cmd)
        stdins.append(input)
        adb_args = cmd[cmd.index("-s") + 2:]
        out = remote.adb(*adb_args, stdin=input)
        return subprocess.CompletedProcess(cmd, 0, out.encode(), b"")

    monkeypatch.setattr(sv.subprocess, "run", run)
    monkeypatch.setattr(p, "healthy", lambda timeout_s=2.0: {"ok": True})
    monkeypatch.setattr(sv.time, "sleep", lambda s: None)
    return p, remote, argvs, stdins


def test_ctl_mode_only_runs_the_fixed_argv(monkeypatch):
    """Everything a ctl-mode supervisor does - status, missing, start, stop,
    logs and a watch-loop restart - is one of the fixed adb argvs a cluster
    policy can allow, never with stdin (and kubectl without -i)."""
    p, remote, argvs, stdins = ctl_phone(monkeypatch)
    put_all(remote)
    remote.files[f"/data/local/tmp/cat-npu/{sv.TOKEN_FILE}"] = b"s3cret-ctl"
    assert p.missing_files() == []
    assert p.start() == 4242
    assert p.process_info() == (4242, False)
    assert p.start() == 4242 and remote.started_with == ["ctl start"]
    assert p.stop() and not p.stop()
    assert "log tail" in p.log_tail()
    p.cfg.watch.failures_before_restart = 1
    p.cfg.watch.min_restart_gap_s = 0
    health = iter([None])
    monkeypatch.setattr(p, "healthy", lambda timeout_s=2.0: next(health, {"ok": True}))

    def sleep(s):
        if s == p.cfg.watch.interval_s:
            raise Done
    monkeypatch.setattr(sv.time, "sleep", sleep)
    with pytest.raises(Done):
        sv.watch(p.cfg, [p])
    assert remote.pid == 4243
    assert set(remote.ctl_calls) == set(sv.CTL_VERBS)
    prefix = ["kubectl", "-n", "phones", "exec", "deploy/adb-phone-a", "--",
              "adb", "-s", "phone-a.example:7001"]
    for cmd in argvs:
        assert cmd[:9] == prefix, cmd
        assert tuple(cmd[9:]) in ALLOWED_CTL_ADB, cmd
    assert all(i is None for i in stdins)
    assert all("s3cret-ctl" not in " ".join(c) for c in argvs)


def test_ctl_mode_missing_files_alert_without_redeploy(monkeypatch):
    """No bundle_dir in ctl mode: missing files (incl. the token file) only
    alert; nothing is pushed and nothing outside the fixed argv runs."""
    c, phones, remotes, alerts = two_phones(monkeypatch)
    for ph in phones:
        ph.cfg.control, ph.cfg.token = "ctl", "t"
    put_all(remotes["phone-a"])                  # token file missing on phone-a
    put_all(remotes["phone-b"])
    remotes["phone-b"].files[f"/data/local/tmp/cat-npu/{sv.TOKEN_FILE}"] = b"t"
    with pytest.raises(Done):
        sv.watch(c, phones)
    assert [k for k, _ in alerts] == ["phone-files:phone-a", "phone-restart:phone-b"]
    assert sv.TOKEN_FILE in alerts[0][1]
    for r in remotes.values():
        assert all(a[0] != "exec-in" for a, _ in r.calls)


@pytest.mark.parametrize("kw, what", [
    (dict(control="ctl", token=""), "needs a token"),
    (dict(control="ctl", token="t", bundle_dir="/b"), "bundle_dir"),
    (dict(control="adb"), "control must be"),
    (dict(model_file="token"), "model_file"),
    (dict(model_file="ctl.sh"), "model_file"),
])
def test_ctl_config_validation(kw, what):
    with pytest.raises(ValueError, match=what):
        sv.validate(cfg(**kw))


def test_install_ctl_pushes_script_and_token_over_stdin(monkeypatch):
    """install-ctl (operator credentials) writes ctl.sh and the token file;
    the token only travels over stdin and is not in ctl.sh, argv or logs."""
    p, remote, argvs, stdins = ctl_phone(monkeypatch, token="s3cret-install")
    assert p.install_ctl() == [sv.CTL_SCRIPT, sv.TOKEN_FILE]
    assert remote.files[CTL] == sv.render_ctl(p.cfg).encode()
    assert remote.files[f"/data/local/tmp/cat-npu/{sv.TOKEN_FILE}"] == b"s3cret-install"
    assert b"s3cret-install" not in remote.files[CTL]
    assert all("s3cret-install" not in " ".join(c) for c in argvs)
    chmods = [c[-1] for c in argvs if c[-1].startswith("chmod ")]
    assert any(x.startswith("chmod 600 ") and x.endswith(f"/{sv.TOKEN_FILE}") for x in chmods)
    assert p.install_ctl() == []                 # up to date: nothing pushed again


def test_render_ctl_cli_has_no_token(tmp_path, capsys, monkeypatch):
    f = tmp_path / "s.yaml"
    f.write_text("control: ctl\nmodel_file: m.bin\nserver_args: [--perf, high]\nphones: []\n")
    monkeypatch.setenv("CAT_NPU_TOKEN", "s3cret-render")
    assert sv.main(["-c", str(f), "render-ctl"]) == 0
    out = capsys.readouterr().out
    assert "s3cret-render" not in out
    assert "--perf high" in out and "/data/local/tmp/cat-npu/m.bin" in out
    for verb in sv.CTL_VERBS:
        assert f"\n{verb})\n" in out


def _local_ctl(tmp_path, **kw):
    """ctl.sh rendered for the authorised dir, with that path swapped for a
    temp dir so it can run here with sh."""
    script = sv.render_ctl(cfg(control="ctl", token="t", **kw))
    d = tmp_path / "cat-npu"
    d.mkdir()
    path = d / "ctl.sh"
    path.write_text(script.replace("/data/local/tmp/cat-npu", str(d)))
    return d, path


def _sh(path, verb):
    return subprocess.run(["sh", str(path), verb], capture_output=True, text=True, timeout=20)


needs_sh = pytest.mark.skipif(not shutil.which("sh"), reason="needs sh")


@needs_sh
def test_ctl_script_syntax_and_verbs(tmp_path):
    d, ctl = _local_ctl(tmp_path)
    assert subprocess.run(["sh", "-n", str(ctl)]).returncode == 0
    assert _sh(ctl, "status").stdout == "stopped\n"
    assert _sh(ctl, "stop").stdout == "stopped\n"
    missing = _sh(ctl, "missing").stdout.split("\n")
    assert missing[:-1] == [f"missing {n}" for n in
                            [sv.BINARY, "model.bin", *sv.RUNTIME_LIBS, sv.TOKEN_FILE]]
    for n in [sv.BINARY, "model.bin", *sv.RUNTIME_LIBS]:
        (d / n).write_bytes(b"x")
    assert _sh(ctl, "missing").stdout == f"missing {sv.TOKEN_FILE}\n"
    (d / sv.BINARY).chmod(0o755)
    assert _sh(ctl, "start").returncode == 12          # no token file: refuses to start
    for bad in ("", "sh", "status;id", "restart"):
        r = _sh(ctl, bad)
        assert r.returncode == 2 and r.stdout == ""
    # a pidfile naming some other process is not ours: never reported or killed
    (d / "server.pid").write_text(f"{os.getpid()}\n")
    assert _sh(ctl, "status").stdout == "stopped\n"
    assert _sh(ctl, "stop").stdout == "stopped\n"


FAKE_SERVER_C = r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
int main(int argc, char **argv) {
    const char *pf = 0, *tok = getenv("CAT_NPU_TOKEN");
    for (int i = 1; i + 1 < argc; i++) if (!strcmp(argv[i], "--pidfile")) pf = argv[i + 1];
    if (!tok || strcmp(tok, "t") || !pf) return 3;
    FILE *f = fopen(pf, "w");
    if (!f) return 4;
    fprintf(f, "%d\n", (int)getpid());
    fclose(f);
    for (;;) pause();
}
"""


@needs_sh
@pytest.mark.skipif(not (shutil.which("cc") and shutil.which("setsid") and shutil.which("nohup")),
                    reason="needs cc, setsid and nohup")
def test_ctl_script_start_status_stop_with_a_real_process(tmp_path):
    """start detaches the server with the token from the token file in its
    environment; status finds it by pidfile + /proc/<pid>/exe; stop ends
    exactly that process."""
    d, ctl = _local_ctl(tmp_path)
    src = tmp_path / "fake.c"
    src.write_text(FAKE_SERVER_C)
    subprocess.run(["cc", "-o", str(d / sv.BINARY), str(src)], check=True)
    for n in ["model.bin", *sv.RUNTIME_LIBS]:
        (d / n).write_bytes(b"x")
    (d / sv.TOKEN_FILE).write_text("t")
    pid = None
    try:
        r = _sh(ctl, "start")
        assert r.returncode == 0 and r.stdout.startswith(sv.LAUNCH_MARKER), r
        for _ in range(100):
            st = _sh(ctl, "status").stdout.split()
            if st[0] == "running":
                pid = int(st[1])
                break
            time.sleep(0.05)
        assert pid, "server did not come up"
        environ = open(f"/proc/{pid}/environ", "rb").read().split(b"\0")
        assert b"CAT_NPU_TOKEN=t" in environ
        assert _sh(ctl, "start").stdout.startswith(f"{sv.LAUNCH_MARKER} {pid}")  # no 2nd one
        assert _sh(ctl, "stop").stdout == f"stopped {pid}\n"
        assert _sh(ctl, "status").stdout == "stopped\n"
        for _ in range(100):
            if not os.path.exists(f"/proc/{pid}") or \
                    open(f"/proc/{pid}/stat").read().split()[2] == "Z":
                break
            time.sleep(0.05)
        else:
            raise AssertionError("process still running after stop")
        pid = None
    finally:
        if pid:
            os.kill(pid, 9)
