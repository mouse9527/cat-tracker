import hashlib
import json
import logging
import os
import re
import shlex
import subprocess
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

    def adb(self, *args, stdin=None, timeout=None):
        self.calls.append((args, stdin is not None))
        if args[0] == "features":
            return self.features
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


UNSAFE_DIRS = [
    "/data/local/tmp/cat-npu/a b",   # adb joins its args into a remote shell line:
    "/data/local/tmp/cat-npu/a;id",  # only plain names may follow the authorised dir
    "/data/local/tmp/cat-npu/$(id)",
    "/data/local/tmp/cat-npu/x'y",
    "/data/local/tmp/cat-npu/v2/*",
    "/data/local/tmp/cat-npu/a\tb",
    "/data/local/tmp/cat-npu/a\n",   # a trailing newline is not a plain name either
    "/data/local/tmp/cat-npu/a\n/",
    "/data/local/tmp/cat-npu/a\nb",
]


@pytest.mark.parametrize("remote_dir", UNSAFE_DIRS)
def test_fixed_entry_remote_dir_components_are_plain_names(tmp_path, remote_dir):
    f = tmp_path / "s.yaml"
    f.write_text(f"fixed_entry: true\nremote_dir: {json.dumps(remote_dir)}\nphones: []\n")
    with pytest.raises(ValueError, match="may only use names"):
        sv.load_config(str(f))
    with pytest.raises(ValueError):
        sv.Phone(cfg(remote_dir=remote_dir, fixed_entry=True), cfg().phones[0])


@pytest.mark.parametrize("remote_dir", UNSAFE_DIRS)
def test_default_mode_keeps_accepting_quoted_dirs(tmp_path, remote_dir):
    """The default mode quotes every remote path itself: existing configs
    with such a directory still load, and the path stays one quoted word."""
    f = tmp_path / "s.yaml"
    f.write_text(f"remote_dir: {json.dumps(remote_dir)}\nphones: []\n")
    assert sv.load_config(str(f)).remote_dir == remote_dir.rstrip("/")
    c = cfg(remote_dir=remote_dir)
    p = sv.Phone(c, c.phones[0])
    assert shlex.quote(p.path("server.pid")) in p._pid_check_script()


@pytest.mark.parametrize("name", ["model.bin\n", "a b", "../x", ""])
def test_plain_file_names_are_whole_matches(name):
    with pytest.raises(ValueError):
        sv.validate(cfg(model_file=name))
    p = sv.Phone(cfg(), cfg().phones[0])
    with pytest.raises(ValueError):
        p.path(name)


@pytest.mark.parametrize("remote_dir", ["/data/local/tmp/cat-npu", "/data/local/tmp/cat-npu/",
                                        "/data/local/tmp/cat-npu/v2",
                                        "/data/local/tmp/cat-npu/v2/a_b-1.0"])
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


# ---------------------------------------------------------------- fixed entry
DIR = "/data/local/tmp/cat-npu"
CTL = f"{DIR}/ctl.sh"


def fixed_cfg(**kw):
    c = cfg(fixed_entry=True, **kw)
    sv.validate(c)
    return c


class FakeCtlPhone:
    """A phone that runs the control script's sub-commands (state only; the
    script's real shell behaviour is tested against the host build below)
    plus the shell commands `deploy` uses.  Every kubectl argv and whether
    stdin was attached is recorded."""

    def __init__(self, c):
        self.c = c
        self.files: dict[str, bytes] = {}
        self.pid = None
        self.next_pid = 4242
        self.stuck = False        # survives SIGKILL
        self.chmod_ignored = False  # chmod "succeeds" but the mode stays
        self.modes: dict[str, str] = {}
        self.argvs: list[tuple[list[str], bool]] = []

    def install(self, script_cfg=None, skip=()):
        put_all(self, skip=skip)
        self.files[CTL] = sv.ctl_script(script_cfg or self.c).encode()

    def run(self, cmd, input=None, capture_output=None, timeout=None):
        self.argvs.append((list(cmd), input is not None))
        a = cmd[cmd.index("--") + 1:]
        assert a[:3] == ["adb", "-s", self.c.phones[0].adb_serial]
        a = a[3:]

        def ok(out=""):
            return subprocess.CompletedProcess(cmd, 0, out.encode(), b"")

        def err(rc, msg):
            return subprocess.CompletedProcess(cmd, rc, b"", msg.encode())

        if a[:2] == ["shell", "sh"] and len(a) == 4 and a[2] == CTL:
            if CTL not in self.files:
                return err(2, f"sh: {CTL}: No such file or directory")
            return self.ctl(a[3], ok, err)
        if a[0] == "exec-in":
            path = re.search(r"cat > (\S+)", a[1]).group(1)
            if "rm -f" in a[1]:
                self.files.pop(path, None)
                self.modes.pop(path, None)
            if "set -C" in a[1] and path in self.files:
                return ok()                       # noclobber: nothing written
            self.files[path] = input
            self.modes.setdefault(path, "600" if "umask 077" in a[1] else "644")
            return ok()
        if a[0] == "shell" and len(a) == 2:
            s = a[1]
            if s.startswith("mkdir -p"):
                return ok("".join(f"{hashlib.sha256(v).hexdigest()}  {k.rsplit('/', 1)[1]}\n"
                                  for k, v in self.files.items()))
            if s.startswith("sha256sum"):
                p = shlex.split(s)[1]
                return ok(f"{hashlib.sha256(self.files[p]).hexdigest()}  {p}\n")
            if s.startswith("chmod") and "stat -c %a" in s:
                path = shlex.split(s)[2]
                if not self.chmod_ignored:
                    self.modes[path] = shlex.split(s)[1]
                return ok(self.modes.get(path, "644") + "\n")
            if s.startswith("chmod"):
                parts = shlex.split(s)
                self.files[parts[-1]] = self.files.pop(parts[-2])
                self.modes.pop(parts[-2], None)
                if not self.chmod_ignored:
                    self.modes[parts[-1]] = parts[1]
                return ok()
        return err(1, "unexpected command")

    def ctl(self, sub, ok, err):
        script = self.files[CTL].decode()
        if sub == "check":
            need = [sv.BINARY, self.c.model_file, *sv.RUNTIME_LIBS]
            out = "".join(f"missing {n}\n" for n in need if f"{DIR}/{n}" not in self.files)
            if "NEED_TOKEN=1" in script and f"{DIR}/token" not in self.files:
                out += "missing token\n"
            return ok(out + f"ctl-version {sv.ctl_version(script)}\n")
        if sub == "status":
            return ok(f"running {self.pid}\n" if self.pid else "stopped\n")
        if sub == "start":
            if self.pid:
                return ok(f"already {self.pid}\n")
            if f"{DIR}/{sv.BINARY}" not in self.files:
                return err(11, "ctl-error binary missing or not executable")
            self.pid, self.next_pid = self.next_pid, self.next_pid + 1
            return ok(f"{sv.LAUNCH_MARKER} {self.pid}\n")
        if sub == "stop":
            if not self.pid:
                return ok("not-running\n")
            if self.stuck:
                return ok(f"still-running {self.pid}\n")
            pid, self.pid = self.pid, None
            return ok(f"stopped {pid}\n")
        if sub == "logs":
            return ok("server log tail\n")
        return err(2, "usage")


def fixed_watch_pass(monkeypatch, setup, healthy):
    """One watch pass over one fixed-entry phone; returns (fake phone, alerts)."""
    c = fixed_cfg()
    c.watch.failures_before_restart = 1
    c.watch.min_restart_gap_s = 0
    fake = FakeCtlPhone(c)
    setup(fake)
    p = sv.Phone(c, c.phones[0])
    monkeypatch.setattr(sv.subprocess, "run", fake.run)
    monkeypatch.setattr(p, "healthy", lambda timeout_s=2.0: healthy(fake))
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
    with pytest.raises(Done):
        sv.watch(c, [p])
    return fake, alerts


def hung(fake):
    """The running instance (pid 4242) is hung; a new one is healthy."""
    fake.pid, fake.next_pid = 4242, 4243


WATCH_SCENARIOS = {
    # name: (setup, healthy(fake), expected alert key)
    "hung-restarted": (lambda f: (f.install(), hung(f)),
                       lambda f: f.pid is not None and f.pid != 4242, "phone-restart:phone-a"),
    "stopped-started": (lambda f: f.install(), lambda f: f.pid is not None,
                        "phone-restart:phone-a"),
    "files-missing": (lambda f: f.install(skip=("libQnnHtpV75Skel.so",)), lambda f: False,
                      "phone-files:phone-a"),
    "ctl-outdated": (lambda f: f.install(script_cfg=fixed_cfg(port=1)), lambda f: False,
                     "phone-files:phone-a"),
    "ctl-not-deployed": (lambda f: put_all(f), lambda f: False, "phone-unreachable:phone-a"),
    "never-healthy": (lambda f: f.install(), lambda f: False, "phone-unreachable:phone-a"),
    "survives-kill": (lambda f: (f.install(), hung(f), setattr(f, "stuck", True)),
                      lambda f: False, "phone-unreachable:phone-a"),
}


@pytest.mark.parametrize("name", WATCH_SCENARIOS)
def test_fixed_entry_watch_scenarios(monkeypatch, name):
    setup, healthy, alert = WATCH_SCENARIOS[name]
    fake, alerts = fixed_watch_pass(monkeypatch, setup, healthy)
    assert [k for k, _ in alerts] == [alert]


def test_fixed_entry_watch_only_runs_allowlisted_commands(monkeypatch):
    """Every exec `watch` issues in any scenario - recovery, missing files,
    outdated or missing control script, failed start, unkillable process -
    is verbatim one of exec_allowlist()'s commands, with stdin off; and the
    scenarios together use the whole list, so it is not wider than needed."""
    c = fixed_cfg()
    allowed = {tuple(cmd) for cmd in sv.exec_allowlist(c)[0]["commands"]}
    assert allowed == {("adb", "-s", "phone-a.example:7001", "shell", "sh", CTL, sub)
                       for sub in ("check", "status", "start", "stop", "logs")}
    prefix = ["kubectl", "-n", "phones", "exec", "deploy/adb-phone-a", "--"]
    seen = set()
    for setup, healthy, _ in WATCH_SCENARIOS.values():
        fake, _ = fixed_watch_pass(monkeypatch, setup, healthy)
        assert fake.argvs
        for argv, has_stdin in fake.argvs:
            assert argv[:len(prefix)] == prefix and "-i" not in argv and not has_stdin
            assert tuple(argv[len(prefix):]) in allowed, argv
            seen.add(tuple(argv[len(prefix):]))
    assert seen == allowed


def test_fixed_entry_cli_commands_stay_in_allowlist(monkeypatch, tmp_path):
    """start / stop / restart / status / logs from the CLI use the same list."""
    f = tmp_path / "s.yaml"
    f.write_text("fixed_entry: true\nphones:\n  - name: phone-a\n    namespace: phones\n"
                 "    target: deploy/adb-phone-a\n    adb_serial: phone-a.example:7001\n"
                 "    url: http://127.0.0.1:1\n")
    c = sv.load_config(str(f))
    fake = FakeCtlPhone(c)
    fake.install()
    monkeypatch.setattr(sv.subprocess, "run", fake.run)
    monkeypatch.setattr(sv.Phone, "healthy", lambda self, timeout_s=2.0: {"ok": True})
    monkeypatch.setattr(sv.time, "sleep", lambda s: None)
    for cmd in ("status", "start", "restart", "logs", "stop", "stop"):
        assert sv.main(["-c", str(f), cmd]) == 0
    allowed = {tuple(x) for x in sv.exec_allowlist(c)[0]["commands"]}
    assert all(tuple(a[a.index("--") + 1:]) in allowed and not s for a, s in fake.argvs)
    assert fake.pid is None


def test_allowlist_cli_prints_commands(tmp_path, capsys):
    f = tmp_path / "s.yaml"
    f.write_text("fixed_entry: true\nphones:\n  - name: phone-a\n    namespace: phones\n"
                 "    target: deploy/adb-phone-a\n    adb_serial: phone-a.example:7001\n"
                 "    url: http://127.0.0.1:1\n")
    assert sv.main(["-c", str(f), "allowlist"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out == [{"phone": "phone-a", "namespace": "phones", "target": "deploy/adb-phone-a",
                    "commands": [["adb", "-s", "phone-a.example:7001", "shell", "sh", CTL, s]
                                 for s in ("check", "status", "start", "stop", "logs")]}]
    f.write_text("phones: []\n")
    assert sv.main(["-c", str(f), "allowlist"]) == 2


def test_fixed_entry_deploy_pushes_script_and_token_file(monkeypatch, tmp_path, caplog):
    """deploy pushes the generated script and the token (mode 600, created
    under umask 077); the token is in no argv and no log line; nothing is
    pushed twice; a config change re-pushes only the script, and until then
    `check` reports the phone's script as outdated."""
    secret = "s3cret-token-123"
    c = fixed_cfg(token=secret)
    fake = FakeCtlPhone(c)
    p = sv.Phone(c, c.phones[0])
    monkeypatch.setattr(sv.subprocess, "run", fake.run)
    caplog.set_level(logging.DEBUG, logger="catgw.supervisor")
    make_bundle(tmp_path / "b")
    files = sv.bundle_files(c, str(tmp_path / "b"), str(tmp_path / "b" / "model.bin"))
    pushed = p.deploy(files)
    assert "ctl.sh" in pushed and "token" in pushed
    assert fake.files[CTL] == sv.ctl_script(c).encode()
    assert fake.files[f"{DIR}/token"] == secret.encode()
    assert fake.modes[f"{DIR}/token"] == "600" and fake.modes[CTL] == "644"
    token_push = [a for a, s in fake.argvs if s and f"{DIR}/.token.tmp" in a[-1]]
    assert token_push and token_push[0][-1] == (f"umask 077 && rm -f {DIR}/.token.tmp && "
                                                f"set -C && cat > {DIR}/.token.tmp")
    assert all(secret not in " ".join(a) for a, _ in fake.argvs)
    assert secret not in caplog.text
    assert secret not in sv.ctl_script(c)                  # only NEED_TOKEN=1
    assert "NEED_TOKEN=1" in sv.ctl_script(c) and "NEED_TOKEN=0" in sv.ctl_script(fixed_cfg())
    assert p.missing_files() == []
    assert p.deploy(files) == []
    c2 = fixed_cfg(token=secret, port=9999)
    p2 = sv.Phone(c2, c2.phones[0])
    assert p2.missing_files() == ["ctl.sh (outdated: generated from another config, run deploy)"]
    assert p2.deploy(files) == ["ctl.sh"]
    assert p2.missing_files() == []


def test_fixed_entry_bundle_may_not_carry_generated_files(monkeypatch, tmp_path):
    c = fixed_cfg()
    fake = FakeCtlPhone(c)
    monkeypatch.setattr(sv.subprocess, "run", fake.run)
    make_bundle(tmp_path)
    (tmp_path / "ctl.sh").write_text("echo hi\n")
    with pytest.raises(sv.BundleError, match="ctl.sh"):
        sv.Phone(c, c.phones[0]).deploy(sv.bundle_files(c, str(tmp_path), None))
    assert fake.argvs == []


def test_fixed_entry_config_checks(tmp_path):
    with pytest.raises(ValueError, match="bundle_dir"):
        sv.validate(cfg(fixed_entry=True, bundle_dir="/bundle"))
    with pytest.raises(ValueError, match="fixed_entry"):
        sv.validate(cfg(fixed_entry="yes"))
    f = tmp_path / "s.yaml"
    f.write_text("fixed_entry: true\nphones: []\n")
    assert sv.load_config(str(f)).fixed_entry is True


def test_fixed_entry_rejects_unknown_answers(monkeypatch):
    """Without shell_v2 the exit code is lost: an answer that is not one of
    the script's own is an error, never "stopped" or "nothing missing"."""
    c = fixed_cfg()
    p = sv.Phone(c, c.phones[0])
    monkeypatch.setattr(sv.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(
        cmd, 0, b"sh: can't open ctl.sh\n", b""))
    for call in (p.process_info, p.missing_files, p.start):
        with pytest.raises(sv.AdbError, match="no valid answer"):
            call()
    with pytest.raises(ValueError):
        p.ctl("rm -rf /")


# The control script itself, run by a real shell against the host build of
# the service (--fake engine) in a temporary directory.
def _free_port():
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def host_ctl(tmp_path):
    import shutil
    binary = os.environ.get("CAT_NPU_SERVER_BIN")
    if not binary or not os.path.isdir("/proc/self") or not shutil.which("setsid"):
        pytest.skip("needs CAT_NPU_SERVER_BIN, /proc and setsid (CI)")
    d = tmp_path.resolve() / "cat-npu"
    d.mkdir()
    shutil.copy2(binary, d / sv.BINARY)
    for n in ["model.bin", *sv.RUNTIME_LIBS]:
        (d / n).write_bytes(b"x")
    port = _free_port()
    c = cfg(fixed_entry=True, port=port, token="tok-123", server_args=["--host", "127.0.0.1"])
    (d / "ctl.sh").write_text(sv.ctl_script(c, remote_dir=str(d), extra_args=("--fake",)))
    (d / "token").write_text("tok-123")
    os.chmod(d / "token", 0o600)

    def ctl(*args):
        r = subprocess.run(["sh", str(d / "ctl.sh"), *args], capture_output=True, text=True,
                           timeout=30, stdin=subprocess.DEVNULL)
        return r.returncode, r.stdout, r.stderr

    yield d, port, ctl
    # Only ever kill the service this fixture started: some tests put a
    # foreign pid (pytest's own) into the pidfile.
    try:
        pid = int((d / "server.pid").read_text().strip())
        if not _not_ours(pid, d):
            os.kill(pid, 9)
    except (OSError, ValueError):
        pass


def _health(port, token):
    import urllib3
    http = urllib3.PoolManager(retries=False)
    try:
        return http.request("GET", f"http://127.0.0.1:{port}/healthz",
                            headers={"X-Cat-Npu-Token": token} if token else {},
                            timeout=1).status
    except Exception:  # noqa: BLE001
        return None


def _wait(cond, timeout_s=15):
    import time as _t
    end = _t.monotonic() + timeout_s
    while _t.monotonic() < end:
        if cond():
            return True
        _t.sleep(0.05)
    return False


def test_ctl_script_on_host(host_ctl):
    d, port, ctl = host_ctl
    assert ctl("check")[:2] == (0, f"ctl-version {sv.ctl_version((d / 'ctl.sh').read_text())}\n")
    assert ctl("status")[:2] == (0, "stopped\n")
    assert ctl("stop")[:2] == (0, "not-running\n")

    rc, out, _ = ctl("start")
    assert rc == 0 and out.startswith(sv.LAUNCH_MARKER)
    assert _wait(lambda: _health(port, "tok-123") == 200)
    assert _health(port, None) == 401                     # the token reached the server
    pid = int((d / "server.pid").read_text())
    assert ctl("status")[:2] == (0, f"running {pid}\n")
    assert b"tok-123" not in open(f"/proc/{pid}/cmdline", "rb").read()
    assert ctl("start")[:2] == (0, f"already {pid}\n")    # no second instance
    assert ctl("logs")[0] == 0

    # deploy replaces the binary under the running instance
    tmp = d / ".new"
    tmp.write_bytes((d / sv.BINARY).read_bytes())
    os.chmod(tmp, 0o755)
    os.replace(tmp, d / sv.BINARY)
    assert ctl("status")[:2] == (0, f"outdated {pid}\n")
    assert ctl("stop")[:2] == (0, f"stopped {pid}\n")
    assert _wait(lambda: _not_ours(pid, d))
    assert _health(port, "tok-123") is None
    assert ctl("status")[:2] == (0, "stopped\n")


def _not_ours(pid, d):
    try:
        return not os.readlink(f"/proc/{pid}/exe").startswith(str(d))
    except OSError:
        return True


@pytest.mark.parametrize("content", ["{pytest}", "1; touch /tmp/x", "", "abc"])
def test_ctl_script_never_signals_a_foreign_pid(host_ctl, content):
    """The pid in the pidfile is only trusted if it is a number and its
    /proc/<pid>/exe is our binary: here it is pytest itself, or garbage."""
    d, _, ctl = host_ctl
    (d / "server.pid").write_text(content.format(pytest=os.getpid()))
    assert ctl("status")[:2] == (0, "stopped\n")
    assert ctl("stop")[:2] == (0, "not-running\n")
    os.kill(os.getpid(), 0)                                # still alive


def test_ctl_script_start_needs_token_and_files(host_ctl):
    d, _, ctl = host_ctl
    (d / "token").unlink()
    (d / "libQnnHtpV75Skel.so").unlink()
    rc, out, _ = ctl("check")
    assert rc == 0 and "missing libQnnHtpV75Skel.so\nmissing token\n" in out
    rc, out, err = ctl("start")
    assert rc == 12 and sv.LAUNCH_MARKER not in out and "token" in err
    assert ctl("status")[1] == "stopped\n"


@pytest.mark.parametrize("args", [[], ["bogus"], ["start", "extra"], ["status; id"]])
def test_ctl_script_rejects_other_arguments(host_ctl, args):
    d, _, ctl = host_ctl
    rc, out, err = ctl(*args)
    assert rc == 2 and out == "" and "usage" in err
    assert not (d / "server.pid").exists()


def test_fixed_entry_token_mode_corrected_and_verified(monkeypatch, tmp_path):
    """A token already on the phone with the same content but mode 644 is not
    skipped as "up to date": its mode is set to 600 and read back; a mode
    that does not stick is an error.  A leftover world-readable temp file is
    replaced, never reused."""
    secret = "s3cret-token-123"
    c = fixed_cfg(token=secret)
    fake = FakeCtlPhone(c)
    fake.files[f"{DIR}/.token.tmp"] = b"stale"
    fake.modes[f"{DIR}/.token.tmp"] = "644"
    p = sv.Phone(c, c.phones[0])
    monkeypatch.setattr(sv.subprocess, "run", fake.run)
    make_bundle(tmp_path)
    files = sv.bundle_files(c, str(tmp_path), str(tmp_path / "model.bin"))
    assert "token" in p.deploy(files)
    assert fake.modes[f"{DIR}/token"] == "600"
    fake.modes[f"{DIR}/token"] = "644"                     # same content, wrong mode
    assert p.deploy(files) == []
    assert fake.modes[f"{DIR}/token"] == "600"
    fake.modes[f"{DIR}/token"] = "644"
    fake.chmod_ignored = True
    with pytest.raises(sv.AdbError, match="mode"):
        p.deploy(files)


def test_token_write_command_never_reuses_a_readable_file(monkeypatch, tmp_path):
    """The command deploy sends to write the token, run by a real shell:
    a leftover 0644 temp file is replaced by a new file that is 0600
    before anything else touches it."""
    import shutil
    if not shutil.which("sh") or os.name != "posix":
        pytest.skip("needs a POSIX shell")
    c = fixed_cfg(token="tok-123")
    fake = FakeCtlPhone(c)
    monkeypatch.setattr(sv.subprocess, "run", fake.run)
    make_bundle(tmp_path / "b")
    sv.Phone(c, c.phones[0]).deploy(
        sv.bundle_files(c, str(tmp_path / "b"), str(tmp_path / "b" / "model.bin")))
    monkeypatch.undo()                     # the fake adb only for deploy, not for `sh` below
    assert subprocess.run != fake.run
    cmd = [a[-1] for a, s in fake.argvs if s and ".token.tmp" in a[-1]][0]
    d = tmp_path / "phone"
    d.mkdir()
    tmp = d / ".token.tmp"
    tmp.write_text("stale")
    os.chmod(tmp, 0o644)
    r = subprocess.run(["sh", "-c", cmd.replace(DIR, str(d))], input=b"tok-123",
                       capture_output=True, timeout=10)
    assert r.returncode == 0, r.stderr
    assert tmp.read_bytes() == b"tok-123"
    assert oct(os.stat(tmp).st_mode & 0o777) == "0o600"
