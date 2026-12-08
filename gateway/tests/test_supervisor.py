import hashlib
import json
import re
import shlex

import pytest

from catgw import supervisor as sv

EXE = "/data/local/tmp/cat-npu/cat-npu-server"


def cfg(**kw):
    base = dict(phones=[sv.PhoneConfig(name="sakura", target="deploy/phone-sakura",
                                       adb_serial="sakura-mi-14.lan:5555",
                                       url="http://127.0.0.1:1")],
                model_file="model.bin")
    base.update(kw)
    return sv.SupervisorConfig(**base)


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

    def adb(self, *args, stdin=None, timeout=None):
        self.calls.append((args, stdin is not None))
        if args[0] == "exec-in":
            path = re.match(r"cat > (\S+)", args[1]).group(1)
            self.files[shlex.split(path)[0]] = stdin
            return ""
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
            self.started_with.append(script)
            self.pid, self.next_pid, self.exe_deleted = self.next_pid, self.next_pid + 1, False
            return ""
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


@pytest.mark.parametrize("remote_dir", ["/data/local/tmp/cat-npu", "/data/local/tmp/cat-npu/",
                                        "/data/local/tmp/cat-npu/v2"])
def test_remote_dir_accepted(tmp_path, remote_dir):
    f = tmp_path / "s.yaml"
    f.write_text(f"remote_dir: {remote_dir}\nphones: []\n")
    assert sv.load_config(str(f)).remote_dir == remote_dir.rstrip("/")


def test_token_not_allowed_in_server_args():
    with pytest.raises(ValueError):
        sv.validate(cfg(server_args=["--token", "x"]))


def test_deploy_pushes_only_changed_files(phone, tmp_path):
    p, remote = phone
    (tmp_path / "cat-npu-server").write_bytes(b"bin-v1")
    (tmp_path / "libQnnHtp.so").write_bytes(b"lib")
    model = tmp_path / "yolo.bin"
    model.write_bytes(b"model")
    files = sv.bundle_files(p.cfg, str(tmp_path), str(model))
    assert set(files) == {"cat-npu-server", "libQnnHtp.so", "model.bin", "yolo.bin"}
    pushed = p.deploy(files)
    assert "cat-npu-server" in pushed and "model.bin" in pushed
    assert remote.files[EXE] == b"bin-v1"
    assert all(k.startswith("/data/local/tmp/cat-npu/") for k in remote.files)
    assert p.deploy(files) == []
    (tmp_path / "cat-npu-server").write_bytes(b"bin-v2")
    assert p.deploy(files) == ["cat-npu-server"]


def test_start_is_detached_and_stop_verifies_exe(phone):
    p, remote = phone
    assert p.start() == 4242
    start = remote.started_with[0]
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


def test_upgrade_while_running_then_restart(phone, tmp_path):
    """Review R1 #1: deploy replaces the binary under a running instance; the
    old instance must still be found, reported as outdated and stopped by
    restart, so the new one can bind the port."""
    p, remote = phone
    (tmp_path / "cat-npu-server").write_bytes(b"bin-v1")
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
    """Review R1 #3: with a token the service is launched with it (via env,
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
