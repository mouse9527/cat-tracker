import hashlib
import re
import shlex

import pytest

from catgw import supervisor as sv


def cfg(**kw):
    base = dict(phones=[sv.PhoneConfig(name="sakura", target="deploy/phone-sakura",
                                       adb_serial="sakura-mi-14.lan:5555",
                                       url="http://127.0.0.1:1")],
                model_file="model.bin")
    base.update(kw)
    return sv.SupervisorConfig(**base)


class FakeRemote:
    """Just enough of the phone's shell to exercise the supervisor's commands."""

    def __init__(self):
        self.files: dict[str, bytes] = {}
        self.pid = None
        self.calls: list[tuple] = []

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
            return ""
        if script.startswith("pid=$(cat"):
            return f"running {self.pid}\n" if self.pid else "stopped\n"
        if "setsid nohup" in script:
            self.pid = 4242
            return ""
        if script.startswith("pid=4242"):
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


def test_remote_dir_must_stay_in_tmp(tmp_path):
    f = tmp_path / "s.yaml"
    f.write_text("remote_dir: /data/local/cat\nphones: []\n")
    with pytest.raises(ValueError):
        sv.load_config(str(f))
    f.write_text("remote_dir: /data/local/tmp/../x\nphones: []\n")
    with pytest.raises(ValueError):
        sv.load_config(str(f))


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
    assert remote.files["/data/local/tmp/cat-npu/cat-npu-server"] == b"bin-v1"
    assert all(k.startswith("/data/local/tmp/cat-npu/") for k in remote.files)
    assert p.deploy(files) == []
    (tmp_path / "cat-npu-server").write_bytes(b"bin-v2")
    assert p.deploy(files) == ["cat-npu-server"]


def test_start_is_detached_and_stop_verifies_exe(phone):
    p, remote = phone
    assert p.start() == 4242
    start = [a[1] for a, _ in remote.calls if a[0] == "shell" and "setsid" in a[1]][0]
    assert "setsid nohup /data/local/tmp/cat-npu/cat-npu-server" in start
    assert "< /dev/null &" in start
    assert "ADSP_LIBRARY_PATH=" in start and "LD_LIBRARY_PATH=" in start
    assert p.start() == 4242  # already running: no second launch
    assert sum(1 for a, _ in remote.calls if a[0] == "shell" and "setsid" in a[1]) == 1
    assert p.stop()
    stop = [a[1] for a, _ in remote.calls if a[0] == "shell" and a[1].startswith("pid=4242")][0]
    assert "readlink /proc/$pid/exe" in stop and "pkill" not in stop and "killall" not in stop
    assert not p.stop()


def test_unsafe_names_rejected(phone):
    p, _ = phone
    with pytest.raises(ValueError):
        p.path("../etc/passwd")
    with pytest.raises(ValueError):
        p.path("a b")
