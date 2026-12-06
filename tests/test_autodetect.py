"""Mock machines for the Docker auto-detect (scripts/autodetect.py): Mac M-series, Intel Mac, Windows ± NVIDIA, Linux ± NVIDIA, ARM + NVIDIA,
small laptops — the plan, the generated compose override, and the guarantee that a large NVIDIA machine gets exactly the old settings."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("autodetect", ROOT / "scripts" / "autodetect.py")
ad = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ad)
G = ad.GIB


def plan(**f):
    base = dict(arch="x86_64", cpus=12, mem_bytes=16 * G, disk_free_bytes=200 * G, gpu_probe=False, host_os="linux", force_gpu="auto",
                lfs_missing=[])
    base.update(f)
    return ad.decide(base)


@pytest.mark.parametrize("name,facts,gpu,dockerfile", [
    ("mac M-series", dict(arch="aarch64", host_os="mac", cpus=8, mem_bytes=8 * G), False, "webapp/tts/Dockerfile.cpu"),
    ("mac Intel", dict(arch="x86_64", host_os="mac", cpus=8), False, "webapp/tts/Dockerfile.cpu"),
    ("windows NVIDIA", dict(host_os="windows", gpu_probe=True), True, "webapp/tts/Dockerfile"),
    ("windows no GPU", dict(host_os="windows"), False, "webapp/tts/Dockerfile.cpu"),
    ("windows on ARM", dict(host_os="windows", arch="arm64"), False, "webapp/tts/Dockerfile.cpu"),
    ("linux NVIDIA", dict(gpu_probe=True), True, "webapp/tts/Dockerfile"),
    ("linux CPU", dict(), False, "webapp/tts/Dockerfile.cpu"),
    ("linux ARM + NVIDIA (Jetson / GH200)", dict(arch="aarch64", gpu_probe=True), False, "webapp/tts/Dockerfile.cpu"),
    ("forced off", dict(gpu_probe=True, force_gpu="0"), False, "webapp/tts/Dockerfile.cpu"),
])
def test_gpu_decision(name, facts, gpu, dockerfile):
    p = plan(**facts)
    assert p["gpu"] is gpu, name
    assert p["tts_dockerfile"] == dockerfile
    y = ad.render(p)
    assert ("driver: nvidia" in y) is gpu                      # the reservation is only ever requested where the probe saw a GPU
    assert f"dockerfile: {dockerfile}" in y


def test_arm_gpu_warns():
    assert any("x86-64 only" in w for w in plan(arch="aarch64", gpu_probe=True)["warn"])


def test_forced_gpu_without_probe_warns():
    p = plan(force_gpu="1")
    assert p["gpu"] is True and any("could not select device driver" in w for w in p["warn"])


def test_mac_note_mentions_native_tts():
    assert any("native" in m for m in plan(arch="arm64", host_os="mac")["info"])


@pytest.mark.parametrize("cpus,face,speech", [(1, 1, 1), (2, 1, 1), (4, 1, 1), (6, 1, 2), (8, 2, 2), (12, 2, 4), (16, 2, 4), (64, 2, 4)])
def test_threads_scale_down_never_up(cpus, face, speech):
    t = plan(cpus=cpus)["tune"]
    assert (t["FACE_THREADS"], t["T2S_SPEECH_THREADS"]) == (face, speech)
    assert t["FACE_THREADS"] <= 2 and t["T2S_SPEECH_THREADS"] <= 4     # the old fixed defaults are the ceiling


def test_owner_machine_keeps_old_values():
    """12 CPUs + NVIDIA (the development box): same GPU reservation and thread numbers as the old docker-compose.yml."""
    p = plan(host_os="windows", gpu_probe=True, cpus=12, mem_bytes=7.4 * G)
    assert p["gpu"] and p["tune"] == {"FACE_THREADS": 2, "T2S_SPEECH_THREADS": 4}


def test_memory_and_disk_warnings():
    small = plan(mem_bytes=3 * G, disk_free_bytes=5 * G, host_os="mac", arch="arm64")
    assert any("OOM" in w and "Docker Desktop" in w for w in small["warn"])
    assert any("free for Docker" in w for w in small["warn"])
    assert not plan(mem_bytes=32 * G)["warn"]


def test_lfs_pointer_detection(tmp_path):
    d = tmp_path / "models" / "model-v12"
    d.mkdir(parents=True)
    (d / "encoder.onnx").write_text("version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 1\n")
    (d / "real.onnx").write_bytes(b"\x08\x01" * 2048)
    assert ad.lfs_missing(tmp_path) == ["models/model-v12/encoder.onnx"]
    assert any("git lfs pull" in w for w in plan(lfs_missing=["x"])["warn"])


def test_override_respects_user_values():
    y = ad.render(plan(cpus=4))
    assert "FACE_THREADS=${FACE_THREADS:-1}" in y and "SPEECH_THREADS=${T2S_SPEECH_THREADS:-1}" in y


def test_never_overwrites_a_user_override(tmp_path, capsys):
    (tmp_path / "docker-compose.override.yml").write_text("services: {}\n")
    assert ad.main(["--root", str(tmp_path), "--write"]) == 3
    assert (tmp_path / "docker-compose.override.yml").read_text() == "services: {}\n"
    (tmp_path / "docker-compose.override.yml").unlink()
    assert ad.main(["--root", str(tmp_path), "--write", "--gpu", "1", "--host-os", "linux"]) == 0
    assert ad.MARKER in (tmp_path / "docker-compose.override.yml").read_text()


def test_tight_memory_is_a_note_not_a_warning():
    p = plan(host_os="windows", gpu_probe=True, mem_bytes=7.4 * G)      # the development box: runs, slowly at start
    assert not any("OOM" in w for w in p["warn"]) and any("tight" in m for m in p["info"])


def test_override_is_ascii():
    ad.render(plan(gpu_probe=True)).encode("ascii")


def test_report_mode_never_writes(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("THAISLM_TTS_MODE", "gpu")
    assert ad.main(["--root", str(tmp_path), "--report"]) == 0
    assert not (tmp_path / "docker-compose.override.yml").exists()
    assert "NVIDIA GPU" in capsys.readouterr().out
    monkeypatch.setenv("THAISLM_TTS_MODE", "cpu")
    ad.main(["--root", str(tmp_path), "--report"])
    assert "FIRST RUN" not in capsys.readouterr().out
    monkeypatch.delenv("THAISLM_TTS_MODE")
    ad.main(["--root", str(tmp_path), "--report"])
    out = capsys.readouterr().out
    assert "FIRST RUN" in out and "start.sh" in out


def test_override_tells_the_report_service():
    assert "THAISLM_TTS_MODE=gpu" in ad.render(plan(gpu_probe=True))
    assert "THAISLM_TTS_MODE=cpu" in ad.render(plan())
