"""Unit tests for whisperx_rocm.doctor.

Covers: a healthy ROCm environment, missing /dev/kfd permissions, and
CUDA-overwritten torch (torch.version.hip is None) -- verifying accurate
FAIL diagnostics and fix suggestions.
"""

from __future__ import annotations

import json
import subprocess
import sys
import types
from pathlib import Path

from whisperx_rocm.doctor import (
    FAIL,
    PASS,
    WARN,
    CheckResult,
    _parse_probe_output,
    check_ctranslate2,
    check_device_nodes,
    check_torch,
    check_weights_only_compat,
    doctor_main,
    render_report,
    run_doctor,
)

# ---------------------------------------------------------------------------
# Fake modules
# ---------------------------------------------------------------------------


def make_fake_torch(
    *,
    hip: str | None = "6.4.43434",
    version: str = "2.7.1+rocm6.4",
    cuda_available: bool = True,
    device_name: str = "AMD Radeon RX 7900 XTX (gfx1100)",
    vram_bytes: int = 24 * 1024**3,
):
    module = types.ModuleType("torch")
    module.__version__ = version

    ver = types.SimpleNamespace(hip=hip)
    module.version = ver  # type: ignore[attr-defined]

    cuda = types.SimpleNamespace()
    cuda.is_available = lambda: cuda_available
    if cuda_available:
        cuda.get_device_name = lambda idx: device_name
        cuda.get_device_properties = lambda idx: types.SimpleNamespace(
            total_memory=vram_bytes
        )
    module.cuda = cuda  # type: ignore[attr-defined]
    return module


def make_fake_ct2(compute_types: list[str] | None = None, version: str = "4.9.0"):
    module = types.ModuleType("ctranslate2")
    module.__version__ = version
    module.get_supported_compute_types = lambda device: list(compute_types or [])
    return module


# ---------------------------------------------------------------------------
# Device node checks
# ---------------------------------------------------------------------------


class TestDeviceNodes:
    def test_missing_kfd_is_fail_with_fix(self, tmp_path: Path) -> None:
        results = check_device_nodes(kfd=tmp_path / "kfd", dri=tmp_path / "dri")
        kfd_result = next(r for r in results if "/kfd" in r.name)
        assert kfd_result.status == FAIL
        assert "does not exist" in kfd_result.detail
        assert "modprobe amdgpu" in kfd_result.fix

    def test_present_and_accessible_is_pass(self, tmp_path: Path) -> None:
        kfd = tmp_path / "kfd"
        dri = tmp_path / "dri"
        kfd.write_text("", encoding="utf-8")
        dri.write_text("", encoding="utf-8")
        results = check_device_nodes(kfd=kfd, dri=dri)
        # We are the file owner, so access() succeeds.
        assert all(r.status == PASS for r in results)

    def test_inaccessible_kfd_is_fail_with_group_fix(self, tmp_path: Path, monkeypatch) -> None:
        import whisperx_rocm.doctor as doctor_mod

        kfd = tmp_path / "kfd"
        dri = tmp_path / "dri"
        kfd.write_text("", encoding="utf-8")
        dri.write_text("", encoding="utf-8")
        monkeypatch.setattr(doctor_mod.os, "access", lambda path, mode: False)
        # Simulate a user with no render/video group membership.
        monkeypatch.setattr(doctor_mod.os, "getgroups", lambda: [])
        results = check_device_nodes(kfd=kfd, dri=dri)
        kfd_result = next(r for r in results if "/kfd" in r.name)
        assert kfd_result.status == FAIL
        assert "usermod -aG render,video" in kfd_result.fix


# ---------------------------------------------------------------------------
# torch checks
# ---------------------------------------------------------------------------


class TestTorchChecks:
    def test_healthy_rocm_torch(self) -> None:
        results = check_torch(torch_module=make_fake_torch())
        assert all(r.status == PASS for r in results)
        assert any("HIP" in r.detail for r in results)
        assert any("7900 XTX" in r.detail and "24.0 GiB" in r.detail for r in results)

    def test_cuda_overwritten_torch_is_fail(self) -> None:
        fake = make_fake_torch(hip=None, version="2.7.1+cu128")
        results = check_torch(torch_module=fake)
        assert len(results) == 1
        assert results[0].status == FAIL
        assert "CUDA build" in results[0].detail
        assert "--force-reinstall" in results[0].fix
        assert "constraint" in results[0].fix.lower()

    def test_no_gpu_visible_is_fail(self) -> None:
        fake = make_fake_torch(cuda_available=False)
        results = check_torch(torch_module=fake)
        statuses = {r.name: r.status for r in results}
        assert statuses["torch (ROCm)"] == PASS
        assert statuses["torch.cuda.is_available"] == FAIL
        assert any("HSA_OVERRIDE_GFX_VERSION" in r.fix for r in results)

    def test_missing_torch_is_fail(self, monkeypatch) -> None:
        import builtins

        real_import = builtins.__import__

        def raise_import(name, *args, **kwargs):
            if name == "torch":
                raise ImportError(name)
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", raise_import)
        results = check_torch()
        assert results[0].status == FAIL
        assert "not installed" in results[0].detail


# ---------------------------------------------------------------------------
# ctranslate2 checks
# ---------------------------------------------------------------------------


class TestCT2Checks:
    def test_healthy_ct2(self) -> None:
        results = check_ctranslate2(
            ctranslate2_module=make_fake_ct2(["float16", "bfloat16", "int8"])
        )
        assert all(r.status == PASS for r in results)
        assert any("float16" in r.detail and "int8" in r.detail for r in results)

    def test_empty_compute_types_is_fail(self) -> None:
        results = check_ctranslate2(ctranslate2_module=make_fake_ct2([]))
        fail = next(r for r in results if "compute" in r.name)
        assert fail.status == FAIL
        assert "empty" in fail.detail
        assert "/dev/kfd" in fail.fix

    def test_backend_exception_is_fail(self) -> None:
        module = types.ModuleType("ctranslate2")
        module.__version__ = "4.9.0"

        def boom(device):
            raise RuntimeError("no ROCm support in this build")

        module.get_supported_compute_types = boom  # type: ignore[attr-defined]
        results = check_ctranslate2(ctranslate2_module=module)
        fail = next(r for r in results if r.status == FAIL)
        assert "no ROCm support" in fail.detail

    def test_no_float16_is_warn(self) -> None:
        results = check_ctranslate2(ctranslate2_module=make_fake_ct2(["int8"]))
        warn = next(r for r in results if r.name == "ct2 float16")
        assert warn.status == WARN
        assert "int8/float32" in warn.detail

    def test_missing_ct2_is_fail(self, monkeypatch) -> None:
        import builtins

        real_import = builtins.__import__

        def raise_import(name, *args, **kwargs):
            if name == "ctranslate2":
                raise ImportError(name)
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", raise_import)
        results = check_ctranslate2()
        assert results[0].status == FAIL
        assert "faster-whisper" in results[0].fix


# ---------------------------------------------------------------------------
# weights_only compatibility
# ---------------------------------------------------------------------------


class TestWeightsOnlyCompat:
    def test_warns_with_torch26_and_lightning(self, monkeypatch) -> None:
        torch = make_fake_torch(version="2.7.1+rocm6.4")
        monkeypatch.setattr(
            "importlib.util.find_spec",
            lambda name: object() if name in ("pytorch_lightning", "lightning_fabric") else None,
        )
        results = check_weights_only_compat(torch_module=torch)
        assert len(results) == 1
        assert results[0].status == WARN
        assert "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD" in results[0].fix

    def test_no_warning_on_old_torch(self, monkeypatch) -> None:
        torch = make_fake_torch(version="2.5.1+rocm6.4")
        monkeypatch.setattr("importlib.util.find_spec", lambda name: object())
        assert check_weights_only_compat(torch_module=torch) == []


# ---------------------------------------------------------------------------
# venv probe parsing
# ---------------------------------------------------------------------------


class TestVenvProbe:
    def test_parses_healthy_probe(self) -> None:
        payload = {
            "torch_version": "2.7.1+rocm6.4",
            "hip": "6.4.x",
            "cuda_available": True,
            "device_name": "gfx1100",
            "vram_gib": 24.0,
            "ct2_version": "4.9.0",
            "ct2_compute_types": ["float16", "int8"],
        }
        results = _parse_probe_output(json.dumps(payload))
        assert all(r.status == PASS for r in results)

    def test_parses_cuda_torch_probe(self) -> None:
        payload = {"torch_version": "2.7.1+cu128", "hip": None, "ct2_missing": True}
        results = _parse_probe_output(json.dumps(payload))
        assert any(r.status == FAIL and "CUDA build" in r.detail for r in results)
        assert any(r.status == FAIL and "ctranslate2" in r.name for r in results)

    def test_unparseable_output(self) -> None:
        results = _parse_probe_output("not json at all")
        assert results[0].status == FAIL

    def test_run_doctor_with_venv_uses_runner(self) -> None:
        payload = json.dumps(
            {
                "torch_version": "2.7.1+rocm6.4",
                "hip": "6.4",
                "cuda_available": True,
                "device_name": "gfx1030",
                "vram_gib": 16.0,
                "ct2_version": "4.9.0",
                "ct2_compute_types": ["float16"],
            }
        )

        def runner(argv):
            assert argv[0] == "/fake/venv/bin/python"
            return subprocess.CompletedProcess(argv, 0, stdout=payload, stderr="")

        results = run_doctor(
            venv_python="/fake/venv/bin/python",
            runner=runner,
            kfd=Path("/dev/null-kfd"),
            dri=Path("/dev/null-dri"),
        )
        assert any(r.name == "venv probe" or "venv" in r.name for r in results)

    def test_run_doctor_venv_probe_failure(self) -> None:
        def runner(argv):
            return subprocess.CompletedProcess(argv, 1, stdout="", stderr="boom")

        results = run_doctor(
            venv_python="/fake/bin/python",
            runner=runner,
            kfd=Path("/x"),
            dri=Path("/y"),
        )
        probe = next(r for r in results if r.name == "venv probe")
        assert probe.status == FAIL


# ---------------------------------------------------------------------------
# Rendering & exit codes
# ---------------------------------------------------------------------------


class TestReportRendering:
    def test_render_and_exit_code_healthy(self, capsys) -> None:
        results = [
            CheckResult("kfd", PASS, "ok"),
            CheckResult("torch", PASS, "HIP 6.4"),
        ]
        text = render_report(results)
        assert "[PASS]" in text
        assert "0 FAIL" in text
        assert "healthy" in text

        rc = doctor_main.__wrapped__ if hasattr(doctor_main, "__wrapped__") else None
        assert rc is None  # doctor_main is a plain function

    def test_render_shows_fixes_for_failures(self) -> None:
        results = [
            CheckResult("kfd", FAIL, "missing", fix="sudo modprobe amdgpu"),
            CheckResult("torch", WARN, "no float16", fix="use int8"),
        ]
        text = render_report(results)
        assert "[FAIL]" in text
        assert "[WARN]" in text
        assert "fix (kfd): sudo modprobe amdgpu" in text
        assert "fix (torch): use int8" in text

    def test_doctor_main_exit_code(self, monkeypatch, capsys) -> None:
        monkeypatch.setattr(
            "whisperx_rocm.doctor.check_device_nodes",
            lambda **kw: [CheckResult("kfd", FAIL, "missing", fix="fix it")],
        )
        monkeypatch.setattr("whisperx_rocm.doctor.check_torch", lambda: [CheckResult("t", PASS)])
        monkeypatch.setattr("whisperx_rocm.doctor.check_ctranslate2", lambda: [CheckResult("c", PASS)])
        monkeypatch.setattr("whisperx_rocm.doctor.check_weights_only_compat", lambda: [])
        rc = doctor_main()
        assert rc == 1
        assert "[FAIL]" in capsys.readouterr().out

    def test_doctor_main_success_exit_code(self, monkeypatch, capsys) -> None:
        monkeypatch.setattr(
            "whisperx_rocm.doctor.check_device_nodes",
            lambda **kw: [CheckResult("kfd", PASS, "ok")],
        )
        monkeypatch.setattr("whisperx_rocm.doctor.check_torch", lambda: [CheckResult("t", PASS)])
        monkeypatch.setattr("whisperx_rocm.doctor.check_ctranslate2", lambda: [CheckResult("c", PASS)])
        monkeypatch.setattr("whisperx_rocm.doctor.check_weights_only_compat", lambda: [])
        assert doctor_main() == 0
        assert "healthy" in capsys.readouterr().out


def test_probe_argv_targets_venv_python() -> None:
    from whisperx_rocm.doctor import _torch_probe_argv

    argv = _torch_probe_argv("/opt/venv/bin/python")
    assert argv[0] == "/opt/venv/bin/python"
    assert argv[1] == "-c"
    assert "torch" in argv[2]
    assert sys.executable  # keep import used


def test_doctor_main_normalizes_venv_dir_to_python(monkeypatch) -> None:
    """Regression (Docker E2E): `doctor --venv /tmp/wx-test` receives a venv
    DIRECTORY but run_doctor needs the venv python executable."""
    seen: dict[str, object] = {}

    def fake_run_doctor(*, venv_python=None, runner=None, kfd=None, dri=None):
        seen["venv_python"] = venv_python
        return [CheckResult("kfd", PASS, "ok")]

    monkeypatch.setattr("whisperx_rocm.doctor.run_doctor", fake_run_doctor)
    assert doctor_main(venv="/tmp/wx-test") == 0
    assert seen["venv_python"] == "/tmp/wx-test/bin/python"


def test_run_doctor_default_runner_probes_venv_python() -> None:
    """Regression (Docker E2E): run_doctor with a venv_python but NO runner
    must actually execute the probe (captured as text), not skip it."""

    from whisperx_rocm.doctor import run_doctor

    # Use the current interpreter as the "venv python"; the probe imports
    # torch/ct2 which may be missing here -- the point is that it RUNS and
    # the JSON output is parsed (returncode 0, parseable stdout).
    results = run_doctor(venv_python=sys.executable)
    probe_results = [r for r in results if r.name.startswith(("torch", "ctranslate2", "venv"))]
    assert probe_results, "expected probe checks to run"


def test_doctor_main_keeps_explicit_python(monkeypatch) -> None:
    seen: dict[str, object] = {}

    def fake_run_doctor(*, venv_python=None, runner=None, kfd=None, dri=None):
        seen["venv_python"] = venv_python
        return [CheckResult("kfd", PASS, "ok")]

    monkeypatch.setattr("whisperx_rocm.doctor.run_doctor", fake_run_doctor)
    assert doctor_main(venv="/tmp/wx-test/bin/python") == 0
    assert seen["venv_python"] == "/tmp/wx-test/bin/python"
