"""Unit tests for whisperx_rocm.detect.

Covers: mocked /opt/rocm/.info/version, mocked rocminfo for RDNA2 (gfx1030),
RDNA3 (gfx1100, gfx1151) and RDNA4 (gfx1201), and missing-ROCm edge cases.
"""

from __future__ import annotations

from pathlib import Path

from conftest import (
    PROPS_CPU,
    PROPS_GFX1030,
    PROPS_GFX1100,
    PROPS_GFX1151,
    ROCMinFO_GFX1030,
    ROCMinFO_GFX1100,
    ROCMinFO_GFX1151,
    ROCMinFO_GFX1201,
    ROCMinFO_NO_GPU,
    make_runner,
    make_sysfs_tree,
)
from whisperx_rocm.detect import (
    NATIVELY_SUPPORTED_GFX_ROCM6,
    NATIVELY_SUPPORTED_GFX_ROCM7,
    detect_gpus,
    detect_installer_backend,
    detect_python_abi,
    detect_rocm_version,
    detect_system,
    needs_hsa_override,
    parse_version_tuple,
    report_to_json,
    report_to_text,
    version_float,
)


class TestRocmVersionDetection:
    def test_reads_version_file(self, tmp_path: Path) -> None:
        vf = tmp_path / "version"
        vf.write_text("6.4.1\n", encoding="utf-8")
        version, source = detect_rocm_version(vf)
        assert version == "6.4.1"
        assert source == str(vf)

    def test_version_file_missing_falls_back_to_rocminfo(self) -> None:
        runner = make_runner({"rocminfo": (0, ROCMinFO_GFX1100)})
        version, source = detect_rocm_version(Path("/nonexistent/version"), runner=runner)
        assert version == "6.4.1"
        assert source == "rocminfo"

    def test_version_file_empty_falls_back_to_rocminfo(self, tmp_path: Path) -> None:
        vf = tmp_path / "version"
        vf.write_text("", encoding="utf-8")
        runner = make_runner({"rocminfo": (0, ROCMinFO_GFX1151)})
        version, source = detect_rocm_version(vf, runner=runner)
        assert version == "7.0.2"
        assert source == "rocminfo"

    def test_missing_rocm_everywhere(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.setattr("shutil.which", lambda name: None)
        vf = tmp_path / "nope"
        version, source = detect_rocm_version(vf, runner=make_runner({}))
        assert version is None
        assert source is None


class TestGpuDetection:
    def test_sysfs_gfx1030_rdna2(self, tmp_path: Path) -> None:
        root = make_sysfs_tree(tmp_path, {"1": PROPS_GFX1030, "2": PROPS_CPU})
        gpus, error = detect_gpus(sysfs_root=root)
        assert error is None
        assert [g.gfx for g in gpus] == ["gfx1030"]
        assert gpus[0].name == "AMD Radeon RX 6800 XT"

    def test_sysfs_multiple_nodes_skips_cpu(self, tmp_path: Path) -> None:
        root = make_sysfs_tree(
            tmp_path, {"0": PROPS_CPU, "1": PROPS_GFX1100, "2": PROPS_GFX1151}
        )
        gpus, error = detect_gpus(sysfs_root=root)
        assert error is None
        assert [g.gfx for g in gpus] == ["gfx1100", "gfx1151"]
        assert [g.index for g in gpus] == [0, 1]

    def test_rocminfo_gfx1201_rdna4(self) -> None:
        runner = make_runner({"rocminfo": (0, ROCMinFO_GFX1201)})
        gpus, error = detect_gpus(runner=runner, sysfs_root=Path("/nonexistent"))
        assert error is None
        assert [g.gfx for g in gpus] == ["gfx1201"]
        assert gpus[0].name == "AMD Radeon RX 9070"

    def test_rocminfo_rdna3_deduplicates_gfx1030(self) -> None:
        runner = make_runner({"rocminfo": (0, ROCMinFO_GFX1030)})
        gpus, error = detect_gpus(runner=runner, sysfs_root=Path("/nonexistent"))
        assert error is None
        assert [g.gfx for g in gpus] == ["gfx1030"]
        assert gpus[0].name == "AMD Radeon RX 6800 XT"

    def test_rocminfo_no_gpu_reports_error(self) -> None:
        runner = make_runner({"rocminfo": (0, ROCMinFO_NO_GPU)})
        gpus, error = detect_gpus(runner=runner, sysfs_root=Path("/nonexistent"))
        assert gpus == []
        assert error is not None
        assert "no AMD GPU" in error

    def test_no_rocminfo_installed(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.setattr("shutil.which", lambda name: None)
        gpus, error = detect_gpus(sysfs_root=tmp_path / "missing")
        assert gpus == []
        assert "rocminfo not installed" in error


class TestHsaOverridePolicy:
    def test_rdna2_gfx1030_never_overridden(self) -> None:
        needed, value, _ = needs_hsa_override("gfx1030", "6.4.1")
        assert needed is False
        assert value is None
        assert "gfx1030" in NATIVELY_SUPPORTED_GFX_ROCM6

    def test_rdna3_gfx1100_never_overridden_on_rocm7(self) -> None:
        needed, value, reason = needs_hsa_override("gfx1100", "7.1.0")
        assert needed is False
        assert value is None
        assert "natively supported" in reason

    def test_rdna3_gfx1151_never_overridden_on_rocm7(self) -> None:
        needed, value, _ = needs_hsa_override("gfx1151", "7.0.2")
        assert needed is False
        assert value is None
        assert "gfx1151" in NATIVELY_SUPPORTED_GFX_ROCM7

    def test_gfx1151_not_overridden_on_rocm64(self) -> None:
        # gfx1151 is not in the 6.4 native set and has no override candidate:
        # policy is to NOT force an override, but to warn instead.
        needed, value, reason = needs_hsa_override("gfx1151", "6.4.1")
        assert needed is False
        assert value is None
        assert "no known override" in reason

    def test_rdna4_gfx1201_never_overridden_on_rocm7(self) -> None:
        needed, value, _ = needs_hsa_override("gfx1201", "7.1.0")
        assert needed is False
        assert value is None
        assert "gfx1201" in NATIVELY_SUPPORTED_GFX_ROCM6

    def test_rdna1_gfx1010_gets_override(self) -> None:
        needed, value, reason = needs_hsa_override("gfx1010", "6.4.1")
        assert needed is True
        assert value == "10.1.0"
        assert "masquerade" in reason

    def test_gfx1034_gets_override(self) -> None:
        needed, value, _ = needs_hsa_override("gfx1034", "6.4.1")
        assert needed is True
        assert value == "10.3.0"


class TestAbiAndBackend:
    def test_python_abi_from_explicit_version(self) -> None:
        assert detect_python_abi((3, 12)) == "cp312"
        assert detect_python_abi((3, 10)) == "cp310"
        assert detect_python_abi((3, 14)) == "cp314"

    def test_installer_backend_prefers_uv(self) -> None:
        assert detect_installer_backend(which=lambda name: "/usr/bin/uv" if name == "uv" else None) == "uv"

    def test_installer_backend_falls_back_to_pip(self) -> None:
        assert detect_installer_backend(which=lambda name: None) == "pip"


class TestVersionParsing:
    def test_parse_version_tuple(self) -> None:
        assert parse_version_tuple("6.4.1") == (6, 4, 1)
        assert parse_version_tuple("rocm-version 7.0") == (7, 0, 0)
        assert parse_version_tuple("garbage") == (0, 0, 0)

    def test_version_float(self) -> None:
        assert version_float("6.4.2") == 6.04
        assert version_float("7.1.0") == 7.01


class TestSystemReport:
    def test_full_report_rdna3(self, tmp_path: Path, monkeypatch) -> None:
        vf = tmp_path / "version"
        vf.write_text("7.0.2\n", encoding="utf-8")
        sysfs = make_sysfs_tree(tmp_path / "sys", {"1": PROPS_GFX1151})
        monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/uv" if name == "uv" else None)

        report = detect_system(version_file=vf, sysfs_root=sysfs)
        assert report.rocm_version == "7.0.2"
        assert report.primary_gfx == "gfx1151"
        assert report.hsa_override is None
        assert report.installer_backend == "uv"
        assert report.errors == ()

    def test_report_serialization(self, tmp_path: Path, monkeypatch) -> None:
        vf = tmp_path / "version"
        vf.write_text("6.4.1\n", encoding="utf-8")
        sysfs = make_sysfs_tree(tmp_path / "sys", {"1": PROPS_GFX1030})
        monkeypatch.setattr("shutil.which", lambda name: None)

        report = detect_system(version_file=vf, sysfs_root=sysfs, python_abi="cp312")
        data = report.to_dict()
        assert data["rocm_version"] == "6.4.1"
        assert data["primary_gfx"] == "gfx1030"
        assert data["python_abi"] == "cp312"
        assert data["installer_backend"] == "pip"

        import json

        parsed = json.loads(report_to_json(report))
        assert parsed == data

        text = report_to_text(report)
        assert "gfx1030" in text
        assert "6.4.1" in text

    def test_missing_rocm_report_has_errors(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.setattr("shutil.which", lambda name: None)
        report = detect_system(version_file=tmp_path / "nope", sysfs_root=tmp_path / "nope")
        assert not report.rocm_found
        assert any("ROCm not detected" in e for e in report.errors)
        assert any("no AMD GPU" in e for e in report.errors)
        text = report_to_text(report)
        assert "NOT FOUND" in text
