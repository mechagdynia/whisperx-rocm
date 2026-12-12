"""Contract tests for the whisperx-rocm CLI surface (cli.py)."""

from __future__ import annotations

import json

import pytest

from whisperx_rocm.cli import build_parser, main


class TestParser:
    def test_detect_subcommand(self) -> None:
        args = build_parser().parse_args(["detect", "--json"])
        assert args.command == "detect"
        assert args.json is True

    def test_install_defaults(self) -> None:
        args = build_parser().parse_args(["install"])
        assert args.command == "install"
        assert args.mode == "faster-whisper"
        assert args.venv is None
        assert args.dry_run is False
        assert args.rocm_version is None

    def test_install_full_options(self) -> None:
        args = build_parser().parse_args(
            ["install", "--mode", "whisperx", "--venv", "/tmp/v", "--dry-run", "--rocm-version", "7.0"]
        )
        assert args.mode == "whisperx"
        assert args.venv == "/tmp/v"
        assert args.dry_run is True
        assert args.rocm_version == "7.0"

    def test_doctor_subcommand(self) -> None:
        args = build_parser().parse_args(["doctor", "--venv", "/tmp/v"])
        assert args.command == "doctor"
        assert args.venv == "/tmp/v"

    def test_missing_subcommand_exits(self) -> None:
        with pytest.raises(SystemExit):
            build_parser().parse_args([])


class TestMain:
    def test_detect_json_output(self, capsys, monkeypatch) -> None:
        from whisperx_rocm import detect as detect_mod

        monkeypatch.setattr(
            detect_mod,
            "detect_system",
            lambda **kw: detect_mod.DetectionReport(
                rocm_version="6.4.1",
                rocm_source="/opt/rocm/.info/version",
                gpus=(),
                python_version="3.12.3",
                python_abi="cp312",
                installer_backend="uv",
                os_pretty="Ubuntu 24.04",
                hsa_override=None,
                hsa_override_reason="n/a",
                errors=(),
            ),
        )
        rc = main(["detect", "--json"])
        assert rc == 0
        data = json.loads(capsys.readouterr().out)
        assert data["rocm_version"] == "6.4.1"
        assert data["installer_backend"] == "uv"

    def test_detect_human_output(self, capsys, monkeypatch) -> None:
        from whisperx_rocm import detect as detect_mod

        monkeypatch.setattr(
            detect_mod,
            "detect_system",
            lambda **kw: detect_mod.DetectionReport(
                rocm_version=None,
                rocm_source=None,
                gpus=(),
                python_version="3.12.3",
                python_abi="cp312",
                installer_backend="pip",
                os_pretty=None,
                hsa_override=None,
                hsa_override_reason="n/a",
                errors=("ROCm not detected",),
            ),
        )
        rc = main(["detect"])
        assert rc == 0
        assert "NOT FOUND" in capsys.readouterr().out

    def test_install_dry_run_via_cli(self, capsys, monkeypatch) -> None:
        from whisperx_rocm import installer as installer_mod

        captured: dict[str, object] = {}

        def fake_install(mode, **kwargs):
            captured["mode"] = mode
            captured.update(kwargs)
            return 0

        monkeypatch.setattr(installer_mod, "install", fake_install)
        rc = main(["install", "--mode", "whisperx", "--dry-run", "--venv", "/tmp/v"])
        assert rc == 0
        assert captured["mode"] == "whisperx"
        assert captured["dry_run"] is True
        assert captured["venv_path"] == "/tmp/v"

    def test_install_error_returns_2(self, capsys, monkeypatch) -> None:
        from whisperx_rocm import installer as installer_mod

        def fake_install(mode, **kwargs):
            raise installer_mod.InstallError("ROCm version could not be detected")

        monkeypatch.setattr(installer_mod, "install", fake_install)
        rc = main(["install"])
        assert rc == 2
        assert "could not be detected" in capsys.readouterr().err

    def test_doctor_delegates(self, monkeypatch) -> None:
        from whisperx_rocm import doctor as doctor_mod

        calls: list[str | None] = []

        def fake_doctor(venv=None):
            calls.append(venv)
            return 0

        monkeypatch.setattr(doctor_mod, "doctor_main", fake_doctor)
        assert main(["doctor", "--venv", "/tmp/v"]) == 0
        assert calls == ["/tmp/v"]

    def test_version_flag(self, capsys) -> None:
        with pytest.raises(SystemExit) as excinfo:
            main(["--version"])
        assert excinfo.value.code == 0
        assert "whisperx-rocm" in capsys.readouterr().out
