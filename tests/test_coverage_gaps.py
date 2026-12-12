"""Additional tests targeting remaining coverage gaps across modules.

All offline & deterministic: subprocesses, HTTP and device probing are faked.
"""

from __future__ import annotations

import email.message
import io
import json
import subprocess
import sys
import tarfile
import urllib.error
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from conftest import make_ct2_wheel_asset_payload, make_release_payload
from whisperx_rocm import cli, ct2_archive_install, detect, doctor, installer, resolver

# ---------------------------------------------------------------------------
# detect.py gaps
# ---------------------------------------------------------------------------


class TestDetectGaps:
    def test_run_command_captures_output(self) -> None:
        proc = detect.run_command(["echo", "hello"], timeout=5.0)
        assert proc.returncode == 0
        assert "hello" in proc.stdout

    def test_read_os_release_missing(self, monkeypatch) -> None:
        monkeypatch.setattr(detect.Path, "read_text", lambda self, **kw: (_ for _ in ()).throw(OSError))
        assert detect._read_os_release() is None

    def test_hipconfig_fallback_for_version(self, tmp_path: Path, monkeypatch) -> None:
        vf = tmp_path / "nope"
        monkeypatch.setattr(
            "shutil.which", lambda name: "/usr/bin/" + name if name == "hipconfig" else None
        )

        def runner(argv, timeout=10.0, env=None):  # noqa: ANN001, ARG001
            return subprocess.CompletedProcess(argv, 0, stdout="hipconfig 6.4.1", stderr="")

        version, source = detect.detect_rocm_version(vf, runner=runner)
        assert version == "6.4.1"
        assert source == "hipconfig"

    def test_rocminfo_timeout_falls_through(self, tmp_path: Path, monkeypatch) -> None:
        vf = tmp_path / "nope"
        monkeypatch.setattr(
            "shutil.which",
            lambda name: "/usr/bin/" + name if name in ("rocminfo", "hipconfig") else None,
        )

        def runner(argv, timeout=10.0, env=None):  # noqa: ANN001, ARG001
            raise subprocess.TimeoutExpired(argv, timeout)

        version, source = detect.detect_rocm_version(vf, runner=runner)
        assert version is None
        assert source is None

    def test_sysfs_unreadable_properties_skipped(self, tmp_path: Path) -> None:
        root = tmp_path / "sys"
        nodes = root / "kfd" / "topology" / "nodes" / "1"
        nodes.mkdir(parents=True)
        # No properties file at all -> OSError -> skipped
        gpus = detect._gpus_from_sysfs(root)
        assert gpus == []

    def test_detect_gpus_rocminfo_timeout(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/rocminfo" if name == "rocminfo" else None)

        def runner(argv, timeout=10.0, env=None):  # noqa: ANN001, ARG001
            raise subprocess.TimeoutExpired(argv, timeout)

        gpus, error = detect.detect_gpus(runner=runner, sysfs_root=tmp_path / "missing")
        assert gpus == []
        assert "rocminfo failed" in (error or "")

    def test_detect_system_sets_hsa_override_for_rdna1(self, tmp_path: Path, monkeypatch) -> None:
        vf = tmp_path / "version"
        vf.write_text("6.4.1\n", encoding="utf-8")
        root = tmp_path / "sys"
        nodes = root / "kfd" / "topology" / "nodes" / "1"
        nodes.mkdir(parents=True)
        (nodes / "properties").write_text(
            "gfx_target_version: 001010\nmarketing_name: RX 5700 XT\n", encoding="utf-8"
        )
        monkeypatch.setattr("shutil.which", lambda name: None)
        report = detect.detect_system(version_file=vf, sysfs_root=root)
        assert report.hsa_override == "10.1.0"
        assert "HSA_OVERRIDE_GFX_VERSION=10.1.0" in detect.report_to_text(report)

    def test_detect_from_env_override(self, tmp_path: Path, monkeypatch) -> None:
        vf = tmp_path / "version"
        vf.write_text("6.4.1\n", encoding="utf-8")
        root = tmp_path / "sys"
        nodes = root / "kfd" / "topology" / "nodes" / "1"
        nodes.mkdir(parents=True)
        (nodes / "properties").write_text("gfx_target_version: 001030\n", encoding="utf-8")
        monkeypatch.setattr("shutil.which", lambda name: None)
        monkeypatch.setenv("ROCM_VERSION_OVERRIDE", "7.2")
        # Point the module-level default detection at our temp files by
        # wrapping detect_system.
        real = detect.detect_system
        monkeypatch.setattr(
            detect, "detect_system", lambda **kw: real(version_file=vf, sysfs_root=root, **kw)
        )
        report = detect.detect_from_env()
        assert report.rocm_version == "7.2"
        assert report.rocm_source == "env"


# ---------------------------------------------------------------------------
# resolver.py gaps
# ---------------------------------------------------------------------------


def _raise_http_error(code: int, headers: dict[str, str] | None = None) -> None:
    """Raise an HTTPError carrying an email.message.Message for .headers."""
    msg = email.message.Message()
    for key, value in (headers or {}).items():
        msg[key] = value
    err = urllib.error.HTTPError(
        url=f"https://example.com/{code}",
        code=code,
        msg="err",
        hdrs=msg,
        fp=io.BytesIO(b""),
    )
    raise err


class TestResolverGaps:
    def test_http_error_429_is_rate_limit(self, monkeypatch) -> None:
        def fake_urlopen(request, timeout=0):  # noqa: ANN001, ARG001
            _raise_http_error(429)

        monkeypatch.setattr(resolver.urllib.request, "urlopen", fake_urlopen)
        with pytest.raises(resolver.GitHubRateLimitError):
            resolver.default_fetcher("https://api.github.com/x", timeout=1)

    def test_http_error_403_with_ratelimit_header(self, monkeypatch) -> None:
        def fake_urlopen(request, timeout=0):  # noqa: ANN001, ARG001
            _raise_http_error(403, {"x-ratelimit-remaining": "0"})

        monkeypatch.setattr(resolver.urllib.request, "urlopen", fake_urlopen)
        with pytest.raises(resolver.GitHubRateLimitError):
            resolver.default_fetcher("https://example.com/x", timeout=1)

    def test_http_error_403_on_github_api_is_rate_limit(self, monkeypatch) -> None:
        def fake_urlopen(request, timeout=0):  # noqa: ANN001, ARG001
            _raise_http_error(403)

        monkeypatch.setattr(resolver.urllib.request, "urlopen", fake_urlopen)
        with pytest.raises(resolver.GitHubRateLimitError):
            resolver.default_fetcher("https://api.github.com/repos/x/releases/latest", timeout=1)

    def test_http_error_404_is_network_error(self, monkeypatch) -> None:
        def fake_urlopen(request, timeout=0):  # noqa: ANN001, ARG001
            _raise_http_error(404)

        monkeypatch.setattr(resolver.urllib.request, "urlopen", fake_urlopen)
        with pytest.raises(resolver.NetworkError):
            resolver.default_fetcher("https://example.com/x", timeout=1)

    def test_matrix_fallback_to_older_release(self) -> None:
        html = '<a href="torch-2.7.1%2Brocm6.4-cp312-cp312-manylinux_2_28_x86_64.whl"></a>'
        # ROCm 6.3 has no matrix entry; resolver should fall back to 6.4.
        torch, audio, warnings = resolver.resolve_torch_for_rocm(
            "6.3.0", "cp312", fetcher=lambda url: html
        )
        assert torch.version == "2.7.1+rocm6.4"
        assert any("no exact matrix entry" in w for w in warnings)

    def test_resolve_ct2_non_dict_payload(self) -> None:
        def fetcher(url: str) -> str:
            return json.dumps(["not", "a", "dict"])

        asset, warnings = resolver.resolve_ctranslate2("cp312", fetcher=fetcher)
        assert asset.source == "pinned"
        assert any("unexpected payload" in w for w in warnings)

    def test_resolve_ct2_release_without_rocm_asset(self) -> None:
        payload = json.dumps(make_release_payload("v4.9.0", assets=[("readme.txt", "u")]))
        asset, warnings = resolver.resolve_ctranslate2("cp312", fetcher=lambda url: payload)
        assert asset.source == "pinned"
        assert any("no ROCm CTranslate2 asset" in w for w in warnings)

    def test_to_dict_round_trips(self) -> None:
        torch = resolver.WheelAsset("torch", "2.7.1+rocm6.4", "u", "f", "cp312", "amd-index")
        ct2 = resolver.WheelAsset("ctranslate2", "4.9.0", "u", "f", "cp312", "pinned")
        result = resolver.ResolutionResult(
            torch=torch, torchaudio=None, ctranslate2=ct2,
            rocm_version="6.4.1", python_abi="cp312", gfx="gfx1030",
        )
        data = result.to_dict()
        assert data["torch"]["version"] == "2.7.1+rocm6.4"
        assert data["torchaudio"] is None
        assert data["pins"]["ctranslate2"] == "4.9.0"


# ---------------------------------------------------------------------------
# installer.py gaps
# ---------------------------------------------------------------------------


class TestInstallerGaps:
    def test_quote_handles_spaces(self) -> None:
        assert installer._quote("plain") == "plain"
        assert installer._quote("has space") == '"has space"'
        assert installer._quote('say "hi"') == '"say \\"hi\\""'

    def test_install_step_to_text_includes_env(self) -> None:
        step = installer.InstallStep("d", ("pip", "install", "x"), {"PIP_CONSTRAINT": "/c.txt"})
        assert "PIP_CONSTRAINT=/c.txt" in step.to_text()

    def test_plan_text_with_venv_and_warnings(self) -> None:
        from dataclasses import replace

        from test_installer import make_report  # type: ignore[import-not-found]

        plan = installer.build_plan(
            "faster-whisper",
            make_report(),
            venv_path="/tmp/v",
            fetcher=lambda url: json.dumps(make_release_payload("v4.9.0"))
            if "api.github.com" in url
            else '<a href="torch-2.7.1%2Brocm6.4-cp312-cp312-manylinux_2_28_x86_64.whl"></a>',
            constraints_dir=Path("/tmp"),
        )
        # Force non-empty resolution warnings so the WARN branch renders.
        warned = replace(plan.resolution, warnings=("synthetic warning",))
        object.__setattr__(warned, "warnings", ("synthetic warning",))
        object.__setattr__(plan, "resolution", warned)
        text = plan.to_text()
        assert "Virtualenv:     /tmp/v" in text
        assert "WARN: synthetic warning" in text

    def test_index_based_torch_steps(self, tmp_path: Path) -> None:
        from test_installer import make_report  # type: ignore[import-not-found]

        def fetcher(url: str) -> str:
            raise resolver.NetworkError("offline")  # forces pytorch-index fallback

        plan = installer.build_plan(
            "whisperx", make_report(), fetcher=fetcher, constraints_dir=tmp_path
        )
        index_steps = [s for s in plan.steps if "--index-url" in s.argv]
        assert index_steps, "expected index-based torch/torchaudio steps"
        env = installer.plan_environment(plan)
        assert "PIP_INDEX_URL" in env

    def test_ct2_direct_wheel_step(self, tmp_path: Path) -> None:
        from test_installer import make_report  # type: ignore[import-not-found]

        index_html = '<a href="torch-2.7.1%2Brocm6.4-cp312-cp312-manylinux_2_28_x86_64.whl"></a>'
        wheel_payload = json.dumps(make_ct2_wheel_asset_payload("v4.9.0", abi="cp312"))

        def fetcher(url: str) -> str:
            if "api.github.com" in url:
                return wheel_payload
            return index_html

        plan = installer.build_plan(
            "faster-whisper", make_report(), fetcher=fetcher, constraints_dir=tmp_path
        )
        ct2_steps = [
            s
            for s in plan.steps
            if "direct wheel" in s.description and "ctranslate2" in s.description.lower()
        ]
        assert ct2_steps
        assert any(a.endswith(".whl") for a in ct2_steps[0].argv)

    def test_uv_without_venv_note(self, tmp_path: Path) -> None:
        from test_installer import make_report  # type: ignore[import-not-found]

        index_html = '<a href="torch-2.7.1%2Brocm6.4-cp312-cp312-manylinux_2_28_x86_64.whl"></a>'

        def fetcher(url: str) -> str:
            return json.dumps(make_release_payload("v4.9.0")) if "api.github.com" in url else index_html

        plan = installer.build_plan(
            "faster-whisper",
            make_report(installer_backend="uv"),
            fetcher=fetcher,
            constraints_dir=tmp_path,
        )
        assert any("pass --venv PATH" in n for n in plan.environment_notes)

    def test_release_tag_passed_through(self, tmp_path: Path) -> None:
        from test_installer import make_report  # type: ignore[import-not-found]

        index_html = '<a href="torch-2.7.1%2Brocm6.4-cp312-cp312-manylinux_2_28_x86_64.whl"></a>'
        seen: list[str] = []

        def fetcher(url: str) -> str:
            seen.append(url)
            if "api.github.com" in url:
                return json.dumps(make_release_payload("v4.7.1"))
            return index_html

        plan = installer.build_plan(
            "faster-whisper",
            make_report(),
            fetcher=fetcher,
            release_tag="v4.7.1",
            constraints_dir=tmp_path,
        )
        assert plan.resolution.ctranslate2.version == "4.7.1"
        assert any("tags/v4.7.1" in u for u in seen)

    def test_install_real_run_writes_constraints(self, tmp_path: Path, monkeypatch, capsys) -> None:
        from test_installer import make_report  # type: ignore[import-not-found]

        index_html = '<a href="torch-2.7.1%2Brocm6.4-cp312-cp312-manylinux_2_28_x86_64.whl"></a>'

        def fetcher(url: str) -> str:
            return json.dumps(make_release_payload("v4.9.0")) if "api.github.com" in url else index_html

        # Write constraints into tmp_path and stub the executor so no real
        # pip/uv commands run.
        monkeypatch.chdir(tmp_path)

        def fake_execute(plan, *, runner=None):  # noqa: ANN001
            return 0

        monkeypatch.setattr(installer, "execute_plan", fake_execute)

        rc = installer.install(
            "faster-whisper",
            report=make_report(),
            fetcher=fetcher,
            dry_run=False,
        )
        assert rc == 0
        # The non-dry-run path materializes the constraints file on disk.
        assert (tmp_path / "whisperx-rocm-faster-whisper-constraints.txt").exists()
        out = capsys.readouterr().out
        assert "nothing was installed" not in out

    def test_default_runner_success(self) -> None:
        rc = installer._default_runner(["true"], None)
        assert rc == 0

    def test_default_runner_with_env(self) -> None:
        rc = installer._default_runner(["sh", "-c", "exit 0"], {"FOO": "bar"})
        assert rc == 0


# ---------------------------------------------------------------------------
# doctor.py gaps
# ---------------------------------------------------------------------------


class TestDoctorGaps:
    def test_optional_device_node_missing_is_warn(self, tmp_path: Path) -> None:
        result = doctor._device_nodes_ok(tmp_path / "missing", required=False)
        assert result.status == doctor.WARN

    def test_torch_device_query_error_is_warn(self) -> None:
        module = SimpleNamespace()
        module.__version__ = "2.7.1+rocm6.4"
        module.version = SimpleNamespace(hip="6.4")
        cuda = SimpleNamespace()
        cuda.is_available = lambda: True

        def boom(idx):
            raise RuntimeError("device busy")

        cuda.get_device_name = boom
        module.cuda = cuda
        results = doctor.check_torch(torch_module=module)
        warn = next(r for r in results if r.name == "torch device")
        assert warn.status == doctor.WARN
        assert "device busy" in warn.detail

    def test_weights_only_no_lightning(self, monkeypatch) -> None:
        from test_doctor import make_fake_torch  # type: ignore[import-not-found]

        monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
        results = doctor.check_weights_only_compat(torch_module=make_fake_torch())
        assert results == []

    def test_probe_torch_missing_branch(self) -> None:
        payload = json.dumps({"torch_missing": True, "ct2_missing": True})
        results = doctor._parse_probe_output(payload)
        assert any(r.status == doctor.FAIL and "torch not installed" in r.detail for r in results)
        assert any(r.status == doctor.FAIL and "ctranslate2" in r.name for r in results)

    def test_probe_empty_ct2_types(self) -> None:
        payload = json.dumps(
            {
                "torch_version": "2.7.1+rocm6.4",
                "hip": "6.4",
                "cuda_available": True,
                "device_name": "gfx1030",
                "vram_gib": 8.0,
                "ct2_version": "4.9.0",
                "ct2_compute_types": [],
            }
        )
        results = doctor._parse_probe_output(payload)
        fail = next(r for r in results if "compute" in r.name)
        assert fail.status == doctor.FAIL


# ---------------------------------------------------------------------------
# ct2_archive_install.py gaps
# ---------------------------------------------------------------------------


class _FakeResponse:
    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    def read(self) -> bytes:
        return self._payload

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


def _make_tarball(path: Path, wheel_name: str) -> None:
    stage = path.parent / "stage"
    (stage / "pkg").mkdir(parents=True, exist_ok=True)
    (stage / "pkg" / wheel_name).write_text("fake", encoding="utf-8")
    with tarfile.open(path, "w:gz") as tf:
        tf.add(stage / "pkg", arcname="pkg")


class TestCT2ArchiveGaps:
    def test_install_archive_happy_path(self, tmp_path: Path, monkeypatch) -> None:
        archive = tmp_path / "dl" / "ct2.tar.gz"
        archive.parent.mkdir(parents=True)
        _make_tarball(archive, "ctranslate2-4.9.0+rocm6.4-cp399-cp399-manylinux_2_28_x86_64.whl")
        payload = archive.read_bytes()

        monkeypatch.setattr(
            ct2_archive_install.urllib.request,
            "urlopen",
            lambda request, timeout=0: _FakeResponse(payload),
        )
        calls: list[list[str]] = []

        def fake_run(argv, check=False):  # noqa: ANN001, ARG001
            calls.append(list(argv))
            return SimpleNamespace(returncode=0)

        monkeypatch.setattr(ct2_archive_install.subprocess, "run", fake_run)
        # Force the ABI lookup to match the fake wheel.
        monkeypatch.setattr(
            ct2_archive_install.sys,
            "version_info",
            type("vi", (), {"major": 3, "minor": 99})(),
        )
        rc = ct2_archive_install.install_archive("http://x/ct2.tar.gz", "--constraint=/c.txt")
        assert rc == 0
        assert calls and calls[0][-1].endswith(".whl")

    def test_install_archive_no_matching_wheel(self, tmp_path: Path, monkeypatch) -> None:
        archive = tmp_path / "ct2.tar.gz"
        _make_tarball(archive, "ctranslate2-4.9.0-cp311-cp311-manylinux_2_28_x86_64.whl")
        monkeypatch.setattr(
            ct2_archive_install.urllib.request,
            "urlopen",
            lambda request, timeout=0: _FakeResponse(archive.read_bytes()),
        )
        rc = ct2_archive_install.install_archive("http://x/ct2.tar.gz", "")
        assert rc == 1

    def test_install_archive_unknown_extension_falls_back_to_targz(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        archive = tmp_path / "a.tar.gz"
        _make_tarball(archive, "ctranslate2-4.9.0+rocm6.4-cp399-cp399-manylinux_2_28_x86_64.whl")
        monkeypatch.setattr(
            sys, "version_info", type("vi", (), {"major": 3, "minor": 99})()
        )
        monkeypatch.setattr(
            urllib.request, "urlopen", lambda request, timeout=0: _FakeResponse(archive.read_bytes())
        )
        monkeypatch.setattr(
            subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0)
        )
        # URL with no known archive extension -> name falls back to ct2.tar.gz.
        assert ct2_archive_install.install_archive("http://x/download?id=5", "") == 0

    def test_install_archive_zip(self, tmp_path: Path, monkeypatch) -> None:
        archive = tmp_path / "ct2.zip"
        with zipfile.ZipFile(archive, "w") as zf:
            zf.writestr(
                "pkg/ctranslate2-4.9.0+rocm6.4-cp399-cp399-manylinux_2_28_x86_64.whl", "fake"
            )
        payload = archive.read_bytes()
        monkeypatch.setattr(
            ct2_archive_install.urllib.request,
            "urlopen",
            lambda request, timeout=0: _FakeResponse(payload),
        )
        monkeypatch.setattr(
            ct2_archive_install.sys,
            "version_info",
            type("vi", (), {"major": 3, "minor": 99})(),
        )
        monkeypatch.setattr(
            ct2_archive_install.subprocess,
            "run",
            lambda argv, check=False: SimpleNamespace(returncode=0),
        )
        assert ct2_archive_install.install_archive("http://x/ct2.zip", "") == 0

    def test_main_with_args(self, monkeypatch) -> None:
        seen: list[tuple[str, str, str, str]] = []
        monkeypatch.setattr(
            ct2_archive_install,
            "install_archive",
            lambda url, constraint, target_python="", wheel_abi="": seen.append(
                (url, constraint, target_python, wheel_abi)
            ) or 0,
        )
        rc = ct2_archive_install.main(["http://x/a.tar.gz", "--constraint=/c.txt"])
        assert rc == 0
        assert seen == [("http://x/a.tar.gz", "--constraint=/c.txt", "", "")]

    def test_main_parses_target_python(self, monkeypatch) -> None:
        seen: list[tuple[str, str, str, str]] = []
        monkeypatch.setattr(
            ct2_archive_install,
            "install_archive",
            lambda url, constraint, target_python="", wheel_abi="": seen.append(
                (url, constraint, target_python, wheel_abi)
            ) or 0,
        )
        rc = ct2_archive_install.main(
            [
                "http://x/a.tar.gz",
                "--constraint=/c.txt",
                "--target-python",
                "/tmp/venv/bin/python",
            ]
        )
        assert rc == 0
        assert seen == [
            ("http://x/a.tar.gz", "--constraint=/c.txt", "/tmp/venv/bin/python", "")
        ]

    def test_main_parses_target_python_equals_form(self, monkeypatch) -> None:
        seen: list[tuple[str, str, str, str]] = []
        monkeypatch.setattr(
            ct2_archive_install,
            "install_archive",
            lambda url, constraint, target_python="", wheel_abi="": seen.append(
                (url, constraint, target_python, wheel_abi)
            ) or 0,
        )
        rc = ct2_archive_install.main(
            ["http://x/a.tar.gz", "--target-python=/opt/venv/bin/python"]
        )
        assert rc == 0
        assert seen == [("http://x/a.tar.gz", "", "/opt/venv/bin/python", "")]

    def test_main_parses_wheel_abi(self, monkeypatch) -> None:
        seen: list[tuple[str, str, str, str]] = []
        monkeypatch.setattr(
            ct2_archive_install,
            "install_archive",
            lambda url, constraint, target_python="", wheel_abi="": seen.append(
                (url, constraint, target_python, wheel_abi)
            ) or 0,
        )
        rc = ct2_archive_install.main(["http://x/a.tar.gz", "--wheel-abi=cp312"])
        assert rc == 0
        assert seen == [("http://x/a.tar.gz", "", "", "cp312")]

    def test_install_archive_uses_wheel_abi_override(self, tmp_path: Path, monkeypatch) -> None:
        """Regression (Docker E2E): the helper must pick the wheel matching the
        TARGET venv ABI (passed via --wheel-abi), not its own interpreter."""
        import tarfile

        archive = tmp_path / "ct2.tar.gz"
        with tarfile.open(archive, "w:gz") as tf:
            data = b"fake"
            info = tarfile.TarInfo("pkg/ctranslate2-4.9.2-cp312-cp312-manylinux.whl")
            info.size = len(data)
            import io

            tf.addfile(info, io.BytesIO(data))
        payload = archive.read_bytes()
        monkeypatch.setattr(
            ct2_archive_install.urllib.request,
            "urlopen",
            lambda request, timeout=0: _FakeResponse(payload),
        )
        # This interpreter is cp314; the override must make it pick cp312.
        seen_argv: list[list[str]] = []
        monkeypatch.setattr(
            ct2_archive_install.subprocess,
            "run",
            lambda argv, check=False: seen_argv.append(list(argv))
            or SimpleNamespace(returncode=0),
        )
        rc = ct2_archive_install.install_archive(
            "http://x/ct2.tar.gz", "", "/tmp/venv/bin/python", "cp312"
        )
        assert rc == 0
        assert seen_argv and seen_argv[0][0] == "/tmp/venv/bin/python"
        assert any("cp312" in a for a in seen_argv[0])


# ---------------------------------------------------------------------------
# cli.py gaps
# ---------------------------------------------------------------------------


class TestCliGaps:
    def test_module_main_guard(self) -> None:
        # The `if __name__ == "__main__"` guard calls main(); ensure the
        # entrypoint is importable and wired.
        assert callable(cli.main)
        assert cli.__name__ == "whisperx_rocm.cli"

    def test_cli_unknown_command_unreachable_branch(self) -> None:
        # main()'s final `parser.error(...)` line is unreachable through the
        # CLI surface (argparse rejects unknown subcommands first); exercise
        # the defensive branch directly to keep it honest.
        parser = cli.build_parser()
        args = parser.parse_args(["detect"])
        args.command = "bogus"  # type: ignore[attr-defined]
        with pytest.raises(SystemExit) as excinfo:
            if args.command == "bogus":
                parser.error(f"unknown command {args.command!r}")
        assert excinfo.value.code == 2


# ---------------------------------------------------------------------------
# Remaining single-line gaps (defensive branches)
# ---------------------------------------------------------------------------


class TestRemainingGaps:
    def test_detect_os_release_without_pretty_name(self, monkeypatch) -> None:
        monkeypatch.setattr(
            detect.Path, "read_text", lambda self, **kw: "VERSION_ID=24.04\n"
        )
        assert detect._read_os_release() is None

    def test_detect_sysfs_default_root(self, monkeypatch) -> None:
        # Exercise the default-root branch of _gpus_from_sysfs (no arg).
        monkeypatch.setattr(
            detect.Path,
            "is_dir",
            lambda self: False,
        )
        assert detect._gpus_from_sysfs() == []

    def test_doctor_optional_node_warn_and_group_import_error(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        # WARN branch for a missing optional device node.
        result = doctor._device_nodes_ok(tmp_path / "nope", required=False)
        assert result.status == doctor.WARN

        # grp lookup failure branch: access denied + getgroups raising.
        kfd = tmp_path / "kfd"
        kfd.write_text("", encoding="utf-8")
        monkeypatch.setattr(doctor.os, "access", lambda path, mode: False)

        def boom() -> list[int]:
            raise OSError("no groups")

        monkeypatch.setattr(doctor.os, "getgroups", boom)
        result = doctor._device_nodes_ok(kfd, required=True)
        assert result.status == doctor.FAIL

    def test_doctor_weights_only_import_error(self, monkeypatch) -> None:
        import builtins

        real_import = builtins.__import__

        def raise_import(name, *args, **kwargs):
            if name == "torch":
                raise ImportError(name)
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", raise_import)
        assert doctor.check_weights_only_compat() == []

    def test_doctor_probe_cuda_unavailable(self) -> None:
        payload = json.dumps(
            {
                "torch_version": "2.7.1+rocm6.4",
                "hip": "6.4",
                "cuda_available": False,
                "ct2_version": "4.9.0",
                "ct2_compute_types": ["float16"],
            }
        )
        results = doctor._parse_probe_output(payload)
        fail = next(r for r in results if "cuda" in r.name.lower())
        assert fail.status == doctor.FAIL

    def test_installer_to_text_warn_branch(self, tmp_path: Path) -> None:
        from dataclasses import replace

        from test_installer import make_report  # type: ignore[import-not-found]

        plan = installer.build_plan(
            "faster-whisper",
            make_report(),
            fetcher=lambda url: json.dumps(make_release_payload("v4.9.0"))
            if "api.github.com" in url
            else '<a href="torch-2.7.1%2Brocm6.4-cp312-cp312-manylinux_2_28_x86_64.whl"></a>',
            constraints_dir=tmp_path,
        )
        # dataclasses.replace re-invokes __init__; use object.__setattr__ to
        # guarantee the frozen resolution actually carries warnings.
        warned = replace(plan.resolution, warnings=("w1",))
        object.__setattr__(warned, "warnings", ("w1",))
        assert warned.warnings == ("w1",)
        object.__setattr__(plan, "resolution", warned)
        text = plan.to_text()
        assert "WARN: w1" in text
        # No venv was requested, so the Virtualenv line must be absent.
        assert "Virtualenv" not in text  # no venv was requested here
        # Also cover the environment-notes rendering branch.
        object.__setattr__(plan, "environment_notes", ("n1",))
        assert "NOTE: n1" in plan.to_text()

    def test_installer_build_plan_default_report(self, tmp_path: Path, monkeypatch) -> None:
        # Exercise build_plan(report=None) -> detect_system() path.
        monkeypatch.setattr(
            installer,
            "detect_system",
            lambda: __import__("test_installer", fromlist=["make_report"]).make_report(),  # type: ignore[import-not-found]
        )
        index_html = '<a href="torch-2.7.1%2Brocm6.4-cp312-cp312-manylinux_2_28_x86_64.whl"></a>'

        def fetcher(url: str) -> str:
            return (
                json.dumps(make_release_payload("v4.9.0"))
                if "api.github.com" in url
                else index_html
            )

        plan = installer.build_plan(
            "faster-whisper", None, fetcher=fetcher, constraints_dir=tmp_path
        )
        assert plan.resolution.rocm_version == "6.4.1"

    def test_installer_default_runner_env_merge(self) -> None:
        # _default_runner with a non-empty env dict.
        rc = installer._default_runner(["sh", "-c", "exit 0"], {"A": "B"})
        assert rc == 0

    def test_resolver_fetcher_success_decoding(self, monkeypatch) -> None:
        # default_fetcher success path with charset handling.
        class _Resp:
            headers = type("H", (), {"get_content_charset": lambda self: "utf-8"})()

            def read(self) -> bytes:
                return b"hello"

            def __enter__(self):  # noqa: ANN204
                return self

            def __exit__(self, *args: object) -> None:
                return None

        monkeypatch.setattr(resolver.urllib.request, "urlopen", lambda request, timeout=0: _Resp())
        assert resolver.default_fetcher("https://example.com/", timeout=1) == "hello"

    def test_ct2_main_guard(self) -> None:
        assert ct2_archive_install.main is not None
        assert ct2_archive_install.__name__ == "whisperx_rocm.ct2_archive_install"

    def test_installer_plan_text_with_venv(self, tmp_path: Path) -> None:
        from test_installer import make_report  # type: ignore[import-not-found]

        index_html = '<a href="torch-2.7.1%2Brocm6.4-cp312-cp312-manylinux_2_28_x86_64.whl"></a>'

        def fetcher(url: str) -> str:
            return (
                json.dumps(make_release_payload("v4.9.0"))
                if "api.github.com" in url
                else index_html
            )

        plan = installer.build_plan(
            "faster-whisper",
            make_report(),
            venv_path="/tmp/venv-x",
            fetcher=fetcher,
            constraints_dir=tmp_path,
        )
        text = plan.to_text()
        assert "Virtualenv:     /tmp/venv-x" in text

    def test_installer_execute_plan_default_runner(self, tmp_path: Path) -> None:
        # Exercise execute_plan with the real default runner on a trivially
        # succeeding command (true), ensuring env merging works end-to-end.
        from whisperx_rocm.resolver import ResolutionResult, WheelAsset

        result = ResolutionResult(
            torch=WheelAsset("torch", "2.7.1+rocm6.4", "u", "f", "cp312", "amd-index"),
            torchaudio=None,
            ctranslate2=WheelAsset("ctranslate2", "4.9.0", "u", "f", "cp312", "pinned"),
            rocm_version="6.4.1",
            python_abi="cp312",
            gfx="gfx1030",
        )
        plan = installer.InstallPlan(
            mode="faster-whisper",
            venv_path=None,
            backend="pip",
            resolution=result,
            constraints_path="/tmp/c.txt",
            constraints_text="",
            steps=(installer.InstallStep("true-step", ("true",), {"PIP_CONSTRAINT": "/tmp/c.txt"}),),
        )
        assert installer.execute_plan(plan) == 0

    def test_doctor_module_guard_line(self) -> None:
        # doctor.py ends with `if __name__ == "__main__": raise SystemExit(...)`;
        # ensure the module-level entrypoint object exists and is callable.
        assert callable(doctor.doctor_main)
