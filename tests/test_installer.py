"""Unit & contract tests for whisperx_rocm.installer.

Covers: --dry-run for both faster-whisper and whisperx modes; asserts
torchvision is NEVER scheduled for installation and that a constraint file
(--constraint=... and/or PIP_CONSTRAINT env) is ALWAYS passed to every
install command.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from conftest import make_index_html, make_release_payload
from whisperx_rocm.detect import DetectionReport, GpuInfo
from whisperx_rocm.installer import (
    FASTER_WHISPER_DEPS,
    WHISPERX_EXTRA_DEPS,
    InstallError,
    InstallStep,
    build_plan,
    execute_plan,
    install,
    plan_environment,
    venv_ready,
    which_uv,
)
from whisperx_rocm.resolver import ResolutionResult, WheelAsset


def make_report(**overrides: object) -> DetectionReport:
    defaults: dict[str, object] = {
        "rocm_version": "6.4.1",
        "rocm_source": "/opt/rocm/.info/version",
        "gpus": (GpuInfo(gfx="gfx1030", name="AMD Radeon RX 6800 XT", index=0),),
        "python_version": "3.12.3",
        "python_abi": "cp312",
        "installer_backend": "pip",
        "os_pretty": "Ubuntu 24.04.1 LTS",
        "hsa_override": None,
        "hsa_override_reason": "gfx1030 is natively supported by ROCm >= 6.4",
        "errors": (),
    }
    defaults.update(overrides)
    return DetectionReport(**defaults)  # type: ignore[arg-type]


def make_fetcher():
    index_html = make_index_html(
        [
            "torch-2.7.1%2Brocm6.4-cp312-cp312-manylinux_2_28_x86_64.whl",
            "torchaudio-2.7.1%2Brocm6.4-cp312-cp312-manylinux_2_28_x86_64.whl",
        ]
    )
    release = json.dumps(make_release_payload("v4.9.0"))

    def fetcher(url: str) -> str:
        if "api.github.com" in url:
            return release
        return index_html

    return fetcher


class TestDryRunFasterWhisper:
    def test_plan_steps_and_constraints(self, tmp_path: Path) -> None:
        plan = build_plan(
            "faster-whisper",
            make_report(),
            venv_path=None,
            fetcher=make_fetcher(),
            constraints_dir=tmp_path,
            dry_run=True,
        )
        assert plan.mode == "faster-whisper"
        assert plan.forbidden_mentions() == {}

        # torch step present with direct wheel URL and constraint flag
        torch_steps = [
            s
            for s in plan.steps
            if "torch" in s.description.lower() and "torchaudio" not in s.description.lower()
        ]
        assert torch_steps, "expected a torch install step"
        torch_step = torch_steps[0]
        assert any(a.startswith("--constraint=") for a in torch_step.argv)
        # AMD index wheels install via find-links + exact version pin so
        # sibling deps (triton+rocm) resolve; direct wheels use the URL.
        assert any("torch-2.7.1" in a or "torch==2.7.1" in a for a in torch_step.argv)

        # faster-whisper step present with constraint flag
        fw_steps = [s for s in plan.steps if any("faster-whisper" in a for a in s.argv)]
        assert fw_steps
        assert any(a.startswith("--constraint=") for a in fw_steps[0].argv)

        # constraints file content is rendered in the plan
        assert "torch==2.7.1+rocm6.4" in plan.constraints_text
        assert "ctranslate2==" in plan.constraints_text

    def test_dry_run_text_mentions_nothing_installed(self) -> None:
        plan = build_plan("faster-whisper", make_report(), fetcher=make_fetcher(), dry_run=True)
        text = plan.to_text()
        assert "DRY RUN" in text
        assert "torchvision" in text  # documented as excluded


class TestDryRunWhisperx:
    def test_whisperx_uses_no_deps_and_curated_deps(self, tmp_path: Path) -> None:
        plan = build_plan(
            "whisperx",
            make_report(),
            fetcher=make_fetcher(),
            constraints_dir=tmp_path,
            dry_run=True,
        )
        whisperx_steps = [s for s in plan.steps if "whisperx" in s.argv]
        assert whisperx_steps, "expected a whisperx install step"
        wx_step = whisperx_steps[0]
        assert "--no-deps" in wx_step.argv
        assert any(a.startswith("--constraint=") for a in wx_step.argv)

        # curated deps step carries constraints too
        dep_steps = [
            s for s in plan.steps if any(d in s.argv for d in ("pyannote.audio", "pysndfile"))
        ]
        assert dep_steps
        assert any(a.startswith("--constraint=") for a in dep_steps[0].argv)
        assert any("weights_only" in n for n in plan.environment_notes)

    def test_torchvision_never_scheduled_in_any_mode(self, tmp_path: Path) -> None:
        for mode in ("faster-whisper", "whisperx"):
            plan = build_plan(
                mode, make_report(), fetcher=make_fetcher(), constraints_dir=tmp_path
            )
            for step in plan.steps:
                assert step.mentions_forbidden() == (), (
                    f"torchvision scheduled in {mode}: {step.argv}"
                )
                for arg in step.argv:
                    # Ignore the constraints-file path itself (it merely
                    # contains the mode name, e.g. ...-faster-whisper-...).
                    if arg == plan.constraints_path or arg.endswith("constraints.txt"):
                        continue
                    assert "torchvision" not in arg.lower()
            # The constraints text must never actively pin torchvision.
            for line in plan.constraints_text.splitlines():
                if not line.strip().startswith("#"):
                    assert not line.strip().startswith("torchvision")

    def test_every_install_step_carries_constraints(self, tmp_path: Path) -> None:
        plan = build_plan(
            "whisperx",
            make_report(installer_backend="uv"),
            venv_path="/tmp/venv-x",
            fetcher=make_fetcher(),
            constraints_dir=tmp_path,
        )
        # venv creation and pip bootstrap steps are exempt (no constrained
        # ML packages are installed there).
        install_steps = [
            s
            for s in plan.steps
            if not s.description.startswith("create isolated virtualenv")
            and "bootstrap pip" not in s.description
        ]
        assert install_steps
        for step in install_steps:
            has_flag = any(a.startswith("--constraint=") for a in step.argv)
            has_env = "PIP_CONSTRAINT" in step.env
            assert has_flag or has_env, f"step without constraints: {step.description} {step.argv}"

    def test_ct2_archive_step_sets_pip_constraint_env(self, tmp_path: Path) -> None:
        plan = build_plan(
            "faster-whisper", make_report(), fetcher=make_fetcher(), constraints_dir=tmp_path
        )
        ct2_steps = [s for s in plan.steps if "ctranslate2" in s.description.lower()]
        assert ct2_steps
        step = ct2_steps[0]
        assert step.env.get("PIP_CONSTRAINT") == plan.constraints_path


class TestVenvAndBackend:
    def test_uv_backend_creates_venv_step(self, tmp_path: Path) -> None:
        plan = build_plan(
            "faster-whisper",
            make_report(installer_backend="uv"),
            venv_path="/tmp/venv-uv",
            fetcher=make_fetcher(),
            constraints_dir=tmp_path,
        )
        venv_steps = [s for s in plan.steps if "virtualenv" in s.description]
        assert venv_steps
        # Regression: uv errors when the venv dir already exists, so the
        # planned step must pass --clear (idempotent re-creation).
        assert venv_steps[0].argv[:2] == ("uv", "venv")
        assert "--clear" in venv_steps[0].argv
        assert venv_steps[0].argv[-1] == "/tmp/venv-uv"

    def test_pip_backend_uses_stdlib_venv(self, tmp_path: Path) -> None:
        plan = build_plan(
            "faster-whisper",
            make_report(installer_backend="pip"),
            venv_path="/tmp/venv-pip",
            fetcher=make_fetcher(),
            constraints_dir=tmp_path,
        )
        venv_steps = [s for s in plan.steps if "virtualenv" in s.description]
        assert venv_steps
        assert venv_steps[0].argv[1:] == ("-m", "venv", "--clear", "/tmp/venv-pip")
        assert venv_steps[0].argv[0] == sys.executable

    def test_hsa_override_note_for_unsupported_gpu(self, tmp_path: Path) -> None:
        report = make_report(
            gpus=(GpuInfo(gfx="gfx1010", name="RX 5700 XT", index=0),),
            hsa_override="10.1.0",
            hsa_override_reason="masquerade",
        )
        plan = build_plan("faster-whisper", report, fetcher=make_fetcher(), constraints_dir=tmp_path)
        assert any("HSA_OVERRIDE_GFX_VERSION=10.1.0" in n for n in plan.environment_notes)

    def test_venv_ready_and_helpers(self, tmp_path: Path) -> None:
        assert venv_ready(None) is False
        assert venv_ready(str(tmp_path / "nope")) is False
        venv = tmp_path / "venv"
        (venv / "bin").mkdir(parents=True)
        python = venv / "bin" / "python"
        python.write_text("", encoding="utf-8")
        python.chmod(0o755)
        assert venv_ready(str(venv)) is True
        assert which_uv() in (None, "uv") or which_uv() is not None  # sanity only


class TestPlanValidation:
    def test_unknown_mode_raises(self) -> None:
        with pytest.raises(InstallError, match="unknown mode"):
            build_plan("tensorflow", make_report(), fetcher=make_fetcher())

    def test_missing_rocm_version_raises(self) -> None:
        report = make_report(rocm_version=None, rocm_source=None)
        with pytest.raises(InstallError, match="--rocm-version"):
            build_plan("faster-whisper", report, fetcher=make_fetcher())

    def test_rocm_override_used_when_detection_fails(self, tmp_path: Path) -> None:
        report = make_report(rocm_version=None, rocm_source=None)
        plan = build_plan(
            "faster-whisper",
            report,
            rocm_version_override="7.0",
            fetcher=make_fetcher(),
            constraints_dir=tmp_path,
        )
        assert plan.resolution.rocm_version == "7.0"

    def test_forbidden_package_guard_trips(self) -> None:
        result = ResolutionResult(
            torch=WheelAsset("torch", "2.7.1+rocm6.4", "u", "f", "cp312", "amd-index"),
            torchaudio=None,
            ctranslate2=WheelAsset("ctranslate2", "4.9.0", "u", "f", "cp312", "pinned"),
            rocm_version="6.4.1",
            python_abi="cp312",
            gfx="gfx1030",
        )
        from whisperx_rocm.installer import InstallPlan, _assert_no_forbidden_packages

        bad_plan = InstallPlan(
            mode="whisperx",
            venv_path=None,
            backend="pip",
            resolution=result,
            constraints_path="/tmp/c.txt",
            constraints_text="",
            steps=(InstallStep("bad", ("pip", "install", "torchvision")),),
        )
        with pytest.raises(InstallError, match="safety violation"):
            _assert_no_forbidden_packages(bad_plan)


class TestCt2HelperInterpreter:
    """Regression (Docker E2E): the ct2 archive helper must run on the
    interpreter that HAS whisperx_rocm importable (the CLI's own Python),
    not on the target venv python which may not have the package."""

    def test_ct2_step_uses_running_interpreter(self, tmp_path: Path) -> None:
        plan = build_plan(
            "faster-whisper", make_report(), fetcher=make_fetcher(),
            venv_path="/tmp/venv-ct2", constraints_dir=tmp_path,
        )
        ct2_steps = [s for s in plan.steps if "ct2_archive_install" in " ".join(s.argv)]
        assert ct2_steps
        assert ct2_steps[0].argv[0] == sys.executable

    def test_ct2_step_targets_venv_python(self, tmp_path: Path) -> None:
        plan = build_plan(
            "faster-whisper", make_report(), fetcher=make_fetcher(),
            venv_path="/tmp/venv-ct2", constraints_dir=tmp_path,
        )
        step = next(
            s for s in plan.steps if "ct2_archive_install" in " ".join(s.argv)
        )
        # Regression (Docker E2E): the helper's main() treats args[0] as the
        # archive URL positionally -- no flag may precede the URL.
        assert step.argv[3].startswith("https://"), step.argv
        assert "--target-python" in step.argv, step.argv
        idx = step.argv.index("--target-python")
        assert step.argv[idx + 1] == "/tmp/venv-ct2/bin/python", step.argv
        # Regression (Docker E2E): the wheel ABI must come from the resolved
        # plan (target venv), not the running interpreter.
        assert "--wheel-abi" in step.argv, step.argv
        abi_idx = step.argv.index("--wheel-abi")
        assert step.argv[abi_idx + 1] == plan.resolution.python_abi, step.argv
        assert any(a.startswith("--constraint=") for a in step.argv), step.argv


class TestDirectWheelInstall:
    """Defensive branch coverage: a kind="wheel" asset installs via its URL."""

    def _plan_with_kinds(self, tmp_path: Path, *, torch_kind: str, audio_kind: str):
        torch = WheelAsset(
            "torch", "2.7.1+rocm6.4", "https://x/torch-2.7.1.whl", "torch-2.7.1.whl",
            "cp312", "direct", kind=torch_kind,
        )
        audio = WheelAsset(
            "torchaudio", "2.7.1+rocm6.4", "https://x/torchaudio-2.7.1.whl", "torchaudio-2.7.1.whl",
            "cp312", "direct", kind=audio_kind,
        )
        result = ResolutionResult(
            torch=torch,
            torchaudio=audio,
            ctranslate2=WheelAsset("ctranslate2", "4.9.0", "u", "f", "cp312", "pinned"),
            rocm_version="6.4.1",
            python_abi="cp312",
            gfx="gfx1030",
        )
        from whisperx_rocm.installer import _torch_install_steps

        return _torch_install_steps("pip", "python", result, "/tmp/c.txt")

    def test_kind_wheel_uses_direct_url(self, tmp_path: Path) -> None:
        steps = self._plan_with_kinds(tmp_path, torch_kind="wheel", audio_kind="wheel")
        torch_step = steps[0]
        assert "direct wheel" in torch_step.description
        assert "https://x/torch-2.7.1.whl" in torch_step.argv

    def test_torchaudio_falls_back_to_filename_branch(self, tmp_path: Path) -> None:
        steps = self._plan_with_kinds(tmp_path, torch_kind="wheel", audio_kind="wheel")
        audio_step = steps[1]
        assert "torchaudio" in audio_step.description
        assert "torchaudio" in audio_step.argv


class TestFindLinksInstall:
    """Regression (Docker E2E): AMD torch wheels need sibling triton+rocm.

    A bare wheel URL cannot resolve `triton==3.2.0+rocm...` dependencies;
    the plan must use --find-links <index-dir> with an exact version pin.
    """

    def test_amd_index_wheels_use_find_links(self, tmp_path: Path) -> None:
        index_html = make_index_html(
            [
                "torch-2.7.1%2Brocm6.4-cp312-cp312-manylinux_2_28_x86_64.whl",
                "torchaudio-2.7.1%2Brocm6.4-cp312-cp312-manylinux_2_28_x86_64.whl",
            ]
        )
        release = json.dumps(make_release_payload("v4.9.0"))

        def fetcher(url: str) -> str:
            if "api.github.com" in url:
                return release
            return index_html

        plan = build_plan(
            "faster-whisper", make_report(), fetcher=fetcher, constraints_dir=tmp_path
        )
        torch_steps = [s for s in plan.steps if "find-links" in s.description.lower()]
        assert torch_steps, "expected find-links based torch/torchaudio steps"
        for step in torch_steps:
            assert "--find-links" in step.argv, step.argv
            # Never a bare wheel URL from the AMD directory listing.
            assert not any(a.endswith(".whl") for a in step.argv), step.argv
        versions = [a for s in torch_steps for a in s.argv if a.startswith("torch==")]
        assert versions == ["torch==2.7.1+rocm6.4"]


class TestVenvTargeting:
    """Regression (Docker E2E): uv pip must be told which venv to target."""

    def test_uv_backend_targets_venv_explicitly(self, tmp_path: Path) -> None:
        report = make_report(installer_backend="uv")
        plan = build_plan(
            "faster-whisper",
            report,
            venv_path="/tmp/venv-target",
            fetcher=make_fetcher(),
            constraints_dir=tmp_path,
        )
        for step in plan.steps:
            if "create isolated virtualenv" in step.description:
                continue
            if "ct2_archive_install" in " ".join(step.argv):
                continue  # archive step uses `python -m whisperx_rocm...` directly
            assert step.argv[:3] == ("uv", "pip", "install"), step.argv
            assert "--python" in step.argv, f"venv not targeted: {step.argv}"
            assert "/tmp/venv-target/bin/python" in step.argv

    def test_pip_backend_uses_venv_python_m_pip(self, tmp_path: Path) -> None:
        report = make_report(installer_backend="pip")
        plan = build_plan(
            "whisperx",
            report,
            venv_path="/tmp/venv-pip2",
            fetcher=make_fetcher(),
            constraints_dir=tmp_path,
        )
        for step in plan.steps:
            if "create isolated virtualenv" in step.description:
                continue
            if "ct2_archive_install" in " ".join(step.argv):
                continue  # archive step uses `python -m whisperx_rocm...` directly
            assert step.argv[:4] == (
                "/tmp/venv-pip2/bin/python",
                "-m",
                "pip",
                "install",
            ), step.argv

    def test_uv_backend_bootstraps_pip_into_venv(self, tmp_path: Path) -> None:
        """Regression (Docker E2E): uv venvs are pip-less; the ct2 helper
        needs `<venv python> -m pip`, so a bootstrap step must exist."""
        report = make_report(installer_backend="uv")
        plan = build_plan(
            "faster-whisper",
            report,
            venv_path="/tmp/venv-boot",
            fetcher=make_fetcher(),
            constraints_dir=tmp_path,
        )
        boot = [s for s in plan.steps if "bootstrap pip" in s.description]
        assert len(boot) == 1
        assert boot[0].argv == (
            "uv",
            "pip",
            "install",
            "--python",
            "/tmp/venv-boot/bin/python",
            "pip",
        )

    def test_uv_backend_no_bootstrap_without_venv(self, tmp_path: Path) -> None:
        report = make_report(installer_backend="uv")
        plan = build_plan(
            "faster-whisper", report, fetcher=make_fetcher(), constraints_dir=tmp_path
        )
        assert not [s for s in plan.steps if "bootstrap pip" in s.description]

    def test_pip_backend_no_bootstrap_step(self, tmp_path: Path) -> None:
        report = make_report(installer_backend="pip")
        plan = build_plan(
            "faster-whisper",
            report,
            venv_path="/tmp/venv-nb",
            fetcher=make_fetcher(),
            constraints_dir=tmp_path,
        )
        assert not [s for s in plan.steps if "bootstrap pip" in s.description]

    def test_no_venv_means_bare_backend(self, tmp_path: Path) -> None:
        plan = build_plan(
            "faster-whisper",
            make_report(),
            fetcher=make_fetcher(),
            constraints_dir=tmp_path,
        )
        for step in plan.steps:
            if "ct2_archive_install" in " ".join(step.argv):
                continue
            assert step.argv[:2] == ("pip", "install"), step.argv


class TestExecution:
    def test_execute_plan_runs_steps_in_order_and_stops_on_failure(self, tmp_path: Path) -> None:
        plan = build_plan(
            "faster-whisper", make_report(), fetcher=make_fetcher(), constraints_dir=tmp_path
        )
        calls: list[tuple[str, ...]] = []

        def ok_runner(argv, env):  # noqa: ANN001
            calls.append(tuple(argv))
            return 0

        assert execute_plan(plan, runner=ok_runner) == 0
        assert len(calls) == len(plan.steps)

        fail_calls: list[tuple[str, ...]] = []

        def failing_runner(argv, env):  # noqa: ANN001
            fail_calls.append(tuple(argv))
            return 3

        assert execute_plan(plan, runner=failing_runner) == 3
        assert len(fail_calls) == 1  # stopped at first failure

    def test_install_dry_run_entrypoint(self, tmp_path: Path, capsys) -> None:
        rc = install(
            "faster-whisper",
            dry_run=True,
            report=make_report(),
            fetcher=make_fetcher(),
        )
        assert rc == 0
        out = capsys.readouterr().out
        assert "DRY RUN" in out
        assert "nothing was installed" in out

    def test_plan_environment_exports_constraint_vars(self, tmp_path: Path) -> None:
        plan = build_plan(
            "faster-whisper", make_report(), fetcher=make_fetcher(), constraints_dir=tmp_path
        )
        env = plan_environment(plan)
        assert env["PIP_CONSTRAINT"] == plan.constraints_path
        assert env["UV_CONSTRAINT"] == plan.constraints_path

    def test_curated_dep_lists_exclude_torchvision(self) -> None:
        for dep in (*FASTER_WHISPER_DEPS, *WHISPERX_EXTRA_DEPS):
            assert not dep.lower().startswith("torchvision")
            assert dep != "torch"
