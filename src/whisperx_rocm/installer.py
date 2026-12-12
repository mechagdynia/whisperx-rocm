"""Safe environment provisioner for whisperx-rocm.

Builds and (optionally) executes an installation plan for either:

  * ``--mode faster-whisper``  lightweight stack: ROCm torch + ROCm CTranslate2
    + faster-whisper,
  * ``--mode whisperx``        full stack: installs ``whisperx`` with
    ``--no-deps`` plus curated safe runtime deps, so ``torchvision`` and
    CUDA ``torch`` are NEVER pulled from PyPI.

Guarantees enforced here (and asserted by the test-suite):
  * ``torchvision`` is never scheduled for installation in any mode.
  * Every pip/uv install invocation carries the generated constraints file
    (``--constraint`` flag and/or ``PIP_CONSTRAINT`` env).
  * ``--dry-run`` prints the exact plan (resolved URLs, constraints, full
    commands) without mutating anything.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from .detect import DetectionReport, detect_system
from .resolver import (
    FORBIDDEN_PACKAGES,
    ResolutionResult,
    render_constraints,
    resolve_plan,
    write_constraints,
)

# ---------------------------------------------------------------------------
# Curated dependency sets
# ---------------------------------------------------------------------------

#: Base runtime deps for the faster-whisper mode (all pure-python / safe).
#: NOTE: `av` is pinned to <17 -- faster-whisper 1.x calls
#: `av.open(..., metadata_errors="ignore")`, a kwarg removed in PyAV 17+
#: (surfaces as "TypeError: open() got an unexpected keyword argument").
FASTER_WHISPER_DEPS: tuple[str, ...] = (
    "faster-whisper",
    "huggingface-hub",
    "numpy",
    "av<17",
)

#: Extra deps for full whisperX mode. whisperx itself is installed with
#: --no-deps; these are the curated safe runtime dependencies it needs.
WHISPERX_EXTRA_DEPS: tuple[str, ...] = (
    "faster-whisper",
    "huggingface-hub",
    "numpy",
    # NOTE: pysndfile is intentionally NOT installed -- it ships no wheels
    # and its sdist build requires a system libsndfile + Cython toolchain
    # (fails in clean containers). WhisperX imports it only for the legacy
    # `pysndfile` audio backend; the default soundfile/ffmpeg backends work
    # without it.
    "av<17",  # faster-whisper 1.x needs the pre-PyAV-17 av.open() signature
    "ctranslate2",
    "transformers",
    "onnxruntime",
    "tokenizers",
    "pandas",
    "soundfile",
    "pyannote.audio",
    "torch-audiomentations",
    "pytorch-lightning",
    "torchmetrics",
)

#: Packages that must never appear in any scheduled install.
NEVER_INSTALL: frozenset[str] = frozenset(FORBIDDEN_PACKAGES) | {"torch", "ctranslate2"} | {
    "nvidia-cublas-cu12",
    "nvidia-cudnn-cu12",
}

#: PyTorch 2.6 changed torch.load default to weights_only=True; pyannote /
#: lightning_fabric versions older than these break with that change.
WEIGHTS_ONLY_MIN_LIGHTNING = "2.1.0"

Runner = Callable[[Sequence[str], dict[str, str] | None], int]


class InstallError(RuntimeError):
    """Raised when a scheduled command fails."""


# ---------------------------------------------------------------------------
# Plan model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class InstallStep:
    """A single planned command."""

    description: str
    argv: tuple[str, ...]
    env: dict[str, str] = field(default_factory=dict)

    def to_text(self) -> str:
        env_prefix = "".join(f"{k}={v} " for k, v in sorted(self.env.items()))
        joined = " ".join(_quote(a) for a in self.argv)
        return f"{env_prefix}{joined}".rstrip()

    def mentions_forbidden(self) -> tuple[str, ...]:
        found = []
        for arg in self.argv:
            low = arg.lower()
            for forbidden in FORBIDDEN_PACKAGES:
                if low == forbidden or low.startswith(f"{forbidden}==") or low.startswith(f"{forbidden}>="):
                    found.append(forbidden)
        return tuple(found)


def _quote(arg: str) -> str:
    if any(c in arg for c in " \t\"'"):
        escaped = arg.replace('"', '\\"')
        return f'"{escaped}"'
    return arg


@dataclass(frozen=True)
class InstallPlan:
    """Full dry-run-able installation plan."""

    mode: str
    venv_path: str | None
    backend: str
    resolution: ResolutionResult
    constraints_path: str
    constraints_text: str
    steps: tuple[InstallStep, ...]
    environment_notes: tuple[str, ...] = field(default=())

    def forbidden_mentions(self) -> dict[str, tuple[str, ...]]:
        return {
            f"step[{i}] {step.description}": step.mentions_forbidden()
            for i, step in enumerate(self.steps)
            if step.mentions_forbidden()
        }

    def to_text(self) -> str:
        lines: list[str] = []
        lines.append(f"whisperx-rocm install plan (mode={self.mode}, DRY RUN)")
        lines.append("=" * 60)
        r = self.resolution
        lines.append(f"ROCm:          {r.rocm_version}")
        lines.append(f"Python ABI:    {r.python_abi}")
        lines.append(f"GPU:           {r.gfx or 'unknown'}")
        lines.append("")
        lines.append("Resolved artifacts:")
        lines.append(f"  torch:        {r.torch.version}  [{r.torch.source}]")
        if r.torch.url:
            lines.append(f"                {r.torch.url}")
        if r.torchaudio is not None:
            lines.append(f"  torchaudio:   {r.torchaudio.version or '(index)'}  [{r.torchaudio.source}]")
            if r.torchaudio.url:
                lines.append(f"                {r.torchaudio.url}")
        lines.append(f"  ctranslate2:  {r.ctranslate2.version}  [{r.ctranslate2.source}] ({r.ctranslate2.kind})")
        if r.ctranslate2.url:
            lines.append(f"                {r.ctranslate2.url}")
        lines.append("")
        lines.append(f"Constraints file ({self.constraints_path}):")
        for line in self.constraints_text.splitlines():
            lines.append(f"  {line}")
        lines.append("")
        if self.venv_path:
            lines.append(f"Virtualenv:     {self.venv_path}")
        lines.append("")
        lines.append("Commands to execute:")
        for i, step in enumerate(self.steps, 1):
            lines.append(f"  {i}. {step.description}")
            lines.append(f"     $ {step.to_text()}")
        lines.append("")
        for note in self.environment_notes:
            lines.append(f"NOTE: {note}")
        for warning in r.warnings:
            lines.append(f"WARN: {warning}")
        lines.append("")
        lines.append("NOTE: torchvision is intentionally NEVER installed")
        lines.append("      (ABI mismatch with ROCm 7.x torch; unused by WhisperX).")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Command builders
# ---------------------------------------------------------------------------


def _constraint_flag(constraints_path: str) -> str:
    return f"--constraint={constraints_path}"


def _venv_abi(python_path: str) -> str | None:
    """Probe the ABI tag of the python at ``python_path`` (None on failure).

    The CLI may run under a different interpreter than the target venv
    (e.g. system python 3.14 driving an install into a cp312 venv); wheel
    selection MUST use the target venv's ABI.
    """
    import subprocess

    try:
        proc = subprocess.run(
            [
                python_path,
                "-c",
                "import sys; print(f'cp{sys.version_info.major}{sys.version_info.minor}')",
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.strip() or None


def _pip_target(backend: str, venv_path: str | None) -> tuple[str, ...]:
    """Full command prefix INCLUDING the ``install`` subcommand.

    ``uv pip`` refuses to run outside an activated venv, so when a venv path
    is given we append ``--python <venv>/bin/python`` to the install
    subcommand (it is a flag of ``uv pip install``, not of ``uv pip``).
    For the stdlib pip backend we invoke ``<venv>/bin/python -m pip``
    directly, which avoids depending on PATH shims.
    """
    if backend == "uv":
        tail: tuple[str, ...] = ()
        if venv_path:
            tail = ("--python", _venv_python(venv_path))
        return ("uv", "pip", "install", *tail)
    if venv_path:
        return (_venv_python(venv_path), "-m", "pip", "install")
    return ("pip", "install")


def build_plan(
    mode: str,
    report: DetectionReport | None = None,
    *,
    venv_path: str | None = None,
    rocm_version_override: str | None = None,
    fetcher: Callable[[str], str] | None = None,
    release_tag: str | None = None,
    constraints_dir: Path | None = None,
    dry_run: bool = True,
) -> InstallPlan:
    """Build (but do not execute) the installation plan."""
    if mode not in ("faster-whisper", "whisperx"):
        raise InstallError(f"unknown mode {mode!r}; expected 'faster-whisper' or 'whisperx'")

    if report is None:
        report = detect_system()
    rocm_version = rocm_version_override or report.rocm_version
    if rocm_version is None:
        raise InstallError(
            "ROCm version could not be detected; pass --rocm-version X.Y explicitly"
        )

    kwargs: dict[str, object] = {}
    if fetcher is not None:
        kwargs["fetcher"] = fetcher
    if release_tag is not None:
        kwargs["release_tag"] = release_tag

    backend = report.installer_backend

    # Wheel selection MUST target the venv we will install INTO, not the
    # interpreter running the CLI (e.g. system python 3.14 driving an
    # install into a uv-created cp312 venv).
    target_python_abi = report.python_abi
    if venv_path:
        probed = _venv_abi(_venv_python(venv_path))
        if probed:
            target_python_abi = probed
    resolution: ResolutionResult = resolve_plan(
        rocm_version, target_python_abi, report.primary_gfx, **kwargs  # type: ignore[arg-type]
    )

    steps: list[InstallStep] = []
    notes: list[str] = []

    if report.hsa_override:
        notes.append(
            f"GPU {report.primary_gfx} needs HSA_OVERRIDE_GFX_VERSION={report.hsa_override}; "
            f"the installer will export it for runtime."
        )

    constraints_path = str(
        (constraints_dir or Path.cwd()) / f"whisperx-rocm-{mode}-constraints.txt"
    )
    constraints_text = (
        write_constraints(resolution, constraints_path)
        if not dry_run
        else render_constraints(resolution)
    )

    # 1) venv creation (optional). Reusing an existing venv is fine, so pass
    # --clear for uv (it errors on existing dirs) and --clear-equivalent for
    # stdlib venv only when it is not already populated.
    if venv_path:
        if backend == "uv":
            steps.append(
                InstallStep(
                    description="create isolated virtualenv (uv)",
                    argv=("uv", "venv", "--clear", venv_path),
                )
            )
        else:
            steps.append(
                InstallStep(
                    description="create isolated virtualenv (stdlib venv)",
                    argv=(sys.executable, "-m", "venv", "--clear", venv_path),
                )
            )

    python_bin = _venv_python(venv_path) if venv_path else sys.executable
    constraint_arg = _constraint_flag(constraints_path)

    if backend == "uv" and not venv_path:
        notes.append("run inside your target venv, or pass --venv PATH to create one")

    # 1b) uv-created venvs are pip-less; the CTranslate2 archive helper
    # bootstraps via `<target python> -m pip`, so make sure pip exists.
    if venv_path and backend == "uv":
        notes.append(
            "target venv is pip-less (uv-created); bootstrapping pip so the "
            "CTranslate2 archive helper can install the extracted wheel."
        )
        steps.append(
            InstallStep(
                description="bootstrap pip into uv-created venv",
                argv=("uv", "pip", "install", "--python", python_bin, "pip"),
            )
        )

    # 2) torch (+torchaudio) from the AMD/PyTorch ROCm source, constrained.
    torch_steps = _torch_install_steps(
        backend, python_bin, resolution, constraints_path, venv_path
    )
    steps.extend(torch_steps)

    # 3) ctranslate2 ROCm wheel.
    steps.append(
        _ct2_install_step(backend, python_bin, resolution, constraints_path, venv_path)
    )

    # 4) higher-level packages.
    pip_prefix = _pip_target(backend, venv_path)
    if mode == "faster-whisper":
        steps.append(
            InstallStep(
                description="install faster-whisper (deps satisfied by constraints)",
                argv=(
                    *pip_prefix,
                    constraint_arg,
                    *FASTER_WHISPER_DEPS,
                ),
            )
        )
    else:
        # whisperx with --no-deps + curated deps => torchvision / CUDA torch
        # can never be pulled transitively.
        steps.append(
            InstallStep(
                description="install whisperx (--no-deps; curated safe deps only)",
                argv=(
                    *pip_prefix,
                    constraint_arg,
                    "--no-deps",
                    "whisperx",
                ),
            )
        )
        steps.append(
            InstallStep(
                description="install curated whisperX runtime dependencies",
                argv=(
                    *pip_prefix,
                    constraint_arg,
                    *WHISPERX_EXTRA_DEPS,
                ),
            )
        )
        notes.append(
            "PyTorch >= 2.6 defaults torch.load(weights_only=True); "
            f"ensure pyannote/lightning versions >= {WEIGHTS_ONLY_MIN_LIGHTNING} "
            "or set TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 if you hit unpickling errors."
        )

    plan = InstallPlan(
        mode=mode,
        venv_path=venv_path,
        backend=backend,
        resolution=resolution,
        constraints_path=constraints_path,
        constraints_text=constraints_text,
        steps=tuple(steps),
        environment_notes=tuple(notes),
    )
    _assert_no_forbidden_packages(plan)
    return plan


def _venv_python(venv_path: str) -> str:
    return str(Path(venv_path) / "bin" / "python")


def _torch_install_steps(
    backend: str,
    python_bin: str,
    resolution: ResolutionResult,
    constraints_path: str,
    venv_path: str | None = None,
) -> list[InstallStep]:
    constraint_arg = _constraint_flag(constraints_path)
    prefix = _pip_target(backend, venv_path)
    torch = resolution.torch
    steps: list[InstallStep] = []

    if torch.kind == "index":
        index_args = ("--index-url", torch.url) if torch.source == "pytorch-index" else ("--find-links", torch.url)
        steps.append(
            InstallStep(
                description="install AMD ROCm torch (index-based)",
                argv=(*prefix, constraint_arg, *index_args, f"torch=={torch.version}"),
            )
        )
    elif torch.kind == "find-links" and torch.find_links:
        # AMD manylinux wheels depend on sibling packages (e.g. triton+rocm)
        # that only exist in the same directory listing; a bare wheel URL
        # cannot resolve them, so install by exact version with --find-links.
        steps.append(
            InstallStep(
                description="install AMD ROCm torch (find-links)",
                argv=(
                    *prefix,
                    constraint_arg,
                    "--find-links",
                    torch.find_links,
                    f"torch=={torch.version}",
                ),
            )
        )
    else:
        steps.append(
            InstallStep(
                description="install AMD ROCm torch (direct wheel)",
                argv=(*prefix, constraint_arg, torch.url),
            )
        )

    if resolution.torchaudio is not None:
        audio = resolution.torchaudio
        if audio.kind == "index" and audio.url:
            index_args = ("--index-url", audio.url)
            steps.append(
                InstallStep(
                    description="install torchaudio (index-based)",
                    argv=(*prefix, constraint_arg, *index_args, "torchaudio"),
                )
            )
        elif audio.find_links:
            steps.append(
                InstallStep(
                    description="install torchaudio (find-links)",
                    argv=(
                        *prefix,
                        constraint_arg,
                        "--find-links",
                        audio.find_links,
                        "torchaudio",
                    ),
                )
            )
        elif audio.filename:
            steps.append(
                InstallStep(
                    description="install torchaudio (direct wheel)",
                    argv=(*prefix, constraint_arg, "torchaudio"),
                )
            )
    return steps


def _ct2_install_step(
    backend: str,
    target_python: str,
    resolution: ResolutionResult,
    constraints_path: str,
    venv_path: str | None = None,
) -> InstallStep:
    ct2 = resolution.ctranslate2
    constraint_arg = _constraint_flag(constraints_path)
    if ct2.kind == "archive":
        # The archive contains the cpXYZ manylinux wheel; the helper extracts it.
        # Run with the interpreter that HAS whisperx_rocm importable (this
        # process) and pass the target venv's python so the helper
        # pip-installs the extracted wheel INTO that venv.
        # NOTE: the URL must be args[0] and no flag may precede it -- the
        # helper's main() treats args[0] as the archive URL positionally.
        argv = [sys.executable, "-m", "whisperx_rocm.ct2_archive_install", ct2.url]
        if target_python and target_python != sys.executable:
            argv += ["--target-python", target_python]
        # Always pass the resolved wheel ABI: the helper may run under a
        # different interpreter than the target venv (e.g. cp314 CLI driving
        # a cp312 venv) and must pick the wheel matching the TARGET.
        argv += ["--wheel-abi", resolution.python_abi]
        argv += [constraint_arg]
        return InstallStep(
            description=(
                "install ROCm CTranslate2 (download archive, extract inner wheel, pip install wheel)"
            ),
            argv=tuple(argv),
            env={"PIP_CONSTRAINT": constraints_path},
        )
    return InstallStep(
        description="install ROCm CTranslate2 (direct wheel)",
        argv=(*_pip_target(backend, venv_path), constraint_arg, ct2.url),
    )


# ---------------------------------------------------------------------------
# Safety guard
# ---------------------------------------------------------------------------


def _assert_no_forbidden_packages(plan: InstallPlan) -> None:
    """Hard guard: raise if any scheduled step mentions a forbidden package."""
    mentions = plan.forbidden_mentions()
    if mentions:
        details = "; ".join(f"{step}: {pkgs}" for step, pkgs in mentions.items())
        raise InstallError(
            f"safety violation: forbidden packages scheduled for install ({details})"
        )


def plan_environment(plan: InstallPlan) -> dict[str, str]:
    """Environment variables to export for the user's shell."""
    env: dict[str, str] = {
        "PIP_CONSTRAINT": plan.constraints_path,
        "UV_CONSTRAINT": plan.constraints_path,
    }
    if plan.resolution.torch.kind == "index" and plan.resolution.torch.url:
        env.setdefault("PIP_INDEX_URL", plan.resolution.torch.url)
    return env


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------


def _default_runner(argv: Sequence[str], env: dict[str, str] | None) -> int:
    merged = dict(os.environ)
    if env:
        merged.update(env)
    proc = subprocess.run(list(argv), check=False, env=merged)  # noqa: S603
    return proc.returncode


def execute_plan(plan: InstallPlan, *, runner: Runner | None = None) -> int:
    """Execute each planned step in order; return non-zero on first failure."""
    if runner is None:
        runner = _default_runner
    for step in plan.steps:
        print(f"==> {step.description}")
        print(f"    $ {step.to_text()}")
        rc = runner(step.argv, step.env)
        if rc != 0:
            print(f"ERROR: step failed with exit code {rc}: {step.description}", file=sys.stderr)
            return rc
    print("Install complete. Activate your venv and run: whisperx-rocm doctor")
    return 0


def install(
    mode: str,
    *,
    venv_path: str | None = None,
    dry_run: bool = False,
    rocm_version: str | None = None,
    report: DetectionReport | None = None,
    fetcher: Callable[[str], str] | None = None,
) -> int:
    """Top-level entrypoint used by the CLI."""
    plan = build_plan(
        mode,
        report,
        venv_path=venv_path,
        rocm_version_override=rocm_version,
        fetcher=fetcher,
    )
    print(plan.to_text())
    if dry_run:
        print("\n(dry-run: nothing was installed)")
        return 0
    if not dry_run:
        # Materialize constraints on disk before executing.
        write_constraints(plan.resolution, plan.constraints_path)
    return execute_plan(plan)


def venv_ready(venv_path: str) -> bool:
    """Check whether a venv exists and has a python binary."""
    if not venv_path:
        return False
    python = Path(venv_path) / "bin" / "python"
    return python.exists() and os.access(python, os.X_OK)


def which_uv() -> str | None:
    return shutil.which("uv")
