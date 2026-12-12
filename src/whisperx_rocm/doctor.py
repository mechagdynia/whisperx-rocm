"""Diagnostic & GPU smoke test for whisperx-rocm (``whisperx-rocm doctor``).

Checks:
  * ``/dev/kfd`` and ``/dev/dri`` exist and are accessible (render/video groups),
  * ``torch.cuda.is_available()`` (ROCm exposes GPUs via the CUDA API),
    ``torch.version.hip`` (None => a CUDA torch was installed by mistake),
    device name and VRAM,
  * ``ctranslate2.get_supported_compute_types("cuda")`` -- note CTranslate2
    uses the ``"cuda"`` device string even on ROCm/HIP -- and that the
    returned compute types are non-empty.

Prints a PASS/WARN/FAIL table with actionable fix commands.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

PASS = "PASS"
WARN = "WARN"
FAIL = "FAIL"


@dataclass(frozen=True)
class CheckResult:
    """One diagnostic check outcome."""

    name: str
    status: str
    detail: str = ""
    fix: str = ""

    def to_row(self) -> str:
        icon = {PASS: "[PASS]", WARN: "[WARN]", FAIL: "[FAIL]"}.get(self.status, "[?]    ")
        line = f"{icon} {self.name:<38} {self.detail}"
        return line


def _device_nodes_ok(path: Path, *, required: bool) -> CheckResult:
    """Check a device node exists and is accessible by the current user."""
    name = str(path)
    if not path.exists():
        if required:
            return CheckResult(
                name,
                FAIL,
                f"{name} does not exist",
                fix="Install/load the amdgpu kernel driver: sudo apt install rocm-amdgpu-dkms && sudo modprobe amdgpu",
            )
        return CheckResult(name, WARN, f"{name} missing (optional)")
    if not os.access(path, os.R_OK | os.W_OK):
        groups = set()
        try:
            import grp

            groups = {grp.getgrgid(g).gr_name for g in os.getgroups()}
        except (ImportError, OSError, KeyError):
            pass
        missing = not groups & {"render", "video"}
        fix_cmd = "sudo usermod -aG render,video $USER  # then log out and back in"
        return CheckResult(
            name,
            FAIL if missing else WARN,
            f"{name} exists but is not accessible (groups: {sorted(groups) or 'unknown'})",
            fix=fix_cmd,
        )
    return CheckResult(name, PASS, f"{name} accessible")


def check_device_nodes(*, kfd: Path | None = None, dri: Path | None = None) -> list[CheckResult]:
    kfd_path = kfd if kfd is not None else Path("/dev/kfd")
    dri_path = dri if dri is not None else Path("/dev/dri")
    return [
        _device_nodes_ok(kfd_path, required=True),
        _device_nodes_ok(dri_path, required=True),
    ]


def check_torch(*, torch_module=None) -> list[CheckResult]:
    """Validate torch is a ROCm build with a visible GPU."""
    results: list[CheckResult] = []

    if torch_module is None:
        try:
            import torch as torch_module  # type: ignore[import-not-found]
        except ImportError:
            return [
                CheckResult(
                    "torch (ROCm)",
                    FAIL,
                    "torch is not installed",
                    fix="run: whisperx-rocm install --mode whisperx",
                )
            ]

    version = getattr(getattr(torch_module, "version", None), "__str__", lambda: "unknown")()
    hip = getattr(torch_module.version, "hip", None)

    if hip is None:
        return [
            CheckResult(
                "torch (ROCm)",
                FAIL,
                f"torch {version} has no HIP support (torch.version.hip is None) -- a CUDA build was installed",
                fix=(
                    "reinstall the AMD build with constraints: "
                    "pip install --constraint=whisperx-rocm-*-constraints.txt --force-reinstall torch"
                ),
            )
        ]

    results.append(CheckResult("torch (ROCm)", PASS, f"torch {version}, HIP {hip}"))

    if not torch_module.cuda.is_available():
        results.append(
            CheckResult(
                "torch.cuda.is_available",
                FAIL,
                "no GPU visible to torch",
                fix=(
                    "check /dev/kfd permissions (sudo usermod -aG render,video $USER), "
                    "and for unsupported cards export HSA_OVERRIDE_GFX_VERSION"
                ),
            )
        )
        return results
    results.append(CheckResult("torch.cuda.is_available", PASS, "GPU visible via ROCm HIP"))

    try:
        name = torch_module.cuda.get_device_name(0)
        vram = torch_module.cuda.get_device_properties(0).total_memory / (1024**3)
        results.append(
            CheckResult(
                "torch device",
                PASS,
                f"{name}, {vram:.1f} GiB VRAM",
            )
        )
    except (AttributeError, RuntimeError) as exc:
        results.append(CheckResult("torch device", WARN, f"could not query device: {exc}"))

    return results


def check_ctranslate2(*, ctranslate2_module=None) -> list[CheckResult]:
    """Validate CTranslate2 sees the GPU. NOTE: device string is 'cuda' on ROCm too."""
    results: list[CheckResult] = []

    module = ctranslate2_module
    if module is None:
        try:
            import ctranslate2 as module  # type: ignore[import-not-found]
        except ImportError:
            return [
                CheckResult(
                    "ctranslate2 (ROCm)",
                    FAIL,
                    "ctranslate2 is not installed",
                    fix="run: whisperx-rocm install --mode faster-whisper (or whisperx)",
                )
            ]

    version = getattr(module, "__version__", "unknown")
    results.append(CheckResult("ctranslate2", PASS, f"version {version}"))

    try:
        compute_types = module.get_supported_compute_types("cuda")
    except Exception as exc:  # noqa: BLE001 -- surface any backend error as FAIL
        return results + [
            CheckResult(
                "ct2 compute types ('cuda')",
                FAIL,
                f"get_supported_compute_types('cuda') raised: {exc}",
                fix="ensure the ROCm build of ctranslate2 is installed, not the CUDA one",
            )
        ]

    compute_types = list(compute_types)
    if not compute_types:
        return results + [
            CheckResult(
                "ct2 compute types ('cuda')",
                FAIL,
                "empty compute-type list -- GPU not visible to CTranslate2",
                fix=(
                    "check /dev/kfd permissions; for unsupported consumer GPUs export "
                    "HSA_OVERRIDE_GFX_VERSION (see `whisperx-rocm detect`)"
                ),
            )
        ]

    results.append(
        CheckResult(
            "ct2 compute types ('cuda')",
            PASS,
            f"supported: {', '.join(compute_types)}",
        )
    )
    if "float16" not in compute_types:
        results.append(
            CheckResult(
                "ct2 float16",
                WARN,
                "float16 not supported; whisper may fall back to int8/float32",
                fix="usually benign; consider compute_type=int8_float16",
            )
        )
    return results


def check_weights_only_compat(*, torch_module=None) -> list[CheckResult]:
    """PyTorch >= 2.6 defaults weights_only=True; warn about old pyannote/lightning."""
    results: list[CheckResult] = []
    if torch_module is None:
        try:
            import torch as torch_module  # type: ignore[import-not-found]
        except ImportError:
            return results

    torch_version = tuple(int(p) for p in str(torch_module.__version__).split(".")[:2] if p.isdigit())
    if not torch_version or torch_version < (2, 6):
        return results

    lightning = importlib.util.find_spec("pytorch_lightning") or importlib.util.find_spec("lightning_fabric")
    if lightning is None:
        return results

    results.append(
        CheckResult(
            "torch>=2.6 weights_only",
            WARN,
            "torch >= 2.6 uses weights_only=True by default; older pyannote/lightning may fail to load",
            fix="upgrade pyannote.audio / pytorch-lightning, or set TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1",
        )
    )
    return results


def run_doctor(
    *,
    venv_python: str | None = None,
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    kfd: Path | None = None,
    dri: Path | None = None,
) -> list[CheckResult]:
    """Run all doctor checks. If `venv_python` is given, torch/ct2 checks run there."""
    results = check_device_nodes(kfd=kfd, dri=dri)

    if venv_python:
        if runner is None:
            # Default: capture the probe's stdout as text.
            runner = lambda argv: subprocess.run(  # noqa: E731
                argv, capture_output=True, text=True
            )
        proc = runner(_torch_probe_argv(venv_python))
        if proc is not None and proc.returncode == 0:
            results.extend(_parse_probe_output(proc.stdout))
        else:
            results.append(
                CheckResult(
                    "venv probe",
                    FAIL,
                    f"could not probe {venv_python}",
                    fix=f"ensure {venv_python} exists; create with: whisperx-rocm install --venv PATH",
                )
            )
    else:
        results.extend(check_torch())
        results.extend(check_ctranslate2())
        results.extend(check_weights_only_compat())

    return results


def _torch_probe_argv(venv_python: str) -> list[str]:
    return [venv_python, "-c", _PROBE_SCRIPT]


_PROBE_SCRIPT = """
import json, sys
out = {}
try:
    import torch
    out["torch_version"] = str(torch.__version__)
    out["hip"] = getattr(torch.version, "hip", None)
    out["cuda_available"] = bool(torch.cuda.is_available())
    if out["cuda_available"]:
        out["device_name"] = torch.cuda.get_device_name(0)
        out["vram_gib"] = torch.cuda.get_device_properties(0).total_memory / 1024**3
except ImportError:
    out["torch_missing"] = True
try:
    import ctranslate2
    out["ct2_version"] = ctranslate2.__version__
    out["ct2_compute_types"] = list(ctranslate2.get_supported_compute_types("cuda"))
except ImportError:
    out["ct2_missing"] = True
print(json.dumps(out))
"""


def _parse_probe_output(stdout: str) -> list[CheckResult]:
    import json

    results: list[CheckResult] = []
    try:
        data = json.loads(stdout.strip().splitlines()[-1])
    except (json.JSONDecodeError, IndexError):
        return [CheckResult("venv probe", FAIL, "unparseable probe output", fix="reinstall torch/ctranslate2")]

    if data.get("torch_missing"):
        results.append(
            CheckResult("torch (venv)", FAIL, "torch not installed in venv", fix="whisperx-rocm install --venv PATH")
        )
    elif data.get("hip") is None:
        results.append(
            CheckResult(
                "torch (venv)",
                FAIL,
                f"torch {data.get('torch_version')} has no HIP support (CUDA build!)",
                fix="reinstall AMD torch with the generated constraints file",
            )
        )
    else:
        results.append(
            CheckResult("torch (venv)", PASS, f"torch {data.get('torch_version')}, HIP {data['hip']}")
        )
        if data.get("cuda_available"):
            results.append(
                CheckResult(
                    "torch.cuda.is_available (venv)",
                    PASS,
                    f"{data.get('device_name')}, {float(data.get('vram_gib', 0)):.1f} GiB VRAM",
                )
            )
        else:
            results.append(
                CheckResult(
                    "torch.cuda.is_available (venv)",
                    FAIL,
                    "no GPU visible",
                    fix="check /dev/kfd perms / HSA_OVERRIDE_GFX_VERSION",
                )
            )

    if data.get("ct2_missing"):
        results.append(
            CheckResult(
                "ctranslate2 (venv)",
                FAIL,
                "ctranslate2 not installed in venv",
                fix="whisperx-rocm install --venv PATH",
            )
        )
    else:
        types = data.get("ct2_compute_types") or []
        if types:
            results.append(CheckResult("ct2 compute types (venv)", PASS, f"supported: {', '.join(types)}"))
        else:
            results.append(
                CheckResult(
                    "ct2 compute types (venv)",
                    FAIL,
                    "empty compute types",
                    fix="ensure ROCm ctranslate2 build and /dev/kfd access",
                )
            )
    return results


def render_report(results: list[CheckResult]) -> str:
    """Render the PASS/WARN/FAIL table."""
    lines = ["whisperx-rocm doctor", "=" * 60]
    for result in results:
        lines.append(result.to_row())
    failures = [r for r in results if r.status == FAIL]
    warnings = [r for r in results if r.status == WARN]
    lines.append("-" * 60)
    lines.append(f"summary: {len(results)} checks, {len(failures)} FAIL, {len(warnings)} WARN")
    for result in failures + warnings:
        if result.fix:
            lines.append(f"  fix ({result.name}): {result.fix}")
    if not failures:
        lines.append("environment looks healthy")
    return "\n".join(lines)


def doctor_main(venv: str | None = None) -> int:
    """CLI entrypoint; returns process exit code (1 when any check FAILs)."""
    # Users may pass either the venv directory or the venv python explicitly.
    venv_python = venv
    if venv and not venv.endswith("python") and not venv.endswith("python3"):
        venv_python = f"{venv.rstrip('/')}/bin/python"
    results = run_doctor(venv_python=venv_python)
    print(render_report(results))
    return 1 if any(r.status == FAIL for r in results) else 0


if __name__ == "__main__":
    raise SystemExit(doctor_main())
