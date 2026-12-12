"""Hardware & ROCm detection for whisperx-rocm.

Detects:
  * the installed ROCm version (``/opt/rocm/.info/version``, ``rocminfo``,
    ``hipconfig`` fallbacks),
  * the AMD GPU ``gfx`` architecture (``gfx1030``, ``gfx1100``, ``gfx1151``,
    ``gfx1200``, ``gfx1201``, ...),
  * the running Python ABI tag (e.g. ``cp312``) and the preferred installer
    backend (``uv`` if present, otherwise ``pip``),
  * whether ``HSA_OVERRIDE_GFX_VERSION`` would be required for the detected
    GPU on the detected ROCm release.

Stdlib-only by design.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# GPU / ROCm compatibility knowledge
# ---------------------------------------------------------------------------

#: gfx architectures natively supported by ROCm 6.4+ (datacenter + modern
#: consumer cards). Cards in this set NEVER need HSA_OVERRIDE_GFX_VERSION.
NATIVELY_SUPPORTED_GFX_ROCM6: frozenset[str] = frozenset(
    {
        "gfx900",
        "gfx906",
        "gfx908",
        "gfx90a",
        "gfx940",
        "gfx941",
        "gfx942",
        "gfx1030",  # RDNA2: Navi 21/22/23 (6800/6900XT, 6700XT)
        "gfx1100",  # RDNA3: Navi 31/32 (7900 XTX/XT)
        "gfx1101",  # RDNA3: Navi 31 (7900 XT/GRE)
        "gfx1102",  # RDNA3: Navi 33 (7600)
        "gfx1200",  # RDNA4: Navi 48 (9070 XT)
        "gfx1201",  # RDNA4: Navi 44 (9070)
    }
)

#: Additional consumer cards natively supported starting with ROCm 7.x.
NATIVELY_SUPPORTED_GFX_ROCM7: frozenset[str] = frozenset(
    {
        "gfx1031",  # RDNA2: Navi 23 (6600/6650 XT) -- supported from ROCm 7.0
        "gfx1032",  # RDNA2: Navi 24 (6500 XT class)
        "gfx1150",  # RDNA3: Phoenix/Hawkpoint APU
        "gfx1151",  # RDNA3: Phoenix2/Hawkpoint APU (8060S Strix Halo)
        "gfx1209",  # RDNA3.5: Strix / gfx1151 successor naming
    }
)

#: Mapping of "unsupported" consumer gfx -> HSA_OVERRIDE_GFX_VERSION value.
#: The override masquerades as a supported architecture; imperfect but the
#: standard workaround.
HSA_OVERRIDE_CANDIDATES: dict[str, str] = {
    "gfx1010": "10.1.0",  # RDNA1: Navi 10 (5700 XT)
    "gfx1011": "10.1.0",
    "gfx1012": "10.1.0",  # RDNA1: Navi 14
    "gfx1034": "10.3.0",  # RDNA2: Navi 23 (6650 XT legacy)
    "gfx1035": "10.3.0",  # RDNA2: Van Gogh APU
    "gfx1036": "10.3.0",  # RDNA2: Rembrandt APU
    "gfx1103": "11.0.0",  # RDNA3: Navi 32 variant
    "gfx1104": "11.0.0",  # RDNA3: Navi 33 variant
    "gfx902": "9.0.2",  # older datacenter
    "gfx904": "9.0.4",
    "gfx90a": "9.0.10",  # CDNA2 (MI100/MI200) -- usually native anyway
}

#: ROCm major.minor as a float, used for comparisons.
ROCMDISPATCH_MIN: float = 6.4
ROCm7_MIN: float = 7.0

_GFX_RE = re.compile(r"gfx(\d{3,4})", re.IGNORECASE)
_VERSION_RE = re.compile(r"(\d+)\.(\d+)(?:\.(\d+))?")


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GpuInfo:
    """A single detected AMD GPU."""

    gfx: str
    name: str = ""
    index: int = 0

    def to_dict(self) -> dict[str, str | int]:
        return {"gfx": self.gfx, "name": self.name, "index": self.index}


@dataclass(frozen=True)
class DetectionReport:
    """Full system detection result."""

    rocm_version: str | None
    rocm_source: str | None
    gpus: tuple[GpuInfo, ...]
    python_version: str
    python_abi: str
    installer_backend: str
    os_pretty: str | None
    hsa_override: str | None = None
    hsa_override_reason: str = ""
    errors: tuple[str, ...] = field(default=())

    @property
    def rocm_found(self) -> bool:
        return self.rocm_version is not None

    @property
    def primary_gfx(self) -> str | None:
        return self.gpus[0].gfx if self.gpus else None

    def to_dict(self) -> dict[str, object]:
        return {
            "rocm_version": self.rocm_version,
            "rocm_source": self.rocm_source,
            "rocm_found": self.rocm_found,
            "gpus": [g.to_dict() for g in self.gpus],
            "primary_gfx": self.primary_gfx,
            "python_version": self.python_version,
            "python_abi": self.python_abi,
            "installer_backend": self.installer_backend,
            "os_pretty": self.os_pretty,
            "hsa_override": self.hsa_override,
            "hsa_override_reason": self.hsa_override_reason,
            "errors": list(self.errors),
        }


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------


def run_command(
    argv: list[str],
    timeout: float = 10.0,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a command, capturing output; never raise for non-zero exit."""
    return subprocess.run(  # noqa: S603
        argv,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
        env=env,
    )


def parse_version_tuple(version: str) -> tuple[int, int, int]:
    """Parse '6.4.1' / 'rocm-version 6.4' into a 3-tuple."""
    match = _VERSION_RE.search(version)
    if match is None:
        return (0, 0, 0)
    major, minor, patch = match.groups()
    return (int(major), int(minor), int(patch or 0))


def version_float(version: str) -> float:
    """Coarse float representation (6.4.2 -> 6.4) for range comparisons."""
    major, minor, _ = parse_version_tuple(version)
    return major + minor / 100.0


def _read_os_release() -> str | None:
    try:
        text = Path("/etc/os-release").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    for line in text.splitlines():
        if line.startswith("PRETTY_NAME="):
            return line.split("=", 1)[1].strip().strip('"')
    return None


# ---------------------------------------------------------------------------
# ROCm version detection
# ---------------------------------------------------------------------------


def detect_rocm_version(
    version_file: Path | None = None,
    *,
    runner=None,
) -> tuple[str | None, str | None]:
    """Return ``(rocm_version, source)`` or ``(None, None)``.

    Detection order:
      1. ``/opt/rocm/.info/version`` (fast, no subprocess)
      2. ``rocminfo`` (parse ``Kernel Driver Version`` / SDK version)
      3. ``hipconfig --version``
    """
    if runner is None:
        runner = run_command

    path = version_file if version_file is not None else Path("/opt/rocm/.info/version")
    try:
        content = path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        content = ""
    if content and _VERSION_RE.search(content):
        return content.splitlines()[0].strip(), str(path)

    # Fallback: rocminfo
    if shutil.which("rocminfo"):
        try:
            proc = runner(["rocminfo"], timeout=15.0)
        except (subprocess.SubprocessError, OSError):
            proc = None
        if proc is not None and proc.returncode == 0 and proc.stdout:
            match = re.search(r"Kernel Driver Version:\s*([\d.]+)", proc.stdout)
            if match:
                return match.group(1), "rocminfo"

    # Fallback: hipconfig
    if shutil.which("hipconfig"):
        try:
            proc = runner(["hipconfig", "--version"], timeout=10.0)
        except (subprocess.SubprocessError, OSError):
            proc = None
        if proc is not None and proc.returncode == 0:
            output = (proc.stdout or proc.stderr or "").strip()
            match = _VERSION_RE.search(output)
            if match:
                return match.group(0), "hipconfig"

    return None, None


# ---------------------------------------------------------------------------
# GPU detection
# ---------------------------------------------------------------------------


def _gpus_from_sysfs(root: Path | None = None) -> list[GpuInfo]:
    """Parse /sys/class/kfd topology for gfx targets (no subprocess).

    `root` defaults to /sys/class/kfd and the node directory is resolved as
    <root>/kfd/topology/nodes (mirroring the real sysfs layout).
    """
    if root is None:
        base = Path("/sys/class/kfd/kfd/topology/nodes")
    else:
        base = root / "kfd" / "topology" / "nodes"
        if not base.is_dir():
            # Tolerate being handed the nodes directory directly.
            base = root
    if not base.is_dir():
        return []
    gpus: list[GpuInfo] = []
    index = 0
    for node_dir in sorted(base.iterdir()):
        props = node_dir / "properties"
        try:
            text = props.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        match = re.search(r"^gfx_target_version:\s*(\d{6})", text, re.MULTILINE)
        if match is None:
            continue
        raw = match.group(1)
        # sysfs stores the target as a zero-padded 6-digit number, e.g.
        # "001030" -> gfx1030, "001100" -> gfx1100, "001201" -> gfx1201.
        # int() strips the leading zeros.
        gfx = f"gfx{int(raw)}"
        name_match = re.search(r"^marketing_name:\s*(.+)$", text, re.MULTILINE)
        name = name_match.group(1).strip() if name_match else ""
        gpus.append(GpuInfo(gfx=gfx, name=name, index=index))
        index += 1
    return gpus


def _gpus_from_rocminfo(output: str) -> list[GpuInfo]:
    gpus: list[GpuInfo] = []
    current: str | None = None
    index = 0
    for line in output.splitlines():
        gfx_match = _GFX_RE.search(line)
        if gfx_match is not None:
            current = f"gfx{gfx_match.group(1)}"
            gpus.append(GpuInfo(gfx=current, index=index))
            index += 1
        elif (
            current is not None
            and not gpus[-1].name
            and ("Marketing Name" in line or "Device Name" in line)
        ):
            gpus[-1] = GpuInfo(gfx=current, name=line.split(":", 1)[1].strip(), index=gpus[-1].index)
    # De-duplicate by gfx, keep first occurrence order.
    seen: set[str] = set()
    unique: list[GpuInfo] = []
    for gpu in gpus:
        if gpu.gfx not in seen:
            seen.add(gpu.gfx)
            unique.append(gpu)
    return unique


def detect_gpus(*, runner=None, sysfs_root: Path | None = None) -> tuple[list[GpuInfo], str | None]:
    """Return ``(gpus, error)``. Tries KFD sysfs first, then rocminfo."""
    gpus = _gpus_from_sysfs(sysfs_root)
    if gpus:
        return gpus, None

    if runner is None:
        runner = run_command

    if shutil.which("rocminfo"):
        try:
            proc = runner(["rocminfo"], timeout=15.0)
        except (subprocess.SubprocessError, OSError) as exc:
            return [], f"rocminfo failed: {exc}"
        if proc.returncode == 0 and proc.stdout:
            parsed = _gpus_from_rocminfo(proc.stdout)
            if parsed:
                return parsed, None
        return [], "rocminfo ran but reported no AMD GPU agents"
    return [], "no AMD GPU detected (no /sys/class/kfd topology and rocminfo not installed)"


# ---------------------------------------------------------------------------
# HSA override decision
# ---------------------------------------------------------------------------


def needs_hsa_override(gfx: str, rocm_version: str | None) -> tuple[bool, str | None, str]:
    """Decide whether ``HSA_OVERRIDE_GFX_VERSION`` is needed for ``gfx``.

    Returns ``(needed, override_value, reason)``.

    Policy (conservative):
      * gfx in ROCm 6.4 native set  -> never override.
      * ROCm >= 7.0 and gfx in ROCm 7 native set -> never override.
      * gfx has a known override candidate -> override with mapped value.
      * unknown gfx -> no override; surface a warning instead.
    """
    gfx = gfx.lower()
    rocm_float = version_float(rocm_version) if rocm_version else 0.0

    if gfx in NATIVELY_SUPPORTED_GFX_ROCM6:
        return False, None, f"{gfx} is natively supported by ROCm >= 6.4"
    if rocm_float >= ROCm7_MIN and gfx in NATIVELY_SUPPORTED_GFX_ROCM7:
        return False, None, f"{gfx} is natively supported by ROCm 7.x"

    if gfx in HSA_OVERRIDE_CANDIDATES:
        value = HSA_OVERRIDE_CANDIDATES[gfx]
        return (
            True,
            value,
            f"{gfx} is not natively supported; masquerade as gfx {value.replace('.', '')}",
        )
    return (
        False,
        None,
        f"{gfx} has no known override mapping; test without HSA_OVERRIDE_GFX_VERSION "
        "first (newer ROCm releases often add native support)",
    )


# ---------------------------------------------------------------------------
# Python ABI / backend detection
# ---------------------------------------------------------------------------


def detect_python_abi(version_info: tuple[int, int] | None = None) -> str:
    """Return the CPython ABI tag for the running interpreter, e.g. cp312."""
    if version_info is None:
        version_info = (sys.version_info.major, sys.version_info.minor)
    return f"cp{version_info[0]}{version_info[1]}"


def detect_installer_backend(which=None) -> str:
    """Prefer ``uv`` when available, else ``pip``."""
    if which is None:
        which = shutil.which
    if which("uv"):
        return "uv"
    return "pip"


# ---------------------------------------------------------------------------
# Top-level entrypoint
# ---------------------------------------------------------------------------


def detect_system(
    *,
    version_file: Path | None = None,
    sysfs_root: Path | None = None,
    runner=None,
    which=None,
    python_abi: str | None = None,
) -> DetectionReport:
    """Run all detections and assemble a :class:`DetectionReport`."""
    errors: list[str] = []

    rocm_version, rocm_source = detect_rocm_version(version_file, runner=runner)
    if rocm_version is None:
        errors.append(
            "ROCm not detected (checked /opt/rocm/.info/version, rocminfo, hipconfig). "
            "Install ROCm 6.4+ from https://rocm.docs.amd.com or use --rocm-version."
        )

    gpus, gpu_error = detect_gpus(runner=runner, sysfs_root=sysfs_root)
    if gpu_error:
        errors.append(gpu_error)

    primary_gfx = gpus[0].gfx if gpus else None
    hsa_override: str | None = None
    hsa_reason = "no GPU detected; cannot evaluate HSA_OVERRIDE_GFX_VERSION"
    if primary_gfx is not None:
        needed, value, reason = needs_hsa_override(primary_gfx, rocm_version)
        hsa_reason = reason
        if needed:
            hsa_override = value

    return DetectionReport(
        rocm_version=rocm_version,
        rocm_source=rocm_source,
        gpus=tuple(gpus),
        python_version=".".join(str(p) for p in sys.version_info[:3]),
        python_abi=python_abi if python_abi is not None else detect_python_abi(),
        installer_backend=detect_installer_backend(which=which),
        os_pretty=_read_os_release(),
        hsa_override=hsa_override,
        hsa_override_reason=hsa_reason,
        errors=tuple(errors),
    )


def detect_from_env() -> DetectionReport:
    """Convenience wrapper reading the ROCM_VERSION_OVERRIDE env hint if set."""
    report = detect_system()
    override = os.environ.get("ROCM_VERSION_OVERRIDE")
    if override:
        report = DetectionReport(
            rocm_version=override,
            rocm_source="env",
            gpus=report.gpus,
            python_version=report.python_version,
            python_abi=report.python_abi,
            installer_backend=report.installer_backend,
            os_pretty=report.os_pretty,
            hsa_override=report.hsa_override,
            hsa_override_reason=report.hsa_override_reason,
            errors=report.errors,
        )
    return report


def report_to_json(report: DetectionReport) -> str:
    return json.dumps(report.to_dict(), indent=2)


def report_to_text(report: DetectionReport) -> str:
    """Human-readable report."""
    lines: list[str] = []
    lines.append("whisperx-rocm detect")
    lines.append("=" * 40)
    lines.append(f"OS:              {report.os_pretty or 'unknown'}")
    lines.append(
        f"ROCm:            {report.rocm_version or 'NOT FOUND'}"
        + (f"  (source: {report.rocm_source})" if report.rocm_source else "")
    )
    if report.gpus:
        for gpu in report.gpus:
            suffix = f" — {gpu.name}" if gpu.name else ""
            lines.append(f"GPU[{gpu.index}]:       {gpu.gfx}{suffix}")
    else:
        lines.append("GPU:             none detected")
    lines.append(f"Python:          {report.python_version} ({report.python_abi})")
    lines.append(f"Installer:       {report.installer_backend}")
    if report.hsa_override:
        lines.append(
            f"HSA override:    HSA_OVERRIDE_GFX_VERSION={report.hsa_override} "
            f"({report.hsa_override_reason})"
        )
    else:
        lines.append(f"HSA override:    not needed ({report.hsa_override_reason})")
    for err in report.errors:
        lines.append(f"ERROR:           {err}")
    return "\n".join(lines)
