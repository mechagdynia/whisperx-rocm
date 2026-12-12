"""Helper: download a CTranslate2 ROCm archive, extract the inner wheel and pip-install it.

CTranslate2 ROCm releases ship as ``ctranslate2-<ver>-rocm.tar.gz`` archives
containing the ``cpXYZ`` manylinux wheel. This module:

  1. downloads the archive (urllib, stdlib only),
  2. extracts it to a temp directory,
  3. locates the wheel matching the running Python ABI,
  4. installs it with pip/uv while ALWAYS passing the constraints file.

Invoked by the installer plan as:
    python -m whisperx_rocm.ct2_archive_install <archive-url> --constraint=<path>
"""

from __future__ import annotations

import subprocess
import sys
import tarfile
import tempfile
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path


def find_inner_wheel(extract_dir: Path, abi: str) -> Path | None:
    """Return the wheel in `extract_dir` matching the given Python ABI tag."""
    for wheel in sorted(extract_dir.rglob("*.whl")):
        name = wheel.name.lower()
        if f"-{abi}-" in name or "-py3-" in name:
            return wheel
    return None


def install_archive(
    archive_url: str, constraint_arg: str, target_python: str = "", wheel_abi: str = ""
) -> int:
    """Download, extract and install the CTranslate2 ROCm wheel from an archive.

    `target_python` optionally names the venv python the wheel should be
    installed into (the helper itself may run under a different interpreter).
    `wheel_abi` optionally overrides the ABI tag used to pick the wheel from
    the archive (e.g. "cp312" when the target venv differs from this
    interpreter); defaults to THIS interpreter's ABI.
    """
    with tempfile.TemporaryDirectory(prefix="whisperx-rocm-ct2-") as tmp:
        tmp_path = Path(tmp)
        # Preserve the archive extension from the URL so .zip vs .tar.gz
        # detection works correctly.
        url_name = urllib.parse.urlparse(archive_url).path.rsplit("/", 1)[-1] or "ct2.tar.gz"
        if not any(url_name.endswith(ext) for ext in (".tar.gz", ".tgz", ".zip")):
            url_name = "ct2.tar.gz"
        archive_path = tmp_path / url_name
        print(f"downloading {archive_url}")
        request = urllib.request.Request(  # noqa: S310
            archive_url, headers={"User-Agent": "whisperx-rocm/0.1"}
        )
        with urllib.request.urlopen(request, timeout=120) as response:  # noqa: S310
            archive_path.write_bytes(response.read())

        if archive_path.name.endswith(".zip"):
            with zipfile.ZipFile(archive_path) as zf:
                zf.extractall(tmp_path / "extracted")
        else:
            with tarfile.open(archive_path) as tf:
                tf.extractall(tmp_path / "extracted", filter="data")

        abi = wheel_abi or f"cp{sys.version_info.major}{sys.version_info.minor}"
        wheel = find_inner_wheel(tmp_path / "extracted", abi)
        if wheel is None:
            print(
                "ERROR: no wheel matching this Python ABI inside the archive",
                file=sys.stderr,
            )
            return 1

        print(f"installing {wheel.name}")
        pip_argv = [target_python, "-m", "pip", "install"] if target_python else [
            sys.executable,
            "-m",
            "pip",
            "install",
        ]
        rc = subprocess.run(  # noqa: S603
            [*pip_argv, constraint_arg, str(wheel)],
            check=False,
        ).returncode
        return rc


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if len(args) < 1:
        print("usage: python -m whisperx_rocm.ct2_archive_install <archive-url> [--constraint=PATH]", file=sys.stderr)
        return 2
    url = args[0]
    constraint = next((a for a in args[1:] if a.startswith("--constraint")), "")
    # Support both "--target-python=PATH" and "--target-python PATH".
    target_python = ""
    wheel_abi = ""
    for i, arg in enumerate(args):
        if arg.startswith("--target-python="):
            target_python = arg.split("=", 1)[1]
        elif arg == "--target-python" and i + 1 < len(args):
            target_python = args[i + 1]
        elif arg.startswith("--wheel-abi="):
            wheel_abi = arg.split("=", 1)[1]
        elif arg == "--wheel-abi" and i + 1 < len(args):
            wheel_abi = args[i + 1]
    return install_archive(url, constraint, target_python, wheel_abi)


if __name__ == "__main__":
    raise SystemExit(main())
