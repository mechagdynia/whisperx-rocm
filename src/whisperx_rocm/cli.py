"""Command-line interface for whisperx-rocm.

Subcommands:
  detect                     system/GPU/ROCm report (human or --json)
  install                    provision faster-whisper / whisperX env
  doctor                     diagnostics & GPU smoke test
"""

from __future__ import annotations

import argparse
import sys

from . import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="whisperx-rocm",
        description=(
            "Zero-pain ROCm installer, environment manager & doctor for "
            "faster-whisper and whisperX on AMD GPUs."
        ),
    )
    parser.add_argument("--version", action="version", version=f"whisperx-rocm {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # detect
    p_detect = sub.add_parser("detect", help="show system/GPU/ROCm detection report")
    p_detect.add_argument("--json", action="store_true", help="emit JSON instead of human text")

    # install
    p_install = sub.add_parser("install", help="install faster-whisper or whisperX with ROCm wheels")
    p_install.add_argument(
        "--mode",
        choices=("faster-whisper", "whisperx"),
        default="faster-whisper",
        help="faster-whisper: lightweight stack; whisperx: full alignment/diarization stack",
    )
    p_install.add_argument("--venv", metavar="PATH", default=None, help="create & target an isolated venv at PATH")
    p_install.add_argument("--dry-run", action="store_true", help="print the exact plan without mutating anything")
    p_install.add_argument("--rocm-version", metavar="X.Y", default=None, help="override detected ROCm version")

    # doctor
    p_doctor = sub.add_parser("doctor", help="run diagnostics & GPU smoke test")
    p_doctor.add_argument("--venv", metavar="PATH", default=None, help="probe torch/ctranslate2 inside this venv")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "detect":
        from .detect import detect_system, report_to_json, report_to_text

        report = detect_system()
        if getattr(args, "json", False):
            print(report_to_json(report))
        else:
            print(report_to_text(report))
        return 0 if report.rocm_found or not report.errors else 0

    if args.command == "install":
        from .installer import InstallError, install

        try:
            return install(
                args.mode,
                venv_path=args.venv,
                dry_run=args.dry_run,
                rocm_version=args.rocm_version,
            )
        except InstallError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2

    if args.command == "doctor":
        from .doctor import doctor_main

        return doctor_main(venv=args.venv)

    parser.error(f"unknown command {args.command!r}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
