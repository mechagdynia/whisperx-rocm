# whisperx-rocm

[![PyPI version](https://img.shields.io/pypi/v/whisperx-rocm.svg)](https://pypi.org/project/whisperx-rocm/)
[![Python versions](https://img.shields.io/pypi/pyversions/whisperx-rocm.svg)](https://pypi.org/project/whisperx-rocm/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/mechagdynia/whisperx-rocm/blob/main/LICENSE)
[![Zero dependencies](https://img.shields.io/badge/deps-0%20(stdlib--only)-brightgreen.svg)](https://pypi.org/project/whisperx-rocm/)
[![Docker](https://img.shields.io/badge/Docker-GHCR-2496ED?logo=docker&logoColor=white)](https://github.com/mechagdynia/whisperx-rocm/pkgs/container/whisperx-rocm)
[![ROCm](https://img.shields.io/badge/AMD_ROCm-6.4--7.2-ED1C24?logo=amd&logoColor=white)](https://rocm.docs.amd.com/)
[![Docker Build](https://github.com/mechagdynia/whisperx-rocm/actions/workflows/docker.yml/badge.svg)](https://github.com/mechagdynia/whisperx-rocm/actions/workflows/docker.yml)

**Zero-dependency AMD ROCm installer, environment manager, and doctor for [faster-whisper](https://github.com/SYSTRAN/faster-whisper) and [WhisperX](https://github.com/m-bain/whisperX) on Linux GPUs.**

Installing WhisperX on an AMD GPU usually ends one of three ways: a CUDA build of PyTorch silently replaces your ROCm build, `torchvision` fails to install due to ABI mismatch, or you spend an hour compiling CTranslate2 from source. `whisperx-rocm` is a single, stdlib-only CLI that does it right the first time.

---

## Why `whisperx-rocm`?

- **🛡️ No silent CUDA `torch` overwrites.** Every install is pinned through a generated `constraints.txt` that hard-pins `torch` and `torchaudio` to the exact AMD ROCm build for your ROCm version — pip/uv can never swap in PyPI CUDA wheels.
- **🚫 No `torchvision` ABI hell.** ROCm 7.x torch builds have no matching `torchvision`, and neither WhisperX nor faster-whisper needs it. `whisperx-rocm` never installs it (it is on the hard "forbidden packages" blocklist).
- **⚡ Prebuilt CTranslate2 ROCm wheels.** The ROCm CTranslate2 release archive is downloaded, the inner manylinux wheel is extracted and installed automatically — no C++ toolchain, no 30-minute compile.
- **🧠 Curated dependency matrix.** `av<17` is pinned (faster-whisper 1.x requires the pre-PyAV-17 `av.open()` signature) and `pysndfile` is deliberately skipped (no wheels; needs a system libsndfile). You get a runtime that actually imports.
- **📌 Strict constraints protection.** A machine-generated `constraints.txt` is passed to every install step, and a built-in safety guard raises an error if any scheduled step would touch a forbidden package.
- **🩺 Built-in `doctor`.** One command verifies device nodes, ROCm/HIP torch build, GPU visibility and CTranslate2 compute types — inside your target venv.
- **🪶 Zero dependencies.** The tool itself is pure Python stdlib, runnable instantly via `uvx` or `pipx`.

---

## Quickstart

```bash
# Full WhisperX environment (pyannote diarization + alignment) in a fresh venv
uvx whisperx-rocm install --mode whisperx --venv .venv

# Or the lighter faster-whisper stack
uvx whisperx-rocm install --mode faster-whisper --venv .venv

# Preview exactly what would happen (nothing is installed)
uvx whisperx-rocm install --mode whisperx --dry-run

# Verify the environment is healthy
uvx whisperx-rocm doctor --venv .venv
```

Then transcribe:

```bash
# faster-whisper
.venv/bin/python -c "from faster_whisper import WhisperModel; \
    m = WhisperModel('large-v3', device='cuda', compute_type='float16'); \
    print(next(m.transcribe('audio.mp3')))"

# WhisperX (note: --device cuda)
.venv/bin/whisperx audio.mp3 --model large-v3 --device cuda
```

> **Note:** on ROCm, PyTorch and CTranslate2 expose the AMD GPU through the **`cuda`** device name — HIP is API-compatible with CUDA. That is why `--device cuda` is correct on an AMD GPU, and why the doctor checks CTranslate2 with `get_supported_compute_types("cuda")`.

---

## CLI Commands

| Command | Description |
|---|---|
| `whisperx-rocm detect` | Show detected OS, ROCm version, GPU (gfx), Python ABI and installer backend |
| `whisperx-rocm detect --json` | Same report as machine-readable JSON |
| `whisperx-rocm install --mode whisperx --venv PATH` | Create/populate a venv with ROCm torch, ROCm CTranslate2 and the curated WhisperX stack |
| `whisperx-rocm install --mode faster-whisper --venv PATH` | Same, for the lighter faster-whisper stack |
| `whisperx-rocm install --dry-run` | Print the full plan (resolved wheels, constraints, commands) without executing anything |
| `whisperx-rocm doctor --venv PATH` | Run diagnostics: device nodes, HIP torch build, GPU visibility, CTranslate2 compute types |

---

## Verified Hardware & E2E Matrix

Both installation modes were verified end-to-end in isolated Docker containers (`ubuntu:26.04`, read-only ROCm mount) with **real GPU kernel transcription**:

| Component | Verified version / result |
|---|---|
| GPU | AMD Radeon AI PRO R9700 (32 GB VRAM, `gfx1201` / RDNA4) |
| ROCm | 7.1.1 (HIP `7.1.25424`) |
| PyTorch / TorchAudio | `2.6.0+rocm7.1.0` |
| CTranslate2 | `4.9.2` (ROCm wheel) |
| faster-whisper | `1.2.1` |
| whisperX | `3.8.6` (`torchvision` not installed ✅) |
| pyannote.audio / pytorch-lightning | `3.4.0` / `2.6.6` |
| Test suite | 187 tests, 99% coverage, `ruff` + `pyright` clean |
| GPU smoke test | Real ROCm/HIP kernel transcription verified (`tiny` model, `cuda`/`float16`) |

---

## Supported AMD GPUs

| Generation | Examples | Status |
|---|---|---|
| RDNA4 (`gfx12xx`) | RX 9070 XT (`gfx1201`), R9700 | ✅ Natively supported (ROCm 7.x) |
| RDNA3 (`gfx11xx`) | RX 7900 XTX (`gfx1100`), RX 7600 (`gfx1102`) | ✅ Natively supported |
| RDNA2 (`gfx10xx`) | RX 6800/6900 XT (`gfx1030`) | ✅ Natively supported |
| RDNA1 / older | RX 5700 XT (`gfx1010`), Vega | ⚠️ Best effort — may require `HSA_OVERRIDE_GFX_VERSION` (e.g. `10.3.0`); not covered by the E2E matrix |

The installer prints the exact `HSA_OVERRIDE_GFX_VERSION` value to export when your GPU needs one.

---

## Requirements

- Linux with an AMD GPU and **ROCm 6.4 – 7.2.x** installed (`/opt/rocm` with `.info/version`). ROCm 10.x support (via the `whl-next` AMD index) is planned for `v0.2.0`.
- Python 3.10–3.14 (the tool itself; target venvs can use any supported ABI)
- `uv` or `pip` (auto-detected; `uv` preferred)
- Access to `/dev/kfd` and `/dev/dri` (your user in the `video`/`render` groups)

> **Verified E2E:** `gfx1201` (RDNA4 — Radeon RX 9070 / RX 9070 XT / AI PRO R9700) is verified end-to-end on ROCm 7.1.1 with real GPU kernel transcription (see the [E2E matrix](#verified-hardware--e2e-matrix)).

---

## How Overwrite Protection Works

1. `detect` reads your ROCm version from `/opt/rocm/.info/version` and your GPU's `gfx` target.
2. The resolver picks the matching AMD manylinux torch/torchaudio build (or falls back to the official PyTorch ROCm index) and the ROCm CTranslate2 release.
3. A `constraints.txt` is generated with **exact** `torch==…+rocmX.Y` pins — `torchvision` and NVIDIA CUDA packages are explicitly excluded/blocked.
4. Every install step receives the constraints file (`--constraint=…` / `PIP_CONSTRAINT`), so any transitive dependency (e.g. `pyannote.audio`) cannot drag in a CUDA torch.
5. A final safety guard inspects the whole plan and **refuses to run** if any step mentions a forbidden package.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `no AMD GPU detected` | Check `/dev/kfd` & `/dev/dri` permissions; add your user to `video`/`render` groups |
| `torch has no HIP support (CUDA build!)` | A CUDA torch overwrote the ROCm build — rerun `whisperx-rocm install` (constraints will re-pin it) |
| GPU works in `torch` but not CTranslate2 | Verify `HSA_OVERRIDE_GFX_VERSION` is exported for your gfx target (`doctor` tells you) |
| `whisperx --device cuda` fails to allocate | Another process owns VRAM; lower batch size or use `compute_type="int8"` |
| Something is just wrong | `whisperx-rocm doctor --venv PATH` prints per-check fixes |

---

## Development

```bash
git clone https://github.com/mechagdynia/whisperx-rocm.git
cd whisperx-rocm
uv sync                # installs dev group: pytest, ruff, pyright
uv run pytest --cov=whisperx_rocm
uv run ruff check src tests
uv run pyright src
uv build               # artifacts in dist/
```

---

## Author & License

**Arkadiusz Awsiukiewicz** ([mechagdynia](https://github.com/mechagdynia)) — mechagdynia@gmail.com

Licensed under the [MIT License](LICENSE).
