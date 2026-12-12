#!/bin/bash
# E2E test: --mode whisperx (Python 3.12) in an ephemeral ubuntu:26.04 container.
set -euo pipefail

# The host ROCm runtime is mounted read-only at /opt/rocm (container has no
# ROCm packages of its own). Torch's ROCm build needs these libs at import.
export LD_LIBRARY_PATH="/opt/rocm/lib:/opt/rocm/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

echo "=== [1/4] installing base tooling ==="
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq curl ca-certificates ffmpeg libgomp1 python3-pip > /dev/null

curl -LsSf https://astral.sh/uv/install.sh | sh > /dev/null 2>&1
export PATH="$HOME/.local/bin:$PATH"

echo "=== [2/4] clean Python 3.12 venv + wheel + real install (mode=whisperx) ==="
uv venv --python 3.12 /tmp/wx-test
# NOTE: run the CLI under system python3 (has whisperx_rocm + pip); the
# installer targets /tmp/wx-test (uv-created, pip-less) explicitly.
python3 -m pip install --quiet --break-system-packages /dist/whisperx_rocm-0.1.0-py3-none-any.whl
python3 -m whisperx_rocm.cli install --mode whisperx --venv /tmp/wx-test

echo "=== [3/4] doctor ==="
python3 -m whisperx_rocm.cli doctor --venv /tmp/wx-test
DOCTOR_RC=$?
echo "doctor exit code: $DOCTOR_RC"
if [ "$DOCTOR_RC" -ne 0 ]; then
    echo "E2E-FAIL: doctor reported failures"
    exit 1
fi

echo "=== [4/4] import / hip / torchvision verification ==="
/tmp/wx-test/bin/python - <<'PYEOF'
import importlib.util

import torch

assert torch.version.hip is not None, "torch.version.hip is None -> CUDA build overwrote ROCm torch!"
print("torch:", torch.__version__, "hip:", torch.version.hip)
print("torch.cuda.is_available():", torch.cuda.is_available())
print("device:", torch.cuda.get_device_name(0))

import whisperx  # noqa: F401

print("import whisperx: OK", getattr(whisperx, "__version__", "?"))

assert importlib.util.find_spec("torchvision") is None, "torchvision must NOT be installed"
print("torchvision not installed: OK")

import ctranslate2

types = ctranslate2.get_supported_compute_types("cuda")
print("ct2:", ctranslate2.__version__, "compute types (cuda):", types)
assert types, "ctranslate2 sees no compute types on cuda device"
PYEOF
echo "verification exit code: $?"

echo "=== versions ==="
uv pip list --python /tmp/wx-test/bin/python | grep -Ei "torch|ctranslate2|faster|whisperx|pyannote|lightning"

echo "E2E-WHISPERX: PASS"