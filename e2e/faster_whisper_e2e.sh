#!/bin/bash
# E2E test: --mode faster-whisper (Python 3.12) in an ephemeral ubuntu:26.04 container.
set -euo pipefail

# The host ROCm runtime is mounted read-only at /opt/rocm (container has no
# ROCm packages of its own). Torch's ROCm build needs these libs at import.
export LD_LIBRARY_PATH="/opt/rocm/lib:/opt/rocm/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

echo "=== [1/6] installing base tooling ==="
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq curl ca-certificates ffmpeg libgomp1 > /dev/null

curl -LsSf https://astral.sh/uv/install.sh | sh > /dev/null 2>&1
export PATH="$HOME/.local/bin:$PATH"

echo "=== [2/6] creating clean Python 3.12 venv + installing whisperx-rocm wheel ==="
uv venv --python 3.12 /tmp/wx-test
uv pip install --python /tmp/wx-test/bin/python /dist/whisperx_rocm-0.1.0-py3-none-any.whl

echo "=== [3/6] detect ==="
# NOTE: use system python3 for the CLI: the installer must run under an
# interpreter that has whisperx_rocm importable AND ships pip (so it can
# bootstrap the ct2 helper's pip install). The target venv (/tmp/wx-test)
# is uv-created and pip-less by design.
if ! python3 -c "import whisperx_rocm" 2>/dev/null; then
    apt-get install -y -qq python3-pip > /dev/null
fi
python3 -m pip install --quiet --break-system-packages /dist/whisperx_rocm-0.1.0-py3-none-any.whl
python3 -m whisperx_rocm.cli detect
echo "detect exit code: $?"

echo "=== [4/6] real install (mode=faster-whisper) ==="
python3 -m whisperx_rocm.cli install --mode faster-whisper --venv /tmp/wx-test

echo "=== [5/6] doctor ==="
python3 -m whisperx_rocm.cli doctor --venv /tmp/wx-test
DOCTOR_RC=$?
echo "doctor exit code: $DOCTOR_RC"
if [ "$DOCTOR_RC" -ne 0 ]; then
    echo "E2E-FAIL: doctor reported failures"
    exit 1
fi

echo "=== [6/6] smoke test: tone WAV + CPU int8 + GPU float16 transcription ==="
/tmp/wx-test/bin/python - <<'PYEOF'
import math
import struct
import wave

RATE = 16000
SECONDS = 2
with wave.open("/tmp/tone.wav", "w") as w:
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(RATE)
    frames = bytearray()
    for i in range(RATE * SECONDS):
        sample = int(12000 * math.sin(2 * math.pi * 440 * i / RATE))
        frames += struct.pack("<h", sample)
    w.writeframes(bytes(frames))
print("tone WAV written: /tmp/tone.wav")

import torch

# Verify ROCm/HIP availability (doctor already checked this; re-confirm here).
print("torch.version.hip:", torch.version.hip)
print("torch.cuda.is_available():", torch.cuda.is_available())
print("device:", torch.cuda.get_device_name(0))

# NOTE: transcription runs on CPU (int8) FIRST: the host GPU VRAM is shared
# with a running LLM service (Qwen, KV-cache fixed at 256k, ~2.28 GB free).
# The `tiny` model on CPU int8 is faster than real time for a 2s clip.
import faster_whisper

model = faster_whisper.WhisperModel("tiny", device="cpu", compute_type="int8")
segments, info = model.transcribe("/tmp/tone.wav")
text = " ".join(s.text for s in segments)
print(f"transcribe OK (cpu/int8): language={info.language} (p={info.language_probability:.2f}) text={text!r}")

# Second smoke test: real GPU transcription with `tiny` + float16.
# ~0.8-1.0 GB VRAM usage fits safely within the ~2.28 GB free VRAM budget.
# This verifies actual ROCm/HIP kernel execution on gfx1201 (not just detection).
print("=== GPU smoke test (tiny, cuda, float16) ===")
gpu_model = faster_whisper.WhisperModel("tiny", device="cuda", compute_type="float16")
# NOTE: faster-whisper 1.x has no transcribe(fp16=...) kwarg; the precision
# is selected via compute_type="float16" on the model itself.
gpu_segments, gpu_info = gpu_model.transcribe("/tmp/tone.wav")
gpu_text = " ".join(s.text for s in gpu_segments)
print(f"transcribe OK (cuda/float16): language={gpu_info.language} (p={gpu_info.language_probability:.2f}) text={gpu_text!r}")
print("GPU kernel execution verified on ROCm/HIP")
PYEOF
echo "smoke test exit code: $?"

echo "=== versions ==="
uv pip list --python /tmp/wx-test/bin/python | grep -Ei "torch|ctranslate2|faster|whisperx|numpy|huggingface"

echo "E2E-FASTER-WHISPER: PASS"