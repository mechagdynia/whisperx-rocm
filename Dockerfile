FROM python:3.12-slim

LABEL org.opencontainers.image.source="https://github.com/mechagdynia/whisperx-rocm"
LABEL org.opencontainers.image.description="Zero-dependency AMD ROCm installer, environment manager, and doctor for faster-whisper and WhisperX"
LABEL org.opencontainers.image.licenses="MIT"

WORKDIR /app

COPY . /app

RUN pip install --no-cache-dir .

ENTRYPOINT ["whisperx-rocm"]
CMD ["--help"]