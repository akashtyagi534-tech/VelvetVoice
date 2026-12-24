FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    VELVET_BUNDLE=mini \
    VELVET_DEVICE=cpu \
    VELVET_CODEC=24k \
    VELVET_CPU_THREADS=2 \
    VELVET_CACHE_DIR=/app/velvet_models \
    VOICES_DIR=/app/data/voices \
    HF_HOME=/app/.hf

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg curl git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU-only PyTorch wheels keep the image small and Render-friendly.
# Pin 2.7.1: VelvetVoice's CPU optimizer relies on torch.jit.freeze (removed in 2.16).
RUN pip install --upgrade pip \
    && pip install torch==2.7.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt ./
RUN pip install -r requirements.txt

COPY velvet_tts ./velvet_tts
COPY server.py ./

# Bake the Mini backbone + voice-generator assets into the image so cold starts
# on Render's ephemeral filesystem do not need to download model weights.
RUN python - <<'PY'
from huggingface_hub import hf_hub_download
files = [
    "tts_backbone/velvet_mini.pt",
    "voice_generator/references.pt",
    "voice_generator/transforms.pt",
]
for f in files:
    p = hf_hub_download(repo_id="YatharthS/VelvetVoice", filename=f, local_dir="/app/velvet_models")
    print("cached", f, "->", p, flush=True)
PY

RUN mkdir -p /app/data/voices

EXPOSE 8000

CMD ["sh", "-c", "uvicorn server:app --host 0.0.0.0 --port ${PORT:-8000}"]
