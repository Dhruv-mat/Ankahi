# Ankahi: one-command demo image (CPU only, no keys needed).
#
#   docker compose up --build      ->  http://localhost:3000
#
# The image runs the FastAPI backend in cloud-fallback mode and serves the web app.
# Without keys, the speech services are clearly-labelled stand-ins ("key not set").
# The full local pipeline (IndicWhisper/Whisper n-best, Gemma correction, personal LoRA,
# voice cloning, Auto-AVSR) needs an NVIDIA GPU + model downloads: see README "Full local setup".

# ---- 1. build the web app -----------------------------------------------------------
FROM node:20-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY web/ ./
RUN npm run build

# ---- 2. backend ----------------------------------------------------------------------
FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    ANKAHI_MODE=fallback ANKAHI_WARMUP=0 ANKAHI_CLOUD_RETRY=0
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements-docker.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0 \
    && pip install -r requirements-docker.txt
COPY ankahi/ ankahi/
COPY prompts/ prompts/
COPY eval/prompts.csv eval/voice_paragraphs.json eval/personal_sentences.csv eval/phrase_bank.csv eval/
COPY --from=web /web/dist web/dist
EXPOSE 3000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:3000/api/v1/health')"
CMD ["uvicorn", "ankahi.api.main:app", "--host", "0.0.0.0", "--port", "3000"]
