FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    TF_CPP_MIN_LOG_LEVEL=2 \
    TF_USE_LEGACY_KERAS=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Native audio DSP (librosa/soundfile/ffmpeg), OpenMP (xgboost/shap), and healthcheck tooling
RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    ffmpeg \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-prod.txt /app/requirements-prod.txt
RUN pip install --upgrade pip && pip install -r /app/requirements-prod.txt

COPY . /app
RUN mkdir -p /app/data && chmod +x /app/*.sh 2>/dev/null || true

# Single image serves either FastAPI (APP_SERVICE=api, default) or Streamlit (APP_SERVICE=dashboard)
CMD ["sh", "-c", "if [ \"$APP_SERVICE\" = \"dashboard\" ]; then exec streamlit run frontend/app.py --server.port=${PORT:-8501} --server.address=0.0.0.0 --server.headless=true --browser.gatherUsageStats=false; else exec uvicorn backend.app:app --host 0.0.0.0 --port ${PORT:-8000}; fi"]
