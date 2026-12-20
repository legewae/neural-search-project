FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_DISABLE_XET=1 \
    HF_HOME=/app/fastembed_cache \
    FASTEMBED_CACHE_PATH=/app/fastembed_cache

WORKDIR /app

# Зависимости отдельным слоем — кэшируются между сборками.
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY src ./src
COPY scripts ./scripts
COPY data ./data

RUN mkdir -p artifacts fastembed_cache

EXPOSE 8765

HEALTHCHECK --interval=30s --timeout=5s --start-period=240s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/health', timeout=3)" || exit 1

# При первом запуске нет индекса — собираем его (модель скачается в fastembed_cache).
CMD ["sh", "-c", "[ -f artifacts/vectors.npz ] || python scripts/build_index.py; exec uvicorn app.main:app --host 0.0.0.0 --port 8765"]
