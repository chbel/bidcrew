FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_CACHE_DIR=/opt/models \
    CACHE_DIR=/tmp/bidcrew-cache

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install -e ".[embeddings]"

# Bake the embedding model into the image so the container never downloads it at runtime.
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5', cache_dir='/opt/models')"

COPY config ./config
COPY data ./data

RUN useradd --create-home --uid 10001 bidcrew && chown -R bidcrew /app /opt/models
USER bidcrew

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",\"8000\")}/healthz')"
CMD ["sh", "-c", "uvicorn bidcrew.api:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
