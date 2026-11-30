# syntax=docker/dockerfile:1

FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /build
COPY pyproject.toml uv.lock README.md ./
COPY src ./src

RUN uv pip install --system --no-cache .


FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FINDEX_INDEX_PATH=/app/data/index.bin

RUN useradd --create-home --uid 10001 findex

WORKDIR /app
COPY --from=builder /usr/local/lib/python3.12/site-packages /usr/local/lib/python3.12/site-packages
COPY --from=builder /usr/local/bin/findex /usr/local/bin/findex
COPY --from=builder /usr/local/bin/uvicorn /usr/local/bin/uvicorn
COPY scripts/make_corpus.py ./scripts/make_corpus.py

RUN mkdir -p /app/data && chown -R findex:findex /app

USER findex
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["sh", "-c", "if [ ! -f \"$FINDEX_INDEX_PATH\" ]; then python scripts/make_corpus.py && findex index data --out \"$FINDEX_INDEX_PATH\"; fi && exec uvicorn findex.api:app --host 0.0.0.0 --port 8000"]
