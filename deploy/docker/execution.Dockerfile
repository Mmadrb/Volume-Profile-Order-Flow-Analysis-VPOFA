# syntax=docker/dockerfile:1.6
# VPOFA6 V8 — minimal low-latency execution engine image.
FROM python:3.11-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential libpq-dev curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build
# Minimal requirements — execution engine only needs asyncio + redis + websockets.
RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --upgrade pip setuptools wheel \
    && /opt/venv/bin/pip install \
        "redis>=5.0" \
        "websockets>=12.0" \
        "aiohttp>=3.9" \
        "orjson>=3.9" \
        "pydantic>=2.5" \
        "prometheus-client>=0.19" \
        "structlog>=24.1"

# ─── runtime ─────────────────────────────────────────────────────────────────
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH=/opt/venv/bin:$PATH \
    VPOFA6_SERVICE=execution

RUN apt-get update && apt-get install -y --no-install-recommends \
        libpq5 curl ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system --gid 1000 vpofa6 \
    && useradd --system --uid 1000 --gid vpofa6 \
               --home-dir /app --shell /sbin/nologin vpofa6

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app
COPY --chown=vpofa6:vpofa6 vpofa6_v8/execution /app/vpofa6_v8/execution
COPY --chown=vpofa6:vpofa6 vpofa6_v8/__init__.py /app/vpofa6_v8/__init__.py

USER vpofa6
EXPOSE 9000
HEALTHCHECK --interval=10s --timeout=3s --start-period=15s --retries=3 \
    CMD curl -fsS http://localhost:9000/health || exit 1

ENTRYPOINT ["/opt/venv/bin/python", "-m", "vpofa6_v8.execution.engine.main"]
CMD []
