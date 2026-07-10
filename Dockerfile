# ─────────────────────────────────────────────────────────────────────────────
# vpofa6 — multi-stage Dockerfile
# Base: python:3.11-slim. Non-root user. Build artifacts separated from runtime.
# ─────────────────────────────────────────────────────────────────────────────

ARG PYTHON_VERSION=3.11-slim

# ── Stage 1: builder ──────────────────────────────────────────────────────────
FROM python:${PYTHON_VERSION} AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1

# Build deps for numpy/pyarrow/catboost wheels
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        gcc \
        g++ \
        git \
        curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build

# Install build tooling
RUN python -m pip install --upgrade pip hatchling

# Copy only metadata first to maximize layer caching
COPY pyproject.toml README.md LICENSE ./
COPY vpofa6/ ./vpofa6/

# Build the wheel
RUN python -m pip wheel --wheel-dir /wheels .

# Stage 1.5: separate wheels for optional extras (kept out of runtime unless wanted)
RUN python -m pip wheel --wheel-dir /wheels \
        "structlog>=24.1" \
        "tenacity>=8.2" \
        "pydantic>=2.6" \
        "pydantic-settings>=2.2" \
        "python-dotenv>=1.0" \
        "ccxt>=4.2" \
        "httpx>=0.27" \
        "aiohttp>=3.9" \
        "websockets>=12.0" \
        "pyyaml>=6.0"

# ── Stage 2: runtime ──────────────────────────────────────────────────────────
FROM python:${PYTHON_VERSION} AS runtime

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    VPOFA6_MODE=research

# Minimal runtime deps (no build-essential)
RUN apt-get update && apt-get install -y --no-install-recommends \
        curl \
        ca-certificates \
        tini \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user (uid 10001 for predictability)
RUN groupadd --system --gid 10001 vpofa6 \
    && useradd --system --uid 10001 --gid vpofa6 \
       --create-home --home-dir /home/vpofa6 --shell /usr/sbin/nologin vpofa6

# Working directory owned by vpofa6
WORKDIR /app
RUN mkdir -p /app/vpofa6_data /app/vpofa6_models /app/vpofa6_plans /app/vpofa6_logs \
    && chown -R vpofa6:vpofa6 /app

# Install wheels from builder
COPY --from=builder /wheels /wheels
RUN python -m pip install --no-index --find-links=/wheels vpofa6 \
    && rm -rf /wheels

# Switch to non-root user
USER vpofa6

# Default env — overridden by docker-compose / -e flags
ENV VPOFA6_DATA_DIR=/app/vpofa6_data \
    VPOFA6_MODEL_DIR=/app/vpofa6_models \
    VPOFA6_PLAN_DIR=/app/vpofa6_plans \
    VPOFA6_LOG_DIR=/app/vpofa6_logs \
    VPOFA6_LEDGER_PATH=/app/vpofa6_data/fills.csv

# Smoke test — fail fast if the install is broken
RUN python -c "import vpofa6; print('vpofa6', vpofa6.__version__)"

ENTRYPOINT ["/usr/bin/tini", "--"]

# Default command: print help. Override in docker-compose.
CMD ["vpofa6", "--help"]
