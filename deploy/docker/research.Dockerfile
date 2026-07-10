# syntax=docker/dockerfile:1.6
# VPOFA6 V8 — research image (heavy: torch CPU + catboost + jupyter).
FROM python:3.11-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        libpq-dev \
        libfreetype6-dev \
        libpng-dev \
        libjpeg-dev \
        curl \
        ca-certificates \
        git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build
COPY requirements.txt ./
RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --upgrade pip setuptools wheel \
    && /opt/venv/bin/pip install -r requirements.txt \
    && /opt/venv/bin/pip install \
        torch --index-url https://download.pytorch.org/whl/cpu \
        catboost shap lime \
        jupyterlab notebook ipywidgets \
        matplotlib seaborn plotly

# ─── runtime ─────────────────────────────────────────────────────────────────
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH=/opt/venv/bin:$PATH \
    VPOFA6_SERVICE=research

RUN apt-get update && apt-get install -y --no-install-recommends \
        libpq5 libfreetype6 libpng16-16 libjpeg62-turbo \
        curl ca-certificates git \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system --gid 1000 vpofa6 \
    && useradd --system --uid 1000 --gid vpofa6 \
               --home-dir /workspace --shell /bin/bash vpofa6 \
    && mkdir -p /workspace /notebooks \
    && chown -R vpofa6:vpofa6 /workspace /notebooks

COPY --from=builder /opt/venv /opt/venv

WORKDIR /workspace
COPY --chown=vpofa6:vpofa6 . /workspace

USER vpofa6
EXPOSE 8888
HEALTHCHECK --interval=60s --timeout=15s --retries=3 \
    CMD curl -fsS http://localhost:8888/api || exit 1

ENTRYPOINT ["/opt/venv/bin/jupyter"]
CMD ["lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", \
     "--ServerApp.token=", "--ServerApp.password=", \
     "--NotebookApp.token=", "--NotebookApp.password="]
