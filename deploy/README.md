# VPOFA6 V8 — Deployment Guide

This guide covers single-host Docker Compose deployment of the VPOFA6 V8
platform.  For Kubernetes deployment, see `deploy/k8s/` (future cloud
migration).

---

## Table of Contents
1. [Prerequisites](#prerequisites)
2. [Quick Start](#quick-start)
3. [Configuration](#configuration)
4. [Monitoring Access](#monitoring-access)
5. [Backup & Restore](#backup--restore)
6. [Troubleshooting](#troubleshooting)
7. [Scaling Notes](#scaling-notes)

---

## Prerequisites

### Hardware
- **CPU**: 8+ cores (16+ recommended for production)
- **RAM**: 16 GB minimum (32 GB recommended)
- **Disk**: 50 GB+ SSD free (100 GB+ for production with full tick data)
- **Network**: 100 Mbps+ sustained (low-latency route to exchange)

### Software
- **OS**: Ubuntu 22.04 LTS / Debian 12 / RHEL 9 (any modern Linux)
- **Docker**: 20.10+ (Engine + CLI)
- **Docker Compose**: v2+ (`docker compose` subcommand)
- **Python**: 3.11+ (only needed for materialize script + local dev)
- **curl**, **jq**, **openssl**, **aws CLI** (optional, for S3 backups)

Verify:
```bash
docker --version          # ≥ 20.10
docker compose version    # ≥ v2.0
free -h                   # ≥ 16GB RAM
df -h .                   # ≥ 50GB disk
```

---

## Quick Start

```bash
# 1. Clone (if not already)
git clone https://github.com/vpofa6/vpofa6-v8.git
cd vpofa6-v8

# 2. Run installer (creates .env, validates deps, brings up stack)
./deploy/scripts/install.sh

# 3. Check health
./deploy/scripts/healthcheck.sh
```

The installer will:
1. Verify Docker 20+ is installed.
2. Check that 16GB RAM + 50GB disk are available.
3. Copy `.env.example` → `.env` (and refuse to proceed until you've
   edited the `CHANGE_ME` placeholders).
4. Pull all container images.
5. `docker compose up -d` — bring up 16 services.
6. Wait for all healthchecks to pass (≤ 5 minutes).
7. Print service URLs + admin passwords.

---

## Configuration

All runtime configuration lives in `deploy/docker/.env`.  The template
(`deploy/docker/.env.example`) documents every variable.

### Critical secrets (must be set before install)
| Variable | Purpose |
|---|---|
| `POSTGRES_PASSWORD` | Model registry DB password |
| `MINIO_ROOT_PASSWORD` | S3 artifact store root password (≥ 12 chars) |
| `GRAFANA_ADMIN_PASSWORD` | Grafana admin login |

### Broker credentials (only for live trading)
| Variable | Purpose |
|---|---|
| `BINANCE_API_KEY` / `BINANCE_API_SECRET` | Binance connector |
| `IBKR_HOST` / `IBKR_PORT` / `IBKR_CLIENT_ID` | Interactive Brokers |
| `MT5_LOGIN` / `MT5_PASSWORD` / `MT5_SERVER` | MetaTrader 5 |

### Alert channels (optional)
| Variable | Purpose |
|---|---|
| `VPOFA6_SMTP_HOST` / `VPOFA6_SMTP_USER` / `VPOFA6_SMTP_PASSWORD` | Email alerts |
| `VPOFA6_TELEGRAM_BOT_TOKEN` / `VPOFA6_TELEGRAM_CHAT_ID` | Telegram alerts |
| `VPOFA6_DISCORD_WEBHOOK` | Discord alerts |
| `VPOFA6_SLACK_WEBHOOK` | Slack alerts |
| `VPOFA6_PAGERDUTY_ROUTING_KEY` | PagerDuty (on-call rotation) |

### Tuning
| Variable | Default | Purpose |
|---|---|---|
| `VPOFA6_API_WORKERS` | 4 | Uvicorn worker processes |
| `VPOFA6_WORKER_CONCURRENCY` | 4 | Background task concurrency |
| `VPOFA6_MATERIALIZATION_INTERVAL_MINUTES` | 60 | Feature materializer cadence |
| `VPOFA6_DRIFT_CHECK_INTERVAL_SECONDS` | 300 | Drift detector cadence |
| `VPOFA6_RETRAIN_CRON` | `0 2 * * 6` | Weekly Saturday 02:00 UTC retrain |

### Per-service resource limits
Every service in `docker-compose.yml` declares CPU + memory limits under
`deploy.resources.limits`.  Total budget across all 16 services fits in
16GB RAM.  To scale up a specific service (e.g., the API), edit the
`memory: 2g` and `cpus: "2.0"` limits for `vpofa6-api` in
`deploy/docker/docker-compose.yml` (or re-run
`./deploy/scripts/materialize.sh` after editing
`vpofa6_v8/mlops/docker/compose_builder.py`).

---

## Monitoring Access

All observability services are behind nginx (HTTP basic auth):

| Service | URL | Default Credentials |
|---|---|---|
| API docs (Swagger) | http://localhost:8000/api/docs | (none — internal) |
| Grafana dashboards | http://localhost:3000/grafana | admin / `$GRAFANA_ADMIN_PASSWORD` |
| Prometheus | http://localhost:9090/prometheus | (htpasswd) |
| Jaeger UI | http://localhost:16686/jaeger | (htpasswd) |
| MLflow | http://localhost:5000/mlflow | (htpasswd) |
| MinIO console | http://localhost:9001 | `$MINIO_ROOT_USER` / `$MINIO_ROOT_PASSWORD` |

### Generate htpasswd
```bash
# Install apache2-utils if missing
sudo apt-get install -y apache2-utils

# Create / append a user
htpasswd -Bb deploy/docker/nginx/.htpasswd <username> <password>
# (use -c only for the FIRST user — it overwrites the file)
```

### Pre-provisioned Grafana dashboards
Five dashboards are auto-loaded on first boot (no manual import needed):
- **VPOFA6 V8 — Trading Operations** — P&L, drawdown, exposure, VaR/ES, breakers, latency.
- **VPOFA6 V8 — Model Health** — IC, drift, prediction latency, model age per model.
- **VPOFA6 V8 — Infrastructure** — CPU/memory/network/disk per container + error rate.
- **VPOFA6 V8 — Data Quality** — Feature freshness, missing features, drift per feature.
- **VPOFA6 V8 — Risk Monitoring** — VaR/ES over time, stress tests, concentration, correlation.

They live under `deploy/docker/grafana/provisioning/dashboards/*.json`
and are mounted read-only into the Grafana container.

---

## Backup & Restore

### Backup
```bash
# Local backup (tarball + postgres dump)
./deploy/scripts/backup.sh

# Backup + upload to S3 (encrypted with $VPOFA6_BACKUP_ENCRYPTION_KEY)
./deploy/scripts/backup.sh s3://my-bucket/vpofa6-backups/
```

Backups include:
- Postgres dump (`pg_dump --clean --if-exists`).
- MinIO bucket snapshot (via `mc mirror`).
- `vpofa6_v8_data/`, `vpofa6_v8_models/`, `vpofa6_v8_plans/` tarballs.
- `.env` (perms 600).
- AES-256-CBC encryption (if `VPOFA6_BACKUP_ENCRYPTION_KEY` is set).
- Local rotation keeps the last 7 backups.

### Restore
```bash
# Local backup
./deploy/scripts/restore.sh backups/vpofa6-20240101T120000Z.tar.gz

# S3 backup (downloaded + decrypted automatically)
./deploy/scripts/restore.sh s3://my-bucket/vpofa6-backups/vpofa6-20240101T120000Z.tar.gz.enc
```

Restore stops the stack, restores postgres + MinIO + data dirs, then
restarts everything.  Existing `.env` is backed up to `.env.pre-restore`.

---

## Troubleshooting

### Stack won't start
```bash
# Check container status
docker compose -f deploy/docker/docker-compose.yml ps

# Inspect a specific service's logs
./deploy/scripts/logs.sh vpofa6-api

# Check resource usage
docker stats --no-stream
```

### Healthcheck failures
```bash
./deploy/scripts/healthcheck.sh
# Inspect which services failed
docker compose -f deploy/docker/docker-compose.yml ps --format json | jq
```

### Common issues
1. **`POSTGRES_PASSWORD must be set`** — edit `.env`, set a real password.
2. **OOM kills** — reduce per-service memory limits in `docker-compose.yml`
   or add RAM.  Check `dmesg | grep -i kill`.
3. **Port already in use** — change `*_PORT` env vars in `.env`.
4. **Prometheus can't scrape targets** — verify the target service is
   healthy: `curl http://localhost:8000/metrics`.
5. **Grafana dashboards missing** — check provisioning logs:
   `docker compose logs grafana | grep -i provision`.
6. **Loki rejects logs** — verify Promtail can reach Loki:
   `docker compose logs promtail`.

### Reset to clean state
```bash
./deploy/scripts/stop.sh
docker compose --env-file deploy/docker/.env -f deploy/docker/docker-compose.yml down -v
# WARNING: ^ this wipes ALL data (postgres, redis, minio, etc.)
./deploy/scripts/install.sh
```

---

## Scaling Notes

V8 is **single-host by design** (per institutional requirement).  When
you outgrow a single host, the path to multi-node is:

1. **Stateful services** (postgres, redis, minio) → managed equivalents
   (RDS, ElastiCache, S3).  Update `.env` to point at the managed URLs.
2. **App tier** (api, worker, execution, materializer, drift, retrain)
   → Kubernetes.  Use the manifests in `deploy/k8s/` (auto-generated by
   `K8sManifestBuilder`).  HPAs scale the API/worker/execution services
   on CPU+memory.
3. **Observability** (prometheus, grafana, jaeger, loki) → managed
   equivalents (Grafana Cloud, Datadog, Honeycomb).  Or run as a
   separate dedicated observability cluster.

### Latency-sensitive path
The `vpofa6-execution` service has the strictest latency budget
(p99 < 500ms).  It is shipped as a **minimal image** (no torch / catboost
/ shap) to keep import time fast + image size small.  When scaling out:
- Pin it to a dedicated CPU set (`cpuset: "0,1"` in compose).
- Disable swap (`memswap_limit: 0`).
- Use host networking for the venue connection (if allowed).

---

## Re-generating Artifacts

Every file under `deploy/docker/`, `deploy/k8s/`, and
`.github/workflows/ci.yml` is generated from Python builders under
`vpofa6_v8/mlops/`.  To regenerate after editing the builders:

```bash
./deploy/scripts/materialize.sh
```

This re-runs `DockerfileBuilder`, `DockerComposeBuilder`,
`DashboardBuilder`, `AlertRulesBuilder`, `GitHubActionsGenerator`, and
`K8sManifestBuilder` and writes every artifact to disk.

---

## Service Inventory (16 services)

| # | Service | Image | Purpose | Port |
|---|---|---|---|---|
| 1 | `vpofa6-api` | `ghcr.io/vpofa6/vpofa6-v8:latest` | FastAPI server | 8000 |
| 2 | `vpofa6-worker` | (same) | Background tasks (drift, retrain, monitor) | — |
| 3 | `vpofa6-execution` | (same) | Low-latency order router | 9000 |
| 4 | `vpofa6-feature-materializer` | (same) | Periodic feature materialization | — |
| 5 | `vpofa6-drift-detector` | (same) | PSI / KS / ADWIN drift monitoring | — |
| 6 | `vpofa6-retrain-scheduler` | (same) | Auto-retrain (cron + drift trigger) | — |
| 7 | `postgres` | `postgres:16-alpine` | Model registry + audit log DB | 5432 |
| 8 | `redis` | `redis:7-alpine` | Online feature store + cache | 6379 |
| 9 | `mlflow` | `ghcr.io/mlflow/mlflow:v2.11.3` | Experiment tracking | 5000 |
| 10 | `prometheus` | `prom/prometheus:latest` | Metrics scraping + alerting | 9090 |
| 11 | `grafana` | `grafana/grafana-oss:latest` | Dashboards | 3000 |
| 12 | `jaeger` | `jaegertracing/all-in-one:latest` | Distributed tracing | 16686 |
| 13 | `loki` | `grafana/loki:latest` | Log aggregation | 3100 |
| 14 | `promtail` | `grafana/promtail:latest` | Log shipper → Loki | — |
| 15 | `minio` | `minio/minio:latest` | S3-compatible artifact store | 9000 / 9001 |
| 16 | `nginx` | `nginx:1.25-alpine` | Reverse proxy / API gateway | 80 |

---

## License

Apache-2.0.  See `LICENSE` in the repo root.
