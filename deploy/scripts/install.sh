#!/usr/bin/env bash
# VPOFA6 V8 — one-shot install script.
# Usage: ./deploy/scripts/install.sh
#
# Checks dependencies, creates directories, copies .env, brings up the
# stack, waits for healthchecks, prints status.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
COMPOSE_FILE="${REPO_ROOT}/deploy/docker/docker-compose.yml"
ENV_FILE="${REPO_ROOT}/deploy/docker/.env"
ENV_EXAMPLE="${REPO_ROOT}/deploy/docker/.env.example"

log()  { echo -e "\033[1;34m[install]\033[0m $*"; }
err()  { echo -e "\033[1;31m[install:ERROR]\033[0m $*" >&2; }
ok()   { echo -e "\033[1;32m[install:OK]\033[0m $*"; }
die()  { err "$*"; exit 1; }

# ── 1. Dependency checks ──────────────────────────────────────────────────
log "Checking dependencies..."

command -v docker >/dev/null 2>&1 || die "docker not found — install Docker 20+ (https://docs.docker.com/get-docker/)"
DOCKER_VERSION=$(docker version --format '{{.Server.Version}}' 2>/dev/null || echo "0.0.0")
DOCKER_MAJOR=$(echo "${DOCKER_VERSION}" | cut -d. -f1)
[[ "${DOCKER_MAJOR}" -ge 20 ]] || die "Docker 20+ required (found ${DOCKER_VERSION})"

if docker compose version >/dev/null 2>&1; then
    COMPOSE_CMD=(docker compose)
elif command -v docker-compose >/dev/null 2>&1; then
    COMPOSE_CMD=(docker-compose)
else
    die "docker compose v2 not found — install Docker Compose v2 (https://docs.docker.com/compose/install/)"
fi
ok "Docker ${DOCKER_VERSION}, $(docker compose version --short)"

# ── 2. System resources ───────────────────────────────────────────────────
log "Checking system resources..."
TOTAL_RAM_KB=$(grep MemTotal /proc/meminfo | awk '{print $2}')
TOTAL_RAM_GB=$(( TOTAL_RAM_KB / 1024 / 1024 ))
[[ ${TOTAL_RAM_GB} -ge 16 ]] || err "WARNING: ${TOTAL_RAM_GB}GB RAM detected — V8 requires 16GB minimum."
TOTAL_DISK_GB=$(df -BG "${REPO_ROOT}" | awk 'NR==2 {gsub("G","",$4); print $4}')
[[ ${TOTAL_DISK_GB} -ge 50 ]] || err "WARNING: only ${TOTAL_DISK_GB}GB free disk — V8 needs 50GB+."

# ── 3. .env file ──────────────────────────────────────────────────────────
log "Setting up .env..."
if [[ ! -f "${ENV_FILE}" ]]; then
    cp "${ENV_EXAMPLE}" "${ENV_FILE}"
    log "Copied .env.example → .env"
    err "IMPORTANT: edit ${ENV_FILE} and set real passwords before continuing."
    err "Then re-run: $0"
    exit 1
fi
ok ".env exists at ${ENV_FILE}"

# Validate that critical secrets have been changed from the placeholder.
if grep -q "CHANGE_ME" "${ENV_FILE}"; then
    die "FATAL: ${ENV_FILE} still contains CHANGE_ME placeholders. Edit it first."
fi
ok ".env validated"

# ── 4. Data directories ───────────────────────────────────────────────────
log "Creating data directories..."
for d in \
    "${REPO_ROOT}/vpofa6_v8_data/feature_store" \
    "${REPO_ROOT}/vpofa6_v8_data/versioned" \
    "${REPO_ROOT}/vpofa6_v8_data/drift/baselines" \
    "${REPO_ROOT}/vpofa6_v8_data/drift/reports" \
    "${REPO_ROOT}/vpofa6_v8_data/observability" \
    "${REPO_ROOT}/vpofa6_v8_models" \
    "${REPO_ROOT}/vpofa6_v8_plans" \
    "${REPO_ROOT}/backups"; do
    mkdir -p "${d}"
done
ok "Data directories created"

# ── 5. Pull + bring up ────────────────────────────────────────────────────
log "Pulling images..."
"${COMPOSE_CMD[@]}" --env-file "${ENV_FILE}" -f "${COMPOSE_FILE}" pull --ignore-pull-failures 2>&1 | tail -5

log "Bringing up the stack..."
"${COMPOSE_CMD[@]}" --env-file "${ENV_FILE}" -f "${COMPOSE_FILE}" up -d --remove-orphans

# ── 6. Wait for healthchecks ──────────────────────────────────────────────
log "Waiting for services to become healthy (max 300s)..."
HEALTHY_TIMEOUT=300
ELAPSED=0
while [[ ${ELAPSED} -lt ${HEALTHY_TIMEOUT} ]]; do
    UNHEALTHY=$("${COMPOSE_CMD[@]}" --env-file "${ENV_FILE}" -f "${COMPOSE_FILE}" ps --format json 2>/dev/null \
        | python3 -c "
import json, sys
for line in sys.stdin:
    try:
        s = json.loads(line)
        health = s.get('Health','')
        if health and health != 'healthy':
            print(s.get('Service','?'), health)
    except Exception:
        pass
" 2>/dev/null | wc -l)
    if [[ ${UNHEALTHY} -eq 0 ]]; then
        ok "All services healthy"
        break
    fi
    sleep 10
    ELAPSED=$((ELAPSED + 10))
    log "  ...waiting (${ELAPSED}s elapsed, ${UNHEALTHY} services still starting)"
done

# ── 7. Status ─────────────────────────────────────────────────────────────
log "Final status:"
"${COMPOSE_CMD[@]}" --env-file "${ENV_FILE}" -f "${COMPOSE_FILE}" ps

echo ""
ok "VPOFA6 V8 stack is up."
echo ""
echo "  • API:          http://localhost:8000/api/docs"
echo "  • Grafana:      http://localhost:3000/grafana  (admin / <GRAFANA_ADMIN_PASSWORD>)"
echo "  • Prometheus:   http://localhost:9090/prometheus"
echo "  • Jaeger:       http://localhost:16686/jaeger"
echo "  • MLflow:       http://localhost:5000/mlflow"
echo "  • MinIO:        http://localhost:9001"
echo ""
echo "  Health check:   ./deploy/scripts/healthcheck.sh"
echo "  Logs:           ./deploy/scripts/logs.sh vpofa6-api"
echo "  Stop:           ./deploy/scripts/stop.sh"
