#!/usr/bin/env bash
# VPOFA6 V8 — start script.
# Usage: ./deploy/scripts/start.sh
#
# Brings up the stack (docker compose up -d), waits for healthchecks,
# prints status.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
COMPOSE_FILE="${REPO_ROOT}/deploy/docker/docker-compose.yml"
ENV_FILE="${REPO_ROOT}/deploy/docker/.env"

log()  { echo -e "\033[1;34m[start]\033[0m $*"; }
ok()   { echo -e "\033[1;32m[start:OK]\033[0m $*"; }
die()  { echo -e "\033[1;31m[start:ERROR]\033[0m $*" >&2; exit 1; }

[[ -f "${ENV_FILE}" ]] || die ".env not found — run ./deploy/scripts/install.sh first."

log "Bringing up VPOFA6 V8 stack..."
docker compose --env-file "${ENV_FILE}" -f "${COMPOSE_FILE}" up -d --remove-orphans

log "Waiting for services to become healthy (max 300s)..."
ELAPSED=0
while [[ ${ELAPSED} -lt 300 ]]; do
    UNHEALTHY=$(docker compose --env-file "${ENV_FILE}" -f "${COMPOSE_FILE}" ps --format json 2>/dev/null \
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
    log "  ...waiting (${ELAPSED}s, ${UNHEALTHY} services still starting)"
done

log "Final status:"
docker compose --env-file "${ENV_FILE}" -f "${COMPOSE_FILE}" ps
ok "VPOFA6 V8 stack started."
