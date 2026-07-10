#!/usr/bin/env bash
# VPOFA6 V8 — stop script.
# Usage: ./deploy/scripts/stop.sh
#
# Stops + removes containers but preserves volumes (data is kept).
# Use ./deploy/scripts/install.sh to start fresh (volumes preserved).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
COMPOSE_FILE="${REPO_ROOT}/deploy/docker/docker-compose.yml"
ENV_FILE="${REPO_ROOT}/deploy/docker/.env"

log()  { echo -e "\033[1;34m[stop]\033[0m $*"; }
ok()   { echo -e "\033[1;32m[stop:OK]\033[0m $*"; }

log "Stopping VPOFA6 V8 stack (volumes preserved)..."
if [[ -f "${ENV_FILE}" ]]; then
    docker compose --env-file "${ENV_FILE}" -f "${COMPOSE_FILE}" down --remove-orphans
else
    docker compose -f "${COMPOSE_FILE}" down --remove-orphans
fi
ok "VPOFA6 V8 stack stopped. Volumes preserved."
echo ""
echo "To wipe all data: docker compose --env-file ${ENV_FILE} -f ${COMPOSE_FILE} down -v"
