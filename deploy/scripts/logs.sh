#!/usr/bin/env bash
# VPOFA6 V8 — logs helper.
# Usage:
#   ./deploy/scripts/logs.sh <service>          # follow last 100 lines
#   ./deploy/scripts/logs.sh <service> 1000     # follow last 1000 lines
#   ./deploy/scripts/logs.sh                    # list services

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
COMPOSE_FILE="${REPO_ROOT}/deploy/docker/docker-compose.yml"
ENV_FILE="${REPO_ROOT}/deploy/docker/.env"

if [[ $# -eq 0 ]]; then
    echo "Available services:"
    docker compose --env-file "${ENV_FILE}" -f "${COMPOSE_FILE}" ps --services
    echo ""
    echo "Usage: $0 <service> [tail-lines]"
    exit 0
fi

SERVICE="${1}"
TAIL="${2:-100}"

echo -e "\033[1;34m[logs]\033[0m Following ${SERVICE} (tail=${TAIL}) — Ctrl+C to exit."
docker compose --env-file "${ENV_FILE}" -f "${COMPOSE_FILE}" logs -f --tail="${TAIL}" "${SERVICE}"
