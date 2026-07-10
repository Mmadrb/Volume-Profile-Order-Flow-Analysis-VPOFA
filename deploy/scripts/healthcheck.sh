#!/usr/bin/env bash
# VPOFA6 V8 — health check script.
# Usage: ./deploy/scripts/healthcheck.sh
#
# Pings every service endpoint, reports status, exits non-zero on failure.

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
ENV_FILE="${REPO_ROOT}/deploy/docker/.env"

# Read ports from .env (fall back to defaults)
[[ -f "${ENV_FILE}" ]] || { echo "ERROR: .env not found"; exit 2; }
get_env() { grep "^${1}=" "${ENV_FILE}" 2>/dev/null | cut -d= -f2 || echo "${2}"; }

API_PORT=$(get_env VPOFA6_API_PORT 8000)
EXEC_PORT=$(get_env VPOFA6_EXECUTION_PORT 9000)
HTTP_PORT=$(get_env VPOFA6_HTTP_PORT 80)
PROM_PORT=$(get_env PROMETHEUS_PORT 9090)
GRAFANA_PORT=$(get_env GRAFANA_PORT 3000)
JAEGER_PORT=$(get_env JAEGER_UI_PORT 16686)
MLFLOW_PORT=$(get_env MLFLOW_PORT 5000)
MINIO_CONSOLE_PORT=$(get_env MINIO_CONSOLE_PORT 9001)
LOKI_PORT=$(get_env LOKI_PORT 3100)
POSTGRES_PORT=$(get_env POSTGRES_PORT 5432)
REDIS_PORT=$(get_env REDIS_PORT 6379)

# Service definitions: name | endpoint | expected_http_code | timeout_sec
SERVICES=(
    "nginx|http://localhost:${HTTP_PORT}/health|200|5"
    "vpofa6-api|http://localhost:${API_PORT}/health|200|10"
    "vpofa6-execution|http://localhost:${EXEC_PORT}/health|200|5"
    "prometheus|http://localhost:${PROM_PORT}/-/healthy|200|5"
    "grafana|http://localhost:${GRAFANA_PORT}/api/health|200|5"
    "jaeger|http://localhost:${JAEGER_PORT}/|200|5"
    "mlflow|http://localhost:${MLFLOW_PORT}/health|200|10"
    "minio|http://localhost:${MINIO_CONSOLE_PORT}/|200|5"
    "loki|http://localhost:${LOKI_PORT}/ready|200|5"
)

# Container-only checks (no HTTP endpoint)
CONTAINER_CHECKS=(
    "postgres:pg_isready -U $(get_env POSTGRES_USER vpofa6)"
    "redis:redis-cli ping"
)

PASS=0
FAIL=0

check_http() {
    local name="$1" url="$2" expected="$3" timeout="$4"
    local code
    code=$(curl -s -o /dev/null -w "%{http_code}" --connect-timeout "${timeout}" --max-time "$((timeout * 2))" "${url}" 2>/dev/null || echo "000")
    if [[ "${code}" == "${expected}" ]] || [[ "${code}" == "200" ]] || [[ "${code}" == "204" ]]; then
        printf "  \033[1;32m✓\033[0m %-25s %s (HTTP %s)\n" "${name}" "${url}" "${code}"
        return 0
    else
        printf "  \033[1;31m✗\033[0m %-25s %s (HTTP %s, expected %s)\n" "${name}" "${url}" "${code}" "${expected}"
        return 1
    fi
}

check_container() {
    local svc="$1" cmd="$2"
    local out
    if out=$(docker compose --env-file "${ENV_FILE}" -f "${REPO_ROOT}/deploy/docker/docker-compose.yml" exec -T "${svc}" sh -c "${cmd}" 2>/dev/null); then
        printf "  \033[1;32m✓\033[0m %-25s %s\n" "${svc}" "${out}"
        return 0
    else
        printf "  \033[1;31m✗\033[0m %-25s (cmd failed: %s)\n" "${svc}" "${cmd}"
        return 1
    fi
}

echo -e "\033[1;34m[healthcheck]\033[0m VPOFA6 V8 service health check"
echo ""

echo "HTTP endpoints:"
for spec in "${SERVICES[@]}"; do
    IFS='|' read -r name url expected timeout <<< "${spec}"
    if check_http "${name}" "${url}" "${expected}" "${timeout}"; then
        PASS=$((PASS + 1))
    else
        FAIL=$((FAIL + 1))
    fi
done

echo ""
echo "Container checks:"
for spec in "${CONTAINER_CHECKS[@]}"; do
    IFS=':' read -r svc cmd <<< "${spec}"
    if check_container "${svc}" "${cmd}"; then
        PASS=$((PASS + 1))
    else
        FAIL=$((FAIL + 1))
    fi
done

echo ""
TOTAL=$((PASS + FAIL))
if [[ ${FAIL} -eq 0 ]]; then
    echo -e "\033[1;32m✓ All ${TOTAL} checks passed.\033[0m"
    exit 0
else
    echo -e "\033[1;31m✗ ${FAIL}/${TOTAL} checks failed.\033[0m"
    exit 1
fi
