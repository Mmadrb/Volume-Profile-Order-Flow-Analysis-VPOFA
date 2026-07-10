#!/usr/bin/env bash
# VPOFA6 V8 — restore script.
# Usage: ./deploy/scripts/restore.sh <backup-file> [--no-decrypt]
#        ./deploy/scripts/restore.sh s3://bucket/vpofa6-20240101T120000Z.tar.gz.enc
#
# Restores: postgres dump, MinIO snapshot, config + model artifacts.
# IMPORTANT: Stops the stack before restore, restarts after.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
COMPOSE_FILE="${REPO_ROOT}/deploy/docker/docker-compose.yml"
ENV_FILE="${REPO_ROOT}/deploy/docker/.env"
BACKUP_DIR="${REPO_ROOT}/backups"

log()  { echo -e "\033[1;34m[restore]\033[0m $*"; }
ok()   { echo -e "\033[1;32m[restore:OK]\033[0m $*"; }
die()  { echo -e "\033[1;31m[restore:ERROR]\033[0m $*" >&2; exit 1; }

[[ $# -ge 1 ]] || die "Usage: $0 <backup-file-or-s3-uri> [--no-decrypt]"
BACKUP_SOURCE="${1}"
NO_DECRYPT="${2:-}"

# ── 0. Resolve backup file ────────────────────────────────────────────────
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT

if [[ "${BACKUP_SOURCE}" == s3://* ]]; then
    log "Downloading from ${BACKUP_SOURCE}..."
    command -v aws >/dev/null 2>&1 || die "aws CLI not installed"
    BACKUP_FILE="${TMP_DIR}/$(basename "${BACKUP_SOURCE}")"
    aws s3 cp "${BACKUP_SOURCE}" "${BACKUP_FILE}"
else
    BACKUP_FILE="${BACKUP_SOURCE}"
fi
[[ -f "${BACKUP_FILE}" ]] || die "Backup file not found: ${BACKUP_FILE}"

# ── 1. Decrypt (if encrypted) ─────────────────────────────────────────────
TARBALL="${BACKUP_FILE}"
if [[ "${BACKUP_FILE}" == *.enc ]] && [[ "${NO_DECRYPT}" != "--no-decrypt" ]]; then
    ENC_KEY=$(grep '^VPOFA6_BACKUP_ENCRYPTION_KEY=' "${ENV_FILE}" | cut -d= -f2 || echo "")
    [[ -n "${ENC_KEY}" ]] || die "Backup is encrypted but VPOFA6_BACKUP_ENCRYPTION_KEY not set in .env"
    log "Decrypting..."
    TARBALL="${TMP_DIR}/$(basename "${BACKUP_FILE}" .enc)"
    openssl enc -d -aes-256-cbc -pbkdf2 -pass pass:"${ENC_KEY}" \
        -in "${BACKUP_FILE}" -out "${TARBALL}"
    ok "Decrypted: ${TARBALL}"
fi

# ── 2. Stop the stack ─────────────────────────────────────────────────────
log "Stopping VPOFA6 V8 stack..."
docker compose --env-file "${ENV_FILE}" -f "${COMPOSE_FILE}" down --remove-orphans

# ── 3. Extract tarball ────────────────────────────────────────────────────
EXTRACT_DIR="${TMP_DIR}/extracted"
mkdir -p "${EXTRACT_DIR}"
log "Extracting ${TARBALL}..."
tar -xzf "${TARBALL}" -C "${EXTRACT_DIR}"
BACKUP_NAME=$(ls "${EXTRACT_DIR}" | head -1)
BACKUP_DIR_LOCAL="${EXTRACT_DIR}/${BACKUP_NAME}"
ok "Extracted to ${BACKUP_DIR_LOCAL}"

# ── 4. Start data tier only (postgres + minio) ────────────────────────────
log "Starting postgres + minio..."
docker compose --env-file "${ENV_FILE}" -f "${COMPOSE_FILE}" up -d postgres minio
sleep 15

# ── 5. Restore postgres ───────────────────────────────────────────────────
if [[ -f "${BACKUP_DIR_LOCAL}/postgres.sql" ]]; then
    log "Restoring postgres..."
    POSTGRES_USER=$(grep '^POSTGRES_USER=' "${ENV_FILE}" | cut -d= -f2)
    POSTGRES_DB=$(grep '^POSTGRES_DB=' "${ENV_FILE}" | cut -d= -f2)
    docker compose --env-file "${ENV_FILE}" -f "${COMPOSE_FILE}" exec -T postgres \
        psql -U "${POSTGRES_USER}" -d "${POSTGRES_DB}" \
        < "${BACKUP_DIR_LOCAL}/postgres.sql"
    ok "Postgres restored"
fi

# ── 6. Restore MinIO ──────────────────────────────────────────────────────
if [[ -d "${BACKUP_DIR_LOCAL}/minio/backup" ]] || [[ -d "${BACKUP_DIR_LOCAL}/minio" ]]; then
    log "Restoring MinIO..."
    MINIO_USER=$(grep '^MINIO_ROOT_USER=' "${ENV_FILE}" | cut -d= -f2)
    MINIO_PASS=$(grep '^MINIO_ROOT_PASSWORD=' "${ENV_FILE}" | cut -d= -f2)
    # Use mc if available
    if docker compose --env-file "${ENV_FILE}" -f "${COMPOSE_FILE}" exec -T minio mc --version >/dev/null 2>&1; then
        docker cp "${BACKUP_DIR_LOCAL}/minio" minio:/tmp/restore || true
        docker compose --env-file "${ENV_FILE}" -f "${COMPOSE_FILE}" exec -T minio sh -c \
            "mc alias set local http://localhost:9000 ${MINIO_USER} ${MINIO_PASS} && \
             mc mirror --overwrite /tmp/restore local/" || log "  (MinIO restore skipped)"
    else
        log "  (mc not available — MinIO restore skipped)"
    fi
fi

# ── 7. Restore config + models ────────────────────────────────────────────
if [[ -d "${BACKUP_DIR_LOCAL}/data" ]]; then
    log "Restoring data + models..."
    for tarball in "${BACKUP_DIR_LOCAL}/data"/*.tar.gz; do
        [[ -f "${tarball}" ]] || continue
        log "  extracting $(basename "${tarball}")"
        tar -xzf "${tarball}" -C "${REPO_ROOT}"
    done
    ok "Data + models restored"
fi

# ── 8. Restore .env (optional) ────────────────────────────────────────────
if [[ -f "${BACKUP_DIR_LOCAL}/.env" ]]; then
    log "Restoring .env (current .env backed up to .env.pre-restore)..."
    cp "${ENV_FILE}" "${ENV_FILE}.pre-restore"
    cp "${BACKUP_DIR_LOCAL}/.env" "${ENV_FILE}"
    chmod 600 "${ENV_FILE}"
    ok ".env restored"
fi

# ── 9. Restart full stack ─────────────────────────────────────────────────
log "Restarting full stack..."
docker compose --env-file "${ENV_FILE}" -f "${COMPOSE_FILE}" up -d --remove-orphans
ok "Restore complete. Stack is starting up."
echo ""
echo "  Check status: ./deploy/scripts/healthcheck.sh"
