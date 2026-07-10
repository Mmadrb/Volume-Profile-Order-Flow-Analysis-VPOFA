#!/usr/bin/env bash
# VPOFA6 V8 — backup script.
# Usage: ./deploy/scripts/backup.sh [s3://bucket/path]
#
# What it backs up:
#   • Postgres dump (pg_dump)
#   • MinIO bucket snapshot (mc mirror)
#   • Config directories (vpofa6_v8_data, vpofa6_v8_models, deploy/docker/.env)
#
# Output:
#   • Local: /home/z/my-project/vpofa6_v8/backups/vpofa6-<timestamp>.tar.gz
#   • S3 (optional): uploads encrypted tarball to specified S3 path.
#
# Encryption:
#   Uses AES-256-CBC with $VPOFA6_BACKUP_ENCRYPTION_KEY (base64-encoded 32-byte key).
#   If the key is unset, the backup is left unencrypted (NOT recommended).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
COMPOSE_FILE="${REPO_ROOT}/deploy/docker/docker-compose.yml"
ENV_FILE="${REPO_ROOT}/deploy/docker/.env"
BACKUP_DIR="${REPO_ROOT}/backups"
TS="$(date -u +%Y%m%dT%H%M%SZ)"
BACKUP_NAME="vpofa6-${TS}"
BACKUP_PATH="${BACKUP_DIR}/${BACKUP_NAME}"
S3_TARGET="${1:-}"

log()  { echo -e "\033[1;34m[backup]\033[0m $*"; }
ok()   { echo -e "\033[1;32m[backup:OK]\033[0m $*"; }
die()  { echo -e "\033[1;31m[backup:ERROR]\033[0m $*" >&2; exit 1; }

mkdir -p "${BACKUP_DIR}"
mkdir -p "${BACKUP_PATH}"

# ── 1. Postgres dump ──────────────────────────────────────────────────────
log "Dumping postgres..."
POSTGRES_USER=$(grep '^POSTGRES_USER=' "${ENV_FILE}" | cut -d= -f2)
POSTGRES_DB=$(grep '^POSTGRES_DB=' "${ENV_FILE}" | cut -d= -f2)
docker compose --env-file "${ENV_FILE}" -f "${COMPOSE_FILE}" exec -T postgres \
    pg_dump -U "${POSTGRES_USER}" -d "${POSTGRES_DB}" --no-owner --clean --if-exists \
    > "${BACKUP_PATH}/postgres.sql"
ok "Postgres dump: $(du -h "${BACKUP_PATH}/postgres.sql" | cut -f1)"

# ── 2. MinIO bucket snapshot ──────────────────────────────────────────────
log "Mirroring MinIO buckets..."
MINIO_USER=$(grep '^MINIO_ROOT_USER=' "${ENV_FILE}" | cut -d= -f2)
MINIO_PASS=$(grep '^MINIO_ROOT_PASSWORD=' "${ENV_FILE}" | cut -d= -f2)
mkdir -p "${BACKUP_PATH}/minio"
# Use mc (MinIO client) if available; else fall back to copying mounted volume.
if docker compose --env-file "${ENV_FILE}" -f "${COMPOSE_FILE}" exec -T minio mc --version >/dev/null 2>&1; then
    docker compose --env-file "${ENV_FILE}" -f "${COMPOSE_FILE}" exec -T minio sh -c \
        "mc alias set local http://localhost:9000 ${MINIO_USER} ${MINIO_PASS} && \
         mc mirror --overwrite local/ /tmp/backup/" \
        > /dev/null 2>&1 || log "  (MinIO mirror failed — continuing)"
    docker compose --env-file "${ENV_FILE}" -f "${COMPOSE_FILE}" cp minio:/tmp/backup "${BACKUP_PATH}/minio" \
        > /dev/null 2>&1 || log "  (MinIO copy failed — continuing)"
else
    log "  (mc not available in container — skipping MinIO snapshot)"
fi

# ── 3. Config + model artifacts ───────────────────────────────────────────
log "Archiving config + models..."
mkdir -p "${BACKUP_PATH}/data"
for d in vpofa6_v8_data vpofa6_v8_models vpofa6_v8_plans; do
    if [[ -d "${REPO_ROOT}/${d}" ]]; then
        tar -czf "${BACKUP_PATH}/data/${d}.tar.gz" -C "${REPO_ROOT}" "${d}" 2>/dev/null || \
            log "  (failed to tar ${d})"
    fi
done

# Copy .env (with restrictive perms)
cp "${ENV_FILE}" "${BACKUP_PATH}/.env"
chmod 600 "${BACKUP_PATH}/.env"

# ── 4. Tarball everything ─────────────────────────────────────────────────
log "Creating tarball..."
TARBALL="${BACKUP_DIR}/${BACKUP_NAME}.tar.gz"
tar -czf "${TARBALL}" -C "${BACKUP_DIR}" "${BACKUP_NAME}"
rm -rf "${BACKUP_PATH}"
ok "Tarball: ${TARBALL} ($(du -h "${TARBALL}" | cut -f1))"

# ── 5. Encrypt (optional) ─────────────────────────────────────────────────
ENC_KEY=$(grep '^VPOFA6_BACKUP_ENCRYPTION_KEY=' "${ENV_FILE}" | cut -d= -f2 || echo "")
if [[ -n "${ENC_KEY}" ]]; then
    log "Encrypting with AES-256-CBC..."
    openssl enc -aes-256-cbc -salt -pbkdf2 -pass pass:"${ENC_KEY}" \
        -in "${TARBALL}" -out "${TARBALL}.enc"
    rm "${TARBALL}"
    TARBALL="${TARBALL}.enc"
    ok "Encrypted: ${TARBALL}"
else
    log "  (VPOFA6_BACKUP_ENCRYPTION_KEY unset — backup is unencrypted!)"
fi

# ── 6. Upload to S3 (optional) ────────────────────────────────────────────
if [[ -n "${S3_TARGET}" ]]; then
    log "Uploading to ${S3_TARGET}..."
    if command -v aws >/dev/null 2>&1; then
        aws s3 cp "${TARBALL}" "${S3_TARGET}/$(basename "${TARBALL}")" \
            --sse AES256
        ok "Uploaded to S3"
    else
        die "aws CLI not installed — cannot upload to ${S3_TARGET}"
    fi
fi

# ── 7. Cleanup old local backups (keep last 7) ────────────────────────────
log "Pruning local backups (keeping last 7)..."
ls -1t "${BACKUP_DIR}"/vpofa6-*.tar.gz* 2>/dev/null | tail -n +8 | xargs -r rm
ok "Backup complete: ${TARBALL}"
