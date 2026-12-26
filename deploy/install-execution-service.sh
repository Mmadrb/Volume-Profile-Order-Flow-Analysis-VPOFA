#!/usr/bin/env bash
set -euo pipefail

APP_DIR="${APP_DIR:-/opt/vpofa}"
SERVICE_USER="${SERVICE_USER:-vpofa}"
SERVICE_NAME="${SERVICE_NAME:-vpofa-execution}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_DIR="/etc/vpofa"
ENV_FILE="${ENV_DIR}/execution.env"
UNIT_FILE="/etc/systemd/system/${SERVICE_NAME}.service"

if [[ "${EUID}" -ne 0 ]]; then
  echo "Run as root: sudo $0" >&2
  exit 1
fi

if [[ ! -f "${REPO_DIR}/execution_service.py" ]]; then
  echo "execution_service.py was not found in ${REPO_DIR}" >&2
  exit 1
fi

if ! id "${SERVICE_USER}" >/dev/null 2>&1; then
  useradd --system --home-dir "${APP_DIR}" --shell /usr/sbin/nologin "${SERVICE_USER}"
fi

install -d -o "${SERVICE_USER}" -g "${SERVICE_USER}" -m 0750 "${APP_DIR}" "${APP_DIR}/data"
install -d -m 0750 "${ENV_DIR}"

# Copy the project into the service directory, excluding local credentials, caches, and databases.
tar --exclude='.git' --exclude='.venv' --exclude='data/*' --exclude='*.db' --exclude='*.db-wal' --exclude='*.db-shm' \
  -C "${REPO_DIR}" -cf - . | tar -C "${APP_DIR}" -xf -
chown -R "${SERVICE_USER}:${SERVICE_USER}" "${APP_DIR}"

python3 -m venv "${APP_DIR}/.venv"
"${APP_DIR}/.venv/bin/python" -m pip install --upgrade pip
"${APP_DIR}/.venv/bin/pip" install -r "${APP_DIR}/requirements-dev.txt"

if [[ ! -f "${ENV_FILE}" ]]; then
  install -m 0600 -o root -g root "${REPO_DIR}/deploy/execution.env.example" "${ENV_FILE}"
  echo "Created ${ENV_FILE}; edit its tokens and settings before starting the service."
fi

install -m 0644 "${REPO_DIR}/deploy/vpofa-execution.service" "${UNIT_FILE}"
sed -i "s#^WorkingDirectory=.*#WorkingDirectory=${APP_DIR}#" "${UNIT_FILE}"
sed -i "s#^ExecStart=.*#ExecStart=${APP_DIR}/.venv/bin/python ${APP_DIR}/execution_service.py#" "${UNIT_FILE}"
sed -i "s#^ReadWritePaths=.*#ReadWritePaths=${APP_DIR}/data#" "${UNIT_FILE}"
sed -i "s#^EnvironmentFile=.*#EnvironmentFile=${ENV_FILE}#" "${UNIT_FILE}"

systemctl daemon-reload
systemctl enable "${SERVICE_NAME}"

echo
systemctl --no-pager --full status "${SERVICE_NAME}" || true
echo
cat <<EOF
Installation complete.

1. Edit ${ENV_FILE}.
2. Keep VPOFA_EXEC_MODE=paper for initial validation.
3. For Binance USDⓈ-M testnet only, set:
     VPOFA_EXEC_MODE=testnet
     VPOFA_EXEC_APPROVE_TESTNET=YES
     VPOFA_API_KEY=...
     VPOFA_API_SECRET=...
4. Start and inspect logs:
     systemctl start ${SERVICE_NAME}
     journalctl -u ${SERVICE_NAME} -f
5. Verify locally:
     curl http://127.0.0.1:8787/health

Live-money mode is not supported by this project.
EOF
