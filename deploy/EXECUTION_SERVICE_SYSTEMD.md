# Execution service with systemd

This directory contains a systemd unit and installer for `execution_service.py`.
The service defaults to paper mode and binds to `127.0.0.1:8787`. The application supports paper mode and Binance USDⓈ-M testnet only; live-money mode is not implemented.

## Install

From the project root on an Ubuntu host:

```bash
sudo ./deploy/install-execution-service.sh
sudoedit /etc/vpofa/execution.env
sudo systemctl start vpofa-execution
sudo systemctl status vpofa-execution
```

The installer creates `/opt/vpofa`, a system user named `vpofa`, a Python virtual environment, and `/etc/vpofa/execution.env` with permissions `0600`.

## Configuration

Start with:

```dotenv
VPOFA_EXEC_MODE=paper
VPOFA_EXEC_HOST=127.0.0.1
VPOFA_EXEC_PORT=8787
VPOFA_EXEC_TOKEN=<long-random-client-token>
VPOFA_EXEC_ADMIN_TOKEN=<separate-long-random-admin-token>
```

For Binance USDⓈ-M testnet, after validating paper mode, set `VPOFA_EXEC_MODE=testnet`, `VPOFA_EXEC_APPROVE_TESTNET=YES`, and provide testnet-only `VPOFA_API_KEY` and `VPOFA_API_SECRET`. Never place live exchange credentials in this file.

Review the hard limits before startup: maximum risk, position notional, open positions, daily loss, price deviation, order rate, and allowed symbols.

## Operations

```bash
sudo systemctl enable vpofa-execution
sudo systemctl start vpofa-execution
sudo systemctl restart vpofa-execution
sudo systemctl stop vpofa-execution
sudo journalctl -u vpofa-execution -f
curl http://127.0.0.1:8787/health
```

The expected health response in paper mode is similar to:

```json
{"status":"ok","mode":"paper","halted":false}
```

Keep the service bound to localhost unless it is placed behind an authenticated, TLS-terminating reverse proxy. The HTTP API token is required for protected operations; the separate admin token is required for kill-switch unlock operations.
