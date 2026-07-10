# Security Policy

## Supported versions

vpofa6 is actively developed. Security fixes are applied to the latest
release line (currently v7.x).

## Reporting a vulnerability

If you discover a security vulnerability, please report it responsibly:

1. **DO NOT** open a public GitHub issue.
2. Email the maintainers at `security@vpofa6.example` (replace with real address).
3. Include a clear description of the issue and a reproduction step if possible.
4. We will acknowledge receipt within 48 hours and provide a fix timeline.

## Security model

vpofa6 v7 enforces a layered security model. Every layer must be passed
before real money can be traded.

### Layer 1: Mode gating

The default mode is `research` — no orders, no real money. Live mode requires
BOTH:
- The `--live` CLI flag
- The `VPOFA6_CONFIRM_LIVE_TRADING=yes` environment variable

This two-key confirmation prevents accidental live trading.

### Layer 2: API key permissions

Before starting in live mode, the system verifies (where the exchange API
allows) that the API key lacks withdrawal permission. If the key can
withdraw, the system refuses to start.

**YOU MUST create API keys with TRADE-ONLY permission in the exchange UI.**
The system check is defense-in-depth; it is not a substitute for proper
key hygiene.

### Layer 3: Pre-trade risk checks

Every order — paper or live — passes through `RiskGuard.check_order()`.
This method runs 18+ checks including:
- Kill switch state
- Drawdown breakers (daily, weekly, trailing-30d)
- Gross/net exposure caps
- Per-symbol and per-category exposure caps
- Max leverage, max order notional
- Spread / slippage limits
- Volatility / stale-data / stale-model / exchange-maintenance halts
- Model schema match

If ANY check fails, the order is rejected and the reason is written to
the audit log. **No code path can bypass the risk guard.**

### Layer 4: Model file security

Model files are signed with HMAC-SHA256 and checksummed with SHA-256.
Loading a model verifies both:
- The manifest's checksum matches the actual file (tamper detection)
- The manifest's signature verifies against `VPOFA6_MODEL_SIGNING_KEY`

Unsigned or tampered models are refused. The `VPOFA6_ALLOW_UNSAFE_MODEL_LOAD=yes`
flag bypasses this for development — NEVER use in production.

### Layer 5: Reconciliation

Every 60 seconds (configurable), the system compares its internal position
ledger with the exchange's reported positions. Any mismatch halts trading
immediately and triggers an alert. The system NEVER auto-corrects — manual
review is required.

### Layer 6: Kill switch

The kill switch is always available:
- Manual: `VPOFA6_KILL_SWITCH=yes` env var, or `vpofa6 emergency-flatten`
- Automatic: triggered by drawdown breakers, reconciliation mismatch,
  exchange disconnect (configurable)

When triggered: all open positions are flattened immediately and the
engine stops.

## Secret handling

- **NO SECRET IS EVER STORED IN CODE.** All secrets come from env vars or `.env`.
- **NO SECRET IS EVER LOGGED.** The structlog processor chain redacts
  `api_key`, `api_secret`, `api_passphrase`, `password`, `token`,
  `telegram_bot_token`, `smtp_password`, `webhook_url` from every log line.
- **`.env` is in `.gitignore`.** Never commit secrets.
- **`.env.example` contains only placeholders.**

## File permissions

- Model files and manifests should be readable only by the user running vpofa6.
- The audit log is append-only — set file permissions to prevent modification.
- The ledger (`fills.csv`) is append-only for the same reason.

## Audit trail

Every trade-related event is written to `vpofa6_logs/audit_YYYYMMDD.jsonl`:
- signal generated / approved / rejected
- risk check passed / failed (with reasons)
- order submitted / accepted / filled / cancelled / rejected
- position reconciled / mismatched
- kill switch activated / cleared
- drawdown breaker triggered
- stale data / stale model / model drift detected
- exchange disconnect / reconnect
- emergency flatten
- mode changed

This is the legal record of what the system did and why.

## Threat model

vpofa6 assumes:
- The exchange API is honest (we verify positions via reconciliation).
- The host machine is not compromised (secrets are in env vars, not encrypted at rest).
- The user has set up API keys with TRADE-ONLY permission (we verify where possible).
- The user has not modified the code to bypass safety checks (we cannot prevent this).

vpofa6 does NOT protect against:
- A compromised host (attacker can read env vars / memory)
- A malicious exchange (we trust exchange-reported positions)
- User negligence (creating keys with withdrawal permission)
- Code modifications that bypass the risk guard

## Disclosure policy

- We will acknowledge receipt of vulnerability reports within 48 hours.
- We will provide an estimated fix timeline within 7 days.
- We will credit reporters in the release notes (unless anonymity is requested).
- We will not take legal action against reporters acting in good faith.
