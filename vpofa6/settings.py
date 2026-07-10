"""
vpofa6.settings — runtime configuration from environment variables.

This module is the v7 replacement for hardcoded config paths and secrets.
It uses pydantic-settings to:
  - load all runtime configuration from environment variables / .env file
  - validate types and ranges
  - keep secrets out of code and static config files
  - provide a single typed Settings object the whole system can import

The legacy `vpofa6.config` module still owns STATIC constants (exchange fee
tables, timeframe specs, strategy constants) — those don't change per-run.
This module owns everything that does: paths, mode, API keys, risk limits.

NO SECRET IS EVER LOGGED. The `secret_fields` set below is consulted by the
observability layer to redact secret values from structured logs.
"""
from __future__ import annotations

import os
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class OperatingMode(str, Enum):
    """Operating mode — strictly increasing risk.

    research  : backtests, training, offline analysis. NO network calls
                except optional OHLCV fetch. No orders.
    paper     : live market data + simulated execution. No real orders.
    testnet   : exchange testnet. Real API keys, testnet endpoints, no real money.
    live      : REAL MONEY. Requires --live flag AND
                VPOFA6_CONFIRM_LIVE_TRADING=yes env var.
    """

    RESEARCH = "research"
    PAPER = "paper"
    TESTNET = "testnet"
    LIVE = "live"

    @property
    def is_live(self) -> bool:
        return self == OperatingMode.LIVE

    @property
    def allows_real_orders(self) -> bool:
        return self in (OperatingMode.TESTNET, OperatingMode.LIVE)

    @property
    def needs_api_keys(self) -> bool:
        return self in (OperatingMode.TESTNET, OperatingMode.LIVE)


class LogLevel(str, Enum):
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"


# Fields whose values must NEVER appear in logs / error messages.
SECRET_FIELDS: frozenset[str] = frozenset({
    "api_key", "api_secret", "api_passphrase",
    "telegram_bot_token", "smtp_password",
})


class Settings(BaseSettings):
    """Typed runtime settings loaded from environment variables.

    All fields map 1:1 to VPOFA6_* env vars. Defaults are conservative
    (research mode, no keys, small risk limits).
    """

    model_config = SettingsConfigDict(
        env_prefix="VPOFA6_",
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Mode ──────────────────────────────────────────────────────────────────
    mode: OperatingMode = OperatingMode.RESEARCH
    confirm_live_trading: bool = Field(
        default=False,
        description="Must be True to start in live mode. Second confirmation gate.",
    )
    kill_switch: bool = Field(
        default=False,
        description="Manual kill switch — halts all trading immediately.",
    )

    # ── Logging ───────────────────────────────────────────────────────────────
    log_level: LogLevel = LogLevel.INFO
    log_json: bool = Field(default=True, description="Emit structured JSON logs.")
    log_dir: Path = Field(default=Path("./vpofa6_logs"))

    # ── Directories ───────────────────────────────────────────────────────────
    data_dir: Path = Field(default=Path("./vpofa6_data"))
    model_dir: Path = Field(default=Path("./vpofa6_models"))
    plan_dir: Path = Field(default=Path("./vpofa6_plans"))
    ledger_path: Path = Field(default=Path("./vpofa6_data/fills.csv"))

    # ── Exchange ──────────────────────────────────────────────────────────────
    exchange: str = Field(default="binance")
    api_key: SecretStr = Field(default=SecretStr(""))
    api_secret: SecretStr = Field(default=SecretStr(""))
    api_passphrase: SecretStr = Field(default=SecretStr(""))
    subaccount_id: str = Field(default="")

    # ── Risk limits (override config.RISK defaults) ───────────────────────────
    max_risk_per_trade: float = Field(default=0.01, ge=0.0, le=1.0)
    max_gross_exposure: float = Field(default=2.0, ge=0.0, le=20.0)
    max_net_bias: float = Field(default=0.80, ge=0.0, le=1.0)
    max_var_95: float = Field(default=0.03, ge=0.0, le=1.0)
    daily_loss_limit: float = Field(default=0.02, ge=0.0, le=1.0)
    weekly_loss_limit: float = Field(default=0.05, ge=0.0, le=1.0)
    trailing_30d_drawdown_limit: float = Field(default=0.10, ge=0.0, le=1.0)
    max_open_positions: int = Field(default=10, ge=1, le=200)
    max_order_notional: float = Field(default=50_000.0, gt=0.0)
    max_leverage: float = Field(default=3.0, ge=1.0, le=125.0)
    max_spread: float = Field(default=0.001, ge=0.0, le=0.05)
    max_slippage: float = Field(default=0.002, ge=0.0, le=0.05)
    per_symbol_exposure_cap: float = Field(default=0.30, ge=0.0, le=1.0)
    per_category_exposure_cap: float = Field(default=0.60, ge=0.0, le=2.0)
    stale_data_seconds: int = Field(default=60, ge=1, le=3600)
    stale_model_hours: int = Field(default=168, ge=1, le=24 * 90)

    # ── Model security ────────────────────────────────────────────────────────
    trusted_model_dir: Path = Field(default=Path("./vpofa6_models"))
    allow_unsafe_model_load: bool = Field(default=False)

    # ── Alerts (all optional) ─────────────────────────────────────────────────
    telegram_bot_token: SecretStr = Field(default=SecretStr(""))
    telegram_chat_id: str = Field(default="")
    discord_webhook_url: SecretStr = Field(default=SecretStr(""))
    slack_webhook_url: SecretStr = Field(default=SecretStr(""))
    smtp_host: str = Field(default="")
    smtp_port: int = Field(default=587)
    smtp_user: str = Field(default="")
    smtp_password: SecretStr = Field(default=SecretStr(""))
    alert_email_from: str = Field(default="")
    alert_email_to: str = Field(default="")

    # ── Metrics (Prometheus prep) ─────────────────────────────────────────────
    metrics_port: int = Field(default=9090, ge=1, le=65535)
    metrics_enabled: bool = Field(default=False)

    # ── Validators ────────────────────────────────────────────────────────────
    @field_validator("exchange")
    @classmethod
    def _validate_exchange(cls, v: str) -> str:
        allowed = {"binance", "bybit", "okx", "kucoin"}
        v_lower = v.lower()
        if v_lower not in allowed:
            raise ValueError(f"exchange must be one of {allowed}, got {v!r}")
        return v_lower

    @model_validator(mode="after")
    def _validate_live_mode(self) -> "Settings":
        """Live mode requires explicit confirmation env var."""
        if self.mode == OperatingMode.LIVE and not self.confirm_live_trading:
            raise ValueError(
                "Live mode requires VPOFA6_CONFIRM_LIVE_TRADING=yes. "
                "This is a safety gate — set it only when you are ready to "
                "trade real money with real risk."
            )
        if self.mode == OperatingMode.LIVE and not self.api_key.get_secret_value():
            raise ValueError(
                "Live mode requires VPOFA6_API_KEY to be set."
            )
        if self.mode == OperatingMode.LIVE and not self.api_secret.get_secret_value():
            raise ValueError(
                "Live mode requires VPOFA6_API_SECRET to be set."
            )
        return self

    @model_validator(mode="after")
    def _ensure_directories(self) -> "Settings":
        """Create the working directories if they don't exist."""
        for d in (self.data_dir, self.model_dir, self.plan_dir, self.log_dir):
            d.mkdir(parents=True, exist_ok=True)
        return self

    # ── Helpers ───────────────────────────────────────────────────────────────
    def safe_dict(self) -> dict[str, Any]:
        """Return a dict with secrets redacted — safe to log."""
        out: dict[str, Any] = {}
        for k, v in self.model_dump().items():
            if k in SECRET_FIELDS:
                out[k] = "<redacted>"
            elif isinstance(v, SecretStr):
                out[k] = "<redacted>"
            elif isinstance(v, Path):
                out[k] = str(v)
            else:
                out[k] = v
        return out

    def has_alert_channel(self) -> bool:
        """True if at least one alert channel is configured."""
        return any([
            self.telegram_bot_token.get_secret_value() and self.telegram_chat_id,
            self.discord_webhook_url.get_secret_value(),
            self.slack_webhook_url.get_secret_value(),
            self.smtp_host and self.alert_email_to,
        ])


# ─────────────────────────────────────────────────────────────────────────────
# Singleton access
# ─────────────────────────────────────────────────────────────────────────────

_settings: Settings | None = None


def get_settings(refresh: bool = False) -> Settings:
    """Return the singleton Settings instance.

    Set `refresh=True` to force re-reading env vars (used by tests that
    monkeypatch os.environ between cases).
    """
    global _settings
    if _settings is None or refresh:
        _settings = Settings()
    return _settings


def reset_settings() -> None:
    """Clear the cached Settings — next get_settings() call re-reads env."""
    global _settings
    _settings = None
