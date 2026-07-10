"""Tests for vpofa6.settings — pydantic-settings env-var configuration."""
from __future__ import annotations

import os
import pytest

from vpofa6.settings import (
    Settings, OperatingMode, LogLevel, get_settings, reset_settings,
    SECRET_FIELDS,
)


@pytest.fixture(autouse=True)
def _reset():
    # Clean env vars before each test
    for key in list(os.environ.keys()):
        if key.startswith("VPOFA6_"):
            del os.environ[key]
    reset_settings()
    yield
    for key in list(os.environ.keys()):
        if key.startswith("VPOFA6_"):
            del os.environ[key]
    reset_settings()


def test_default_settings_research_mode():
    """Default mode is research — the safest mode."""
    s = Settings()
    assert s.mode == OperatingMode.RESEARCH
    assert s.exchange == "binance"
    assert s.log_level == LogLevel.INFO


def test_live_mode_requires_confirmation():
    """Live mode without confirm_live_trading=True must raise."""
    os.environ["VPOFA6_MODE"] = "live"
    # confirm_live_trading not set → should fail
    with pytest.raises(Exception, match="CONFIRM_LIVE_TRADING"):
        Settings()


def test_live_mode_requires_api_key():
    """Live mode with confirmation but no API key must raise."""
    os.environ["VPOFA6_MODE"] = "live"
    os.environ["VPOFA6_CONFIRM_LIVE_TRADING"] = "yes"
    with pytest.raises(Exception, match="API_KEY"):
        Settings()


def test_live_mode_with_full_config():
    """Live mode with all required fields should construct."""
    os.environ["VPOFA6_MODE"] = "live"
    os.environ["VPOFA6_CONFIRM_LIVE_TRADING"] = "yes"
    os.environ["VPOFA6_API_KEY"] = "test-key"
    os.environ["VPOFA6_API_SECRET"] = "test-secret"
    s = Settings()
    assert s.mode == OperatingMode.LIVE
    assert s.confirm_live_trading is True


def test_paper_mode_does_not_require_api_keys():
    os.environ["VPOFA6_MODE"] = "paper"
    s = Settings()
    assert s.mode == OperatingMode.PAPER


def test_invalid_exchange_rejected():
    os.environ["VPOFA6_EXCHANGE"] = "ftx"
    with pytest.raises(Exception):
        Settings()


def test_risk_limits_loaded_from_env():
    os.environ["VPOFA6_MAX_RISK_PER_TRADE"] = "0.02"
    os.environ["VPOFA6_MAX_GROSS_EXPOSURE"] = "3.0"
    os.environ["VPOFA6_DAILY_LOSS_LIMIT"] = "0.03"
    s = Settings()
    assert s.max_risk_per_trade == 0.02
    assert s.max_gross_exposure == 3.0
    assert s.daily_loss_limit == 0.03


def test_risk_limit_validation_rejects_out_of_range():
    """max_risk_per_trade must be in [0, 1]."""
    os.environ["VPOFA6_MAX_RISK_PER_TRADE"] = "5.0"
    with pytest.raises(Exception):
        Settings()


def test_safe_dict_redacts_secrets():
    """safe_dict should redact all secret fields."""
    os.environ["VPOFA6_API_KEY"] = "my-secret-key"
    os.environ["VPOFA6_API_SECRET"] = "my-secret-secret"
    os.environ["VPOFA6_MODE"] = "paper"
    s = Settings()
    d = s.safe_dict()
    assert d["api_key"] == "<redacted>"
    assert d["api_secret"] == "<redacted>"
    # Non-secret fields are visible
    assert d["mode"] == "paper"


def test_secret_fields_constant_includes_known_secrets():
    """SECRET_FIELDS must include every known secret field."""
    assert "api_key" in SECRET_FIELDS
    assert "api_secret" in SECRET_FIELDS
    assert "api_passphrase" in SECRET_FIELDS
    assert "telegram_bot_token" in SECRET_FIELDS
    assert "smtp_password" in SECRET_FIELDS


def test_has_alert_channel_false_when_none_configured():
    s = Settings()
    assert not s.has_alert_channel()


def test_has_alert_channel_true_when_telegram_configured():
    os.environ["VPOFA6_TELEGRAM_BOT_TOKEN"] = "123:abc"
    os.environ["VPOFA6_TELEGRAM_CHAT_ID"] = "@test"
    s = Settings()
    assert s.has_alert_channel()


def test_get_settings_caches_singleton():
    """get_settings returns the same instance until reset."""
    s1 = get_settings()
    s2 = get_settings()
    assert s1 is s2
    reset_settings()
    s3 = get_settings()
    assert s3 is not s1


def test_operating_mode_properties():
    """OperatingMode enum has correct is_live / allows_real_orders."""
    assert OperatingMode.LIVE.is_live
    assert not OperatingMode.PAPER.is_live
    assert not OperatingMode.RESEARCH.allows_real_orders
    assert OperatingMode.TESTNET.allows_real_orders
    assert OperatingMode.LIVE.allows_real_orders
    assert OperatingMode.LIVE.needs_api_keys
    assert not OperatingMode.RESEARCH.needs_api_keys
