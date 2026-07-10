"""
vpofa6.alerts.notifier — multi-channel alert dispatcher.

Routes alert events to whichever channel(s) the user has configured:
  - Telegram bot
  - Discord webhook
  - Slack webhook
  - Email (SMTP)

All channels are OPTIONAL — if no credentials are set, alerts are logged
but not sent. This keeps the system usable in research/paper modes
without forcing alert configuration.

Every alert is sent asynchronously (via httpx) so a slow Telegram API
never blocks the trading loop. Failures are logged but don't propagate.
"""
from __future__ import annotations

import asyncio
import json
import logging
import smtplib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.mime.text import MIMEText
from typing import Any

from ..observability.logging import get_logger
from ..settings import get_settings

log = get_logger("vpofa6.alerts")


# ─────────────────────────────────────────────────────────────────────────────
# Alert severity
# ─────────────────────────────────────────────────────────────────────────────

class AlertSeverity:
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


@dataclass
class Alert:
    """One alert event to dispatch."""
    event: str
    title: str
    message: str
    severity: str = AlertSeverity.INFO
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event": self.event,
            "title": self.title,
            "message": self.message,
            "severity": self.severity,
            "timestamp": self.timestamp.isoformat(),
            "details": self.details,
        }

    def format_text(self) -> str:
        """Plain-text format for email / log."""
        return (
            f"[{self.severity.upper()}] {self.title}\n"
            f"Event: {self.event}\n"
            f"Time:  {self.timestamp.isoformat()}\n"
            f"\n{self.message}\n"
            f"\nDetails: {json.dumps(self.details, default=str)}"
        )

    def format_telegram(self) -> str:
        """Telegram-friendly markdown."""
        emoji = {"info": "ℹ️", "warning": "⚠️", "critical": "🚨"}.get(self.severity, "•")
        return (
            f"{emoji} *{self.title}*\n"
            f"\n"
            f"`{self.event}` · {self.timestamp.strftime('%Y-%m-%d %H:%M UTC')}\n"
            f"\n"
            f"{self.message}\n"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Channel senders
# ─────────────────────────────────────────────────────────────────────────────

async def send_telegram(alert: Alert, bot_token: str, chat_id: str) -> bool:
    """Send via Telegram bot API."""
    try:
        import httpx
    except ImportError:
        log.warning("httpx not installed — cannot send Telegram alert")
        return False
    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    payload = {"chat_id": chat_id, "text": alert.format_telegram(), "parse_mode": "Markdown"}
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.post(url, json=payload)
            if r.status_code != 200:
                log.warning("telegram send failed: %s %s", r.status_code, r.text[:200])
                return False
        return True
    except Exception as exc:
        log.warning("telegram send error: %s", exc)
        return False


async def send_discord(alert: Alert, webhook_url: str) -> bool:
    """Send via Discord webhook."""
    try:
        import httpx
    except ImportError:
        return False
    color = {"info": 0x3498DB, "warning": 0xF1C40F, "critical": 0xE74C3C}.get(
        alert.severity, 0x95A5A6
    )
    payload = {
        "embeds": [{
            "title": alert.title,
            "description": alert.message,
            "color": color,
            "timestamp": alert.timestamp.isoformat(),
            "fields": [
                {"name": "event", "value": f"`{alert.event}`", "inline": True},
            ],
        }],
    }
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.post(webhook_url, json=payload)
            if r.status_code not in (200, 204):
                log.warning("discord send failed: %s %s", r.status_code, r.text[:200])
                return False
        return True
    except Exception as exc:
        log.warning("discord send error: %s", exc)
        return False


async def send_slack(alert: Alert, webhook_url: str) -> bool:
    """Send via Slack incoming webhook."""
    try:
        import httpx
    except ImportError:
        return False
    color = {"info": "#3498DB", "warning": "#F1C40F", "critical": "#E74C3C"}.get(
        alert.severity, "#95A5A6"
    )
    payload = {
        "attachments": [{
            "title": alert.title,
            "text": alert.message,
            "color": color,
            "ts": int(alert.timestamp.timestamp()),
            "fields": [
                {"title": "event", "value": alert.event, "short": True},
            ],
        }],
    }
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.post(webhook_url, json=payload)
            if r.status_code != 200:
                log.warning("slack send failed: %s", r.status_code)
                return False
        return True
    except Exception as exc:
        log.warning("slack send error: %s", exc)
        return False


def send_email(alert: Alert, host: str, port: int, user: str, password: str,
               from_: str, to: str) -> bool:
    """Send via SMTP. Synchronous (called from a thread)."""
    msg = MIMEText(alert.format_text())
    msg["Subject"] = f"[{alert.severity.upper()}] {alert.title}"
    msg["From"] = from_
    msg["To"] = to
    try:
        with smtplib.SMTP(host, port, timeout=10.0) as s:
            s.starttls()
            if user and password:
                s.login(user, password)
            s.sendmail(from_, [to], msg.as_string())
        return True
    except Exception as exc:
        log.warning("email send error: %s", exc)
        return False


# ─────────────────────────────────────────────────────────────────────────────
# Alert dispatcher
# ─────────────────────────────────────────────────────────────────────────────

class AlertDispatcher:
    """Routes alerts to every configured channel. Failures don't propagate."""

    def __init__(self):
        s = get_settings()
        self.has_telegram = bool(
            s.telegram_bot_token.get_secret_value() and s.telegram_chat_id
        )
        self.has_discord = bool(s.discord_webhook_url.get_secret_value())
        self.has_slack = bool(s.slack_webhook_url.get_secret_value())
        self.has_email = bool(
            s.smtp_host and s.alert_email_to and s.alert_email_from
        )

    async def dispatch(self, alert: Alert) -> dict[str, bool]:
        """Send alert to all configured channels. Returns {channel: success}."""
        s = get_settings()
        results: dict[str, bool] = {}
        if not (self.has_telegram or self.has_discord or self.has_slack or self.has_email):
            log.info("no alert channels configured — logging only: %s", alert.title)
            return results

        if self.has_telegram:
            results["telegram"] = await send_telegram(
                alert,
                s.telegram_bot_token.get_secret_value(),
                s.telegram_chat_id,
            )
        if self.has_discord:
            results["discord"] = await send_discord(
                alert, s.discord_webhook_url.get_secret_value(),
            )
        if self.has_slack:
            results["slack"] = await send_slack(
                alert, s.slack_webhook_url.get_secret_value(),
            )
        if self.has_email:
            # Run SMTP in a thread to avoid blocking the event loop
            loop = asyncio.get_event_loop()
            results["email"] = await loop.run_in_executor(
                None,
                send_email,
                alert,
                s.smtp_host, s.smtp_port,
                s.smtp_user, s.smtp_password.get_secret_value(),
                s.alert_email_from, s.alert_email_to,
            )
        return results


# ─────────────────────────────────────────────────────────────────────────────
# Convenience constructors for common alert events
# ─────────────────────────────────────────────────────────────────────────────

def alert_signal_approved(symbol: str, direction: str, ml_score: float,
                          size_frac: float) -> Alert:
    return Alert(
        event="signal_approved",
        title=f"Signal approved: {symbol} {direction}",
        message=(
            f"Symbol: {symbol}\n"
            f"Direction: {direction}\n"
            f"ML score: {ml_score:.3f}\n"
            f"Size: {size_frac:.4f} of equity"
        ),
        severity=AlertSeverity.INFO,
        details={"symbol": symbol, "direction": direction,
                 "ml_score": ml_score, "size_frac": size_frac},
    )


def alert_order_rejected(symbol: str, reason: str) -> Alert:
    return Alert(
        event="order_rejected",
        title=f"Order rejected: {symbol}",
        message=f"Reason: {reason}",
        severity=AlertSeverity.WARNING,
        details={"symbol": symbol, "reason": reason},
    )


def alert_drawdown_breaker(triggered_by: str, current_dd: float, limit: float) -> Alert:
    return Alert(
        event="drawdown_breaker_triggered",
        title=f"Drawdown breaker: {triggered_by}",
        message=(
            f"Current drawdown: {current_dd:.4f}\n"
            f"Limit: {limit:.4f}\n"
            f"Trading halted until manual reset."
        ),
        severity=AlertSeverity.CRITICAL,
        details={"triggered_by": triggered_by, "current_dd": current_dd, "limit": limit},
    )


def alert_kill_switch(reason: str) -> Alert:
    return Alert(
        event="kill_switch_activated",
        title="KILL SWITCH ACTIVATED",
        message=f"Reason: {reason}\nAll trading halted. Manual reset required.",
        severity=AlertSeverity.CRITICAL,
        details={"reason": reason},
    )


def alert_stale_data(symbol: str, age_seconds: float) -> Alert:
    return Alert(
        event="stale_data_detected",
        title=f"Stale data: {symbol}",
        message=f"Last update {age_seconds:.1f}s ago. Signals invalidated.",
        severity=AlertSeverity.WARNING,
        details={"symbol": symbol, "age_seconds": age_seconds},
    )


def alert_model_drift(symbol: str, max_psi: float, feature: str) -> Alert:
    return Alert(
        event="model_drift_detected",
        title=f"Model drift: {symbol}",
        message=f"PSI={max_psi:.3f} on feature {feature}. Retrain recommended.",
        severity=AlertSeverity.WARNING,
        details={"symbol": symbol, "max_psi": max_psi, "feature": feature},
    )


def alert_exchange_disconnect(exchange: str, error: str) -> Alert:
    return Alert(
        event="exchange_disconnect",
        title=f"Exchange disconnect: {exchange}",
        message=f"Error: {error[:200]}",
        severity=AlertSeverity.CRITICAL,
        details={"exchange": exchange, "error": error},
    )


def alert_reconciliation_mismatch(symbol: str, internal: float, exchange: float) -> Alert:
    return Alert(
        event="reconciliation_mismatch",
        title=f"Reconciliation mismatch: {symbol}",
        message=(
            f"Internal size: {internal}\n"
            f"Exchange size: {exchange}\n"
            f"Trading halted until resolved."
        ),
        severity=AlertSeverity.CRITICAL,
        details={"symbol": symbol, "internal": internal, "exchange": exchange},
    )


# ─────────────────────────────────────────────────────────────────────────────
# Singleton dispatcher
# ─────────────────────────────────────────────────────────────────────────────

_dispatcher: AlertDispatcher | None = None


def get_dispatcher() -> AlertDispatcher:
    global _dispatcher
    if _dispatcher is None:
        _dispatcher = AlertDispatcher()
    return _dispatcher


async def dispatch_alert(alert: Alert) -> dict[str, bool]:
    """Send an alert through the singleton dispatcher."""
    return await get_dispatcher().dispatch(alert)
