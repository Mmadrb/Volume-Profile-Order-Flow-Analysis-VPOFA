"""vpofa6.alerts — Telegram / Discord / Slack / email alerting (v7 NEW)."""

from .notifier import (
    Alert, AlertSeverity, AlertDispatcher,
    send_telegram, send_discord, send_slack, send_email,
    dispatch_alert, get_dispatcher,
    alert_signal_approved, alert_order_rejected,
    alert_drawdown_breaker, alert_kill_switch,
    alert_stale_data, alert_model_drift,
    alert_exchange_disconnect, alert_reconciliation_mismatch,
)

__all__ = [
    "Alert", "AlertSeverity", "AlertDispatcher",
    "send_telegram", "send_discord", "send_slack", "send_email",
    "dispatch_alert", "get_dispatcher",
    "alert_signal_approved", "alert_order_rejected",
    "alert_drawdown_breaker", "alert_kill_switch",
    "alert_stale_data", "alert_model_drift",
    "alert_exchange_disconnect", "alert_reconciliation_mismatch",
]
