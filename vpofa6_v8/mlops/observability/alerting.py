"""
Alerting — levelled, deduplicated, multi-channel alert manager.

Provides :class:`AlertManager` with:
  * Four severity levels (INFO, WARNING, CRITICAL, EMERGENCY).
  * Six delivery channels (log, email, telegram, discord, slack, pagerduty),
    all lazy-imported and individually configurable.
  * Predefined alert rules for the most common V8 operational events
    (breaker, drift, performance degradation, stale data, reconciliation
    failure, drawdown, latency spike, broker disconnect).
  * Deduplication + token-bucket rate limiting per alert key.
  * SQLite-backed history table for audit + post-mortem analysis.

Channel credentials are read from environment variables — never passed
in code.  Email/HTTP clients are lazy-imported so missing deps don't
break the manager.
"""
from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Severity levels
# ─────────────────────────────────────────────────────────────────────────────

class AlertLevel:
    """Alert severity levels (constants — not an Enum for JSON-friendliness)."""
    INFO: str = "INFO"
    WARNING: str = "WARNING"
    CRITICAL: str = "CRITICAL"
    EMERGENCY: str = "EMERGENCY"


_SEVERITY_RANK: dict[str, int] = {
    AlertLevel.INFO: 1,
    AlertLevel.WARNING: 2,
    AlertLevel.CRITICAL: 3,
    AlertLevel.EMERGENCY: 4,
}


@dataclass
class Alert:
    """A single alert instance."""

    level: str
    title: str
    message: str
    source: str
    timestamp: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    alert_key: str = ""
    dedup_count: int = 1

    def __post_init__(self) -> None:
        if not self.timestamp:
            self.timestamp = datetime.now(timezone.utc).isoformat()
        if not self.alert_key:
            # Stable dedup key — same title+source collapses to one alert
            self.alert_key = f"{self.level}:{self.source}:{self.title}"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ─────────────────────────────────────────────────────────────────────────────
# Predefined alert rules (name → default level + message template).
# ─────────────────────────────────────────────────────────────────────────────

PREDEFINED_RULES: dict[str, dict[str, Any]] = {
    "breaker_triggered": {
        "level": AlertLevel.CRITICAL,
        "title": "Circuit breaker triggered",
        "message": "Circuit breaker {breaker_name} triggered on {symbol}. Reason: {reason}",
        "source": "risk_engine",
    },
    "model_drift_detected": {
        "level": AlertLevel.WARNING,
        "title": "Model drift detected",
        "message": "Model {model_id} drift PSI={psi:.3f} (threshold={threshold})",
        "source": "drift_monitor",
    },
    "model_performance_degraded": {
        "level": AlertLevel.WARNING,
        "title": "Model performance degraded",
        "message": "Model {model_id} OOS Sharpe={sharpe:.2f} (threshold={threshold})",
        "source": "performance_monitor",
    },
    "data_stale": {
        "level": AlertLevel.WARNING,
        "title": "Data stale",
        "message": "Feature {feature} last updated {age_seconds}s ago (limit={max_age}s)",
        "source": "feature_store",
    },
    "reconciliation_failed": {
        "level": AlertLevel.EMERGENCY,
        "title": "Reconciliation failed",
        "message": "Reconciliation failed for {venue}: {details}",
        "source": "reconciliation",
    },
    "drawdown_threshold_breached": {
        "level": AlertLevel.CRITICAL,
        "title": "Drawdown threshold breached",
        "message": "Drawdown {drawdown:.2%} exceeds threshold {threshold:.2%}",
        "source": "risk_engine",
    },
    "latency_spike": {
        "level": AlertLevel.WARNING,
        "title": "Latency spike",
        "message": "{metric} p99={p99_ms:.0f}ms (threshold={threshold_ms}ms) on {venue}",
        "source": "execution_engine",
    },
    "broker_disconnect": {
        "level": AlertLevel.CRITICAL,
        "title": "Broker disconnected",
        "message": "Broker {venue} disconnected: {details}",
        "source": "execution_engine",
    },
}


# ─────────────────────────────────────────────────────────────────────────────
# Token-bucket rate limiter (per alert_key).
# ─────────────────────────────────────────────────────────────────────────────

class _TokenBucket:
    """Simple token-bucket rate limiter."""

    def __init__(self, rate: float, burst: int) -> None:
        self.rate: float = rate
        self.burst: int = burst
        self.tokens: float = float(burst)
        self.last: float = time.monotonic()
        self._lock: threading.Lock = threading.Lock()

    def consume(self, n: float = 1.0) -> bool:
        with self._lock:
            now = time.monotonic()
            self.tokens = min(self.burst, self.tokens + (now - self.last) * self.rate)
            self.last = now
            if self.tokens >= n:
                self.tokens -= n
                return True
            return False


# ─────────────────────────────────────────────────────────────────────────────
# AlertManager
# ─────────────────────────────────────────────────────────────────────────────

class AlertManager:
    """
    Levelled, deduplicating, multi-channel alert manager.

    Parameters
    ----------
    history_db
        SQLite path for alert history.  ``None`` ⇒ in-memory.
    default_channels
        Channels every alert goes to (default: ``("log",)``).
    rate_per_minute
        Maximum alerts per (alert_key, channel) per minute.  Default 5.
    burst
        Token-bucket burst size.  Default 10.
    """

    CHANNELS: tuple[str, ...] = (
        "log", "email", "telegram", "discord", "slack", "pagerduty",
    )

    def __init__(
        self,
        history_db: Optional[Path | str] = None,
        default_channels: tuple[str, ...] = ("log",),
        rate_per_minute: float = 5.0,
        burst: int = 10,
    ) -> None:
        self.default_channels: tuple[str, ...] = tuple(
            c for c in default_channels if c in self.CHANNELS
        )
        self._rate: float = rate_per_minute / 60.0  # per second
        self._burst: int = burst
        self._buckets: dict[tuple[str, str], _TokenBucket] = defaultdict(
            lambda: _TokenBucket(self._rate, self._burst)
        )
        self._dedup_window: dict[str, deque[float]] = defaultdict(deque)
        self._dedup_ttl_seconds: float = 300.0  # 5 minutes
        self._lock: threading.Lock = threading.Lock()
        self._db_path: Optional[str] = str(history_db) if history_db else None
        self._init_db()
        self._channel_handlers: dict[str, Callable[[Alert], bool]] = {
            "log": self._send_log,
            "email": self._send_email,
            "telegram": self._send_telegram,
            "discord": self._send_discord,
            "slack": self._send_slack,
            "pagerduty": self._send_pagerduty,
        }
        logger.info(
            "AlertManager initialised (channels=%s, rate=%.1f/min, db=%s)",
            self.default_channels, rate_per_minute, self._db_path or "<memory>",
        )

    # ── history DB ─────────────────────────────────────────────────────────
    def _init_db(self) -> None:
        if not self._db_path:
            return
        try:
            conn = sqlite3.connect(self._db_path, check_same_thread=False)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts TEXT NOT NULL,
                    level TEXT NOT NULL,
                    title TEXT NOT NULL,
                    message TEXT,
                    source TEXT,
                    alert_key TEXT,
                    dedup_count INTEGER DEFAULT 1,
                    channels TEXT,
                    metadata TEXT
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_alerts_ts ON alerts(ts)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_alerts_key ON alerts(alert_key)")
            conn.commit()
            conn.close()
        except sqlite3.Error as exc:
            logger.error("failed to initialise alert history DB: %s", exc)
            self._db_path = None

    def _persist(self, alert: Alert, channels: tuple[str, ...]) -> None:
        if not self._db_path:
            return
        try:
            conn = sqlite3.connect(self._db_path, check_same_thread=False)
            conn.execute(
                "INSERT INTO alerts (ts, level, title, message, source, alert_key, "
                "dedup_count, channels, metadata) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    alert.timestamp,
                    alert.level,
                    alert.title,
                    alert.message,
                    alert.source,
                    alert.alert_key,
                    alert.dedup_count,
                    ",".join(channels),
                    json.dumps(alert.metadata, default=str),
                ),
            )
            conn.commit()
            conn.close()
        except sqlite3.Error:
            logger.exception("failed to persist alert to history DB")

    # ── public API ─────────────────────────────────────────────────────────
    def raise_alert(
        self,
        level: str,
        title: str,
        message: str,
        source: str,
        channels: Optional[tuple[str, ...]] = None,
        **metadata: Any,
    ) -> Optional[Alert]:
        """
        Raise an alert.

        Returns the :class:`Alert` if it was dispatched (after dedup +
        rate-limiting), else ``None``.
        """
        if level not in _SEVERITY_RANK:
            logger.warning("unknown alert level %s — defaulting to INFO", level)
            level = AlertLevel.INFO

        alert = Alert(
            level=level,
            title=title,
            message=message,
            source=source,
            metadata=metadata,
        )

        # Dedup: collapse repeated alerts within the window into one
        with self._lock:
            now = time.monotonic()
            dq = self._dedup_window[alert.alert_key]
            # Drop expired entries
            while dq and now - dq[0] > self._dedup_ttl_seconds:
                dq.popleft()
            if dq:
                # Duplicate within the window — increment counter, suppress
                # (but always let EMERGENCY through, just in case).
                if level != AlertLevel.EMERGENCY:
                    logger.debug("suppressed duplicate alert: %s", alert.alert_key)
                    return None
            dq.append(now)

        # Rate-limit per channel
        targets = tuple(channels) if channels else self.default_channels
        dispatched_any = False
        for ch in targets:
            if ch not in self._channel_handlers:
                logger.warning("unknown alert channel: %s", ch)
                continue
            bucket = self._buckets[(alert.alert_key, ch)]
            if not bucket.consume():
                logger.debug("rate-limited alert %s on channel %s", alert.alert_key, ch)
                continue
            try:
                ok = self._channel_handlers[ch](alert)
                if ok:
                    dispatched_any = True
            except Exception:
                logger.exception("alert channel %s failed for %s", ch, alert.alert_key)

        if dispatched_any:
            self._persist(alert, targets)
            return alert
        return None

    def raise_predefined(self, rule_name: str, **fields: Any) -> Optional[Alert]:
        """
        Raise an alert using one of :data:`PREDEFINED_RULES`.

        ``fields`` are substituted into the message template via
        :meth:`str.format_map`.  Missing fields default to ``"?"``.
        """
        rule = PREDEFINED_RULES.get(rule_name)
        if rule is None:
            logger.error("no predefined alert rule named %s", rule_name)
            return None
        # Safe format: missing fields become '?'
        class _SafeDict(dict):
            def __missing__(self, key: str) -> str:  # type: ignore[override]
                return "?"

        try:
            message = rule["message"].format_map(_SafeDict(fields))
        except Exception:
            message = rule["message"]
        return self.raise_alert(
            level=rule["level"],
            title=rule["title"],
            message=message,
            source=fields.get("source", rule["source"]),
            **{k: v for k, v in fields.items() if k != "source"},
        )

    # ── history query ──────────────────────────────────────────────────────
    def recent_alerts(self, limit: int = 100) -> list[dict[str, Any]]:
        """Return the most recent ``limit`` alerts from the history DB."""
        if not self._db_path:
            return []
        try:
            conn = sqlite3.connect(self._db_path, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM alerts ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            conn.close()
            return [dict(r) for r in rows]
        except sqlite3.Error:
            logger.exception("failed to query alert history")
            return []

    # ── channel implementations ────────────────────────────────────────────
    def _send_log(self, alert: Alert) -> bool:
        level_map = {
            AlertLevel.INFO: logging.INFO,
            AlertLevel.WARNING: logging.WARNING,
            AlertLevel.CRITICAL: logging.CRITICAL,
            AlertLevel.EMERGENCY: logging.CRITICAL,
        }
        logger.log(
            level_map.get(alert.level, logging.INFO),
            "ALERT [%s] %s: %s (source=%s, meta=%s)",
            alert.level,
            alert.title,
            alert.message,
            alert.source,
            alert.metadata,
        )
        return True

    def _send_email(self, alert: Alert) -> bool:
        """Send an email alert (lazy-import smtplib)."""
        host = os.environ.get("VPOFA6_SMTP_HOST")
        if not host:
            logger.debug("email alert skipped — VPOFA6_SMTP_HOST unset")
            return False
        try:
            import smtplib
            from email.mime.text import MIMEText

            port = int(os.environ.get("VPOFA6_SMTP_PORT", "587"))
            user = os.environ.get("VPOFA6_SMTP_USER", "")
            password = os.environ.get("VPOFA6_SMTP_PASSWORD", "")
            from_addr = os.environ.get("VPOFA6_ALERT_FROM", user)
            to_addr = os.environ.get("VPOFA6_ALERT_TO", "")
            if not to_addr:
                return False

            subject = f"[VPOFA6 {alert.level}] {alert.title}"
            body = (
                f"Alert: {alert.title}\n"
                f"Level: {alert.level}\n"
                f"Source: {alert.source}\n"
                f"Time: {alert.timestamp}\n"
                f"Message: {alert.message}\n"
                f"Metadata: {json.dumps(alert.metadata, default=str)}\n"
            )
            msg = MIMEText(body)
            msg["Subject"] = subject
            msg["From"] = from_addr
            msg["To"] = to_addr

            with smtplib.SMTP(host, port) as srv:
                if user and password:
                    srv.starttls()
                    srv.login(user, password)
                srv.sendmail(from_addr, [to_addr], msg.as_string())
            return True
        except Exception:
            logger.exception("email alert failed")
            return False

    def _send_telegram(self, alert: Alert) -> bool:
        """Send a Telegram alert (lazy-import urllib)."""
        token = os.environ.get("VPOFA6_TELEGRAM_BOT_TOKEN")
        chat_id = os.environ.get("VPOFA6_TELEGRAM_CHAT_ID")
        if not token or not chat_id:
            return False
        try:
            import urllib.request
            import urllib.parse

            text = (
                f"*[{alert.level}] {alert.title}*\n"
                f"_{alert.source}_\n\n"
                f"{alert.message}\n\n"
                f"`{json.dumps(alert.metadata, default=str)}`"
            )
            url = (
                f"https://api.telegram.org/bot{token}/sendMessage?"
                + urllib.parse.urlencode({
                    "chat_id": chat_id,
                    "text": text,
                    "parse_mode": "Markdown",
                })
            )
            req = urllib.request.Request(url)
            urllib.request.urlopen(req, timeout=5)
            return True
        except Exception:
            logger.exception("telegram alert failed")
            return False

    def _send_discord(self, alert: Alert) -> bool:
        """Send a Discord webhook alert."""
        webhook = os.environ.get("VPOFA6_DISCORD_WEBHOOK")
        if not webhook:
            return False
        try:
            import urllib.request
            import json as _json

            color = {
                AlertLevel.INFO: 0x3498DB,
                AlertLevel.WARNING: 0xF1C40F,
                AlertLevel.CRITICAL: 0xE74C3C,
                AlertLevel.EMERGENCY: 0x8B0000,
            }.get(alert.level, 0x95A5A6)
            payload = {
                "embeds": [{
                    "title": alert.title,
                    "description": alert.message,
                    "color": color,
                    "fields": [
                        {"name": "Level", "value": alert.level, "inline": True},
                        {"name": "Source", "value": alert.source, "inline": True},
                        {"name": "Time", "value": alert.timestamp, "inline": True},
                    ],
                    "footer": {"text": "VPOFA6 V8 AlertManager"},
                }],
            }
            req = urllib.request.Request(
                webhook,
                data=_json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            urllib.request.urlopen(req, timeout=5)
            return True
        except Exception:
            logger.exception("discord alert failed")
            return False

    def _send_slack(self, alert: Alert) -> bool:
        """Send a Slack webhook alert."""
        webhook = os.environ.get("VPOFA6_SLACK_WEBHOOK")
        if not webhook:
            return False
        try:
            import urllib.request
            import json as _json

            emoji = {
                AlertLevel.INFO: ":information_source:",
                AlertLevel.WARNING: ":warning:",
                AlertLevel.CRITICAL: ":rotating_light:",
                AlertLevel.EMERGENCY: ":fire:",
            }.get(alert.level, ":question:")
            payload = {
                "text": f"{emoji} *[{alert.level}] {alert.title}*\n"
                        f"*Source:* {alert.source}\n"
                        f"*Message:* {alert.message}\n"
                        f"*Time:* {alert.timestamp}",
            }
            req = urllib.request.Request(
                webhook,
                data=_json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            urllib.request.urlopen(req, timeout=5)
            return True
        except Exception:
            logger.exception("slack alert failed")
            return False

    def _send_pagerduty(self, alert: Alert) -> bool:
        """Trigger a PagerDuty event (Events API v2)."""
        key = os.environ.get("VPOFA6_PAGERDUTY_ROUTING_KEY")
        if not key:
            return False
        try:
            import urllib.request
            import json as _json

            severity_map = {
                AlertLevel.INFO: "info",
                AlertLevel.WARNING: "warning",
                AlertLevel.CRITICAL: "critical",
                AlertLevel.EMERGENCY: "critical",
            }
            payload = {
                "routing_key": key,
                "event_action": "trigger",
                "dedup_key": alert.alert_key,
                "payload": {
                    "summary": f"[{alert.level}] {alert.title}",
                    "severity": severity_map.get(alert.level, "warning"),
                    "source": alert.source,
                    "custom_details": {
                        "message": alert.message,
                        "metadata": alert.metadata,
                        "timestamp": alert.timestamp,
                    },
                },
            }
            req = urllib.request.Request(
                "https://events.pagerduty.com/v2/enqueue",
                data=_json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            urllib.request.urlopen(req, timeout=5)
            return True
        except Exception:
            logger.exception("pagerduty alert failed")
            return False


__all__ = [
    "AlertManager",
    "Alert",
    "AlertLevel",
    "PREDEFINED_RULES",
]
