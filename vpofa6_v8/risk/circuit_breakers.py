"""
Circuit Breakers — V8 risk guard (V7's risk manager evolved).

A circuit breaker is a single risk rule that can **halt** or **reject**
a trade. Every breaker exposes:

  * ``name``           — a string identifier (used for audit trails).
  * ``check(...)``     — a method returning ``(allowed: bool, reason: str)``.

The :class:`CircuitBreakerEngine` aggregates all registered breakers
and runs them pre-trade and post-trade, logging every decision to an
in-memory audit trail (which can be persisted by a downstream agent).

V8 breakers (12 total):

  1. DailyLossBreaker               — halt if daily P&L < −2%.
  2. WeeklyLossBreaker              — halt if weekly P&L < −5%.
  3. TrailingDrawdownBreaker        — halt if 30d drawdown > 10%.
  4. ExposureBreaker                — reject if gross exposure > 200%.
  5. NetBiasBreaker                 — reject if |net bias| > 80%.
  6. VaRBreaker                     — reject if 95% 1d VaR > 3% of equity.
  7. CorrelationBreaker             — reject if avg pairwise corr > 70%.
  8. StaleDataBreaker               — reject if data > 60s old.
  9. StaleModelBreaker              — reject if model > 168h old.
 10. VolatilityHaltBreaker          — reject if current vol > 5× median.
 11. MaxPositionsBreaker            — reject if > 10 open positions.
 12. KillSwitch                     — manual + automatic master halt.

References
----------
* Basel Committee on Banking Supervision (1988). *Internationally
  Convergent Capital Measurement and Capital Standards* (Basel I).
* SEC Rule 80B (2012). *Circuit Breakers and Trading Curbles*.
* Greenwald, Kahn, Loudis & Rzeznik (2021). *Risk Management*,
  Courant Institute Lecture Notes.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────
# Base class
# ─────────────────────────────────────────────────────────────────────
class CircuitBreaker:
    """Base class — subclasses override ``check`` and set ``name``."""

    name: str = "base"

    def check(self, *args, **kwargs) -> tuple[bool, str]:
        """Return ``(allowed, reason)``.

        Subclasses MUST override this method. ``allowed=True`` ⇒ the
        breaker permits the trade; ``allowed=False`` ⇒ the breaker
        blocks the trade and ``reason`` explains why.
        """
        raise NotImplementedError

    @staticmethod
    def _ok(reason: str = "OK") -> tuple[bool, str]:
        return True, reason

    @staticmethod
    def _reject(reason: str) -> tuple[bool, str]:
        return False, reason


# ─────────────────────────────────────────────────────────────────────
# Audit-trail entry
# ─────────────────────────────────────────────────────────────────────
@dataclass
class AuditEntry:
    """One row in the circuit-breaker audit trail."""
    timestamp: float = field(default_factory=lambda: time.time())
    breaker: str = ""
    decision: str = ""        # "allow" | "reject"
    reason: str = ""
    context: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "iso_ts": datetime.fromtimestamp(self.timestamp, tz=timezone.utc).isoformat(),
            "breaker": self.breaker,
            "decision": self.decision,
            "reason": self.reason,
            "context": self.context,
        }


# ─────────────────────────────────────────────────────────────────────
# 1. Daily loss breaker
# ─────────────────────────────────────────────────────────────────────
class DailyLossBreaker(CircuitBreaker):
    """Halt trading if realized daily P&L is below the limit."""

    name = "daily_loss"

    def __init__(self, daily_loss_limit: float = 0.02) -> None:
        self.daily_loss_limit = float(daily_loss_limit)

    def check(self, daily_pnl_pct: float, **_: Any) -> tuple[bool, str]:
        if daily_pnl_pct < -self.daily_loss_limit:
            return self._reject(
                f"Daily loss {daily_pnl_pct:.4%} breaches limit "
                f"-{self.daily_loss_limit:.4%}"
            )
        return self._ok()


# ─────────────────────────────────────────────────────────────────────
# 2. Weekly loss breaker
# ─────────────────────────────────────────────────────────────────────
class WeeklyLossBreaker(CircuitBreaker):
    """Halt trading if trailing 7-day P&L is below the limit."""

    name = "weekly_loss"

    def __init__(self, weekly_loss_limit: float = 0.05) -> None:
        self.weekly_loss_limit = float(weekly_loss_limit)

    def check(self, weekly_pnl_pct: float, **_: Any) -> tuple[bool, str]:
        if weekly_pnl_pct < -self.weekly_loss_limit:
            return self._reject(
                f"Weekly loss {weekly_pnl_pct:.4%} breaches limit "
                f"-{self.weekly_loss_limit:.4%}"
            )
        return self._ok()


# ─────────────────────────────────────────────────────────────────────
# 3. Trailing drawdown breaker
# ─────────────────────────────────────────────────────────────────────
class TrailingDrawdownBreaker(CircuitBreaker):
    """Halt if 30-day drawdown exceeds the configured limit."""

    name = "trailing_drawdown"

    def __init__(self, drawdown_limit: float = 0.10) -> None:
        self.drawdown_limit = float(drawdown_limit)

    def check(self, trailing_drawdown_pct: float, **_: Any) -> tuple[bool, str]:
        if trailing_drawdown_pct > self.drawdown_limit:
            return self._reject(
                f"Trailing 30d drawdown {trailing_drawdown_pct:.4%} breaches "
                f"limit {self.drawdown_limit:.4%}"
            )
        return self._ok()


# ─────────────────────────────────────────────────────────────────────
# 4. Exposure breaker
# ─────────────────────────────────────────────────────────────────────
class ExposureBreaker(CircuitBreaker):
    """Reject new entries if gross exposure exceeds the limit."""

    name = "gross_exposure"

    def __init__(self, max_gross_exposure: float = 2.00) -> None:
        self.max_gross_exposure = float(max_gross_exposure)

    def check(self, gross_exposure: float, **_: Any) -> tuple[bool, str]:
        if gross_exposure > self.max_gross_exposure:
            return self._reject(
                f"Gross exposure {gross_exposure:.4f} exceeds limit "
                f"{self.max_gross_exposure:.4f}"
            )
        return self._ok()


# ─────────────────────────────────────────────────────────────────────
# 5. Net bias breaker
# ─────────────────────────────────────────────────────────────────────
class NetBiasBreaker(CircuitBreaker):
    """Reject if |net bias| (long − short) / (long + short) exceeds limit."""

    name = "net_bias"

    def __init__(self, max_net_bias: float = 0.80) -> None:
        self.max_net_bias = float(max_net_bias)

    def check(self, net_bias: float, **_: Any) -> tuple[bool, str]:
        if abs(net_bias) > self.max_net_bias:
            return self._reject(
                f"|Net bias| {abs(net_bias):.4f} exceeds limit "
                f"{self.max_net_bias:.4f}"
            )
        return self._ok()


# ─────────────────────────────────────────────────────────────────────
# 6. VaR breaker
# ─────────────────────────────────────────────────────────────────────
class VaRBreaker(CircuitBreaker):
    """Reject if 95% 1-day portfolio VaR exceeds the limit."""

    name = "var_95"

    def __init__(self, max_var_95: float = 0.03) -> None:
        self.max_var_95 = float(max_var_95)

    def check(self, var_95: float, **_: Any) -> tuple[bool, str]:
        if var_95 > self.max_var_95:
            return self._reject(
                f"1-day 95% VaR {var_95:.4%} exceeds limit "
                f"{self.max_var_95:.4%}"
            )
        return self._ok()


# ─────────────────────────────────────────────────────────────────────
# 7. Correlation breaker
# ─────────────────────────────────────────────────────────────────────
class CorrelationBreaker(CircuitBreaker):
    """Reject new positions if average pairwise correlation is too high."""

    name = "correlation"

    def __init__(self, max_correlation: float = 0.70) -> None:
        self.max_correlation = float(max_correlation)

    def check(self, avg_correlation: float, **_: Any) -> tuple[bool, str]:
        if avg_correlation > self.max_correlation:
            return self._reject(
                f"Average pairwise correlation {avg_correlation:.4f} exceeds "
                f"limit {self.max_correlation:.4f}"
            )
        return self._ok()

    @staticmethod
    def average_correlation(corr_matrix: np.ndarray | pd.DataFrame) -> float:
        """Compute the mean of the off-diagonal correlation entries."""
        if isinstance(corr_matrix, pd.DataFrame):
            c = corr_matrix.to_numpy(dtype=float)
        else:
            c = np.asarray(corr_matrix, dtype=float)
        n = c.shape[0]
        if n < 2:
            return 0.0
        mask = ~np.eye(n, dtype=bool)
        return float(np.mean(np.abs(c[mask])))


# ─────────────────────────────────────────────────────────────────────
# 8. Stale-data breaker
# ─────────────────────────────────────────────────────────────────────
class StaleDataBreaker(CircuitBreaker):
    """Reject if market data is older than the staleness threshold."""

    name = "stale_data"

    def __init__(self, max_age_seconds: float = 60.0) -> None:
        self.max_age_seconds = float(max_age_seconds)

    def check(self, data_age_seconds: float, **_: Any) -> tuple[bool, str]:
        if data_age_seconds > self.max_age_seconds:
            return self._reject(
                f"Market data age {data_age_seconds:.1f}s exceeds "
                f"limit {self.max_age_seconds:.1f}s"
            )
        return self._ok()


# ─────────────────────────────────────────────────────────────────────
# 9. Stale-model breaker
# ─────────────────────────────────────────────────────────────────────
class StaleModelBreaker(CircuitBreaker):
    """Reject if the model has not been retrained within the threshold."""

    name = "stale_model"

    def __init__(self, max_age_hours: float = 168.0) -> None:
        # 168 hours = 7 days (V8 default for production models).
        self.max_age_hours = float(max_age_hours)

    def check(self, model_age_hours: float, **_: Any) -> tuple[bool, str]:
        if model_age_hours > self.max_age_hours:
            return self._reject(
                f"Model age {model_age_hours:.1f}h exceeds limit "
                f"{self.max_age_hours:.1f}h"
            )
        return self._ok()


# ─────────────────────────────────────────────────────────────────────
# 10. Volatility halt breaker
# ─────────────────────────────────────────────────────────────────────
class VolatilityHaltBreaker(CircuitBreaker):
    """Reject if current realized vol is multiple of median (regime change)."""

    name = "volatility_halt"

    def __init__(self, vol_multiple: float = 5.0) -> None:
        self.vol_multiple = float(vol_multiple)

    def check(self, current_vol: float, median_vol: float, **_: Any) -> tuple[bool, str]:
        if median_vol <= 0:
            return self._ok()
        ratio = current_vol / median_vol
        if ratio > self.vol_multiple:
            return self._reject(
                f"Current vol {current_vol:.6f} is {ratio:.1f}× median "
                f"{median_vol:.6f} (limit {self.vol_multiple}×)"
            )
        return self._ok()


# ─────────────────────────────────────────────────────────────────────
# 11. Max-positions breaker
# ─────────────────────────────────────────────────────────────────────
class MaxPositionsBreaker(CircuitBreaker):
    """Reject new entries if the portfolio has too many open positions."""

    name = "max_positions"

    def __init__(self, max_positions: int = 10) -> None:
        self.max_positions = int(max_positions)

    def check(self, n_open_positions: int, **_: Any) -> tuple[bool, str]:
        if n_open_positions >= self.max_positions:
            return self._reject(
                f"Open positions {n_open_positions} >= limit "
                f"{self.max_positions}"
            )
        return self._ok()


# ─────────────────────────────────────────────────────────────────────
# 12. Kill switch
# ─────────────────────────────────────────────────────────────────────
class KillSwitch(CircuitBreaker):
    """Master halt — manual + automatic.

    The kill switch is armed by setting ``self.armed = True``. Once
    armed, every ``check`` call returns ``reject``. The switch is
    typically triggered by:

      * Manual operator command (REST endpoint / button).
      * Automatic risk escalation (e.g. loss limits blown by 2×).
      * Reconciliation disagreement (V7 invariant #4).
    """

    name = "kill_switch"

    def __init__(self, armed: bool = False) -> None:
        self.armed = bool(armed)
        self.reason: str = ""

    def arm(self, reason: str = "manual") -> None:
        self.armed = True
        self.reason = reason
        logger.critical("KILL SWITCH ARMED: %s", reason)

    def disarm(self) -> None:
        self.armed = False
        self.reason = ""
        logger.info("Kill switch disarmed.")

    def check(self, *_, **__) -> tuple[bool, str]:
        if self.armed:
            return self._reject(f"Kill switch armed: {self.reason}")
        return self._ok()


# ─────────────────────────────────────────────────────────────────────
# Engine
# ─────────────────────────────────────────────────────────────────────
class CircuitBreakerEngine:
    """Aggregate and run all V8 circuit breakers.

    Parameters
    ----------
    config : RiskEngineConfig, optional
        If None, defaults from :data:`vpofa6_v8.config.RISK_ENGINE`
        are used to construct the individual breakers.

    Notes
    -----
    Every decision (allow or reject) is logged to :attr:`audit_trail`.
    The trail is bounded by ``max_audit_entries`` (default 10_000)
    and can be flushed to disk by a downstream agent.
    """

    def __init__(self, config=None) -> None:
        if config is None:
            from vpofa6_v8.config import RISK_ENGINE as _cfg
            config = _cfg
        self.config = config
        self.kill_switch = KillSwitch()
        self.breakers: list[CircuitBreaker] = [
            DailyLossBreaker(getattr(config, "daily_loss_limit", 0.02)),
            WeeklyLossBreaker(getattr(config, "weekly_loss_limit", 0.05)),
            TrailingDrawdownBreaker(getattr(config, "trailing_30d_drawdown_limit", 0.10)),
            ExposureBreaker(getattr(config, "max_gross_exposure", 2.00)),
            NetBiasBreaker(getattr(config, "max_net_bias", 0.80)),
            VaRBreaker(getattr(config, "max_var_95", 0.03)),
            CorrelationBreaker(getattr(config, "max_correlation", 0.70)),
            StaleDataBreaker(60.0),
            StaleModelBreaker(168.0),
            VolatilityHaltBreaker(5.0),
            MaxPositionsBreaker(10),
            self.kill_switch,
        ]
        self.audit_trail: list[AuditEntry] = []
        self.max_audit_entries = 10_000

    # ───────────────────────────────────────────────────────────────────
    # Decision API
    # ───────────────────────────────────────────────────────────────────
    def check_pre_trade(
        self,
        signal: Mapping[str, Any] | None = None,
        position: Mapping[str, Any] | None = None,
        portfolio: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> tuple[bool, str]:
        """Run all breakers before submitting a new trade.

        Returns ``(allowed, reason)``. The reason string concatenates
        all failing breakers (semicolon-separated) for full visibility.
        If any breaker rejects, ``allowed=False``.

        The context passed to each breaker is the union of ``kwargs``
        plus values extracted from ``portfolio`` and ``signal``. This
        keeps breaker signatures uniform: every breaker receives the
        full context and picks out only what it needs.
        """
        ctx = self._build_context(signal, position, portfolio, kwargs)
        failures: list[str] = []
        for breaker in self.breakers:
            try:
                allowed, reason = self._run_breaker(breaker, ctx)
            except Exception as exc:  # noqa: BLE001
                logger.exception("Breaker %s raised: %s", breaker.name, exc)
                allowed = False
                reason = f"{breaker.name} raised: {exc}"
                self._audit(breaker.name, False, reason, ctx)
                failures.append(f"{breaker.name}: {reason}")
                continue
            if not allowed:
                failures.append(f"{breaker.name}: {reason}")
        if failures:
            return False, "; ".join(failures)
        return True, "OK"

    def check_post_trade(
        self,
        fill: Mapping[str, Any] | None = None,
        portfolio: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> tuple[bool, str]:
        """Run the post-trade subset of breakers.

        Post-trade we re-evaluate loss, exposure, net-bias, VaR,
        correlation, max-positions, and the kill switch. Pre-trade-only
        breakers (stale-data, stale-model, vol-halt) are skipped.
        """
        ctx = self._build_context(None, fill, portfolio, kwargs)
        post_trade_names = {
            "daily_loss", "weekly_loss", "trailing_drawdown",
            "gross_exposure", "net_bias", "var_95", "correlation",
            "max_positions", "kill_switch",
        }
        failures: list[str] = []
        for breaker in self.breakers:
            if breaker.name not in post_trade_names:
                continue
            try:
                allowed, reason = self._run_breaker(breaker, ctx)
            except Exception as exc:  # noqa: BLE001
                logger.exception("Post-trade breaker %s raised: %s", breaker.name, exc)
                allowed = False
                reason = f"{breaker.name} raised: {exc}"
            if not allowed:
                failures.append(f"{breaker.name}: {reason}")
        if failures:
            return False, "; ".join(failures)
        return True, "OK"

    def status(self) -> dict[str, dict[str, Any]]:
        """Return a per-breaker summary suitable for dashboards.

        Returns
        -------
        dict
            ``{breaker_name: {"armed_or_active": bool, "description": str}}``.
        """
        out: dict[str, dict[str, Any]] = {}
        for b in self.breakers:
            out[b.name] = {
                "active": getattr(b, "armed", False) if isinstance(b, KillSwitch) else True,
                "description": (b.__doc__ or "").strip().splitlines()[0] if b.__doc__ else "",
            }
        return out

    def flush_audit(self) -> list[dict]:
        """Drain and return the audit trail as a list of dicts."""
        records = [entry.as_dict() for entry in self.audit_trail]
        self.audit_trail.clear()
        return records

    # ───────────────────────────────────────────────────────────────────
    # Internals
    # ───────────────────────────────────────────────────────────────────
    def _run_breaker(self, breaker: CircuitBreaker, ctx: dict) -> tuple[bool, str]:
        # Map context keys to breaker.check signature args dynamically.
        # Each breaker's check accepts kwargs by name; we filter to those
        # it accepts via introspection of its signature.
        import inspect

        sig = inspect.signature(breaker.check)
        kwargs: dict[str, Any] = {}
        for pname, param in sig.parameters.items():
            if pname == "self":
                continue
            if param.kind in (inspect.Parameter.VAR_POSITIONAL,
                              inspect.Parameter.VAR_KEYWORD):
                continue
            if pname in ctx:
                kwargs[pname] = ctx[pname]
        allowed, reason = breaker.check(**kwargs)
        self._audit(breaker.name, allowed, reason, ctx)
        return allowed, reason

    def _audit(
        self,
        breaker_name: str,
        allowed: bool,
        reason: str,
        context: dict,
    ) -> None:
        entry = AuditEntry(
            breaker=breaker_name,
            decision="allow" if allowed else "reject",
            reason=reason,
            context=dict(context),
        )
        self.audit_trail.append(entry)
        # Bounded trail.
        if len(self.audit_trail) > self.max_audit_entries:
            self.audit_trail = self.audit_trail[-self.max_audit_entries:]
        if not allowed:
            logger.warning("Breaker %s REJECTED: %s", breaker_name, reason)

    @staticmethod
    def _build_context(
        signal: Mapping[str, Any] | None,
        position: Mapping[str, Any] | None,
        portfolio: Mapping[str, Any] | None,
        extra: Mapping[str, Any],
    ) -> dict:
        ctx: dict = {}
        for src in (signal, position, portfolio):
            if src:
                for k, v in src.items():
                    if isinstance(v, (int, float, str, bool)) or v is None:
                        ctx[k] = v
                    elif isinstance(v, (list, tuple)):
                        ctx[k] = list(v)
                    elif isinstance(v, Mapping):
                        # Don't splat nested mappings — keep as-is.
                        ctx[k] = dict(v)
        for k, v in extra.items():
            ctx[k] = v
        return ctx
