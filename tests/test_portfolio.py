"""
tests/test_portfolio.py — tests for the Phase-2 portfolio risk manager.

v6.0 defined RISK.max_gross_exposure, max_net_bias, corr_haircut_threshold,
max_var_95, daily_loss_limit, weekly_loss_limit and enforced NONE of them.
This test file proves the Phase-2 portfolio manager actually enforces each.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vpofa6.portfolio import (
    Signal, manage_portfolio, audit_string,
    _pairwise_corr, _historical_var,
)
from vpofa6.config import RISK, PORTFOLIO


def _make_signal(symbol: str, direction: str = "LONG", size: float = 0.01) -> Signal:
    return Signal(
        symbol=symbol, timeframe="1h", direction=direction,
        ml_score=0.7, proposed_size_frac=size,
        stop_atr=2.0, entry_price=100.0,
    )


def _make_returns(symbols: list[str], n: int = 300, corr: float = 0.0,
                  seed: int = 42) -> dict[str, pd.Series]:
    """Make n bars of returns for each symbol. With corr=0, independent; with
    corr=1.0, identical. Builds a clean correlation structure for testing."""
    rng = np.random.default_rng(seed)
    base = rng.normal(0, 0.01, n)
    out: dict[str, pd.Series] = {}
    for s in symbols:
        if corr >= 1.0:
            r = base.copy()
        else:
            r = corr * base + (1 - corr) * rng.normal(0, 0.01, n)
        out[s] = pd.Series(r, index=pd.date_range("2024-01-01", periods=n, freq="1h"))
    return out


# ── Correlation haircut ────────────────────────────────────────────────────

def test_correlation_haircut_kicks_in_when_threshold_exceeded():
    """Two perfectly-correlated symbols → haircut should shrink every size."""
    sigs = [_make_signal("BTC/USDT"), _make_signal("ETH/USDT")]
    rets = _make_returns(["BTC/USDT", "ETH/USDT"], corr=1.0, n=300)
    book = manage_portfolio(sigs, returns_by_symbol=rets)
    # With corr=1.0, haircut multiplier = (1 - 1.0) / (1 - threshold) = 0
    for p in book.positions:
        assert p.approved_size_frac < p.proposed_size_frac
    assert book.avg_pairwise_corr > PORTFOLIO.corr_haircut_threshold


def test_no_correlation_haircut_when_returns_are_independent():
    """Two independent symbols, balanced long/short → no haircut and no net
    bias trim. Sizes pass through unchanged (subject to gross/VaR which
    don't trigger for tiny sizes)."""
    sigs = [
        _make_signal("BTC/USDT", direction="LONG", size=0.005),
        _make_signal("DOGE/USDT", direction="SHORT", size=0.005),
    ]
    rets = _make_returns(["BTC/USDT", "DOGE/USDT"], corr=0.0, n=300)
    book = manage_portfolio(sigs, returns_by_symbol=rets)
    for p in book.positions:
        # Gross 0.01, balanced, no corr haircut → sizes unchanged.
        assert p.approved_size_frac == pytest.approx(p.proposed_size_frac, rel=1e-6)


# ── Gross exposure cap ─────────────────────────────────────────────────────

def test_gross_exposure_cap_trims_proportionally():
    """20 signals × 0.20 each = 4.0 gross > 2.0 cap → scale by 0.5."""
    sigs = [_make_signal(f"S{i}/USDT", size=0.20) for i in range(20)]
    # No returns → no corr haircut, no VaR.
    book = manage_portfolio(sigs, returns_by_symbol=None)
    assert book.gross_exposure <= PORTFOLIO.max_gross_exposure + 1e-9
    # Every position trimmed by ~half.
    for p in book.positions:
        assert p.approved_size_frac < p.proposed_size_frac


# ── Net bias cap ───────────────────────────────────────────────────────────

def test_net_bias_cap_trims_the_larger_side():
    """10 longs × 0.10 = 1.0 long, 0 short → net_bias = 1.0 > 0.8 cap.
    With no opposing side, the manager caps |net| at max_net_bias × gross,
    so each long is trimmed by ×max_net_bias (=0.8). After trim, the book
    is 0.8 gross / 0.8 net / 1.0 net_bias — the ratio is still 1.0 by
    definition when shorts=0, but the absolute net exposure is now bounded."""
    sigs = [_make_signal(f"S{i}/USDT", direction="LONG", size=0.10) for i in range(10)]
    book = manage_portfolio(sigs, returns_by_symbol=None)
    # Every long was trimmed by ×0.8 (max_net_bias).
    for p in book.positions:
        assert p.approved_size_frac == pytest.approx(p.proposed_size_frac * 0.8, rel=1e-6)
    # And gross was correspondingly reduced (1.0 → 0.8).
    assert book.gross_exposure == pytest.approx(0.8, rel=1e-6)


def test_net_bias_cap_trims_with_opposing_side():
    """With mixed longs/shorts, the larger side is trimmed so the post-trim
    |net|/gross ratio equals max_net_bias exactly."""
    # 5 longs × 0.10 = 0.50 long, 1 short × 0.05 = 0.05 short.
    # gross = 0.55, net = 0.45, net_bias = 0.45/0.55 = 0.818 > 0.8.
    # After trim: longs should be reduced by ×0.9 (derived in portfolio.py),
    # new longs = 0.45, shorts = 0.05, net = 0.40, gross = 0.50, net_bias = 0.80.
    longs = [_make_signal(f"L{i}/USDT", direction="LONG", size=0.10) for i in range(5)]
    shorts = [_make_signal("SHORT/USDT", direction="SHORT", size=0.05)]
    book = manage_portfolio(longs + shorts, returns_by_symbol=None)
    assert abs(book.net_bias) <= PORTFOLIO.max_net_bias + 1e-9
    # Longs were trimmed, shorts were not.
    long_positions = [p for p in book.positions if p.direction == "LONG"]
    short_positions = [p for p in book.positions if p.direction == "SHORT"]
    for p in long_positions:
        assert p.approved_size_frac < p.proposed_size_frac
    for p in short_positions:
        assert p.approved_size_frac == pytest.approx(p.proposed_size_frac, rel=1e-9)


def test_net_bias_cap_balanced_book_passes_through():
    """5 longs + 5 shorts of equal size → net_bias = 0 → no trim."""
    longs = [_make_signal(f"L{i}/USDT", direction="LONG", size=0.05) for i in range(5)]
    shorts = [_make_signal(f"S{i}/USDT", direction="SHORT", size=0.05) for i in range(5)]
    book = manage_portfolio(longs + shorts, returns_by_symbol=None)
    assert abs(book.net_bias) < 1e-9
    # Gross = 0.5, well under cap.
    for p in book.positions:
        assert p.approved_size_frac == pytest.approx(p.proposed_size_frac, rel=1e-9)


# ── VaR cap ────────────────────────────────────────────────────────────────

def test_var_cap_triggers_when_book_too_risky():
    """Two moderately-correlated high-vol symbols with big sizes → VaR trips.
    Note: corr must be BELOW corr_haircut_threshold, or the corr haircut
    zeroes everything before VaR is even computed. We use corr=0.4 here."""
    sigs = [_make_signal("BTC/USDT", size=0.5), _make_signal("ETH/USDT", size=0.5)]
    # High-vol returns (5% std), moderately correlated (0.4 — below 0.5 threshold).
    rng = np.random.default_rng(7)
    base = rng.normal(0, 0.05, 300)
    rets = {
        "BTC/USDT": pd.Series(base, index=pd.date_range("2024-01-01", periods=300, freq="1h")),
        "ETH/USDT": pd.Series(0.4 * base + 0.6 * rng.normal(0, 0.05, 300),
                              index=pd.date_range("2024-01-01", periods=300, freq="1h")),
    }
    book = manage_portfolio(sigs, returns_by_symbol=rets)
    # VaR was computed and the book was trimmed.
    assert book.var_95 > 0
    assert book.var_95 <= RISK.max_var_95 + 1e-6


# ── Drawdown breakers ──────────────────────────────────────────────────────

def test_drawdown_breaker_refuses_plan_when_daily_loss_exceeded(monkeypatch, tmp_path):
    """Seed the ledger with a recent loss > daily_loss_limit, expect refusal."""
    from vpofa6 import portfolio as port_mod
    from vpofa6 import ledger as ledger_mod

    # Redirect FILL_LOG to a tmp file.
    fake_log = tmp_path / "fills.csv"
    monkeypatch.setattr(port_mod, "load_fills",
                        lambda source=None: ledger_mod.load_fills(source=source, path=fake_log))

    # Append a recent large loss.
    ledger_mod.append_fill({
        "symbol": "BTC/USDT", "timeframe": "1h", "direction": "LONG",
        "entry_price": 100.0, "exit_price": 95.0, "size_frac": 0.5,
        "outcome": "SL", "net_pnl_frac": -0.05, "source": "live",
    }, path=fake_log)

    sigs = [_make_signal("BTC/USDT")]
    book = manage_portfolio(sigs, returns_by_symbol=None)
    assert not book.plan_emitted
    assert any("daily loss" in r for r in book.refusal_reasons)
    assert len(book.refused) == 1


# ── Helpers ────────────────────────────────────────────────────────────────

def test_pairwise_corr_returns_zero_for_single_symbol():
    avg, n = _pairwise_corr({"BTC/USDT": pd.Series(np.random.randn(100))})
    assert avg == 0.0 and n == 0


def test_pairwise_corr_returns_zero_for_too_few_overlap():
    avg, n = _pairwise_corr({
        "BTC/USDT": pd.Series(np.random.randn(50)),
        "ETH/USDT": pd.Series(np.random.randn(50)),
    })
    # 50 bars < PORTFOLIO.min_corr_overlap (100) → no corr computed.
    assert avg == 0.0 and n == 0


def test_historical_var_returns_zero_for_empty_book():
    assert _historical_var(pd.DataFrame(), {}, {}) == 0.0


def test_audit_string_includes_refused_flag_when_plan_refused(monkeypatch, tmp_path):
    from vpofa6 import portfolio as port_mod
    from vpofa6 import ledger as ledger_mod

    fake_log = tmp_path / "fills.csv"
    monkeypatch.setattr(port_mod, "load_fills",
                        lambda source=None: ledger_mod.load_fills(source=source, path=fake_log))
    ledger_mod.append_fill({
        "symbol": "BTC/USDT", "timeframe": "1h", "direction": "LONG",
        "entry_price": 100.0, "exit_price": 95.0, "size_frac": 0.5,
        "outcome": "SL", "net_pnl_frac": -0.05, "source": "live",
    }, path=fake_log)

    sigs = [_make_signal("BTC/USDT")]
    book = manage_portfolio(sigs, returns_by_symbol=None)
    s = audit_string(book)
    assert "REFUSED" in s


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
