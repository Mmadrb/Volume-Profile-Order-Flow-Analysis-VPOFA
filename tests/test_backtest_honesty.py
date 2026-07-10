"""
tests/test_backtest_honesty.py — referenced by vpofa6/synthetic.py's own
docstring since the module was written, but never existed anywhere in the
delivered project (Phase-1 audit finding #29).

Two things this guards against regressing, both found in the Phase-1 audit:
  1. The Trade dataclass was missing 4 fields that _close_trade() always
     passed as kwargs -> TypeError on every single trade close. backtest.py
     had never run to completion on real data before this fix.
  2. The legacy system hardcoded commission_total=0.0, slippage_total=0.0
     "for backward compat", making every historical performance number
     fictional. vpofa6.costs fixes this, but only if run_backtest() actually
     uses it — this test proves the costs are real, not just present.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vpofa6 import synthetic
from vpofa6.features.matrix import build_feature_matrix
from vpofa6.backtest import run_backtest, Trade


def _prepared_data(n=1500, seed=13):
    df = synthetic.trending_with_pullback(n=n, seed=seed)
    feats, atr, regime = build_feature_matrix(df)
    return df, feats, atr, regime


def test_trade_dataclass_accepts_the_fields_close_trade_actually_passes():
    """Direct regression test for the exact crash found in Phase 1:
    TypeError: Trade.__init__() got an unexpected keyword argument
    'cost_frac_entry_exit'. If this test fails, the crash is back."""
    t = Trade(
        entry_bar=0, exit_bar=1, direction="LONG", entry_price=100.0,
        fill_price=100.02, exit_price=97.5, stop=97.5, target=102.5,
        size_frac=0.01, bars_held=1, outcome="SL",
        gross_pnl_frac=-0.025, cost_frac=0.001, net_pnl_frac=-0.026,
        regime="trending",
        cost_frac_entry_exit=0.0004, cost_frac_spread=0.0002,
        cost_frac_slippage=0.0003, cost_frac_funding=0.0001,
    )
    assert t.cost_frac_entry_exit == 0.0004


def test_backtest_runs_to_completion_without_crashing():
    """The end-to-end regression test: a real backtest, with real trades
    closing, must complete. This used to crash on the first trade close."""
    df, feats, atr, regime = _prepared_data()
    # Constant high score -> every eligible bar is a candidate entry. We're
    # testing backtest MECHANICS here, not model quality, so a trained model
    # isn't needed — that's covered by test_causality.py and the CLI itself.
    scores = pd.Series(0.90, index=feats.index)
    result = run_backtest(df, scores, atr, regime, timeframe="1h", symbol="BTC/USDT",
                           min_ml_score=0.55)
    assert result.n_trades > 0, "test setup should generate at least some trades"


def test_costs_are_never_zero_when_trades_occur():
    """The direct regression test for the legacy 'always 0' bug. A backtest
    with real trades must show nonzero fees and spread — if this regresses
    to 0.0, every historical metric downstream becomes fictional again."""
    df, feats, atr, regime = _prepared_data()
    scores = pd.Series(0.90, index=feats.index)
    result = run_backtest(df, scores, atr, regime, timeframe="1h", symbol="BTC/USDT",
                           min_ml_score=0.55)
    assert result.n_trades > 0
    assert result.total_fees > 0, "commission must not be hardcoded to zero"
    assert result.total_spread > 0, "spread cost must not be hardcoded to zero"
    assert result.total_slippage >= 0


def test_equity_curve_is_internally_consistent():
    df, feats, atr, regime = _prepared_data()
    scores = pd.Series(0.90, index=feats.index)
    result = run_backtest(df, scores, atr, regime, timeframe="1h", symbol="BTC/USDT",
                           min_ml_score=0.55, initial_capital=10000.0)
    assert result.equity_curve[-1] == pytest.approx(result.final_capital)
    expected_return_pct = (result.final_capital / result.initial_capital - 1) * 100
    assert result.total_return_pct == pytest.approx(expected_return_pct)


def test_every_trade_net_pnl_equals_gross_minus_cost():
    """Cost accounting must actually be SUBTRACTED per trade, not just
    computed and left sitting next to an untouched gross figure."""
    df, feats, atr, regime = _prepared_data()
    scores = pd.Series(0.90, index=feats.index)
    result = run_backtest(df, scores, atr, regime, timeframe="1h", symbol="BTC/USDT",
                           min_ml_score=0.55)
    assert result.n_trades > 0
    for t in result.trades:
        assert t.net_pnl_frac == pytest.approx(t.gross_pnl_frac - t.cost_frac, abs=1e-9)


def test_stops_do_not_fill_exactly_at_the_stop_level():
    """Regression test for the legacy 'stops fill exactly at the level'
    bug (ml_pipeline.py:3782). At least some SL-outcome trades in a decent
    sample should show slippage cost > 0."""
    df, feats, atr, regime = _prepared_data(n=2000, seed=21)
    scores = pd.Series(0.90, index=feats.index)
    result = run_backtest(df, scores, atr, regime, timeframe="1h", symbol="BTC/USDT",
                           min_ml_score=0.55)
    sl_trades = [t for t in result.trades if t.outcome == "SL"]
    if sl_trades:  # only meaningful if the sample happened to produce SL exits
        assert any(t.cost_frac_slippage > 0 for t in sl_trades)


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
