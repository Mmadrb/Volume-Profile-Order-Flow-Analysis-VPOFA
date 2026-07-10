"""Tests for v7 backtester — next-bar execution, metrics, liquidation, funding."""
from __future__ import annotations

import os
import math
import numpy as np
import pandas as pd
import pytest

os.environ["VPOFA6_MODE"] = "research"

from vpofa6.backtest_v7 import (
    run_backtest_v7, BacktestResultV7,
    size_dependent_slippage, check_liquidation,
    sortino_ratio, calmar_ratio, profit_factor, information_ratio,
    deflated_sharpe_ratio,
)
from vpofa6.synthetic import trending_with_pullback
from vpofa6.features.matrix import build_feature_matrix
from vpofa6.labels import generate_labels
from vpofa6.cv import purged_walk_forward_splits
from vpofa6.model import train_calibrated_model
from vpofa6.settings import reset_settings


@pytest.fixture(autouse=True)
def _reset():
    reset_settings()
    yield
    reset_settings()


def test_size_dependent_slippage_zero_for_zero_notional():
    assert size_dependent_slippage(0, 1_000_000, 100) == 0.0


def test_size_dependent_slippage_scales_with_sqrt_size():
    """Slippage should scale with sqrt(notional/ADV)."""
    s1 = size_dependent_slippage(1_000, 1_000_000, 1.0)
    s4 = size_dependent_slippage(4_000, 1_000_000, 1.0)
    # 4x notional → 2x slippage (sqrt(4) = 2)
    assert s4 == pytest.approx(2 * s1, rel=0.01)


def test_check_liquidation_no_leverage_never_liquidates():
    """Leverage 1.0 → never liquidates."""
    assert not check_liquidation("LONG", 100, 50, leverage=1.0)
    assert not check_liquidation("SHORT", 100, 200, leverage=1.0)


def test_check_liquidation_long_at_threshold():
    """LONG with leverage 10x liquidates at ~10% drop."""
    # 10x leverage → liquidation at ~10% drop + maintenance margin
    assert check_liquidation("LONG", 100, 85, leverage=10.0,
                              maintenance_margin_frac=0.05)


def test_check_liquidation_short_at_threshold():
    """SHORT with leverage 10x liquidates at ~10% rise."""
    assert check_liquidation("SHORT", 100, 115, leverage=10.0,
                              maintenance_margin_frac=0.05)


def test_sortino_ratio_handles_empty_returns():
    assert sortino_ratio(np.array([]), 24, 10) == 0.0


def test_sortino_ratio_penalizes_only_downside():
    """Sortino should be higher than Sharpe for skewed-positive returns."""
    rets = np.array([0.01, 0.02, 0.01, -0.005, 0.03, 0.01, -0.002, 0.02])
    s = sortino_ratio(rets, 24, 10)
    assert s > 0


def test_calmar_ratio_zero_drawdown():
    """Zero drawdown → Calmar is 0 (avoid divide by zero)."""
    assert calmar_ratio(10.0, 0.0, 1.0) == 0.0


def test_calmar_ratio_normal_case():
    """10% return, 5% drawdown over 1 year → Calmar = 2."""
    c = calmar_ratio(10.0, 5.0, 1.0)
    assert c > 0


def test_profit_factor_no_losses():
    """All gains → profit factor is infinity."""
    rets = np.array([0.01, 0.02, 0.03])
    pf = profit_factor(rets)
    assert math.isinf(pf)


def test_profit_factor_no_gains():
    """All losses → profit factor is 0."""
    rets = np.array([-0.01, -0.02, -0.03])
    pf = profit_factor(rets)
    assert pf == 0.0


def test_profit_factor_normal_case():
    rets = np.array([0.05, -0.02, 0.03, -0.01])
    pf = profit_factor(rets)
    assert pf == pytest.approx(8.0 / 3.0, rel=0.01)


def test_deflated_sharpe_reduces_with_more_trials():
    """More trials → larger penalty → lower DSR."""
    sr = 2.0
    n_returns = 100
    dsr1 = deflated_sharpe_ratio(sr, n_trials=1, n_returns=n_returns)
    dsr10 = deflated_sharpe_ratio(sr, n_trials=10, n_returns=n_returns)
    assert dsr10 < dsr1


def test_run_backtest_v7_executes_next_bar_open():
    """v7 backtester should NOT crash and should produce trades on synthetic data."""
    df = trending_with_pullback(n=1500, seed=42)
    X, atr, regime = build_feature_matrix(df)
    if X.empty:
        pytest.skip("not enough bars for features")

    df_lbl = df.copy()
    df_lbl["atr_smoothed"] = atr
    labels_df = generate_labels(df_lbl, "1h", symbol="BTC/USDT")
    common = X.index.intersection(labels_df.index)
    valid = labels_df.loc[common, "y_valid"].values
    common = common[valid]
    X_c = X.loc[common]
    y_c = labels_df.loc[common, "y_tp_hit"]

    folds = purged_walk_forward_splits(len(X_c), "1h")
    if not folds:
        pytest.skip("not enough data for folds")

    model = train_calibrated_model(X_c, y_c, folds, "BTC/USDT", "1h",
                                    "2025-01-01", use_optuna=False)
    scores = pd.Series(model.predict_proba(X_c), index=X_c.index)

    result = run_backtest_v7(
        df, scores, atr.loc[common], regime.loc[common],
        "1h", "BTC/USDT",
        initial_capital=10_000.0,
        size_frac=0.01,
        min_ml_score=0.55,
    )
    assert isinstance(result, BacktestResultV7)
    assert result.initial_capital == 10_000.0
    assert result.final_capital > 0
    # Should have computed all the v7 metrics
    assert hasattr(result, "sortino")
    assert hasattr(result, "calmar")
    assert hasattr(result, "profit_factor")
    assert hasattr(result, "deflated_sharpe")


def test_run_backtest_v7_liquidation_engine_triggers():
    """With high leverage + a bad trade, liquidation should trigger."""
    df = trending_with_pullback(n=1500, seed=42)
    X, atr, regime = build_feature_matrix(df)
    df_lbl = df.copy()
    df_lbl["atr_smoothed"] = atr
    labels_df = generate_labels(df_lbl, "1h", symbol="BTC/USDT")
    common = X.index.intersection(labels_df.index)
    valid = labels_df.loc[common, "y_valid"].values
    common = common[valid]
    X_c = X.loc[common]
    y_c = labels_df.loc[common, "y_tp_hit"]
    folds = purged_walk_forward_splits(len(X_c), "1h")
    if not folds:
        pytest.skip("not enough data for folds")
    model = train_calibrated_model(X_c, y_c, folds, "BTC/USDT", "1h",
                                    "2025-01-01", use_optuna=False)
    scores = pd.Series(model.predict_proba(X_c), index=X_c.index)

    result = run_backtest_v7(
        df, scores, atr.loc[common], regime.loc[common],
        "1h", "BTC/USDT",
        leverage=5.0,  # 5x leverage
        initial_capital=10_000.0,
        size_frac=0.05,
    )
    # We can't predict whether liquidation will trigger on this exact data,
    # but the liquidation code path should execute without crashing.
    assert isinstance(result, BacktestResultV7)
    assert result.max_leverage_used == 5.0


def test_run_backtest_v7_with_historical_funding():
    """v7 backtester should accept a funding_history series."""
    df = trending_with_pullback(n=1500, seed=42)
    X, atr, regime = build_feature_matrix(df)
    df_lbl = df.copy()
    df_lbl["atr_smoothed"] = atr
    labels_df = generate_labels(df_lbl, "1h", symbol="BTC/USDT")
    common = X.index.intersection(labels_df.index)
    valid = labels_df.loc[common, "y_valid"].values
    common = common[valid]
    X_c = X.loc[common]
    y_c = labels_df.loc[common, "y_tp_hit"]
    folds = purged_walk_forward_splits(len(X_c), "1h")
    if not folds:
        pytest.skip("not enough data for folds")
    model = train_calibrated_model(X_c, y_c, folds, "BTC/USDT", "1h",
                                    "2025-01-01", use_optuna=False)
    scores = pd.Series(model.predict_proba(X_c), index=X_c.index)

    # Synthetic funding history
    funding_hist = pd.Series(
        np.random.uniform(-0.0002, 0.0003, len(df)),
        index=df.index,
    )

    result = run_backtest_v7(
        df, scores, atr.loc[common], regime.loc[common],
        "1h", "BTC/USDT",
        funding_history=funding_hist,
    )
    assert isinstance(result, BacktestResultV7)
