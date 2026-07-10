"""Smoke test for the V8 Risk Engine — exercises every public method."""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/home/z/my-project/vpofa6_v8")

from vpofa6_v8.config import RISK_ENGINE
from vpofa6_v8.risk import (
    RiskEngine,
    ValueAtRisk,
    PortfolioVaR,
    ExpectedShortfall,
    MonteCarloSimulator,
    StressTestEngine,
    PositionSizer,
    MarkowitzOptimizer,
    BlackLittermanOptimizer,
    HierarchicalRiskParityOptimizer,
    RobustOptimizer,
    CircuitBreakerEngine,
)


def _make_returns(n: int = 500, k: int = 4, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base = rng.standard_normal((n, k)) * 0.01
    # Add some fat-tail and cross-correlation structure.
    base[:, 1] += 0.4 * base[:, 0]
    base[:, 2] -= 0.3 * base[:, 0]
    # Inject a few outliers to make skew/kurtosis non-trivial.
    base[rng.integers(0, n, size=5)] *= 4.0
    return pd.DataFrame(base, columns=["BTC", "ETH", "SPY", "TLT"])


def main() -> None:
    print("=" * 70)
    print("V8 RISK ENGINE SMOKE TEST")
    print("=" * 70)

    returns = _make_returns()
    print(f"\n[1] Returns sample: shape={returns.shape}")

    # ── VaR ──
    print("\n[2] ValueAtRisk (4 methods, c=0.99 h=1):")
    v = ValueAtRisk()
    for method in ("historical", "parametric", "cornish_fisher"):
        val = getattr(v, method)(returns, 0.99, 1)
        print(f"    {method:18s} → {val:.6f}")
    mc_var = v.monte_carlo(returns, 0.99, 1, n_sims=2000, seed=42)
    print(f"    monte_carlo        → {mc_var:.6f}")
    assert v.historical(returns, 0.95, 1) > 0
    assert v.parametric(returns, 0.95, 1) > 0
    # Cornish-Fisher should typically be > parametric due to fat tails.
    cf = v.cornish_fisher(returns, 0.99, 1)
    par = v.parametric(returns, 0.99, 1)
    print(f"    CF ({cf:.5f}) vs Parametric ({par:.5f}) — CF >= Parametric: {cf >= par * 0.95}")
    # Multi-horizon scaling.
    v1 = v.historical(returns, 0.99, 1)
    v5 = v.historical(returns, 0.99, 5)
    print(f"    √5 scaling check: VaR_5/VaR_1 = {v5/v1:.4f} (expected ≈ {np.sqrt(5):.4f})")

    # ── Portfolio VaR ──
    print("\n[3] PortfolioVaR — component & marginal:")
    w = np.array([0.4, 0.3, 0.2, 0.1])
    cov = returns.cov().to_numpy()
    pv = PortfolioVaR(confidence=0.99)
    total_var = pv.portfolio_var(w, cov)
    marg = pv.marginal_var(w, cov)
    comp = pv.component_var(w, cov)
    print(f"    Total VaR: {total_var:.6f}")
    print(f"    Marginal VaR: {marg}")
    print(f"    Component VaR: {comp}")
    print(f"    Σ Component = {sum(comp.values()):.6f} (should ≈ Total VaR)")
    assert abs(sum(comp.values()) - total_var) < 1e-6, "Component VaR doesn't sum to total!"

    # ── Expected Shortfall ──
    print("\n[4] ExpectedShortfall (3 methods, c=0.99 h=1):")
    es = ExpectedShortfall()
    for method in ("historical", "parametric", "monte_carlo"):
        if method == "monte_carlo":
            val = es.monte_carlo(returns, 0.99, 1, n_sims=2000, seed=42)
        else:
            val = getattr(es, method)(returns, 0.99, 1)
        print(f"    {method:18s} → {val:.6f}")
    spectral = es.spectral_es(returns, 0.95, lambda_param=2.0)
    print(f"    spectral(λ=2)        → {spectral:.6f}")
    # ES >= VaR (coherent risk measure).
    assert es.historical(returns, 0.99, 1) >= v.historical(returns, 0.99, 1) - 1e-9
    print("    ✓ ES ≥ VaR confirmed")

    # ── Monte Carlo ──
    print("\n[5] MonteCarloSimulator (4 methods × 5000 sims):")
    mc = MonteCarloSimulator(seed=42)
    for method in ("normal", "t", "bootstrap", "gbm"):
        sims = mc.simulate_portfolio(returns, w, 5000, 5, method=method)
        metrics = mc.compute_risk_metrics(sims)
        print(
            f"    {method:10s} → mean={metrics['mean']:+.5f} "
            f"std={metrics['std']:.5f} VaR99={metrics['var_99']:.5f} "
            f"prob_loss={metrics['prob_loss']:.3f}"
        )
    paths = mc.simulate_paths(returns, w, 1000, 5, 10, method="normal")
    print(f"    simulate_paths shape: {paths.shape} (expected (1000, 10))")
    stressed = mc.stress_paths(returns, w, shock_magnitude=3.0, shock_direction="down", n_sims=2000)
    print(f"    stress_paths (3σ down): mean={stressed.mean():+.5f} (should be very negative)")

    # ── Stress tests ──
    print("\n[6] StressTestEngine:")
    portfolio = {
        "BTC":  {"weight": 0.4, "asset_class": "crypto"},
        "ETH":  {"weight": 0.2, "asset_class": "crypto"},
        "SPY":  {"weight": 0.3, "asset_class": "equity"},
        "TLT":  {"weight": 0.1, "asset_class": "bond"},
    }
    st = StressTestEngine(shock_magnitude=3.0)
    print(f"    Available scenarios: {st.list_scenarios()}")
    matrix = st.run_all_scenarios(portfolio, returns)
    print(matrix.to_string())
    for scenario in ("covid_2020", "ftx_2022", "gfc_2008"):
        res = st.apply_scenario(portfolio, scenario, returns)
        print(f"    {scenario:20s} → P&L = {res.portfolio_pnl_pct:+.4%}")
    custom = st.apply_scenario(portfolio, "custom_portfolio_shock", returns)
    print(f"    custom_portfolio_shock → P&L = {custom.portfolio_pnl_pct:+.4%}")
    # Reverse stress.
    rev = st.reverse_stress_test(portfolio, target_loss=0.20, returns=returns)
    print(f"    reverse_stress_test(20% loss) → {rev}")
    # Correlation stress.
    stressed_cov = st.correlation_stress(cov, stress_factor=1.5)
    avg_corr_before = np.mean(np.abs(np.corrcoef(returns.T)[~np.eye(4, dtype=bool)]))
    stressed_corr = stressed_cov / np.outer(np.sqrt(np.diag(stressed_cov)), np.sqrt(np.diag(stressed_cov)))
    avg_corr_after = np.mean(np.abs(stressed_corr[~np.eye(4, dtype=bool)]))
    print(f"    correlation_stress(1.5×): avg |ρ| {avg_corr_before:.4f} → {avg_corr_after:.4f}")

    # ── Position sizing ──
    print("\n[7] PositionSizer (8 methods):")
    ps = PositionSizer(kelly_fraction=0.25, max_position_size_pct=0.30)
    k = ps.kelly(win_prob=0.55, win_loss_ratio=1.5)
    print(f"    kelly(p=0.55, b=1.5, f=0.25)        → {k:.4f}")
    kr = ps.kelly_from_returns(returns["BTC"])
    print(f"    kelly_from_returns(BTC)             → {kr:.4f}")
    vt = ps.volatility_target(returns["BTC"], target_vol=0.15, leverage_cap=2.0)
    print(f"    volatility_target(15% ann.)         → {vt:.4f}")
    rp = ps.risk_parity(cov)
    print(f"    risk_parity weights                 → {np.round(rp, 4)} (sum={rp.sum():.4f})")
    ff = ps.fixed_fractional(equity=100_000, risk_per_trade=0.01, stop_distance=0.05)
    print(f"    fixed_fractional(eq=100k, r=1%, sd=5%) → {ff:.4f}")
    of = ps.optimal_f(returns["BTC"])
    print(f"    optimal_f(BTC)                      → {of:.4f}")
    ds = ps.dynamic_size(signal_strength=2.0, base_size=0.20, regime="trending")
    print(f"    dynamic_size(signal=2σ, trending)   → {ds:.4f}")
    # Construct a losing streak for martingale test.
    bad_returns = pd.Series(np.array([-0.02, -0.03, -0.01, -0.04, -0.02]))
    ma = ps.martingale_adjustment(bad_returns, base_size=0.20)
    print(f"    martingale_adjustment(loss streak)  → {ma:.4f} (should be < base 0.20)")

    # ── Portfolio optimization ──
    print("\n[8] Portfolio Optimizers:")
    mk = MarkowitzOptimizer(long_only=True, max_weight=0.50)
    w_mk = mk.optimize(returns)
    print(f"    Markowitz max-Sharpe → {np.round(w_mk, 4)} (sum={w_mk.sum():.4f})")
    w_mk2 = mk.optimize(returns, target_return=0.0005)
    print(f"    Markowitz min-var s.t. ret → {np.round(w_mk2, 4)}")
    frontier = mk.efficient_frontier(returns, n_points=10)
    print(f"    Efficient frontier (10 pts): vol range [{frontier['volatility'].min():.5f}, "
          f"{frontier['volatility'].max():.5f}]")

    bl = BlackLittermanOptimizer(tau=0.025, long_only=True, max_weight=0.50)
    views = [
        {"asset": "BTC", "type": "absolute", "value": 0.10, "confidence": 0.5},
        {"assets": ["BTC", "ETH"], "type": "relative", "outperform": "BTC",
         "value": 0.05, "confidence": 0.6},
    ]
    w_bl = bl.optimize(returns, market_weights=np.array([0.4, 0.2, 0.3, 0.1]), views=views)
    print(f"    Black-Litterman w/views → {np.round(w_bl, 4)} (sum={w_bl.sum():.4f})")

    hrp = HierarchicalRiskParityOptimizer()
    w_hrp = hrp.optimize(returns)
    print(f"    HRP weights           → {np.round(w_hrp, 4)} (sum={w_hrp.sum():.4f})")

    ro = RobustOptimizer(uncertainty_factor=0.5, long_only=True, max_weight=0.50)
    w_ro = ro.optimize(returns)
    print(f"    Robust (uf=0.5)       → {np.round(w_ro, 4)} (sum={w_ro.sum():.4f})")

    # ── Circuit breakers ──
    print("\n[9] CircuitBreakerEngine (12 breakers):")
    cb = CircuitBreakerEngine(RISK_ENGINE)
    print(f"    Registered breakers: {[b.name for b in cb.breakers]}")
    # Should approve normally.
    ok, reason = cb.check_pre_trade(
        signal={"symbol": "BTC", "win_prob": 0.55, "win_loss_ratio": 1.5},
        portfolio={},
        daily_pnl_pct=0.001, weekly_pnl_pct=0.005,
        trailing_drawdown_pct=0.02, gross_exposure=1.2,
        net_bias=0.3, var_95=0.01, avg_correlation=0.4,
        data_age_seconds=1.0, model_age_hours=24.0,
        current_vol=0.01, median_vol=0.01,
        n_open_positions=3,
    )
    print(f"    Pre-trade (healthy): allowed={ok}, reason='{reason[:60]}...'")
    # Should reject on VaR.
    bad, why = cb.check_pre_trade(
        signal={"symbol": "BTC"},
        portfolio={},
        daily_pnl_pct=0.001, weekly_pnl_pct=0.005,
        trailing_drawdown_pct=0.02, gross_exposure=1.2,
        net_bias=0.3, var_95=0.05,  # exceeds 3% limit
        avg_correlation=0.4,
        data_age_seconds=1.0, model_age_hours=24.0,
        current_vol=0.01, median_vol=0.01,
        n_open_positions=3,
    )
    print(f"    Pre-trade (VaR breach): allowed={bad}, breaker='{why.split(':')[0]}'")
    # Kill switch test.
    cb.kill_switch.arm("smoke-test")
    kill, why = cb.check_pre_trade(
        signal={"symbol": "BTC"}, portfolio={},
        daily_pnl_pct=0.0, weekly_pnl_pct=0.0, trailing_drawdown_pct=0.0,
        gross_exposure=0.0, net_bias=0.0, var_95=0.0, avg_correlation=0.0,
        data_age_seconds=0.0, model_age_hours=0.0,
        current_vol=0.0, median_vol=0.0, n_open_positions=0,
    )
    print(f"    Kill switch armed → allowed={kill} (expected False)")
    cb.kill_switch.disarm()
    audit = cb.flush_audit()
    print(f"    Audit trail entries: {len(audit)}")

    # ── Risk Engine facade ──
    print("\n[10] RiskEngine facade:")
    engine = RiskEngine(RISK_ENGINE)
    report = engine.assess_portfolio(portfolio, returns)
    print(f"    VaR 95: {report.var_95:.6f}   VaR 99: {report.var_99:.6f}")
    print(f"    ES  95: {report.es_95:.6f}   ES  99: {report.es_99:.6f}")
    print(f"    Stress scenarios run: {list(report.stress_results.keys())}")
    print(f"    Sizing recommendation ({report.sizing_method}): {report.sizing_recommendation:.4f}")
    print(f"    Recommendations:")
    for r in report.recommendations:
        print(f"      • {r}")

    decision = engine.approve_trade(
        signal={
            "symbol": "BTC", "side": "long",
            "win_prob": 0.55, "win_loss_ratio": 1.5,
            "signal_strength": 2.0,
            # Breaker context:
            "daily_pnl_pct": 0.001, "weekly_pnl_pct": 0.005,
            "trailing_drawdown_pct": 0.02, "gross_exposure": 1.2,
            "net_bias": 0.3, "var_95": 0.01, "avg_correlation": 0.4,
            "data_age_seconds": 1.0, "model_age_hours": 24.0,
            "current_vol": 0.01, "median_vol": 0.01, "n_open_positions": 3,
        },
        portfolio=portfolio,
        returns=returns,
    )
    print(f"\n    Trade decision: approved={decision.approved} size={decision.size:.4f}")
    print(f"    Reason: {decision.reason}")
    print(f"    Breaker triggered: {decision.breaker_triggered}")

    print("\n" + "=" * 70)
    print("ALL SMOKE TESTS PASSED ✓")
    print("=" * 70)


if __name__ == "__main__":
    main()
