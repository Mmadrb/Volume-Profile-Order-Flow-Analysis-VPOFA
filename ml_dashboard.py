"""VPOFA v4.4 — Market Regime Intelligence & Research Dashboard.

Run:
    streamlit run ml_dashboard.py

Pages: Overview, Equity & Drawdown, Market Regime Monitor, Strategy
Performance, Trade History, ML Lab, Agent Activity, Risk Monitor.
All numbers come from stored backtests, the experiment registry or the
paper execution database. Simulated results are labelled as simulated.
"""

from __future__ import annotations

import json
import os
import sqlite3
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))

import storage
import shadow_engine as se
from data_layer import (
    DataLayer, PROVENANCE_OHLCV_PROXY, dataset_version, load_frozen_csv,
    prepare_ohlcv, validate_ohlcv,
)
from exchange_gateway import ExchangeGateway
from ml_pipeline import MODEL_VERSION
from regime_engine import (
    REGIMES, RegimeResult, _make_detector, _model_frame, build_regime_features,
    label_regime, regime_metrics, result_from_probs, walk_forward_regime_predictions,
)
from research_agent import APPROVED_EXPERIMENTS, ResearchAgent
from research_engine import (
    ARM_LABELS, CostModel, run_research_experiment, summarize_weaknesses,
)
from strategy_engine import DEFAULT_REGIME_PERMISSIONS, StrategyRiskConfig

st.set_page_config(
    page_title="VPOFA v4.4 Research Platform",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

PLOTLY_LAYOUT = dict(
    template="plotly_white",
    margin=dict(l=10, r=10, t=40, b=10),
    font=dict(size=11, color="#334155"),
    paper_bgcolor="white",
    plot_bgcolor="#fafafa",
)

SYMBOLS = {
    "BTCUSDT": "BTC/USDT:USDT",
    "ETHUSDT": "ETH/USDT:USDT",
}
TIMEFRAMES = ["15m", "1h", "4h"]


# ─────────────────────────────────────────────────────────────────────────────
# DATA HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _data_root() -> Path:
    return Path(os.environ.get("VPOFA_DATA_DIR") or (Path(__file__).parent / "data"))


def _layer() -> DataLayer:
    return DataLayer(root=_data_root())


def find_local_dataset(symbol: str, timeframe: str) -> Optional[pd.DataFrame]:
    layer = _layer()
    safe = DataLayer._safe_name(symbol)
    processed = layer.processed_dir() / f"{safe}-{timeframe}.csv"
    if processed.exists():
        return layer.load(symbol, timeframe)
    raw = layer.raw_dir() / f"{safe}-{timeframe}.csv"
    if raw.exists():
        df = layer.load(symbol, timeframe, processed=False)
        return prepare_ohlcv(df, timeframe)
    frozen = _data_root() / "binance" / "frozen" / "um" / f"{safe}-{timeframe}.csv"
    if frozen.exists():
        return load_frozen_csv(frozen, symbol, timeframe)
    return None


def list_local_datasets() -> list[tuple[str, str]]:
    layer = _layer()
    pairs: list[tuple[str, str]] = []
    for d in (layer.processed_dir(), layer.raw_dir()):
        if d.exists():
            for p in sorted(d.glob("*.csv")):
                parts = p.stem.split("-")
                if len(parts) >= 2:
                    pairs.append((parts[0], parts[1]))
    frozen = _data_root() / "binance" / "frozen" / "um"
    if frozen.exists():
        for p in sorted(frozen.glob("*.csv")):
            parts = p.stem.split("-")
            if len(parts) >= 2:
                pairs.append((parts[0], parts[1]))
    seen: set[tuple[str, str]] = set()
    out = []
    for pair in pairs:
        if pair not in seen:
            seen.add(pair)
            out.append(pair)
    return out


def fetch_public_data(symbol: str, timeframe: str, limit: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    native = SYMBOLS.get(symbol, symbol)
    gw = ExchangeGateway(stage="read_only")
    raw = gw.fetch_ohlcv(native, timeframe, limit=int(limit))
    rep = validate_ohlcv(raw, timeframe, symbol)
    if rep.checks.get("incomplete_last_bar") and len(raw) > 1:
        raw = raw.iloc[:-1]
    prepared = prepare_ohlcv(raw, timeframe)
    return prepared, rep


# ─────────────────────────────────────────────────────────────────────────────
# AUTH (v4.2, kept)
# ─────────────────────────────────────────────────────────────────────────────

def _login_gate() -> Optional[str]:
    """Return the signed-in username, or show the setup / sign-in form."""
    storage.init_db()
    if st.session_state.get("auth_user"):
        return st.session_state["auth_user"]

    if not storage.list_users():
        st.markdown("## 📊 VPOFA v4.4 — First-run setup")
        st.caption(
            "No account exists yet. Create the owner account. "
            "The password is stored as a salted hash in data/vpofa.db."
        )
        with st.form("first_run_form"):
            u = st.text_input("Owner username")
            p1 = st.text_input("Password (min 8 characters)", type="password")
            p2 = st.text_input("Confirm password", type="password")
            submitted = st.form_submit_button("Create owner account", type="primary")
        if submitted:
            if p1 != p2:
                st.error("Passwords do not match.")
            else:
                try:
                    storage.create_user(u, p1, role="owner")
                except ValueError as exc:
                    st.error(str(exc))
                else:
                    name = u.strip().lower()
                    storage.log_event(name, "user_created", "role=owner")
                    st.session_state["auth_user"] = name
                    st.rerun()
        return None

    st.markdown("## 📊 VPOFA v4.4 — Sign in")
    with st.form("login_form"):
        u = st.text_input("Username")
        p = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Sign in", type="primary")
    if submitted:
        ok, msg = storage.login(u, p)
        if ok:
            st.session_state["auth_user"] = u.strip().lower()
            st.rerun()
        else:
            st.error(msg)
    return None


def _user_role(username: str) -> str:
    for u in storage.list_users():
        if u["username"] == username:
            return str(u.get("role", "trader"))
    return "trader"


def _is_admin(username: str) -> bool:
    """Admin rights for approvals: owner account or role 'admin' (ADR-005)."""
    return _user_role(username) in ("owner", "admin")


# ─────────────────────────────────────────────────────────────────────────────
# REGIME ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────

def compute_regime_state(
    df: pd.DataFrame, model_type: str = "rule", min_confidence: float = 0.45,
    n_states: int = 4, vp_window: int = 120, vp_bins: int = 30,
) -> dict[str, Any]:
    """Walk-forward regime analysis for the loaded data (cached by caller)."""
    feats = build_regime_features(df, vp_window=vp_window, vp_bins=vp_bins, include_vp=True)
    labels = label_regime(feats)
    valid = feats.notna().any(axis=1) & labels.notna()
    Xv, yv = feats.loc[valid], labels.loc[valid].astype(str)
    n = len(Xv)
    if n < 80:
        raise ValueError(f"Not enough valid bars for regime analysis ({n}). Load more data.")
    n_folds = 3 if n >= 400 else 2
    min_train = 150 if n >= 400 else 70
    min_test = 40 if n >= 400 else 25
    kwargs = {"n_states": n_states} if model_type == "hmm" else {}
    wf_error = ""
    try:
        wf = walk_forward_regime_predictions(
            df, model_type, features=feats, labels=labels, n_folds=n_folds,
            embargo_bars=5, min_train=min_train, min_test=min_test,
            min_confidence=min_confidence, **kwargs,
        )
        preds = wf.predictions
        metrics = wf.metrics
    except ValueError as exc:
        wf_error = str(exc)
        det = _make_detector(model_type, min_confidence, **kwargs)
        if model_type != "rule":
            det.fit(Xv, yv)
        preds = _model_frame(model_type, det, feats.loc[valid].tail(min(n, 300)))
        metrics = regime_metrics(yv.reindex(preds.index).to_numpy(),
                                 preds["regime"].to_numpy(),
                                 preds[[f"prob_{r}" for r in REGIMES]].to_numpy())

    last = preds.iloc[-1]
    probs = {r: float(last.get(f"prob_{r}", 0.0)) for r in REGIMES}
    reasons = [str(last.get("reason", ""))] if last.get("reason") else []

    feature_importance: dict[str, float] = {}
    state_summary: list[dict[str, Any]] = []
    state_map: dict[str, str] = {}
    transition_matrix: Optional[list[list[float]]] = None
    final_reasons = list(reasons)
    try:
        det = _make_detector(model_type, min_confidence, **kwargs)
        if model_type != "rule":
            det.fit(Xv, yv)
        if model_type == "lightgbm":
            feature_importance = dict(det.feature_importance_)
            r = det.predict_row(feats.iloc[-1])
            if r.reasons:
                final_reasons = r.reasons
        elif model_type == "hmm":
            state_summary = list(det.state_summary_)
            state_map = {str(k): v for k, v in det.state_map_.items()}
            tm = det.transition_matrix_
            transition_matrix = np.asarray(tm).round(4).tolist() if tm is not None else None
        elif model_type == "rule":
            r = det.predict_row(feats.iloc[-1])
            final_reasons = r.reasons
    except Exception as exc:
        metrics["final_model_error"] = str(exc)

    # Transitions in the out-of-sample prediction history
    transitions: list[dict[str, Any]] = []
    prev = None
    for ts, row in preds.iterrows():
        reg = str(row["regime"])
        if prev is not None and reg != prev:
            transitions.append({"time": str(ts), "from": prev, "to": reg,
                                "confidence": round(float(row["confidence"]), 3)})
        prev = reg

    return {
        "model_type": model_type,
        "predictions": preds,
        "metrics": metrics,
        "current": {
            "regime": str(last["regime"]),
            "confidence": float(last["confidence"]),
            "uncertain": bool(last.get("uncertain", False)),
            "probabilities": probs,
            "reasons": final_reasons,
            "time": str(preds.index[-1]),
        },
        "feature_importance": feature_importance,
        "state_summary": state_summary,
        "state_map": state_map,
        "transition_matrix": transition_matrix,
        "transitions": transitions[-50:],
        "features_tail": feats.tail(120),
        "error": wf_error,
        "n_valid": int(n),
    }


def _get_regime_state(df: pd.DataFrame, version: str, model_type: str, **kwargs: Any) -> dict[str, Any]:
    cache = st.session_state.setdefault("regime_cache", {})
    key = f"{version}|{model_type}|{kwargs.get('min_confidence', 0.45)}|{kwargs.get('n_states', 4)}"
    if key not in cache:
        cache[key] = compute_regime_state(df, model_type, **kwargs)
    return cache[key]


# ─────────────────────────────────────────────────────────────────────────────
# EXPERIMENT HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _parse_result(rec: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
    if not rec:
        return None
    try:
        res = json.loads(rec.get("results_json") or "{}")
    except (TypeError, json.JSONDecodeError):
        return None
    if not res.get("arms"):
        return None
    res.setdefault("experiment_id", rec.get("experiment_id"))
    res.setdefault("created_at", rec.get("created_at"))
    return res


def latest_experiment() -> tuple[Optional[dict[str, Any]], Optional[dict[str, Any]]]:
    if st.session_state.get("last_experiment_record") is not None:
        rec = st.session_state["last_experiment_record"]
        return _parse_result(rec), rec
    rows = storage.list_experiments(limit=1)
    if not rows:
        return None, None
    return _parse_result(rows[0]), rows[0]


def _arm_label(arm: str) -> str:
    return ARM_LABELS.get(arm, arm)


def _fmt(v: Any, digits: int = 2, suffix: str = "") -> str:
    if v is None:
        return "n/a"
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not np.isfinite(f):
        return "inf" if f > 0 else "0"
    return f"{f:,.{digits}f}{suffix}"


# ─────────────────────────────────────────────────────────────────────────────
# PAGE: OVERVIEW
# ─────────────────────────────────────────────────────────────────────────────

def page_overview(user: str) -> None:
    st.subheader("Overview")
    result, rec = latest_experiment()
    dd = st.session_state.get("loaded_data")
    regime = st.session_state.get("current_regime")

    if result:
        st.caption(
            f"Mode: **Backtest (simulated)** — experiment `{result.get('experiment_id')}`. "
            "These are not live account numbers."
        )
        arms = list(result["arms"].keys())
        arm = st.selectbox("Arm", arms, format_func=_arm_label, key="ov_arm")
        a = result["arms"][arm]
        initial = float(result.get("config", {}).get("initial_capital", 10000.0))
        eq_curve = a.get("equity_curve") or []
        final_equity = float(eq_curve[-1]["equity"]) if eq_curve else initial + float(a.get("net_pnl", 0.0))
        balance = float(eq_curve[-1]["balance"]) if eq_curve else final_equity
        daily_pnl = 0.0
        if len(eq_curve) >= 2:
            daily_pnl = float(eq_curve[-1]["equity"]) - float(eq_curve[-2]["equity"])
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Account balance (sim)", _fmt(balance, 2))
        m2.metric("Equity (sim)", _fmt(final_equity, 2))
        m3.metric("Realized PnL (net)", _fmt(a.get("net_pnl"), 2))
        m4.metric("Unrealized PnL", _fmt(final_equity - balance, 2))
        m5, m6, m7, m8 = st.columns(4)
        m5.metric("Daily PnL (last bar)", _fmt(daily_pnl, 2))
        dd_curve = a.get("drawdown_curve") or []
        cur_dd = float(dd_curve[-1]["drawdown_pct"]) if dd_curve else 0.0
        m6.metric("Current drawdown", _fmt(cur_dd, 2, "%"))
        m7.metric("Open positions (backtest)", 0)
        m8.metric("Trades", int(a.get("trades", 0)))
    else:
        st.info(
            "No experiment yet. Load market data in the sidebar, then run an experiment "
            "in **ML Lab** or the **Agent Activity** page."
        )

    st.markdown("#### Paper system status")
    ex_status = _execution_status()
    if ex_status:
        c1, c2, c3 = st.columns(3)
        c1.metric("Paper equity", _fmt(ex_status.get("equity"), 2))
        c2.metric("Working positions", len(ex_status.get("open_trades") or []))
        c3.metric("Kill switch", "ON" if ex_status.get("halted") else "OFF")
        if ex_status.get("open_trades"):
            st.dataframe(pd.DataFrame(ex_status["open_trades"]), hide_index=True, width="stretch")
    else:
        st.caption("Execution database not found. Start execution_service.py to see the paper account.")
    try:
        paper_outcomes = storage.list_trade_outcomes(limit=100000)
    except Exception:
        paper_outcomes = []
    if paper_outcomes:
        st.caption(
            f"Runner outcomes: {len(paper_outcomes)} closed trades, "
            f"net PnL {sum(float(o.get('net_pnl') or 0.0) for o in paper_outcomes):.2f}"
        )
    else:
        st.caption("No runner trade outcomes yet.")

    st.markdown("#### Current market regime")
    if regime:
        cur = regime["current"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Regime", cur["regime"])
        c2.metric("Confidence", _fmt(cur["confidence"] * 100, 1, "%"))
        c3.metric("Uncertain", "YES" if cur["uncertain"] else "NO")
        permitted = DEFAULT_REGIME_PERMISSIONS.get(cur["regime"], [])
        st.caption(
            f"Model: {regime['model_type']} · Permitted strategies: "
            f"{', '.join(permitted) if permitted else 'none'} · "
            f"Data: {dd['symbol']} {dd['timeframe']} · {regime['current']['time']}"
        )
    else:
        st.info("No regime computed yet. Load data in the sidebar.")

    st.markdown("#### Strategy status")
    if result:
        a = result["arms"][list(result["arms"].keys())[0]]
        warn = a.get("warnings") or []
        st.write(
            "Backtest finished. No live trading is enabled in this build. "
            "Paper and testnet orders use the separate execution service."
        )
        for w in warn[:3]:
            st.warning(w)
    else:
        st.write("Waiting for data and a research experiment.")


# ─────────────────────────────────────────────────────────────────────────────
# PAGE: EQUITY & DRAWDOWN
# ─────────────────────────────────────────────────────────────────────────────

def page_equity() -> None:
    st.subheader("Equity & Drawdown")
    tabs = st.tabs(["Backtest Comparison", "Paper Equity", "Shadow Comparison"])
    with tabs[0]:
        _equity_backtest_tab()
    with tabs[1]:
        _equity_paper_tab()
    with tabs[2]:
        _equity_shadow_tab()


def _equity_backtest_tab() -> None:
    result, _ = latest_experiment()
    if not result:
        st.info("No stored backtest yet. Run an experiment in ML Lab or Agent Activity.")
        return
    st.markdown("#### Backtest comparison (same historical data, same costs)")
    st.caption(
        "Simulated walk-forward backtests, net of fees, slippage and flat funding. "
        "These are not paper results."
    )
    arms = list(result["arms"].keys())
    rows = []
    comp_fig = go.Figure()
    for arm_name in arms:
        a_arm = result["arms"][arm_name]
        rows.append({
            "Arm": _arm_label(arm_name),
            "Net return %": round(a_arm.get("net_profit_pct", 0.0), 2),
            "Max DD %": round(a_arm.get("max_drawdown_pct", 0.0), 2),
            "Profit factor": round(a_arm.get("profit_factor", 0.0), 2),
            "Win rate %": round(100.0 * (a_arm.get("win_rate") or 0.0), 1),
            "Trades": a_arm.get("trades", 0),
            "Sharpe": round(a_arm.get("sharpe_ratio", 0.0), 2),
            "Expectancy": round(a_arm.get("expectancy", 0.0), 2),
        })
        curve = pd.DataFrame(a_arm.get("equity_curve") or [])
        if not curve.empty:
            curve["time"] = pd.to_datetime(curve["time"])
            comp_fig.add_trace(go.Scatter(
                x=curve["time"], y=curve["equity"], name=_arm_label(arm_name),
            ))
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    if comp_fig.data:
        comp_fig.update_layout(title="Equity by strategy arm (simulated)", height=340, **PLOTLY_LAYOUT)
        st.plotly_chart(comp_fig, width="stretch", key="eq_compare_chart")

    st.markdown("#### Details for one arm")
    arm = st.selectbox("Arm", arms, format_func=_arm_label, key="eq_arm")
    a = result["arms"][arm]
    st.caption("Simulated backtest data (net of fees, slippage and flat funding).")
    eq = pd.DataFrame(a.get("equity_curve") or [])
    ddc = pd.DataFrame(a.get("drawdown_curve") or [])
    if eq.empty:
        st.warning("No equity data for this arm.")
        return
    eq["time"] = pd.to_datetime(eq["time"])
    initial = float(result.get("config", {}).get("initial_capital", 10000.0))

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Initial capital", _fmt(initial, 2))
    c2.metric("Current capital", _fmt(eq["equity"].iloc[-1], 2))
    c3.metric("Peak equity", _fmt(eq["equity"].max(), 2))
    c4.metric("Max drawdown", _fmt(a.get("max_drawdown_pct"), 2, "%"))
    c5.metric("Current drawdown", _fmt(ddc["drawdown_pct"].iloc[-1] if not ddc.empty else None, 2, "%"))
    peak = float(eq["equity"].max())
    recovery = float(eq["equity"].iloc[-1]) / peak * 100.0 if peak > 0 else 0.0
    c6.metric("Recovery from peak", _fmt(recovery, 1, "%"))

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=eq["time"], y=eq["equity"], name="Equity", line=dict(color="#2563eb")))
    fig.add_trace(go.Scatter(x=eq["time"], y=eq["balance"], name="Balance (realized)", line=dict(color="#64748b", dash="dot")))
    fig.add_hline(y=initial, line_dash="dash", line_color="#94a3b8")
    fig.update_layout(title="Equity curve", height=340, **PLOTLY_LAYOUT)
    st.plotly_chart(fig, width="stretch", key="eq_chart")

    if not ddc.empty:
        ddc["time"] = pd.to_datetime(ddc["time"])
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=ddc["time"], y=-ddc["drawdown_pct"], fill="tozeroy",
                                  name="Drawdown", line=dict(color="#dc2626")))
        fig2.update_layout(title="Underwater chart (drawdown %)", height=280, **PLOTLY_LAYOUT)
        st.plotly_chart(fig2, width="stretch", key="dd_chart")

    monthly = a.get("monthly_returns_pct") or {}
    if monthly:
        mdf = pd.DataFrame({"month": list(monthly.keys()), "return_pct": list(monthly.values())})
        fig3 = go.Figure(go.Bar(x=mdf["month"], y=mdf["return_pct"],
                                marker_color=["#16a34a" if v >= 0 else "#dc2626" for v in mdf["return_pct"]]))
        fig3.update_layout(title="Monthly returns % (simulated)", height=280, **PLOTLY_LAYOUT)
        st.plotly_chart(fig3, width="stretch", key="month_chart")
    else:
        st.caption("Monthly returns need at least one full month of backtest equity data.")
    st.caption("Benchmark comparison: no benchmark series is loaded, so none is shown.")


def _equity_paper_tab() -> None:
    """Continuous paper equity of the Trading Runner (saved after each cycle)."""
    st.markdown("#### Paper equity (Trading Runner, simulated)")
    snaps = storage.list_equity_snapshots(limit=5000)
    if not snaps:
        st.info(
            "No paper equity snapshot yet. The Trading Runner saves one snapshot after each "
            "cycle in the equity_snapshots table. Start the Execution Service and the Runner."
        )
        return
    df = pd.DataFrame(snaps)
    df["as_of"] = pd.to_datetime(df["as_of"], utc=True, errors="coerce")
    df["equity"] = pd.to_numeric(df["equity"], errors="coerce")
    df = df.dropna(subset=["as_of", "equity"]).sort_values(["as_of", "id"])
    if df.empty:
        st.info("No valid paper equity snapshot yet.")
        return
    first_payload = df.iloc[0].get("payload") or {}
    initial = float(first_payload.get("total_capital") or 10000.0)
    eq_series = df["equity"].astype(float)
    current = float(eq_series.iloc[-1])
    peak = eq_series.cummax()
    dd = (peak - eq_series) / peak.replace(0, np.nan) * 100.0
    max_dd = float(dd.max()) if dd.notna().any() else 0.0
    last = df.iloc[-1]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Initial equity", _fmt(initial, 2))
    c2.metric("Current equity", _fmt(current, 2))
    c3.metric("Net return", _fmt((current / initial - 1.0) * 100.0 if initial > 0 else None, 2, "%"))
    c4.metric("Max drawdown", _fmt(max_dd, 2, "%"))
    c5.metric("Open positions", int(last.get("open_positions") or 0))
    st.caption(
        f"Snapshots: {len(df)} · mode: {last.get('mode')} · model: {last.get('model_id')} · "
        f"last snapshot: {last['as_of']}"
    )
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["as_of"], y=df["equity"], name="Equity",
                             line=dict(color="#2563eb")))
    fig.add_trace(go.Scatter(x=df["as_of"], y=df["balance"], name="Balance (realized)",
                             line=dict(color="#64748b", dash="dot")))
    fig.add_hline(y=initial, line_dash="dash", line_color="#94a3b8")
    fig.update_layout(title="Paper equity (simulated, net of paper fees and slippage)",
                      height=340, **PLOTLY_LAYOUT)
    st.plotly_chart(fig, width="stretch", key="paper_eq_chart")
    show_cols = [c for c in ("as_of", "mode", "equity", "balance", "realized_pnl",
                             "unrealized_pnl", "open_positions", "open_risk_amount", "model_id")
                 if c in df.columns]
    st.dataframe(df[show_cols].tail(20).iloc[::-1], hide_index=True, width="stretch")
    st.caption("Paper results are simulations. A fill at the next bar close is an assumption; live fills can differ.")


def _equity_shadow_tab() -> None:
    """Champion arm vs challenger arm on the same forward bars, without orders."""
    st.markdown("#### Shadow comparison (champion arm vs challenger arm, no orders)")
    st.caption(se.SHADOW_COST_NOTE)
    all_rows = storage.list_shadow_trades(limit=100000)
    if not all_rows:
        st.info(
            "No shadow trades yet. Train a challenger, then start Shadow Mode: "
            "learning_jobs.py shadow <model_id> --by <admin> --role admin. "
            "The Trading Runner then evaluates both arms on the same forward bars without orders."
        )
        return
    shadow_models = [m for m in storage.list_models(limit=50) if str(m.get("status")) == "shadow"]
    challenger_ids = list(dict.fromkeys(
        str(r["model_id"]) for r in all_rows if r.get("arm") == "challenger"
    ))
    active_id = str(shadow_models[0]["model_id"]) if shadow_models else ""
    options = ([active_id] if active_id else []) + [m for m in challenger_ids if m != active_id]
    if not options:
        st.info("No challenger arm in the shadow ledger yet.")
        return
    model_id = st.selectbox("Challenger model", options, key="sh_model")
    champ_row = storage.get_champion_model()
    champ_id = str((champ_row or {}).get("model_id") or "regime-rule-v1")
    challenger_rows = [r for r in all_rows
                       if str(r["model_id"]) == model_id and r.get("arm") == "challenger"]
    champion_rows = [r for r in all_rows
                     if str(r["model_id"]) == champ_id and r.get("arm") == "champion"]
    comp = se.compare(
        model_id=model_id, champion_id=champ_id,
        challenger_trades=challenger_rows, champion_trades=champion_rows,
        initial_capital=10000.0,
    )
    mrows = []
    for label, arm_key, mid in (("Champion arm", "champion", champ_id),
                                ("Challenger arm", "challenger", model_id)):
        m = comp[arm_key]
        mrows.append({
            "Arm": label, "Model": mid, "Closed trades": m["trades"],
            "Net PnL": round(m["net_pnl"], 2), "Net %": round(m["net_pnl_pct"], 2),
            "Max DD %": m["max_drawdown_pct"], "Profit factor": m["profit_factor"],
            "Win rate %": round(m["win_rate"] * 100.0, 1),
            "Expectancy": round(m["expectancy"], 2),
        })
    st.dataframe(pd.DataFrame(mrows), hide_index=True, width="stretch")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Net PnL difference", _fmt(comp["net_pnl_delta"], 2))
    m2.metric("Expectancy difference", _fmt(comp["expectancy_delta"], 2))
    m3.metric("Shadow edge proven", "YES" if comp["trade_edge_improved"] else "NO")
    m4.metric("Shadow status", "ACTIVE" if active_id == model_id else "NOT ACTIVE")
    model_rows = {str(m.get("model_id")): m for m in storage.list_models(limit=100)}
    info_rows = []
    for label, mid in (("Champion", champ_id), ("Challenger", model_id)):
        mr = model_rows.get(mid)
        info_rows.append({
            "Role": label, "Model": mid,
            "Status": (mr or {}).get("status") or ("champion" if label == "Champion" else "candidate"),
            "Type": (mr or {}).get("model_type") or ("rule" if mid == "regime-rule-v1" else ""),
            "Version": (mr or {}).get("version") or ("built-in" if mid == "regime-rule-v1" else ""),
            "Trained until": (mr or {}).get("trained_until") or "n/a",
        })
    st.dataframe(pd.DataFrame(info_rows), hide_index=True, width="stretch")
    fig = go.Figure()
    for label, arm_key, trades_rows in (("Champion arm", "champion", champion_rows),
                                        ("Challenger arm", "challenger", challenger_rows)):
        summary = se.summarize(trades_rows, 10000.0, include_curve=True)
        curve = pd.DataFrame(summary.get("equity_curve") or [])
        if curve.empty:
            continue
        curve["time"] = pd.to_datetime(curve["time"], utc=True, errors="coerce")
        fig.add_trace(go.Scatter(x=curve["time"], y=curve["equity"], name=label))
    if fig.data:
        fig.add_hline(y=10000.0, line_dash="dash", line_color="#94a3b8")
        fig.update_layout(title="Shadow equity by arm (no orders, net of costs)",
                          height=340, **PLOTLY_LAYOUT)
        st.plotly_chart(fig, width="stretch", key="shadow_eq_chart")
    else:
        st.caption("No closed shadow trades yet. Open arms appear here after the first exit.")
    for r in comp.get("reasons") or []:
        st.caption(f"- {r}")
    st.caption(
        "The shadow gate needs at least 100 closed challenger shadow trades and at least 30 "
        "closed champion-arm shadow trades, with higher net PnL and higher expectancy per trade "
        "for the challenger after costs."
    )


# ─────────────────────────────────────────────────────────────────────────────
# PAGE: MARKET REGIME MONITOR
# ─────────────────────────────────────────────────────────────────────────────

def page_regime() -> None:
    st.subheader("Market Regime Monitor")
    dd = st.session_state.get("loaded_data")
    if not dd:
        st.info("Load market data in the sidebar first.")
        return
    df = dd["df"]
    c1, c2, c3, c4 = st.columns(4)
    model_type = c1.selectbox("Regime model", ["rule", "lightgbm", "hmm"], key="rg_model",
                              help="rule = transparent baseline; lightgbm = calibrated classifier; "
                                   "hmm = learned hidden states with regime mapping.")
    min_conf = c2.slider("Min confidence", 0.30, 0.80, 0.45, 0.05, key="rg_conf")
    n_states = c3.selectbox("HMM states", [3, 4, 5], index=1, key="rg_states")
    c4.write("")
    c4.write("")
    if c4.button("Run regime analysis", key="rg_run"):
        st.session_state["current_regime"] = _get_regime_state(
            df, dd["version"], model_type, min_confidence=min_conf,
            n_states=int(n_states), vp_window=min(150, max(60, len(df) // 4)),
        )
    regime = st.session_state.get("current_regime")
    if regime is None:
        try:
            regime = _get_regime_state(
                df, dd["version"], model_type, min_confidence=min_conf,
                n_states=int(n_states), vp_window=min(150, max(60, len(df) // 4)),
            )
            st.session_state["current_regime"] = regime
        except Exception as exc:
            st.error(f"Regime analysis failed: {exc}")
            return

    cur = regime["current"]
    st.caption(
        f"{dd['symbol']} {dd['timeframe']} · model {regime['model_type']} · "
        f"out-of-sample folds: {regime['metrics'].get('n_folds', 'n/a')} · "
        f"valid bars: {regime['n_valid']}"
    )
    if regime.get("error"):
        st.warning(f"Walk-forward note: {regime['error']}")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Current regime", cur["regime"])
    m2.metric("Confidence", _fmt(cur["confidence"] * 100, 1, "%"))
    m3.metric("Uncertainty status", "UNCERTAIN" if cur["uncertain"] else "Confident")
    permitted = DEFAULT_REGIME_PERMISSIONS.get(cur["regime"], [])
    m4.metric("Permitted strategies", ", ".join(permitted) if permitted else "None")

    left, right = st.columns(2)
    with left:
        probs = pd.DataFrame({"regime": list(cur["probabilities"].keys()),
                              "probability": list(cur["probabilities"].values())})
        fig = go.Figure(go.Bar(x=probs["regime"], y=probs["probability"],
                               marker_color="#2563eb"))
        fig.update_layout(title="Regime probabilities", yaxis_range=[0, 1], height=300, **PLOTLY_LAYOUT)
        st.plotly_chart(fig, width="stretch", key="rg_prob")
    with right:
        st.markdown("**Reasons for the classification**")
        for r in cur["reasons"][:6]:
            st.write(f"- {r}")
        st.markdown("**Market conditions (last bar)**")
        feat_tail = regime["features_tail"].iloc[-1]
        keys = ["adx_14", "linreg_r2_20", "linreg_slope_20", "atr_pct", "atr_pct_rank",
                "realvol_30", "rsi_14", "range_pos_20", "vol_expansion", "dist_poc_pct"]
        cond = pd.DataFrame({
            "feature": keys,
            "value": [_fmt(feat_tail.get(k), 3) for k in keys],
        })
        st.dataframe(cond, hide_index=True, width="stretch")

    preds = regime["predictions"].reset_index().rename(columns={"index": "time"})
    time_col = preds.columns[0]
    preds[time_col] = pd.to_datetime(preds[time_col])
    fig2 = go.Figure(go.Scatter(
        x=preds[time_col], y=preds["regime"], mode="lines+markers",
        line=dict(color="#0f766e", width=1.5), marker=dict(size=3),
    ))
    fig2.update_layout(title="Regime history (out-of-sample walk-forward)", height=300, **PLOTLY_LAYOUT)
    st.plotly_chart(fig2, width="stretch", key="rg_hist")

    if regime["transitions"]:
        st.markdown("**Recent regime transitions**")
        st.dataframe(pd.DataFrame(regime["transitions"]).tail(12), hide_index=True,
                     width="stretch")

    if regime["feature_importance"]:
        st.markdown("**Feature importance (LightGBM, last fold)**")
        imp = pd.Series(regime["feature_importance"]).sort_values(ascending=False).head(12)
        st.bar_chart(imp)
    if regime["state_summary"]:
        st.markdown("**HMM state interpretation**")
        st.dataframe(pd.DataFrame(regime["state_summary"]), hide_index=True,
                     width="stretch")
        if regime["transition_matrix"]:
            st.caption(f"Transition matrix: {regime['transition_matrix']}")

    m = regime["metrics"]
    st.markdown("**Classification quality (out-of-sample)**")
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Accuracy", _fmt(m.get("accuracy"), 3))
    q2.metric("Macro F1", _fmt(m.get("macro_f1"), 3))
    q3.metric("Brier score", _fmt(m.get("brier_score"), 3))
    q4.metric("Uncertain rate", _fmt((m.get("uncertain_rate") or 0) * 100, 1, "%"))
    cm = m.get("confusion_matrix")
    if cm:
        fig3 = go.Figure(go.Heatmap(z=cm["matrix"], x=cm["labels"], y=cm["labels"],
                                    colorscale="Blues", text=cm["matrix"], texttemplate="%{text}"))
        fig3.update_layout(title="Confusion matrix (true rows, predicted columns)", height=340, **PLOTLY_LAYOUT)
        st.plotly_chart(fig3, width="stretch", key="rg_cm")


# ─────────────────────────────────────────────────────────────────────────────
# PAGE: STRATEGY PERFORMANCE
# ─────────────────────────────────────────────────────────────────────────────

def page_performance() -> None:
    st.subheader("Strategy Performance")
    result, _ = latest_experiment()
    if not result:
        st.info("No stored experiment yet. Run one in ML Lab or Agent Activity.")
        return
    st.caption(f"Experiment `{result.get('experiment_id')}` · simulated walk-forward backtest, net of costs.")
    rows = []
    for arm, a in result["arms"].items():
        rows.append({
            "Arm": _arm_label(arm),
            "Trades": a.get("trades", 0),
            "Net profit": round(a.get("net_pnl", 0.0), 2),
            "Net %": round(a.get("net_profit_pct", 0.0), 2),
            "Profit factor": round(a.get("profit_factor", 0.0), 2),
            "Expectancy": round(a.get("expectancy", 0.0), 2),
            "Win rate %": round(100.0 * (a.get("win_rate") or 0.0), 1),
            "Max DD %": round(a.get("max_drawdown_pct", 0.0), 2),
            "Sharpe": round(a.get("sharpe_ratio", 0.0), 2),
            "Sortino": round(a.get("sortino_ratio", 0.0), 2),
            "Avg hold bars": round(a.get("avg_holding_bars", 0.0), 1),
            "Exposure %": round(a.get("exposure_pct", 0.0), 1),
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    arms = list(result["arms"].keys())
    arm = st.selectbox("Details for arm", arms, format_func=_arm_label, key="perf_arm")
    a = result["arms"][arm]
    lo, hi = a.get("expectancy_ci_low"), a.get("expectancy_ci_high")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Expectancy 95% CI", f"[{_fmt(lo)}, {_fmt(hi)}]")
    c2.metric("Turnover", _fmt(a.get("turnover"), 2))
    c3.metric("Fees", _fmt(a.get("fees_total"), 2))
    c4.metric("Funding (flat)", _fmt(a.get("funding_total"), 2))

    cs = a.get("cost_sensitivity") or {}
    if cs:
        st.markdown("**Cost sensitivity (net PnL)**")
        crow = [{"Cost (round trip)": k, "Trades": v.get("trades", 0),
                 "Net PnL": round(v.get("net_pnl", 0.0), 2),
                 "Expectancy": round(v.get("expectancy", 0.0), 2)}
                for k, v in sorted(cs.items(), key=lambda kv: float(kv[0].rstrip("%")))]
        st.dataframe(pd.DataFrame(crow), hide_index=True, width="stretch")

    cols = st.columns(3)
    with cols[0]:
        st.markdown("**By regime**")
        br = a.get("by_regime") or {}
        st.dataframe(pd.DataFrame([
            {"Regime": k, "Trades": v["trades"], "Net PnL": round(v["net_pnl"], 2),
             "Win rate %": round(v["win_rate"] * 100, 1),
             "Expectancy": round(v["expectancy"], 2)}
            for k, v in br.items()
        ]) if br else pd.DataFrame({"Regime": ["none"]}), hide_index=True, width="stretch")
    with cols[1]:
        st.markdown("**By symbol**")
        by_sym: dict[str, list[dict]] = {}
        for t in a.get("trade_log") or []:
            by_sym.setdefault(t.get("symbol", "?"), []).append(t)
        srows = []
        for sym, ts in by_sym.items():
            pnl = sum(float(t["net_pnl"]) for t in ts)
            srows.append({"Symbol": sym, "Trades": len(ts), "Net PnL": round(pnl, 2)})
        st.dataframe(pd.DataFrame(srows) if srows else pd.DataFrame({"Symbol": ["none"]}),
                     hide_index=True, width="stretch")
    with cols[2]:
        st.markdown("**By timeframe**")
        by_tf: dict[str, list[dict]] = {}
        for t in a.get("trade_log") or []:
            by_tf.setdefault(t.get("timeframe", "?"), []).append(t)
        trows = []
        for tf, ts in by_tf.items():
            pnl = sum(float(t["net_pnl"]) for t in ts)
            trows.append({"Timeframe": tf, "Trades": len(ts), "Net PnL": round(pnl, 2)})
        st.dataframe(pd.DataFrame(trows) if trows else pd.DataFrame({"Timeframe": ["none"]}),
                     hide_index=True, width="stretch")

    comp = result.get("comparison") or {}
    if comp:
        st.markdown("**Compared with baseline (same data and costs)**")
        comp_rows = [
            {"Arm": _arm_label(k), "Delta expectancy": round(v.get("delta_expectancy", 0.0), 2),
             "Delta net PnL": round(v.get("delta_net_pnl", 0.0), 2),
             "Delta trades": v.get("delta_trades", 0)}
            for k, v in comp.items() if v
        ]
        st.dataframe(pd.DataFrame(comp_rows), hide_index=True, width="stretch")
    for w in a.get("warnings") or []:
        st.warning(w)
    st.caption(
        "Win rate is not the success metric. A claim of edge needs 100+ trades, an "
        "expectancy confidence range above zero, the same sign on both assets, and "
        "repetition over time."
    )


# ─────────────────────────────────────────────────────────────────────────────
# PAGE: TRADE HISTORY
# ─────────────────────────────────────────────────────────────────────────────

def page_trades() -> None:
    st.subheader("Trade History")
    # Real runner outcomes first (paper/testnet), then backtest trades.
    outcomes = storage.list_trade_outcomes(limit=200)
    st.markdown("#### Runner outcomes (paper/testnet)")
    if outcomes:
        odf = pd.DataFrame(outcomes)
        cols = [c for c in (
            "exit_ts", "stream", "side", "qty", "entry_price", "exit_price",
            "exit_reason", "net_pnl", "r_multiple", "regime", "model_id", "mode",
        ) if c in odf.columns]
        st.dataframe(odf[cols], hide_index=True, width="stretch")
        if "net_pnl" in odf.columns:
            st.caption(f"{len(odf)} outcomes · net PnL {odf['net_pnl'].sum():.2f}")
        st.download_button(
            "Download runner outcomes CSV",
            data=odf.to_csv(index=False).encode("utf-8"),
            file_name="vpofa_runner_outcomes.csv",
            mime="text/csv",
            key="dl_runner_outcomes",
        )
    else:
        st.caption("No runner trade outcomes yet. The trading runner writes them after closed paper trades.")
    st.markdown("#### Backtest trades")
    result, _ = latest_experiment()
    if not result:
        st.info("No stored experiment yet. Trade history appears after a backtest.")
        return
    arms = list(result["arms"].keys())
    arm = st.selectbox("Arm", arms, format_func=_arm_label, key="tr_arm")
    trades = result["arms"][arm].get("trade_log") or []
    if not trades:
        st.info("This arm made no trades. Check the reject reasons in Strategy Performance.")
        return
    df = pd.DataFrame(trades)
    rename = {
        "entry_time": "Entry time", "exit_time": "Exit time", "symbol": "Symbol",
        "timeframe": "TF", "direction": "Direction", "entry": "Entry", "exit": "Exit",
        "entry_reason": "Entry reason", "exit_reason": "Exit reason", "regime": "Regime at entry",
        "regime_confidence": "Regime conf.", "stop": "Stop loss", "take_profit": "Take profit",
        "qty": "Qty", "notional": "Position size (notional)",
        "gross_pnl": "Gross PnL", "fees": "Fees", "slippage": "Slippage",
        "funding": "Funding", "net_pnl": "Net PnL", "holding_bars": "Holding (bars)",
    }
    cols = [c for c in rename if c in df.columns]
    show = df[cols].rename(columns=rename)
    st.caption(f"{len(show)} simulated trades · net PnL {show['Net PnL'].sum():.2f}")
    st.dataframe(show, hide_index=True, width="stretch")
    st.download_button(
        "Download trade history CSV",
        data=show.to_csv(index=False).encode("utf-8"),
        file_name=f"vpofa_trades_{result.get('experiment_id', 'exp')}_{arm}.csv",
        mime="text/csv",
    )


# ─────────────────────────────────────────────────────────────────────────────
# PAGE: ML LAB
# ─────────────────────────────────────────────────────────────────────────────

def page_ml_lab(user: str) -> None:
    st.subheader("ML Lab")
    dd = st.session_state.get("loaded_data")
    st.markdown("#### Run an experiment")
    if not dd:
        st.info("Load market data in the sidebar to run an experiment.")
        return
    df = dd["df"]
    with st.form("experiment_form"):
        c1, c2, c3 = st.columns(3)
        arms = c1.multiselect(
            "Model arms", ["baseline", "rule", "lightgbm", "hmm"],
            default=["baseline", "rule", "lightgbm"],
            format_func=_arm_label, key="lab_arms",
        )
        cost_pct = c2.selectbox("Round-trip cost %", [0.30, 0.14, 0.0], index=0, key="lab_cost")
        holdout = c3.slider("Final holdout fraction (last part kept untouched)", 0.0, 0.3, 0.0, 0.05,
                            key="lab_holdout")
        c4, c5, c6, c7 = st.columns(4)
        n_folds = c4.number_input("Walk-forward folds", 2, 6, 3, 1, key="lab_folds")
        min_train = c5.number_input("Min train bars", 60, 2000, 200, 10, key="lab_mintrain")
        min_test = c6.number_input("Min test bars", 20, 1000, 50, 5, key="lab_mintest")
        min_conf = c7.slider("Min regime confidence", 0.30, 0.80, 0.45, 0.05, key="lab_conf")
        c8, c9, c10, c11 = st.columns(4)
        risk_pct = c8.number_input("Risk per trade %", 0.1, 5.0, 1.0, 0.1, key="lab_risk")
        max_hold = c9.number_input("Max holding bars (time exit)", 2, 100, 10, 1, key="lab_hold")
        n_states = c10.selectbox("HMM states", [3, 4, 5], index=1, key="lab_states")
        vp_window = c11.number_input("VP window (bars)", 40, 500, 200, 10, key="lab_vp")
        d1, d2 = st.columns(2)
        start_d = d1.date_input("Start date", value=df.index[0].date(), key="lab_start")
        end_d = d2.date_input("End date", value=df.index[-1].date(), key="lab_end")
        submitted = st.form_submit_button("Start training / run experiment", type="primary")
    if submitted:
        if not arms:
            st.error("Select at least one arm.")
        else:
            mask = (df.index.date >= start_d) & (df.index.date <= end_d)
            sub = df.loc[mask]
            if len(sub) < int(min_train) + int(min_test) + 20:
                st.error(f"Not enough bars in the chosen dates ({len(sub)}).")
            else:
                try:
                    with st.spinner("Running walk-forward training and comparable backtests…"):
                        result = run_research_experiment(
                            [{"symbol": dd["symbol"], "timeframe": dd["timeframe"], "df": sub}],
                            arms=arms, cost_pct=float(cost_pct),
                            cost_sensitivity_pct=tuple(sorted({0.0, 0.14, float(cost_pct)})),
                            risk=StrategyRiskConfig(risk_per_trade_pct=float(risk_pct),
                                                    max_holding_bars=int(max_hold)),
                            n_folds=int(n_folds), min_train=int(min_train), min_test=int(min_test),
                            min_confidence=float(min_conf), vp_window=int(vp_window),
                            vp_bins=40, holdout_frac=float(holdout),
                            model_kwargs={"n_states": int(n_states)},
                            save=True, created_by=user, validate=True,
                        )
                    rows = storage.list_experiments(limit=1)
                    st.session_state["last_experiment_record"] = rows[0] if rows else None
                    st.session_state["current_regime"] = None
                    st.rerun()
                except Exception as exc:
                    st.error(f"Experiment failed: {exc}")

    result, rec = latest_experiment()
    st.markdown("#### Latest experiment")
    if result:
        st.write(
            f"`{result.get('experiment_id')}` · symbols {rec.get('symbols')} · "
            f"timeframes {rec.get('timeframes')} · model version {rec.get('model_version')}"
        )
        rq = result.get("regime_quality") or {}
        if rq:
            sel_key = st.selectbox("Dataset", list(rq.keys()), key="lab_rq_key")
            model_arm = st.selectbox("Regime model", list(rq[sel_key].keys()), key="lab_rq_arm")
            m = rq[sel_key][model_arm]
            if isinstance(m, dict) and not m.get("error"):
                q1, q2, q3, q4 = st.columns(4)
                q1.metric("Accuracy", _fmt(m.get("accuracy"), 3))
                q2.metric("Macro F1", _fmt(m.get("macro_f1"), 3))
                q3.metric("Brier", _fmt(m.get("brier_score"), 3))
                q4.metric("Uncertain rate", _fmt((m.get("uncertain_rate") or 0) * 100, 1, "%"))
                cm = m.get("confusion_matrix")
                if cm:
                    cmdf = pd.DataFrame(cm["matrix"], index=cm["labels"], columns=cm["labels"])
                    st.markdown("**Confusion matrix**")
                    st.dataframe(cmdf, width="stretch")
                fi = m.get("feature_importance") or {}
                if fi:
                    st.markdown("**Feature importance (top 12)**")
                    ser = pd.Series(fi).sort_values(ascending=False).head(12)
                    st.bar_chart(ser)
                if m.get("state_summary"):
                    st.markdown("**HMM states**")
                    st.dataframe(pd.DataFrame(m["state_summary"]), hide_index=True,
                                 width="stretch")
                st.caption("Calibrated probabilities: " + ("yes" if m.get("calibrated") else "no/not applicable"))
            else:
                st.error(f"Regime model failed: {m.get('error') if isinstance(m, dict) else m}")
        if st.button("Request promotion of this model (needs human approval)", key="lab_promote"):
            aid = storage.request_approval(
                "deploy_production_model",
                f"Promote model from experiment {result.get('experiment_id')}; "
                f"symbols={rec.get('symbols')}; timeframes={rec.get('timeframes')}",
                requested_by=user,
            )
            storage.log_event(user, "approval_requested", f"deploy_production_model #{aid}")
            st.info(f"Approval request #{aid} created. No model was deployed.")
        if rec and rec.get("logs_json"):
            with st.expander("Experiment step logs"):
                try:
                    st.dataframe(pd.DataFrame(json.loads(rec["logs_json"])),
                                 hide_index=True, width="stretch")
                except Exception:
                    st.text(rec["logs_json"][:2000])
    else:
        st.caption("No experiment recorded yet.")

    st.markdown("#### Experiment history")
    hist = storage.list_experiments(limit=20)
    if hist:
        hrows = []
        for r in hist:
            try:
                res = json.loads(r.get("results_json") or "{}")
                arms_r = res.get("arms") or {}
                best = max(arms_r, key=lambda a: float(arms_r[a].get("net_pnl", 0.0))) if arms_r else "-"
                best_pnl = arms_r.get(best, {}).get("net_pnl") if best != "-" else None
                trades = arms_r.get(best, {}).get("trades") if best != "-" else None
            except Exception:
                best, best_pnl, trades = "-", None, None
            hrows.append({
                "Experiment": r.get("experiment_id"), "Created": r.get("created_at"),
                "Symbols": r.get("symbols"), "Timeframes": r.get("timeframes"),
                "Models": r.get("model_type"), "Best arm": best,
                "Best net PnL": round(float(best_pnl), 2) if best_pnl is not None else None,
                "Trades": trades, "Dataset": r.get("dataset_version"),
                "Status": r.get("status"),
            })
        st.dataframe(pd.DataFrame(hrows), hide_index=True, width="stretch")
        st.caption("Compare experiments in this table. All runs share the recorded config and costs.")
    else:
        st.caption("No experiments stored yet.")

    st.markdown("#### Models and promotion requests")
    models = storage.list_models(limit=10)
    if models:
        st.dataframe(pd.DataFrame([
            {"Model": m.get("model_id"), "Type": m.get("model_type"),
             "Version": m.get("version"), "Status": m.get("status"),
             "Mean macro F1": (m.get("metrics") or {}).get("macro_f1"),
             "ECE": (m.get("metrics") or {}).get("ece"),
             "Data version": str(m.get("data_version") or "")[:60],
             "Trained until": m.get("trained_until")}
            for m in models
        ]), hide_index=True, width="stretch")
        st.caption("Only a status 'champion' model is used by the Trading Runner.")
    else:
        st.caption("No models registered yet. The rule baseline is the champion.")
    promos = storage.list_promotion_requests(limit=10)
    if promos:
        st.dataframe(pd.DataFrame([
            {"Request": p.get("request_id"), "Model": p.get("model_id"),
             "Status": p.get("status"), "Approval": p.get("approval_id"),
             "Requested by": p.get("requested_by"), "Created": p.get("created_at")}
            for p in promos
        ]), hide_index=True, width="stretch")
        st.caption(
            "An admin approves the linked approval in Agent Activity, then runs "
            "learning_jobs.py activate. A request alone never changes the model. No live trading."
        )
    else:
        st.caption("No promotion requests yet.")


# ─────────────────────────────────────────────────────────────────────────────
# PAGE: AGENT ACTIVITY
# ─────────────────────────────────────────────────────────────────────────────

def page_agent(user: str) -> None:
    st.subheader("Agent Activity")
    st.caption(
        "The agent can read data, validate it, run approved experiments, compare models and "
        "write reports. It cannot change production rules, deploy models, connect trading "
        "accounts, enable live trading or place real-money orders without human approval."
    )
    dd = st.session_state.get("loaded_data")
    if dd:
        with st.form("agent_form"):
            c1, c2, c3 = st.columns(3)
            template = c1.selectbox("Approved experiment", list(APPROVED_EXPERIMENTS.keys()), key="ag_template")
            arms_default = APPROVED_EXPERIMENTS[template]["arms"]
            arms = c2.multiselect("Arms", arms_default,
                                  default=[a for a in arms_default if a in ("baseline", "rule")],
                                  format_func=_arm_label, key="ag_arms")
            cost_pct = c3.selectbox("Round-trip cost %", [0.30, 0.14, 0.0], index=0, key="ag_cost")
            c4, c5, c6 = st.columns(3)
            n_folds = c4.number_input("Folds", 2, 5, 2, 1, key="ag_folds")
            min_train = c5.number_input("Min train bars", 60, 1000, 150, 10, key="ag_mintrain")
            min_test = c6.number_input("Min test bars", 20, 500, 40, 5, key="ag_mintest")
            run_btn = st.form_submit_button("Run research agent", type="primary")
        if run_btn:
            if not arms:
                st.error("Select at least one arm.")
            else:
                try:
                    with st.spinner("Agent is running the research workflow…"):
                        agent = ResearchAgent(created_by=user)
                        run = agent.run_workflow(
                            [{"symbol": dd["symbol"], "timeframe": dd["timeframe"], "df": dd["df"]}],
                            config={
                                "template": template, "arms": arms, "cost_pct": float(cost_pct),
                                "cost_sensitivity_pct": sorted({0.0, 0.14, float(cost_pct)}),
                                "n_folds": int(n_folds), "min_train": int(min_train),
                                "min_test": int(min_test), "min_confidence": 0.45,
                                "vp_window": min(200, max(60, len(dd["df"]) // 4)), "vp_bins": 30,
                                "holdout_frac": 0.2 if template == "single_arm_holdout" else 0.0,
                                "model_kwargs": {"n_states": 4},
                            },
                        )
                    st.session_state["last_agent_run"] = run.to_dict(include_result=False)
                    rows = storage.list_experiments(limit=1)
                    st.session_state["last_experiment_record"] = rows[0] if rows else None
                    st.session_state["current_regime"] = None
                    st.rerun()
                except Exception as exc:
                    st.error(f"Agent run failed: {exc}")
    else:
        st.info("Load market data in the sidebar to let the agent run an experiment.")

    run_data = st.session_state.get("last_agent_run")
    if run_data:
        st.markdown("#### Last agent run")
        status = run_data.get("status", "?")
        st.write(f"Experiment `{run_data.get('experiment_id')}` · status **{status}**")
        if run_data.get("error"):
            st.error(run_data["error"])
        steps = pd.DataFrame(run_data.get("steps") or [])
        if not steps.empty:
            st.markdown("**Steps**")
            st.dataframe(steps[["number", "name", "status", "detail"]], hide_index=True,
                         width="stretch")
        if run_data.get("findings"):
            st.markdown("**Findings**")
            for f in run_data["findings"]:
                st.write(f"- {f}")
        if run_data.get("recommendations"):
            st.markdown("**Recommendations**")
            for r in run_data["recommendations"]:
                st.write(f"- {r}")
        if run_data.get("report"):
            with st.expander("Full research report", expanded=False):
                st.markdown(run_data["report"])

    st.markdown("#### Approvals (human decision)")
    approvals = storage.list_approvals(limit=20)
    if approvals:
        st.dataframe(pd.DataFrame(approvals), hide_index=True, width="stretch")
        pending = [a for a in approvals if a.get("status") == "pending"]
        if pending and _is_admin(user):
            opts = {f"#{a['id']} {a['action']}: {a['detail'][:60]}": a["id"] for a in pending}
            choice = st.selectbox("Pending request", list(opts.keys()), key="ag_approval")
            b1, b2 = st.columns(2)
            if b1.button("Approve", key="ag_approve"):
                storage.decide_approval(opts[choice], True, user, role=_user_role(user))
                storage.log_event(user, "approval_granted", f"#{opts[choice]}")
                st.success("Approved. This does not deploy or trade by itself.")
            if b2.button("Reject", key="ag_reject"):
                storage.decide_approval(opts[choice], False, user, role=_user_role(user))
                storage.log_event(user, "approval_rejected", f"#{opts[choice]}")
                st.warning("Rejected.")
        elif pending:
            st.caption("Only an admin (owner account or role 'admin') can approve or reject requests.")
    else:
        st.caption("No approval requests yet.")

    st.markdown("#### Experiment history")
    hist = storage.list_experiments(limit=10)
    if hist:
        st.dataframe(pd.DataFrame([
            {"Experiment": r.get("experiment_id"), "Created": r.get("created_at"),
             "Models": r.get("model_type"), "Symbols": r.get("symbols"),
             "Timeframes": r.get("timeframes"), "Dataset": r.get("dataset_version"),
             "Status": r.get("status"), "Created by": r.get("created_by")}
            for r in hist
        ]), hide_index=True, width="stretch")
    else:
        st.caption("No experiments yet.")

    st.markdown("#### Audit trail")
    audit = storage.list_audit(limit=30)
    if audit:
        st.dataframe(pd.DataFrame(audit), hide_index=True, width="stretch")
    else:
        st.caption("No audit events yet.")


# ─────────────────────────────────────────────────────────────────────────────
# PAGE: RISK MONITOR
# ─────────────────────────────────────────────────────────────────────────────

def _execution_status() -> Optional[dict[str, Any]]:
    path = Path(os.environ.get("VPOFA_EXEC_DB") or (_data_root() / "execution.db"))
    if not path.exists():
        return None
    try:
        conn = sqlite3.connect(str(path))
        conn.row_factory = sqlite3.Row
        acc = conn.execute("SELECT equity, halted FROM account WHERE id = 1").fetchone()
        open_rows = conn.execute(
            "SELECT symbol, side, qty, entry, stop, tp, status FROM trades "
            "WHERE status IN ('PENDING','OPEN','UNKNOWN')"
        ).fetchall()
        conn.close()
        open_trades = []
        for r in open_rows:
            row = dict(r)
            qty = row.get("qty")
            entry = row.get("entry")
            stop = row.get("stop")
            row["risk_usd"] = (
                abs(float(entry) - float(stop)) * float(qty)
                if qty is not None and entry is not None and stop is not None else None
            )
            open_trades.append(row)
        return {
            "path": str(path),
            "equity": float(acc["equity"]) if acc else None,
            "halted": bool(acc["halted"]) if acc else False,
            "open_trades": open_trades,
        }
    except sqlite3.Error:
        return None


def page_risk(user: str) -> None:
    st.subheader("Risk Monitor")
    risk_cfg = StrategyRiskConfig()
    result, _ = latest_experiment()
    ex = _execution_status()
    dd = st.session_state.get("loaded_data")

    st.markdown("#### Configured limits")
    lim = pd.DataFrame([
        {"Limit": "Risk per trade", "Value": f"{risk_cfg.risk_per_trade_pct:.2f}% of equity"},
        {"Limit": "Max open positions (account cap, all streams)", "Value": str(risk_cfg.max_account_positions)},
        {"Limit": "Max open risk (account)", "Value": f"{risk_cfg.max_account_risk_pct:.2f}% of equity"},
        {"Limit": "Max daily loss", "Value": f"{risk_cfg.max_daily_loss_pct:.2f}%"},
        {"Limit": "Max drawdown (halt)", "Value": f"{risk_cfg.max_drawdown_pct:.2f}%"},
        {"Limit": "Max exposure", "Value": f"{risk_cfg.max_exposure_pct:.0f}% of equity"},
        {"Limit": "Correlation limit", "Value": str(risk_cfg.correlation_limit)},
        {"Limit": "Min reward / cost ratio", "Value": str(risk_cfg.min_reward_cost_ratio)},
        {"Limit": "Max holding bars", "Value": str(risk_cfg.max_holding_bars)},
        {"Limit": "Kill switch (strategy config)", "Value": "ON" if risk_cfg.kill_switch else "OFF"},
    ])
    st.dataframe(lim, hide_index=True, width="stretch")

    st.markdown("#### Current state")
    if result:
        arms = list(result["arms"].keys())
        arm = st.selectbox("Backtest arm", arms, format_func=_arm_label, key="risk_arm")
        a = result["arms"][arm]
        dd_curve = a.get("drawdown_curve") or []
        cur_dd = float(dd_curve[-1]["drawdown_pct"]) if dd_curve else 0.0
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Current drawdown (backtest)", _fmt(cur_dd, 2, "%"))
        c2.metric("Max drawdown (backtest)", _fmt(a.get("max_drawdown_pct"), 2, "%"))
        c3.metric("Exposure (backtest)", _fmt(a.get("exposure_pct"), 1, "%"))
        c4.metric("Open positions (backtest)", 0)
    else:
        st.caption("No backtest yet. Risk state for a backtest appears after an experiment.")

    st.markdown("#### Paper / testnet execution service")
    if ex:
        c1, c2, c3 = st.columns(3)
        c1.metric("Service equity", _fmt(ex["equity"], 2))
        c2.metric("Kill switch / halt", "ON" if ex["halted"] else "OFF")
        c3.metric("Open or pending orders", len(ex["open_trades"]))
        if ex["open_trades"]:
            st.dataframe(pd.DataFrame(ex["open_trades"]), hide_index=True, width="stretch")
        else:
            st.caption("No open paper/testnet orders.")
    else:
        st.caption(
            "Execution service database not found. Start execution_service.py in paper mode "
            "(default) or testnet mode. There is no live-money mode in this build."
        )

    paper = storage.list_paper_trades(user)
    open_paper = [t for t in paper if str(t.get("outcome", "")).upper() == "OPEN"]
    st.markdown("#### Dashboard paper trades")
    st.write(f"Open paper trades logged for this user: **{len(open_paper)}**")
    if open_paper:
        st.dataframe(pd.DataFrame(open_paper), hide_index=True, width="stretch")
    if dd:
        st.markdown("#### Correlation exposure")
        st.caption(
            f"Only one symbol is loaded ({dd['symbol']}). Correlation exposure needs two or "
            "more open symbols with return history, so it is not measured here."
        )
    st.caption(
        "Position size never increases because a model reports high confidence. Risk limits "
        "are checked before every entry."
    )


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR AND MAIN
# ─────────────────────────────────────────────────────────────────────────────

def _sidebar_data_controls() -> None:
    st.sidebar.markdown("### Market data")
    local_pairs = list_local_datasets()
    symbol_opts = sorted(set(SYMBOLS.keys()) | {s for s, _ in local_pairs})
    symbol = st.sidebar.selectbox("Symbol", symbol_opts, index=0, key="sb_symbol")
    tf = st.sidebar.selectbox("Timeframe", TIMEFRAMES, index=1, key="sb_tf")
    source = st.sidebar.radio("Source", ["Local file", "Fetch public data"], key="sb_source")
    limit = st.sidebar.slider("Bars to fetch (public)", 200, 1000, 600, 100, key="sb_limit")
    if st.sidebar.button("Load / refresh data", key="sb_load"):
        try:
            if source == "Local file":
                df = find_local_dataset(symbol, tf)
                if df is None:
                    st.sidebar.error(f"No local dataset for {symbol} {tf}.")
                    return
                rep = validate_ohlcv(df, tf, symbol)
            else:
                df, rep = fetch_public_data(symbol, tf, limit)
            if not rep.ok:
                st.sidebar.error("Data validation failed: " + "; ".join(rep.errors[:4]))
                return
            version = dataset_version(df, tf, symbol)
            st.session_state["loaded_data"] = {
                "df": df, "symbol": symbol, "timeframe": tf, "version": version,
                "quality": rep.to_dict(), "order_flow_source": df.attrs.get(
                    "order_flow_source", PROVENANCE_OHLCV_PROXY),
                "source": source,
            }
            st.session_state["current_regime"] = None
            st.session_state["regime_cache"] = {}
            if rep.warnings:
                st.sidebar.warning("; ".join(rep.warnings[:2]))
        except Exception as exc:
            st.sidebar.error(f"Load failed: {exc}")

    dd = st.session_state.get("loaded_data")
    if dd:
        st.sidebar.caption(
            f"Loaded: {dd['symbol']} {dd['timeframe']} · {len(dd['df'])} bars\n\n"
            f"Version: `{dd['version'][:28]}`\n\n"
            f"Order flow: {dd['order_flow_source']}\n\n"
            f"Range: {dd['df'].index[0].date()} to {dd['df'].index[-1].date()}"
        )
    else:
        st.sidebar.caption("No data loaded. Choose a source and press Load.")


def main() -> None:
    user = _login_gate()
    if not user:
        return

    st.markdown(
        f"<div style='font-size:1.6rem;font-weight:700;color:#0f172a;'>VPOFA v{MODEL_VERSION} "
        "— Market Regime Intelligence &amp; Research</div>"
        "<div style='color:#64748b;font-size:.85rem;margin-bottom:.6rem;'>"
        "Evidence-driven research platform. No profitability is promised. "
        "Live trading is disabled in this build.</div>",
        unsafe_allow_html=True,
    )

    st.sidebar.markdown("### Account")
    st.sidebar.write(f"Signed in as **{user}** ({_user_role(user)})")
    if st.sidebar.button("Sign out", key="sb_logout"):
        for k in ("auth_user", "loaded_data", "current_regime", "regime_cache",
                  "last_agent_run", "last_experiment_record"):
            st.session_state.pop(k, None)
        st.rerun()
    st.sidebar.divider()
    _sidebar_data_controls()
    st.sidebar.divider()

    # Auto rule-based current regime on first data load (cheap, no training).
    dd = st.session_state.get("loaded_data")
    if dd and not st.session_state.get("current_regime"):
        try:
            st.session_state["current_regime"] = _get_regime_state(
                dd["df"], dd["version"], "rule", min_confidence=0.45,
                vp_window=min(150, max(60, len(dd["df"]) // 4)),
            )
        except Exception:
            pass

    tabs = st.tabs([
        "Overview", "Equity & Drawdown", "Regime Monitor", "Strategy Performance",
        "Trade History", "ML Lab", "Agent Activity", "Risk Monitor",
    ])
    with tabs[0]:
        page_overview(user)
    with tabs[1]:
        page_equity()
    with tabs[2]:
        page_regime()
    with tabs[3]:
        page_performance()
    with tabs[4]:
        page_trades()
    with tabs[5]:
        page_ml_lab(user)
    with tabs[6]:
        page_agent(user)
    with tabs[7]:
        page_risk(user)


if __name__ == "__main__":
    main()
