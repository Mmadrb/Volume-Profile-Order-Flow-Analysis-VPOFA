"""AI Research Agent for VPOFA v4.4 (Phase 6).

The agent orchestrates a complete research workflow:

  1. inspect data availability
  2. identify data-quality problems
  3. select an approved research experiment
  4. prepare the dataset (data version + hash)
  5. generate regime features
  6. train candidate models (inside walk-forward folds)
  7. perform chronological walk-forward validation
  8. run comparable strategy backtests (arms A/B/C/D)
  9. analyze performance
 10. compare experiments
 11. identify weaknesses
 12. recommend the next experiment
 13. produce a research report

Every run is stored in the experiment registry with the data version,
config snapshot, results and step logs. Assumptions do not change silently:
the config is recorded with the experiment and reused for comparisons.

Autonomy:
  The agent MAY read data, validate it, run approved training and backtests,
  compare models, write reports and recommend changes.
  The agent MUST ask for explicit human approval before changing production
  trading rules, deploying a model, connecting a trading account with
  trading permissions, enabling live trading or placing real-money orders.
  This module never bypasses risk limits and never places orders.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd

import storage
from data_layer import DataQualityReport, dataset_version, frame_hash, prepare_ohlcv, validate_ohlcv
from ml_pipeline import MODEL_VERSION
from regime_engine import REGIME_FEATURES, build_regime_features, label_regime, regime_metrics
from research_engine import (
    ARM_LABELS, normalize_datasets, recommend_next_experiment, run_research_experiment,
    summarize_weaknesses,
)
from strategy_engine import StrategyRiskConfig

# Approved experiment templates. The agent may only run one of these.
APPROVED_EXPERIMENTS: dict[str, dict[str, Any]] = {
    "regime_filter_comparison": {
        "description": "Compare arms A (baseline), B (rule), C (LightGBM) and D (HMM) "
                       "regime filters with identical data, costs and risk limits.",
        "arms": ["baseline", "rule", "lightgbm", "hmm"],
        "defaults": {"cost_pct": 0.30, "cost_sensitivity_pct": [0.0, 0.14, 0.30]},
    },
    "single_arm_holdout": {
        "description": "Run one arm with a final holdout (last part of data untouched "
                       "by walk-forward tuning).",
        "arms": ["baseline", "lightgbm"],
        "defaults": {"cost_pct": 0.30, "holdout_frac": 0.2},
    },
    "timeframe_scan": {
        "description": "Run the same comparison for each timeframe in the dataset.",
        "arms": ["baseline", "lightgbm"],
        "defaults": {"cost_pct": 0.30},
    },
}

# Actions that always need explicit human approval. The agent never performs them.
SENSITIVE_ACTIONS = {
    "change_production_rules": "Change production trading rules",
    "deploy_production_model": "Deploy a model to production",
    "connect_trading_account": "Connect a trading account with trading permissions",
    "enable_live_trading": "Enable live trading",
    "place_real_money_order": "Place a real-money order",
}

DEFAULT_WORKFLOW_CONFIG: dict[str, Any] = {
    "template": "regime_filter_comparison",
    "arms": ["baseline", "rule", "lightgbm", "hmm"],
    "cost_pct": 0.30,
    "cost_sensitivity_pct": [0.0, 0.14, 0.30],
    "funding_rate_per_8h": 0.0001,
    "n_folds": 5,
    "embargo_bars": 10,
    "min_train": 200,
    "min_test": 50,
    "min_confidence": 0.45,
    "vp_window": 200,
    "vp_bins": 40,
    "include_vp": True,
    "holdout_frac": 0.0,
    "initial_capital": 10000.0,
    "model_kwargs": {"n_states": 4},
    "risk": {
        "risk_per_trade_pct": 1.0,
        "max_account_positions": 1,
        "max_daily_loss_pct": 3.0,
        "max_drawdown_pct": 20.0,
        "max_exposure_pct": 100.0,
        "min_reward_cost_ratio": 3.0,
        "max_holding_bars": 10,
    },
}

ProgressFn = Optional[Callable[[str, str, dict[str, Any]], None]]


@dataclass
class AgentStep:
    number: int
    name: str
    status: str = "pending"       # pending | running | done | failed | skipped
    detail: str = ""
    started_at: Optional[str] = None
    finished_at: Optional[str] = None


@dataclass
class AgentRun:
    experiment_id: str
    status: str = "running"
    steps: list[AgentStep] = field(default_factory=list)
    logs: list[dict[str, Any]] = field(default_factory=list)
    result: Optional[dict[str, Any]] = None
    report: str = ""
    error: str = ""
    findings: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)
    approval_requests: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self, include_result: bool = True) -> dict[str, Any]:
        d = {
            "experiment_id": self.experiment_id,
            "status": self.status,
            "steps": [s.__dict__ for s in self.steps],
            "logs": self.logs,
            "report": self.report,
            "error": self.error,
            "findings": self.findings,
            "recommendations": self.recommendations,
            "approval_requests": self.approval_requests,
        }
        if include_result:
            d["result"] = self.result
        return d


class ResearchAgent:
    """Evidence-driven research workflow. It never changes trading rules."""

    STEP_NAMES = [
        "inspect_data_availability",
        "identify_data_quality_problems",
        "select_approved_experiment",
        "prepare_dataset",
        "generate_features",
        "train_candidate_models",
        "walk_forward_validation",
        "run_strategy_backtests",
        "analyze_performance",
        "compare_experiments",
        "identify_weaknesses",
        "recommend_next_experiment",
        "produce_research_report",
    ]

    def __init__(self, created_by: str = "agent", progress: ProgressFn = None) -> None:
        self.created_by = created_by
        self.progress = progress
        storage.init_db()

    # ── helpers ──────────────────────────────────────────────────────────
    def _emit(self, step: AgentStep, run: AgentRun, status: str, detail: str = "") -> None:
        step.status = status
        if detail:
            step.detail = detail
        now = datetime.now(timezone.utc).isoformat()
        if status == "running":
            step.started_at = now
        if status in ("done", "failed", "skipped"):
            step.finished_at = now
        run.logs.append({
            "time": now, "step": step.number, "name": step.name,
            "status": status, "detail": detail[:1000],
        })
        if self.progress is not None:
            try:
                self.progress(step.name, status, {"detail": detail, "step": step.number})
            except Exception:
                pass

    def _audit(self, action: str, detail: str) -> None:
        try:
            storage.log_event(self.created_by, action, detail[:1000])
        except Exception:
            pass

    # ── approval gates ───────────────────────────────────────────────────
    def requires_approval(self, action: str) -> bool:
        return action in SENSITIVE_ACTIONS

    def request_human_approval(self, action: str, detail: str, run: Optional[AgentRun] = None) -> int:
        """Create a pending approval request. Does not perform the action."""
        if action not in SENSITIVE_ACTIONS:
            raise ValueError(f"Unknown sensitive action: {action!r}")
        aid = storage.request_approval(action, detail, requested_by=self.created_by)
        self._audit("approval_requested", f"{action}: {detail}")
        if run is not None:
            run.approval_requests.append({
                "id": aid, "action": action, "detail": detail, "status": "pending",
            })
        return aid

    def perform_sensitive(self, action: str, detail: str = "") -> None:
        """Sensitive actions are blocked here. They need an approved human action."""
        if action in SENSITIVE_ACTIONS:
            aid = self.request_human_approval(action, detail)
            raise PermissionError(
                f"Action '{action}' needs explicit human approval (request id {aid}). "
                "The agent cannot perform it."
            )
        raise ValueError(f"Unknown sensitive action: {action!r}")

    # ── workflow ─────────────────────────────────────────────────────────
    def run_workflow(
        self,
        datasets: Any,
        config: Optional[dict[str, Any]] = None,
        *,
        experiment_id: Optional[str] = None,
    ) -> AgentRun:
        cfg = dict(DEFAULT_WORKFLOW_CONFIG)
        cfg.update(config or {})
        template = str(cfg.get("template", "regime_filter_comparison"))
        exp_id = experiment_id or (
            f"exp-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
        )
        run = AgentRun(
            experiment_id=exp_id,
            steps=[AgentStep(number=i + 1, name=n) for i, n in enumerate(self.STEP_NAMES)],
        )
        self._audit("agent_start", f"{exp_id} template={template}")
        try:
            self._run_steps(run, datasets, cfg, template, exp_id)
            run.status = "completed"
            self._audit("agent_complete", f"{exp_id} status={run.status}")
        except Exception as exc:
            run.status = "failed"
            run.error = str(exc)
            run.logs.append({
                "time": datetime.now(timezone.utc).isoformat(), "step": 0,
                "name": "workflow", "status": "failed", "detail": str(exc)[:1000],
            })
            self._audit("agent_failed", f"{exp_id}: {exc}")
        return run

    def _run_steps(
        self, run: AgentRun, datasets: Any, cfg: dict[str, Any], template: str, exp_id: str,
    ) -> None:
        steps = run.steps

        # 1. Data availability
        st = steps[0]
        self._emit(st, run, "running")
        dsets = normalize_datasets(datasets)
        if not dsets:
            self._emit(st, run, "failed", "No datasets provided.")
            raise ValueError("No datasets provided.")
        availability = []
        for d in dsets:
            df = d["df"]
            availability.append({
                "symbol": d["symbol"], "timeframe": d["timeframe"],
                "rows": int(len(df) if df is not None else 0),
                "start": str(df.index[0]) if df is not None and len(df) else None,
                "end": str(df.index[-1]) if df is not None and len(df) else None,
                "hash": frame_hash(df) if df is not None and len(df) else None,
            })
        run.findings.append(
            "Data available: " + ", ".join(
                f"{a['symbol']} {a['timeframe']} ({a['rows']} bars)" for a in availability
            )
        )
        self._emit(st, run, "done", f"{len(availability)} dataset(s)")

        # 2. Data quality
        st = steps[1]
        self._emit(st, run, "running")
        quality: list[dict[str, Any]] = []
        failing: list[str] = []
        prepared: list[dict[str, Any]] = []
        for d in dsets:
            df = d["df"]
            rep: DataQualityReport = validate_ohlcv(df, d["timeframe"], d["symbol"])
            quality.append({"symbol": d["symbol"], "timeframe": d["timeframe"],
                            "order_flow_source": getattr(df, "attrs", {}).get("order_flow_source", "n/a"),
                            **rep.to_dict()})
            if not rep.ok:
                failing.append(f"{d['symbol']} {d['timeframe']}: {'; '.join(rep.errors)}")
            if "atr_smoothed" not in getattr(df, "columns", []):
                df = prepare_ohlcv(df, d["timeframe"])
            prepared.append({"symbol": d["symbol"], "timeframe": d["timeframe"], "df": df})
            if rep.warnings:
                run.findings.append(
                    f"{d['symbol']} {d['timeframe']} data warnings: {'; '.join(rep.warnings[:3])}"
                )
        if failing:
            self._emit(st, run, "failed", "; ".join(failing)[:900])
            raise ValueError("Data quality failed: " + "; ".join(failing))
        self._emit(st, run, "done", f"{len(prepared)} dataset(s) passed validation")
        quality_by_key = {f"{q['symbol']}|{q['timeframe']}": q for q in quality}

        # 3. Select approved experiment
        st = steps[2]
        self._emit(st, run, "running")
        if template not in APPROVED_EXPERIMENTS:
            self._emit(st, run, "failed", f"Experiment template '{template}' is not approved.")
            raise ValueError(f"Experiment template '{template}' is not approved.")
        tmpl = APPROVED_EXPERIMENTS[template]
        arms = list(cfg.get("arms") or tmpl["arms"])
        allowed_arms = set(tmpl["arms"])
        if not set(arms) <= allowed_arms:
            self._emit(st, run, "failed", f"Arms {set(arms) - allowed_arms} are not in template.")
            raise ValueError(f"Arms not approved for template '{template}': {set(arms) - allowed_arms}")
        for k, v in tmpl.get("defaults", {}).items():
            cfg.setdefault(k, v)
        if "cost_sensitivity_pct" in cfg and not isinstance(cfg["cost_sensitivity_pct"], (list, tuple)):
            cfg["cost_sensitivity_pct"] = [cfg["cost_sensitivity_pct"]]
        config_snapshot = json.loads(json.dumps(cfg, default=str))
        self._emit(st, run, "done", f"template={template}, arms={arms}")

        # 4. Prepare dataset (versions)
        st = steps[3]
        self._emit(st, run, "running")
        versions = {}
        for d in prepared:
            ver = dataset_version(d["df"], d["timeframe"], d["symbol"])
            versions[f"{d['symbol']}|{d['timeframe']}"] = ver
        combined = frame_hash(pd.DataFrame({"versions": pd.Series(versions)}))[:16]
        self._emit(st, run, "done", f"dataset_version={combined}")

        # 5. Features (causal)
        st = steps[4]
        self._emit(st, run, "running")
        feature_summary = []
        for d in prepared:
            feats = build_regime_features(
                d["df"], vp_window=int(cfg["vp_window"]), vp_bins=int(cfg["vp_bins"]),
                include_vp=bool(cfg.get("include_vp", True)),
            )
            labels = label_regime(feats)
            feature_summary.append({
                "symbol": d["symbol"], "timeframe": d["timeframe"],
                "features": int(len(REGIME_FEATURES)),
                "valid_rows": int(labels.notna().sum()),
                "label_distribution": {
                    str(k): int(v) for k, v in labels.dropna().value_counts().items()
                },
            })
        self._emit(st, run, "done", f"{len(REGIME_FEATURES)} causal regime features")

        # 6-8. Train, walk-forward, backtest (one experiment call)
        st = steps[5]
        self._emit(st, run, "running", "training starts inside walk-forward folds")
        st7, st8 = steps[6], steps[7]
        self._emit(st7, run, "running")
        self._emit(st8, run, "running")
        risk = StrategyRiskConfig(**cfg.get("risk", {}))
        result = run_research_experiment(
            prepared,
            arms=arms,
            cost_pct=float(cfg["cost_pct"]),
            cost_sensitivity_pct=tuple(cfg["cost_sensitivity_pct"]),
            funding_rate_per_8h=float(cfg["funding_rate_per_8h"]),
            risk=risk,
            initial_capital=float(cfg["initial_capital"]),
            n_folds=int(cfg["n_folds"]),
            embargo_bars=int(cfg["embargo_bars"]),
            min_train=int(cfg["min_train"]),
            min_test=int(cfg["min_test"]),
            min_confidence=float(cfg["min_confidence"]),
            vp_window=int(cfg["vp_window"]),
            vp_bins=int(cfg["vp_bins"]),
            include_vp=bool(cfg.get("include_vp", True)),
            holdout_frac=float(cfg.get("holdout_frac", 0.0)),
            model_kwargs=dict(cfg.get("model_kwargs") or {}),
            save=True,
            created_by=self.created_by,
            experiment_id=exp_id,
            validate=False,
        )
        run.result = result
        self._emit(st, run, "done", f"models trained for arms {[a for a in arms if a != 'baseline']}")
        self._emit(st7, run, "done", "walk-forward out-of-sample predictions ready")
        self._emit(st8, run, "done", f"{len(arms)} arms backtested at identical costs")

        # 9. Analyze performance
        st = steps[8]
        self._emit(st, run, "running")
        for arm, a in result["arms"].items():
            if not a.get("trades"):
                continue
            run.findings.append(
                f"{arm}: {a['trades']} trades, net PnL {a['net_pnl']:.2f} "
                f"({a['net_profit_pct']:.2f}%), profit factor {a['profit_factor']:.2f}, "
                f"max DD {a['max_drawdown_pct']:.1f}%, expectancy CI "
                f"[{a['expectancy_ci_low']}, {a['expectancy_ci_high']}]"
                if a.get("expectancy_ci_low") is not None else
                f"{arm}: {a['trades']} trades, net PnL {a['net_pnl']:.2f}"
            )
        self._emit(st, run, "done")

        # 10. Compare experiments
        st = steps[9]
        self._emit(st, run, "running")
        previous = []
        try:
            for rec in storage.list_experiments(limit=10):
                if rec.get("experiment_id") == exp_id:
                    continue
                previous.append(rec)
        except Exception as exc:
            run.logs.append({"time": datetime.now(timezone.utc).isoformat(),
                             "step": st.number, "name": st.name, "status": "warning",
                             "detail": f"Could not read experiment history: {exc}"})
        comparison_to_history = self._compare_to_history(result, previous)
        result["history_comparison"] = comparison_to_history
        n_history = len(comparison_to_history)
        self._emit(st, run, "done", f"compared with {n_history} previous experiment(s)")

        # 11. Identify weaknesses
        st = steps[10]
        self._emit(st, run, "running")
        weaknesses = summarize_weaknesses(result)
        result["weaknesses"] = weaknesses
        run.findings.extend(weaknesses)
        self._emit(st, run, "done", f"{len(weaknesses)} weakness(es) found")

        # 12. Recommend next experiment
        st = steps[11]
        self._emit(st, run, "running")
        recs = recommend_next_experiment(result, weaknesses)
        result["recommendations"] = recs
        run.recommendations = recs
        self._emit(st, run, "done", f"{len(recs)} recommendation(s)")

        # 13. Report
        st = steps[12]
        self._emit(st, run, "running")
        report = build_report(
            result, quality_by_key=quality_by_key, feature_summary=feature_summary,
            weaknesses=weaknesses, recommendations=recs, config_snapshot=config_snapshot,
            experiment_id=exp_id, template=template, dataset_versions=versions,
            history_comparison=comparison_to_history,
        )
        run.report = report
        result["report"] = report
        try:
            safe_result = _json_safe_result(result)
            storage.update_experiment(
                exp_id, results=safe_result,
                logs=run.logs, status="completed",
            )
        except Exception as exc:
            run.logs.append({"time": datetime.now(timezone.utc).isoformat(),
                             "step": st.number, "name": st.name, "status": "warning",
                             "detail": f"Could not update experiment record: {exc}"})
        self._emit(st, run, "done", "research report produced")

    def _compare_to_history(
        self, result: dict[str, Any], previous: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        best_arm = max(result["arms"], key=lambda a: float(result["arms"][a].get("net_pnl", 0.0)))
        cur = result["arms"][best_arm]
        for rec in previous:
            try:
                prev_results = json.loads(rec.get("results_json") or "{}")
            except (TypeError, json.JSONDecodeError):
                continue
            pre_arms = prev_results.get("arms") or {}
            if not pre_arms:
                continue
            same_arm = best_arm in pre_arms
            key_arm = best_arm if same_arm else max(
                pre_arms, key=lambda a: float(pre_arms[a].get("net_pnl", 0.0)))
            pa = pre_arms[key_arm]
            out.append({
                "experiment_id": rec.get("experiment_id"),
                "arm": best_arm if same_arm else key_arm,
                "same_arm": bool(same_arm),
                "previous_net_pnl": float(pa.get("net_pnl", 0.0) or 0.0),
                "current_net_pnl": float(cur.get("net_pnl", 0.0)),
                "delta_net_pnl": float(cur.get("net_pnl", 0.0)) - float(pa.get("net_pnl", 0.0) or 0.0),
            })
        return out


# ─────────────────────────────────────────────────────────────────────────────
# REPORT
# ─────────────────────────────────────────────────────────────────────────────

def _fmt(v: Any, digits: int = 2) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, float):
        if not np.isfinite(v):
            return "inf" if v > 0 else "0"
        return f"{v:.{digits}f}"
    return str(v)


def build_report(
    result: dict[str, Any],
    *,
    quality_by_key: dict[str, Any],
    feature_summary: list[dict[str, Any]],
    weaknesses: list[str],
    recommendations: list[str],
    config_snapshot: dict[str, Any],
    experiment_id: str,
    template: str,
    dataset_versions: dict[str, str],
    history_comparison: list[dict[str, Any]],
) -> str:
    lines: list[str] = []
    lines.append(f"# VPOFA research report - {experiment_id}")
    lines.append("")
    lines.append(f"- Template: `{template}`")
    lines.append(f"- Created: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")
    lines.append(f"- Model version: {MODEL_VERSION}")
    lines.append("- This is a technical research report, not financial advice.")
    lines.append("")
    lines.append("## Data")
    for d in result.get("datasets", []):
        lines.append(
            f"- {d['symbol']} {d['timeframe']}: {d['rows']} bars, {d['start']} to {d['end']}, "
            f"version `{d['dataset_version']}`"
        )
    for key, q in quality_by_key.items():
        lines.append(
            f"- Quality {key}: errors={len(q.get('errors', []))}, "
            f"warnings={len(q.get('warnings', []))}, gaps={q.get('counts', {}).get('gaps', 0)}, "
            f"duplicates={q.get('counts', {}).get('duplicates', 0)}, "
            f"order-flow source={q.get('order_flow_source') or q.get('checks', {}).get('order_flow_source', 'n/a')}"
        )
    lines.append("")
    lines.append("## Assumptions (same for every arm)")
    lines.append(f"- Costs: {config_snapshot.get('cost_sensitivity_pct')} round trip, "
                 f"flat funding {config_snapshot.get('funding_rate_per_8h')} per 8h")
    lines.append(f"- Walk-forward: {config_snapshot.get('n_folds')} folds, "
                 f"embargo {config_snapshot.get('embargo_bars')} bars, "
                 f"min train {config_snapshot.get('min_train')}, min test {config_snapshot.get('min_test')}")
    lines.append(f"- Risk: {config_snapshot.get('risk')}")
    lines.append(f"- Holdout fraction: {config_snapshot.get('holdout_frac', 0.0)}")
    lines.append("")
    lines.append("## Regime features")
    for f in feature_summary:
        lines.append(
            f"- {f['symbol']} {f['timeframe']}: {f['features']} features, "
            f"{f['valid_rows']} valid rows, labels {f['label_distribution']}"
        )
    lines.append("")
    lines.append("## Arm results (net of costs)")
    lines.append("")
    lines.append("| Arm | Trades | Net PnL | Net % | Profit factor | Max DD % | Expectancy | "
                 "95% CI | Win rate | Sharpe | Sortino | Exposure % |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|")
    for arm, a in result.get("arms", {}).items():
        ci = f"[{_fmt(a.get('expectancy_ci_low'))}, {_fmt(a.get('expectancy_ci_high'))}]"
        lines.append(
            f"| {ARM_LABELS.get(arm, arm)} | {a.get('trades', 0)} | {_fmt(a.get('net_pnl'))} | "
            f"{_fmt(a.get('net_profit_pct'))} | {_fmt(a.get('profit_factor'))} | "
            f"{_fmt(a.get('max_drawdown_pct'))} | {_fmt(a.get('expectancy'))} | {ci} | "
            f"{_fmt((a.get('win_rate') or 0) * 100)}% | {_fmt(a.get('sharpe_ratio'))} | "
            f"{_fmt(a.get('sortino_ratio'))} | {_fmt(a.get('exposure_pct'))} |"
        )
    lines.append("")
    lines.append("## Cost sensitivity (net PnL)")
    cost_labels = sorted({
        label for a in result.get("arms", {}).values()
        for label in (a.get("cost_sensitivity") or {}).keys()
    }, key=lambda s: float(s.rstrip("%")))
    if cost_labels:
        lines.append("| Arm | " + " | ".join(cost_labels) + " |")
        lines.append("|---" * (len(cost_labels) + 1) + "|")
        for arm, a in result.get("arms", {}).items():
            cs = a.get("cost_sensitivity") or {}
            lines.append(f"| {arm} | " + " | ".join(
                _fmt((cs.get(lbl) or {}).get("net_pnl")) for lbl in cost_labels
            ) + " |")
        lines.append("")
    comparison = result.get("comparison") or {}
    if any(comparison.get(a) for a in comparison):
        lines.append("## Compared with baseline")
        lines.append("| Arm | Delta expectancy | Delta net PnL | Delta trades |")
        lines.append("|---|---:|---:|---:|")
        for arm, c in comparison.items():
            if not c:
                continue
            lines.append(
                f"| {arm} | {_fmt(c.get('delta_expectancy'))} | {_fmt(c.get('delta_net_pnl'))} | "
                f"{c.get('delta_trades')} |"
            )
        lines.append("")
    rq = result.get("regime_quality") or {}
    if rq:
        lines.append("## Regime classification quality (out-of-sample folds)")
        lines.append("| Dataset | Model | Accuracy | Macro F1 | Brier | Uncertain % | Persistence |")
        lines.append("|---|---|---:|---:|---:|---:|---:|")
        for key, per_arm in rq.items():
            for arm, m in per_arm.items():
                if not isinstance(m, dict) or m.get("error"):
                    lines.append(f"| {key} | {arm} | failed: {m.get('error', 'error')} | | | | |")
                    continue
                lines.append(
                    f"| {key} | {arm} | {_fmt(m.get('accuracy'), 3)} | "
                    f"{_fmt(m.get('macro_f1'), 3)} | {_fmt(m.get('brier_score'), 3)} | "
                    f"{_fmt((m.get('uncertain_rate') or 0) * 100, 1)} | "
                    f"{_fmt(m.get('persistence'), 3)} |"
                )
        lines.append("")
    if history_comparison:
        lines.append("## Comparison with earlier experiments")
        for h in history_comparison:
            lines.append(
                f"- {h['experiment_id']} ({h['arm']}): net PnL {_fmt(h['previous_net_pnl'])} -> "
                f"{_fmt(h['current_net_pnl'])} (delta {_fmt(h['delta_net_pnl'])})"
            )
        lines.append("")
    lines.append("## Weaknesses")
    lines.extend([f"- {w}" for w in weaknesses] or ["- None found by the automatic checks."])
    lines.append("")
    lines.append("## Recommended next experiments")
    lines.extend([f"- {r}" for r in recommendations])
    lines.append("")
    lines.append("## Claim rule")
    lines.append(
        "No claim of edge unless: at least 100 trades, the 95% confidence range of net "
        "expectancy is above zero, the sign repeats on both assets, and it repeats in "
        "at least two of three time periods. If the range includes zero, the result is "
        "'no measurable edge'. With 6 to 20 trades it is 'not enough data'."
    )
    return "\n".join(lines)


def _json_safe_result(result: dict[str, Any]) -> dict[str, Any]:
    from research_engine import _json_safe
    return _json_safe({k: v for k, v in result.items() if k != "_datasets"})


# ─────────────────────────────────────────────────────────────────────────────
# CONVENIENCE ENTRY POINTS
# ─────────────────────────────────────────────────────────────────────────────

def run_agent_workflow(
    datasets: Any, config: Optional[dict[str, Any]] = None,
    created_by: str = "agent", progress: ProgressFn = None,
) -> AgentRun:
    return ResearchAgent(created_by=created_by, progress=progress).run_workflow(datasets, config)


def agent_activity_summary(limit: int = 20) -> dict[str, Any]:
    """Data for the Agent Activity dashboard page."""
    return {
        "experiments": storage.list_experiments(limit=limit),
        "approvals": storage.list_approvals(limit=limit),
        "audit": storage.list_audit(limit=limit * 2),
    }
