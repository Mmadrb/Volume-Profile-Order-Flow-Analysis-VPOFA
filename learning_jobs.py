"""VPOFA Learning Jobs (scheduled, outside the trading loop, v4.5).

A job:
  1. reads paper outcomes and checks the paper evidence gate;
  2. trains and evaluates a challenger regime model with purged walk-forward;
  3. applies the promotion gates (ADR-007 to ADR-009);
  4. writes a PromotionRequest in 'awaiting_approval' only when all gates pass.

It never changes the champion model by itself, never changes trading rules
and never places an order. An admin approves the linked approval record,
then `activate_promotion` (admin only) sets the champion.

Contract: DATA_API_CONTRACTS.md section 6.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import secrets
import sys
from datetime import datetime, timezone
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

import storage
import shadow_engine as se
from engine_contracts import (
    DEFAULT_RULE_MODEL, FEATURE_SET_VERSION, SCHEMA_VERSION, PAPER_STREAMS, MarketSnapshot,
    iso_utc, is_admin_role, json_safe, make_snapshot_fetcher, normalize_symbol,
    parse_utc, stream_of, utc_now,
)
from ml_engine import save_regime_model
from regime_engine import (
    REGIMES, LightGBMRegimeDetector, build_regime_features, label_regime,
    regime_metrics, walk_forward_regime_predictions,
)

# Accepted promotion rules (ADR-007, ADR-008, ADR-009).
MIN_EVAL_TRADES_TOTAL = 30
MIN_PROMOTION_TRADES_PER_STREAM = 30
MIN_PROMOTION_TRADES_TOTAL = 100
MIN_PAPER_WEEKS = 4.0
ECE_CAP = 0.05
ECE_DELTA_CAP = 0.02
# Shadow gate: the challenger arm needs this many closed shadow trades on
# forward bars; the champion arm needs the evaluation minimum for a fair match.
MIN_SHADOW_TRADES_TOTAL = MIN_PROMOTION_TRADES_TOTAL
MIN_SHADOW_BASELINE_TRADES = MIN_EVAL_TRADES_TOTAL

PROB_COLS = [f"prob_{r}" for r in REGIMES]


# ─────────────────────────────────────────────────────────────────────────────
# PAPER EVIDENCE AND ECE
# ─────────────────────────────────────────────────────────────────────────────

def _stream_id(s: Any) -> str:
    if isinstance(s, str):
        return s
    if s.get("stream"):
        return str(s["stream"])
    return stream_of(s["symbol"], s["timeframe"])


def paper_readiness(outcomes: list[dict[str, Any]], streams: Optional[list[Any]] = None,
                    *, now: Optional[pd.Timestamp] = None,
                    model_id: Optional[str] = None, mode: Optional[str] = None,
                    ) -> dict[str, Any]:
    """Check paper trading weeks and closed-trade minimums (ADR-007/008).

    Optional ``model_id`` and ``mode`` filters link the evidence to one model
    version and one execution mode. Evidence from another model or mode does
    not count.
    """
    stream_ids = [_stream_id(s) for s in (streams if streams is not None else PAPER_STREAMS)]
    per = {sid: 0 for sid in stream_ids}
    other = 0
    skipped = 0
    times: list[pd.Timestamp] = []
    for o in outcomes or []:
        if model_id is not None and str(o.get("model_id") or "") != str(model_id):
            skipped += 1
            continue
        if mode is not None and str(o.get("mode") or "") != str(mode):
            skipped += 1
            continue
        sid = str(o.get("stream") or "")
        if sid in per:
            per[sid] += 1
        else:
            other += 1
        for key in ("entry_ts", "exit_ts"):
            t = parse_utc(o.get(key))
            if t is not None:
                times.append(t)
    total = int(sum(per.values()))
    span_days = 0.0
    if len(times) >= 2:
        span_days = max(0.0, (max(times) - min(times)).total_seconds() / 86400.0)
    weeks = span_days / 7.0
    missing = [sid for sid in stream_ids if per[sid] < MIN_PROMOTION_TRADES_PER_STREAM]
    reasons: list[str] = []
    if total < MIN_EVAL_TRADES_TOTAL:
        reasons.append(f"Initial evaluation needs at least {MIN_EVAL_TRADES_TOTAL} closed trades in total (has {total}).")
    if total < MIN_PROMOTION_TRADES_TOTAL:
        reasons.append(f"Promotion needs at least {MIN_PROMOTION_TRADES_TOTAL} closed trades in total (has {total}).")
    if missing:
        reasons.append(
            f"Promotion needs at least {MIN_PROMOTION_TRADES_PER_STREAM} closed trades in each stream "
            f"(short: {', '.join(f'{m}={per[m]}' for m in missing)})."
        )
    if weeks < MIN_PAPER_WEEKS - 1e-9:
        reasons.append(f"Promotion needs at least {MIN_PAPER_WEEKS:.0f} weeks of paper trading (has {weeks:.2f}).")
    if now is not None and outcomes:
        pass  # time span is measured from outcome timestamps, not the wall clock
    evaluation_ready = total >= MIN_EVAL_TRADES_TOTAL
    promotion_ready = (
        total >= MIN_PROMOTION_TRADES_TOTAL
        and weeks >= MIN_PAPER_WEEKS - 1e-9
        and bool(stream_ids)
        and all(per[sid] >= MIN_PROMOTION_TRADES_PER_STREAM for sid in stream_ids)
    )
    return {
        "total_trades": total, "per_stream": per, "other_trades": int(other),
        "span_days": round(float(span_days), 3), "weeks": round(float(weeks), 3),
        "evaluation_ready": bool(evaluation_ready), "promotion_ready": bool(promotion_ready),
        "min_eval_total": MIN_EVAL_TRADES_TOTAL,
        "min_promotion_total": MIN_PROMOTION_TRADES_TOTAL,
        "min_promotion_per_stream": MIN_PROMOTION_TRADES_PER_STREAM,
        "min_weeks": MIN_PAPER_WEEKS,
        "missing_streams": missing, "reasons": reasons,
        "model_id_filter": None if model_id is None else str(model_id),
        "mode_filter": None if mode is None else str(mode),
        "skipped_unlinked": int(skipped),
    }


def compute_ece(metrics: Optional[dict[str, Any]]) -> Optional[float]:
    """Expected calibration error from regime_metrics reliability bins.

    ECE = sum over bins (n_bin / n) * |mean_confidence - accuracy|.
    """
    if not isinstance(metrics, dict):
        return None
    rel = metrics.get("reliability") or []
    n = float(metrics.get("n") or 0.0)
    if not rel or n <= 0:
        return None
    total = 0.0
    covered = 0.0
    for b in rel:
        nb = float(b.get("n") or 0.0)
        if nb <= 0:
            continue
        total += nb * abs(float(b.get("accuracy") or 0.0) - float(b.get("mean_confidence") or 0.0))
        covered += nb
    if covered <= 0:
        return None
    return float(total / covered)


def ece_gate(candidate_ece: Optional[float], baseline_ece: Optional[float],
             *, cap: float = ECE_CAP, delta_cap: float = ECE_DELTA_CAP) -> dict[str, Any]:
    """ADR-009: absolute ECE <= 0.05 and increase vs the current model <= 0.02."""
    reasons: list[str] = []
    if candidate_ece is None or not np.isfinite(float(candidate_ece)):
        return {
            "pass": False, "candidate_ece": None,
            "baseline_ece": None if baseline_ece is None else round(float(baseline_ece), 6),
            "delta": None, "absolute_cap": float(cap), "delta_cap": float(delta_cap),
            "reasons": ["Candidate ECE is not available."],
        }
    cand = float(candidate_ece)
    base = None if baseline_ece is None else float(baseline_ece)
    ok_abs = cand <= float(cap) + 1e-12
    delta = None if base is None else cand - base
    ok_rel = True if delta is None else delta <= float(delta_cap) + 1e-12
    if not ok_abs:
        reasons.append(f"Candidate ECE {cand:.4f} is above the absolute cap {cap:.2f}.")
    if not ok_rel:
        reasons.append(
            f"Candidate ECE is {delta:.4f} above the current model (limit {delta_cap:.2f})."
        )
    return {
        "pass": bool(ok_abs and ok_rel), "candidate_ece": round(cand, 6),
        "baseline_ece": None if base is None else round(base, 6),
        "delta": None if delta is None else round(delta, 6),
        "absolute_cap": float(cap), "delta_cap": float(delta_cap), "reasons": reasons,
    }


# ─────────────────────────────────────────────────────────────────────────────
# PAIRED BOOTSTRAP
# ─────────────────────────────────────────────────────────────────────────────

def _probs_matrix(preds: pd.DataFrame, index: pd.Index) -> np.ndarray:
    p = preds.reindex(index)[PROB_COLS].to_numpy(dtype=float)
    p = np.nan_to_num(p, nan=1.0 / len(REGIMES), posinf=0.0, neginf=0.0)
    p = np.clip(p, 1e-9, None)
    return p / p.sum(axis=1, keepdims=True)


def _logloss(y_true: np.ndarray, probs: np.ndarray) -> float:
    cols = list(REGIMES)
    idx = np.array([cols.index(v) if v in cols else 0 for v in y_true])
    return float(-np.mean(np.log(probs[np.arange(len(y_true)), idx])))


def paired_bootstrap(
    y_true: np.ndarray, probs_a: np.ndarray, probs_b: np.ndarray,
    pred_a: np.ndarray, pred_b: np.ndarray,
    *, n_boot: int = 1000, block: int = 10, seed: int = 42,
    groups: Optional[Any] = None,
) -> dict[str, Any]:
    """Block bootstrap of candidate minus baseline (macro-F1 and log-loss).

    Positive delta_macro_f1 is better. Negative delta_log_loss is better.
    When ``groups`` is given (one stream id per row), blocks are drawn inside
    each stream only, so BTC/ETH and 1h/4h rows are never mixed or treated as
    one continuous series.
    """
    y = np.asarray(y_true, dtype=object)
    n = len(y)
    labels = sorted(set(y) | set(pred_a) | set(pred_b))
    f1_a = float(f1_score(y, pred_a, labels=labels, average="macro", zero_division=0))
    f1_b = float(f1_score(y, pred_b, labels=labels, average="macro", zero_division=0))
    ll_a = _logloss(y, probs_a)
    ll_b = _logloss(y, probs_b)
    out: dict[str, Any] = {
        "n": int(n), "macro_f1_delta": f1_a - f1_b, "log_loss_delta": ll_a - ll_b,
        "macro_f1_ci_low": None, "macro_f1_ci_high": None,
        "log_loss_ci_low": None, "log_loss_ci_high": None,
        "n_boot": 0, "block": int(block),
        "n_groups": 1, "grouped": False,
    }
    if n < max(20, 2 * block):
        return out
    rng = np.random.default_rng(seed)
    if groups is not None:
        g_arr = np.asarray(groups, dtype=object)
        if len(g_arr) != n:
            raise ValueError("groups must have one label per row.")
        group_positions = [np.flatnonzero(g_arr == g) for g in dict.fromkeys(g_arr.tolist())]
        out["n_groups"] = int(len(group_positions))
        out["grouped"] = True
    else:
        group_positions = [np.arange(n)]
    d_f1: list[float] = []
    d_ll: list[float] = []
    for _ in range(int(n_boot)):
        idx_parts: list[np.ndarray] = []
        for pos in group_positions:
            m = len(pos)
            n_blocks = int(np.ceil(m / block))
            starts = rng.integers(0, max(1, m - block + 1), size=n_blocks)
            local = np.concatenate([np.arange(s, min(s + block, m)) for s in starts])[:m]
            idx_parts.append(pos[local])
        idx = np.concatenate(idx_parts)
        yb = y[idx]
        if len(set(yb)) < 2:
            continue
        d_f1.append(
            float(f1_score(yb, pred_a[idx], labels=labels, average="macro", zero_division=0))
            - float(f1_score(yb, pred_b[idx], labels=labels, average="macro", zero_division=0))
        )
        d_ll.append(_logloss(yb, probs_a[idx]) - _logloss(yb, probs_b[idx]))
    if len(d_f1) >= 10:
        out["macro_f1_ci_low"] = float(np.percentile(d_f1, 2.5))
        out["macro_f1_ci_high"] = float(np.percentile(d_f1, 97.5))
        out["log_loss_ci_low"] = float(np.percentile(d_ll, 2.5))
        out["log_loss_ci_high"] = float(np.percentile(d_ll, 97.5))
        out["n_boot"] = int(len(d_f1))
    return json_safe(out)


# ─────────────────────────────────────────────────────────────────────────────
# CHALLENGER TRAINING AND EVALUATION
# ─────────────────────────────────────────────────────────────────────────────

def _model_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    return f"regime-lightgbm-{stamp}-{secrets.token_hex(2)}"


def evaluate_challenger(
    snapshots: list[MarketSnapshot],
    *,
    n_folds: int = 5,
    embargo: int = 10,
    min_train: int = 200,
    min_test: int = 50,
    min_confidence: float = 0.45,
    vp_window: int = 200,
    vp_bins: int = 80,
    seed: int = 42,
    model_version: str = "1.0",
    register: bool = True,
) -> dict[str, Any]:
    """Train and evaluate a LightGBM challenger against the rule baseline.

    Every fold fits features medians, model and calibration on the training
    folder only (G1/G2). Uses the same folds and rows for both models.
    """
    valid_snaps = [s for s in snapshots if s is not None and s.ok]
    if not valid_snaps:
        raise ValueError("No valid MarketSnapshot to train on.")

    per_dataset: dict[str, dict[str, Any]] = {}
    y_parts: list[np.ndarray] = []
    pc_parts: list[np.ndarray] = []
    pr_parts: list[np.ndarray] = []
    dc_parts: list[np.ndarray] = []
    dr_parts: list[np.ndarray] = []
    X_parts: list[pd.DataFrame] = []
    y_train_parts: list[pd.Series] = []
    dataset_versions: list[str] = []
    stream_ids: list[str] = []
    group_parts: list[np.ndarray] = []

    for snap in valid_snaps:
        sid = stream_of(snap.symbol, snap.timeframe)
        features = build_regime_features(
            snap.bars, vp_window=int(vp_window), vp_bins=int(vp_bins), include_vp=True
        )
        labels = label_regime(features)
        kwargs = dict(
            features=features, labels=labels, n_folds=int(n_folds),
            embargo_bars=int(embargo), min_train=int(min_train), min_test=int(min_test),
            min_confidence=float(min_confidence), vp_window=int(vp_window),
            vp_bins=int(vp_bins), include_vp=True, random_state=int(seed),
        )
        wf_c = walk_forward_regime_predictions(snap.bars, "lightgbm", **kwargs)
        wf_r = walk_forward_regime_predictions(snap.bars, "rule", **kwargs)
        idx = wf_c.predictions.index.intersection(wf_r.predictions.index)
        if len(idx) == 0:
            raise ValueError(f"{sid}: candidate and baseline predictions do not align.")
        y = labels.reindex(idx).astype(str).to_numpy(dtype=object)
        pred_c = wf_c.predictions.loc[idx, "regime"].astype(str).to_numpy(dtype=object)
        pred_r = wf_r.predictions.loc[idx, "regime"].astype(str).to_numpy(dtype=object)
        probs_c = _probs_matrix(wf_c.predictions.loc[idx], idx)
        probs_r = _probs_matrix(wf_r.predictions.loc[idx], idx)
        per_dataset[sid] = {
            "symbol": snap.symbol, "timeframe": snap.timeframe,
            "data_version": snap.data_version, "n_oof_rows": int(len(idx)),
            "candidate_metrics": wf_c.metrics, "baseline_metrics": wf_r.metrics,
            "candidate_ece": compute_ece(wf_c.metrics),
            "baseline_ece": compute_ece(wf_r.metrics),
        }
        y_parts.append(y)
        pc_parts.append(probs_c)
        pr_parts.append(probs_r)
        dc_parts.append(pred_c)
        dr_parts.append(pred_r)
        group_parts.append(np.full(len(y), sid, dtype=object))
        dataset_versions.append(f"{sid}={snap.data_version}")
        stream_ids.append(sid)
        X_parts.append(features)
        y_train_parts.append(labels)

    y_all = np.concatenate(y_parts)
    probs_c_all = np.concatenate(pc_parts)
    probs_r_all = np.concatenate(pr_parts)
    pred_c_all = np.concatenate(dc_parts)
    pred_r_all = np.concatenate(dr_parts)

    pooled_c = regime_metrics(y_all, pred_c_all, probs_c_all)
    pooled_c["model_type"] = "lightgbm"
    pooled_r = regime_metrics(y_all, pred_r_all, probs_r_all)
    pooled_r["model_type"] = "rule"
    pooled_c["ece"] = compute_ece(pooled_c)
    pooled_r["ece"] = compute_ece(pooled_r)
    groups_all = np.concatenate(group_parts)
    boot = paired_bootstrap(
        y_all, probs_c_all, probs_r_all, pred_c_all, pred_r_all,
        n_boot=1000, block=max(5, int(embargo)), seed=seed, groups=groups_all,
    )

    # Final challenger fit on all labelled rows (for the artifact only).
    # Key rows by (stream, timestamp): BTC/ETH and 1h/4h share timestamps, so a
    # plain timestamp index has duplicate labels and breaks reindex/alignment.
    keyed_X: list[pd.DataFrame] = []
    keyed_y: list[pd.Series] = []
    for sid, xf, yf in zip(stream_ids, X_parts, y_train_parts):
        mi = pd.MultiIndex.from_arrays(
            [np.full(len(xf), sid, dtype=object), xf.index], names=["stream", "timestamp"]
        )
        keyed_X.append(xf.set_axis(mi))
        keyed_y.append(yf.set_axis(mi))
    X_all = pd.concat(keyed_X).sort_index()
    y_all_train = pd.concat(keyed_y).reindex(X_all.index)
    mask = X_all.notna().any(axis=1) & y_all_train.notna()
    X_fit = X_all.loc[mask]
    y_fit = y_all_train.loc[mask].astype(str)
    det = LightGBMRegimeDetector(min_confidence=float(min_confidence), random_state=int(seed))
    det.fit(X_fit, y_fit)
    new_model_id = _model_id()
    combined_version = "|".join(dataset_versions)
    trained_until = X_fit.index.get_level_values("timestamp").max()
    meta = save_regime_model(
        det, model_id=new_model_id, model_type="lightgbm", version=str(model_version),
        trained_until=iso_utc(trained_until), feature_set_version=FEATURE_SET_VERSION,
        data_version=combined_version, metrics={**pooled_c, "ece": pooled_c.get("ece")},
    )
    result = {
        "schema_version": SCHEMA_VERSION,
        "model_id": new_model_id,
        "model_type": "lightgbm",
        "model_version": str(model_version),
        "artifact_path": meta["artifact_path"],
        "artifact_sha256": meta["artifact_sha256"],
        "trained_until": meta["trained_until"],
        "feature_set_version": FEATURE_SET_VERSION,
        "data_version": combined_version,
        "dataset_versions": dataset_versions,
        "n_training_rows": int(len(X_fit)),
        "n_oof_rows": int(len(y_all)),
        "folds": int(n_folds), "embargo": int(embargo),
        "min_train": int(min_train), "min_test": int(min_test),
        "min_confidence": float(min_confidence),
        "pooled": {"candidate": pooled_c, "baseline": pooled_r},
        "per_dataset": per_dataset,
        "bootstrap": boot,
        "ece": {"candidate": pooled_c.get("ece"), "baseline": pooled_r.get("ece")},
    }
    if register:
        storage.register_model({
            "model_id": new_model_id, "model_type": "lightgbm",
            "version": str(model_version), "artifact_path": meta["artifact_path"],
            "artifact_sha256": meta["artifact_sha256"],
            "trained_until": meta["trained_until"],
            "feature_set_version": FEATURE_SET_VERSION, "data_version": combined_version,
            "status": "candidate",
            "metrics": {
                "ece": pooled_c.get("ece"), "macro_f1": pooled_c.get("macro_f1"),
                "log_loss": pooled_c.get("log_loss"), "accuracy": pooled_c.get("accuracy"),
                "baseline_ece": pooled_r.get("ece"),
                "baseline_macro_f1": pooled_r.get("macro_f1"),
                "baseline_log_loss": pooled_r.get("log_loss"),
            },
            "notes": "Challenger from learning job. Not active.",
        })
    return result


# ─────────────────────────────────────────────────────────────────────────────
# GATES, JOB, ACTIVATION
# ─────────────────────────────────────────────────────────────────────────────

def _gate(passed: bool, detail: str, **extra: Any) -> dict[str, Any]:
    d = {"pass": bool(passed), "detail": detail}
    d.update(json_safe(extra))
    return d


def shadow_evaluation(
    model_id: str, *, champion_id: Optional[str] = None,
    initial_capital: float = 10000.0,
) -> dict[str, Any]:
    """Forward comparison of a challenger model against the champion arm.

    Reads the Shadow Mode ledger written by the Trading Runner. Both arms ran
    on the same forward bars with the same rule, capital, risk config and
    cost model. No order is involved. The challenger arm must have at least
    MIN_SHADOW_TRADES_TOTAL closed trades, the champion arm at least
    MIN_SHADOW_BASELINE_TRADES, and the challenger must have higher net PnL
    and higher expectancy per trade after costs.
    """
    storage.init_db()
    champ = str(champion_id or DEFAULT_RULE_MODEL.get("model_id") or "regime-rule-v1")
    challenger_rows = storage.list_shadow_trades(
        model_id=str(model_id), arm="challenger", status="CLOSED", limit=100000,
    )
    champion_rows = storage.list_shadow_trades(
        model_id=champ, arm="champion", status="CLOSED", limit=100000,
    )
    return se.compare(
        model_id=str(model_id), champion_id=champ,
        challenger_trades=challenger_rows, champion_trades=champion_rows,
        initial_capital=initial_capital, min_trades=MIN_SHADOW_TRADES_TOTAL,
        min_baseline_trades=MIN_SHADOW_BASELINE_TRADES,
    )


def evaluate_gates(
    evaluation: dict[str, Any],
    readiness: dict[str, Any],
    *,
    champion: Optional[dict[str, Any]] = None,
    config_hash: str = "",
) -> dict[str, Any]:
    """Apply ADR-007 to ADR-009 promotion gates. Human approval is separate."""
    gates: dict[str, Any] = {}
    cand = evaluation["pooled"]["candidate"]
    base = evaluation["pooled"]["baseline"]
    boot = evaluation["bootstrap"]

    # G1 reproducible
    ok_repro = bool(evaluation.get("artifact_sha256") and evaluation.get("data_version") and config_hash)
    gates["reproducible"] = _gate(
        ok_repro,
        "Artifact hash, data versions and config hash are recorded." if ok_repro
        else "Missing artifact hash, data version or config hash.",
        artifact_sha256=evaluation.get("artifact_sha256"),
        data_version=evaluation.get("data_version"), config_hash=config_hash,
    )

    # G2 no leakage (by construction; recorded)
    gates["no_leakage"] = _gate(
        True,
        f"Purged walk-forward ({evaluation.get('folds')} folds), embargo {evaluation.get('embargo')} bars, "
        "feature medians, calibration and model fit on the training fold only. "
        "The fit for the artifact uses past rows only.",
        folds=evaluation.get("folds"), embargo=evaluation.get("embargo"),
        min_train=evaluation.get("min_train"), min_test=evaluation.get("min_test"),
    )

    # G3 beats baselines out of sample (paired block bootstrap on the same rows)
    f1_delta = float(boot.get("macro_f1_delta") or 0.0)
    ll_delta = float(boot.get("log_loss_delta") or 0.0)
    f1_low = boot.get("macro_f1_ci_low")
    ll_high = boot.get("log_loss_ci_high")
    point_ok = f1_delta > 0 and ll_delta < 0
    ci_ok = (f1_low is not None and ll_high is not None and f1_low > 0 and ll_high < 0)
    gates["beats_baselines"] = _gate(
        bool(point_ok and ci_ok),
        ("Candidate beats the rule baseline on macro-F1 and log-loss, 95% block-bootstrap CI excludes zero."
         if point_ok and ci_ok else
         f"Not proven: macro-F1 delta {f1_delta:+.4f} (95% CI low {f1_low}), "
         f"log-loss delta {ll_delta:+.4f} (95% CI high {ll_high}). Both must improve with CI excluding zero."),
        macro_f1_delta=f1_delta, macro_f1_ci_low=f1_low, macro_f1_ci_high=boot.get("macro_f1_ci_high"),
        log_loss_delta=ll_delta, log_loss_ci_low=boot.get("log_loss_ci_low"), log_loss_ci_high=ll_high,
    )

    # G4 calibration: ECE <= 0.05 and <= 0.02 above the current model
    reference = "rule baseline"
    baseline_ece = evaluation["ece"].get("baseline")
    if champion and isinstance(champion.get("metrics"), dict):
        champ_ece = champion["metrics"].get("ece")
        if champ_ece is None:
            champ_ece = compute_ece(champion["metrics"])
        if champ_ece is not None:
            baseline_ece = float(champ_ece)
            reference = str(champion.get("model_id") or "champion")
    ece_res = ece_gate(evaluation["ece"].get("candidate"), baseline_ece)
    gates["calibration"] = _gate(
        ece_res["pass"],
        ("; ".join(ece_res["reasons"]) if ece_res["reasons"] else
         f"ECE {ece_res['candidate_ece']:.4f} <= {ECE_CAP:.2f}, and delta vs {reference} "
         f"{ece_res['delta'] if ece_res['delta'] is not None else 'n/a'} <= {ECE_DELTA_CAP:.2f}."),
        reference=reference, **{k: v for k, v in ece_res.items() if k not in ("pass", "reasons")},
    )

    # G5 stable across streams
    per = evaluation.get("per_dataset") or {}
    failures: list[str] = []
    for sid, d in per.items():
        cm = d.get("candidate_metrics") or {}
        bm = d.get("baseline_metrics") or {}
        f1_gap = float(cm.get("macro_f1") or 0.0) - float(bm.get("macro_f1") or 0.0)
        cov_gap = abs(float(cm.get("uncertain_rate") or 0.0) - float(bm.get("uncertain_rate") or 0.0))
        if f1_gap < -0.02:
            failures.append(f"{sid}: macro-F1 {f1_gap:+.3f} vs baseline")
        if cov_gap > 0.10:
            failures.append(f"{sid}: uncertain rate differs by {cov_gap:.3f}")
    gates["stable"] = _gate(
        len(per) > 0 and not failures,
        "No stream worsens macro-F1 by more than 0.02 or shifts uncertain rate by more than 0.10."
        if per and not failures else ("; ".join(failures) or "No per-stream results."),
        streams_checked=sorted(per.keys()), failures=failures,
    )

    # G6 paper evidence: 4 weeks, 30 trades per stream, 100 total
    gates["paper_evidence"] = _gate(
        bool(readiness.get("promotion_ready")),
        ("Paper run meets the minimums: "
         f"{readiness.get('weeks')} weeks, {readiness.get('total_trades')} trades total."
         if readiness.get("promotion_ready") else
         " ".join(readiness.get("reasons") or ["Paper minimums are not met."])),
        weeks=readiness.get("weeks"), total_trades=readiness.get("total_trades"),
        per_stream=readiness.get("per_stream"),
        model_id_filter=readiness.get("model_id_filter"),
        mode_filter=readiness.get("mode_filter"),
    )

    # G7 shadow evidence: the candidate ran in Shadow Mode next to the champion
    # arm on the same forward bars (no orders), and it has more net profit and
    # more expectancy per trade after costs.
    shadow = evaluation.get("shadow") if isinstance(evaluation.get("shadow"), dict) else {}
    shadow_ok = (
        bool(shadow.get("model_id")) and str(shadow.get("model_id")) == str(evaluation.get("model_id"))
        and int(shadow.get("n_trades") or 0) >= MIN_SHADOW_TRADES_TOTAL
        and bool(shadow.get("trade_edge_improved"))
    )
    shadow_detail = (
        f"Challenger ran in shadow mode on forward bars and beat the champion arm after costs: "
        f"{shadow.get('n_trades')} closed shadow trades vs {shadow.get('champion_n_trades')}, "
        f"net PnL delta {shadow.get('net_pnl_delta')}, expectancy delta {shadow.get('expectancy_delta')}."
        if shadow_ok else
        "Blocked: " + " ".join(str(r) for r in (shadow.get("reasons") or [
            "challenger has not run in shadow mode on forward bars yet. "
            "Start it after the learning job with: learning_jobs.py shadow <model_id> --by <admin> --role admin."
        ]))
    )
    gates["shadow_evidence"] = _gate(
        shadow_ok, shadow_detail,
        shadow=shadow or None,
    )
    return gates


def _build_report(run_id: str, evaluation: dict[str, Any], gates: dict[str, Any],
                  readiness: dict[str, Any], status: str) -> str:
    cand = evaluation["pooled"]["candidate"]
    base = evaluation["pooled"]["baseline"]
    lines = [
        f"# Learning run {run_id}", "",
        f"Status: **{status}**  ",
        f"Challenger model: `{evaluation['model_id']}` (LightGBM regime)  ",
        f"Artifact SHA-256: `{evaluation.get('artifact_sha256', '')[:16]}...`  ",
        f"Data: {evaluation.get('data_version')}", "",
        "## Out-of-sample regime quality (purged walk-forward)", "",
        "| Metric | Challenger | Rule baseline |", "|---|---|---|",
        f"| Macro F1 | {cand.get('macro_f1', 0):.4f} | {base.get('macro_f1', 0):.4f} |",
        f"| Log loss | {cand.get('log_loss', 0):.4f} | {base.get('log_loss', 0):.4f} |",
        f"| ECE | {evaluation['ece'].get('candidate')} | {evaluation['ece'].get('baseline')} |",
        f"| Accuracy | {cand.get('accuracy', 0):.4f} | {base.get('accuracy', 0):.4f} |",
        f"| Uncertain rate | {cand.get('uncertain_rate', 0):.3f} | {base.get('uncertain_rate', 0):.3f} |",
        "", "## Promotion gates", "",
        "| Gate | Result | Detail |", "|---|---|---|",
    ]
    for name, g in gates.items():
        lines.append(f"| {name} | {'PASS' if g.get('pass') else 'FAIL'} | {g.get('detail')} |")
    lines += [
        "", "## Paper evidence", "",
        f"- Total closed trades: {readiness.get('total_trades')}",
        f"- Per stream: {readiness.get('per_stream')}",
        f"- Span: {readiness.get('weeks')} weeks ({readiness.get('span_days')} days)",
        f"- Evaluation ready: {readiness.get('evaluation_ready')}; promotion ready: {readiness.get('promotion_ready')}",
        "", "## Control", "",
        "The Learning Engine never promotes a model. If all gates pass, a pending",
        "`deploy_production_model` approval is created for an admin. An admin must",
        "approve it, then run `learning_jobs.py activate <request_id> --by <admin> --role admin`.",
        "No live orders are placed by this job.",
        "", "## Shadow mode (forward bars, no orders)", "",
    ]
    shadow = evaluation.get("shadow") if isinstance(evaluation.get("shadow"), dict) else {}
    if shadow:
        lines += [
            f"- Challenger arm closed shadow trades: {shadow.get('n_trades')}",
            f"- Champion arm closed shadow trades: {shadow.get('champion_n_trades')}",
            f"- Net PnL delta (challenger - champion): {shadow.get('net_pnl_delta')}",
            f"- Expectancy delta: {shadow.get('expectancy_delta')}",
            f"- Trade edge improved: {shadow.get('trade_edge_improved')}",
        ]
        for r in shadow.get("reasons") or []:
            lines.append(f"- {r}")
    else:
        lines.append("- No shadow comparison is recorded for this candidate yet.")
    lines += [
        "",
        "Start shadow mode after the job with: `learning_jobs.py shadow <model_id> --by <admin> --role admin`.",
        "The Trading Runner then evaluates the champion arm and the challenger arm on the same",
        "forward bars, with the same rule, capital, risk config and cost model. No order is sent.",
        "The paper evidence gate counts only outcomes linked to this candidate model version.",
        "The shadow_evidence gate stays closed until forward shadow trading proves an edge.",
    ]
    return "\n".join(lines)


def run_learning_job(
    *,
    streams: Optional[list[Any]] = None,
    source: str = "auto",
    frozen_dir: Optional[str] = None,
    processed_dir: Optional[str] = None,
    snapshot_fetcher: Optional[Callable[[str, str], MarketSnapshot]] = None,
    n_folds: int = 5,
    embargo: int = 10,
    min_train: int = 200,
    min_test: int = 50,
    min_confidence: float = 0.45,
    vp_window: int = 200,
    vp_bins: int = 80,
    seed: int = 42,
    created_by: str = "learning_job",
    now: Optional[pd.Timestamp] = None,
    register: bool = True,
) -> dict[str, Any]:
    """Run one scheduled learning job. Never changes the champion model."""
    storage.init_db()
    stream_entries = list(streams) if streams is not None else [dict(s) for s in PAPER_STREAMS]
    run_id = "learn_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + secrets.token_hex(3)
    fetcher = snapshot_fetcher or make_snapshot_fetcher(
        source, limit=100000, frozen_dir=frozen_dir, processed_dir=processed_dir,
    )
    config = {
        "streams": stream_entries, "source": source, "n_folds": int(n_folds),
        "embargo": int(embargo), "min_train": int(min_train), "min_test": int(min_test),
        "min_confidence": float(min_confidence), "vp_window": int(vp_window),
        "vp_bins": int(vp_bins), "seed": int(seed),
        "ece_cap": ECE_CAP, "ece_delta_cap": ECE_DELTA_CAP,
        "min_paper_weeks": MIN_PAPER_WEEKS,
        "min_trades_per_stream": MIN_PROMOTION_TRADES_PER_STREAM,
        "min_trades_total": MIN_PROMOTION_TRADES_TOTAL,
    }
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()[:16]
    base_result: dict[str, Any] = {"run_id": run_id, "config_hash": config_hash}

    snapshots: list[MarketSnapshot] = []
    errors: list[str] = []
    for s in stream_entries:
        sid = _stream_id(s)
        sym = s.get("symbol") if isinstance(s, dict) else sid.split(":")[0]
        tf = s.get("timeframe") if isinstance(s, dict) else sid.rsplit(":", 1)[-1]
        try:
            snap = fetcher(normalize_symbol(sym), str(tf))
            if snap.ok:
                snapshots.append(snap)
            else:
                errors.append(f"{sid}: invalid data: {'; '.join(snap.errors[:3])}")
        except Exception as exc:
            errors.append(f"{sid}: snapshot failed: {exc}")
    if not snapshots:
        status = "failed"
        msg = "No valid snapshot for any stream. " + " | ".join(errors)
        storage.save_learning_run({
            "run_id": run_id, "status": status, "kind": "regime_challenger",
            "config": config, "results": {"error": msg, "errors": errors},
            "report": f"# Learning run {run_id}\n\nStatus: **failed**\n\n{msg}\n",
            "created_by": created_by,
        })
        return {**base_result, "status": status, "error": msg, "errors": errors, "gates": {}, "all_pass": False}

    try:
        evaluation = evaluate_challenger(
            snapshots, n_folds=n_folds, embargo=embargo, min_train=min_train,
            min_test=min_test, min_confidence=min_confidence, vp_window=vp_window,
            vp_bins=vp_bins, seed=seed, register=register,
        )
    except Exception as exc:
        status = "failed"
        msg = f"Challenger evaluation failed: {exc}"
        storage.save_learning_run({
            "run_id": run_id, "status": status, "kind": "regime_challenger",
            "config": config, "results": {"error": msg, "errors": errors},
            "report": f"# Learning run {run_id}\n\nStatus: **failed**\n\n{msg}\n",
            "created_by": created_by,
        })
        return {**base_result, "status": status, "error": msg, "errors": errors, "gates": {}, "all_pass": False}

    outcomes = storage.list_trade_outcomes(limit=100000)
    readiness = paper_readiness(
        outcomes, streams=stream_entries, now=now,
        model_id=evaluation["model_id"], mode="paper",
    )
    champion = None
    try:
        champion = storage.get_champion_model()
    except Exception:
        champion = None
    champion_id = str((champion or {}).get("model_id")
                      or DEFAULT_RULE_MODEL.get("model_id") or "regime-rule-v1")
    try:
        shadow = shadow_evaluation(evaluation["model_id"], champion_id=champion_id)
    except Exception as exc:
        shadow = {"model_id": evaluation["model_id"], "n_trades": 0,
                  "champion_n_trades": 0, "trade_edge_improved": False,
                  "reasons": [f"Shadow comparison failed: {exc}"], "error": str(exc)}
    evaluation["shadow"] = shadow
    gates = evaluate_gates(evaluation, readiness, champion=champion, config_hash=config_hash)
    all_pass = all(bool(g.get("pass")) for g in gates.values())

    promotion_request_id: Optional[str] = None
    approval_id: Optional[int] = None
    if all_pass:
        promotion_request_id = "prom_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + secrets.token_hex(3)
        summary = (
            f"Promote challenger {evaluation['model_id']} ({evaluation['model_type']}). "
            f"All gates pass. Paper: {readiness.get('total_trades')} trades, {readiness.get('weeks')} weeks. "
            "Admin approval required; no model changes until activation."
        )
        approval_id = storage.request_approval(
            "deploy_production_model", f"{summary} request={promotion_request_id}",
            requested_by=created_by,
        )
        storage.save_promotion_request({
            "request_id": promotion_request_id, "candidate_id": evaluation["model_id"],
            "model_id": evaluation["model_id"], "model_type": evaluation["model_type"],
            "requested_by": created_by, "status": "awaiting_approval",
            "approval_id": approval_id, "summary": summary, "gates": gates,
            "details": {
                "run_id": run_id, "config_hash": config_hash,
                "ece": evaluation["ece"], "bootstrap": evaluation["bootstrap"],
                "data_version": evaluation["data_version"],
                "artifact_sha256": evaluation["artifact_sha256"],
                "paper_readiness": readiness,
                "pooled": {
                    "candidate": {k: evaluation["pooled"]["candidate"].get(k) for k in
                                  ("macro_f1", "log_loss", "accuracy", "ece", "uncertain_rate", "n")},
                    "baseline": {k: evaluation["pooled"]["baseline"].get(k) for k in
                                 ("macro_f1", "log_loss", "accuracy", "ece", "uncertain_rate", "n")},
                },
            },
        })
        storage.log_event(created_by, "promotion_requested",
                          f"{promotion_request_id} model={evaluation['model_id']} approval=#{approval_id}")
        status = "awaiting_approval"
    else:
        status = "gates_failed"

    report = _build_report(run_id, evaluation, gates, readiness, status)
    results = {
        "config_hash": config_hash,
        "model_id": evaluation["model_id"],
        "artifact_sha256": evaluation["artifact_sha256"],
        "data_version": evaluation["data_version"],
        "dataset_versions": evaluation["dataset_versions"],
        "pooled": {
            "candidate": {k: evaluation["pooled"]["candidate"].get(k) for k in
                          ("macro_f1", "log_loss", "accuracy", "brier_score", "ece",
                           "uncertain_rate", "coverage", "n", "persistence")},
            "baseline": {k: evaluation["pooled"]["baseline"].get(k) for k in
                         ("macro_f1", "log_loss", "accuracy", "brier_score", "ece",
                          "uncertain_rate", "coverage", "n", "persistence")},
        },
        "per_dataset": {
            sid: {
                "n_oof_rows": d.get("n_oof_rows"), "data_version": d.get("data_version"),
                "candidate_ece": d.get("candidate_ece"), "baseline_ece": d.get("baseline_ece"),
                "candidate": {k: (d.get("candidate_metrics") or {}).get(k) for k in
                              ("macro_f1", "log_loss", "accuracy", "uncertain_rate", "n")},
                "baseline": {k: (d.get("baseline_metrics") or {}).get(k) for k in
                             ("macro_f1", "log_loss", "accuracy", "uncertain_rate", "n")},
            }
            for sid, d in (evaluation.get("per_dataset") or {}).items()
        },
        "bootstrap": evaluation["bootstrap"],
        "ece": evaluation["ece"],
        "gates": gates,
        "all_pass": all_pass,
        "paper_readiness": readiness,
        "shadow": shadow,
        "promotion_request_id": promotion_request_id,
        "approval_id": approval_id,
        "errors": errors,
    }
    storage.save_learning_run({
        "run_id": run_id, "status": status, "kind": "regime_challenger",
        "config": config, "results": results, "report": report, "created_by": created_by,
    })
    return {
        **base_result, "status": status, "all_pass": all_pass, "gates": gates,
        "promotion_request_id": promotion_request_id, "approval_id": approval_id,
        "model_id": evaluation["model_id"], "ece": evaluation["ece"],
        "bootstrap": evaluation["bootstrap"], "paper_readiness": readiness,
        "shadow": shadow,
        "data_version": evaluation["data_version"], "artifact_sha256": evaluation["artifact_sha256"],
        "errors": errors, "report": report,
    }


def activate_shadow(model_id: str, *, activated_by: str, role: str) -> dict[str, Any]:
    """Admin only: start Shadow Mode for one candidate model.

    Shadow Mode sends no order. The Trading Runner then evaluates the champion
    arm and this challenger arm on the same forward bars. Only one model can
    be in shadow mode at a time; the previous shadow model returns to
    'candidate'. This never changes the champion and never enables live trading.
    """
    if not is_admin_role(role):
        raise PermissionError("Only an admin (owner account or role 'admin') can start shadow mode.")
    storage.init_db()
    row = storage.get_model(model_id)
    if row is None:
        raise ValueError(f"Model {model_id} is not registered.")
    storage.set_shadow_model(model_id)
    storage.log_event(activated_by, "shadow_mode_started", f"model={model_id}")
    return {
        "ok": True, "model_id": model_id, "status": "shadow",
        "live_trading": False, "orders": False, "activated_by": activated_by,
    }


def activate_promotion(request_id: str, *, activated_by: str, role: str) -> dict[str, Any]:
    """Activate an approved promotion. Admin only. Never enables live trading."""
    if not is_admin_role(role):
        raise PermissionError("Only an admin (owner account or role 'admin') can activate a promotion.")
    storage.init_db()
    req = storage.get_promotion_request(request_id)
    if req is None:
        raise ValueError(f"Unknown promotion request: {request_id}")
    model_id = str(req.get("model_id") or "")
    if req.get("status") == "active":
        return {"ok": True, "already_active": True, "request_id": request_id, "model_id": model_id}
    if req.get("status") != "awaiting_approval":
        raise PermissionError(
            f"Promotion request {request_id} is {req.get('status')}, not awaiting_approval."
        )
    approval = storage.get_approval(int(req["approval_id"])) if req.get("approval_id") else None
    if approval is None or approval.get("status") != "approved":
        raise PermissionError(
            "The linked approval is not approved. An admin must approve it in the dashboard first."
        )
    model = storage.get_model(model_id)
    if model is None:
        raise ValueError(f"Model {model_id} is not registered.")
    storage.set_champion_model(model_id, approval_id=int(req["approval_id"]))
    storage.update_promotion_request(request_id, status="active", decided_by=activated_by)
    storage.log_event(activated_by, "model_promoted",
                      f"request={request_id} model={model_id} approval=#{req['approval_id']}")
    return {
        "ok": True, "request_id": request_id, "model_id": model_id,
        "approval_id": req["approval_id"], "activated_by": activated_by, "live_trading": False,
    }


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="VPOFA Learning Jobs (scheduled; never promotes itself)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    rp = sub.add_parser("run", help="Train/evaluate a challenger and apply the promotion gates.")
    rp.add_argument("--source", choices=["auto", "ccxt", "frozen", "processed"], default="auto")
    rp.add_argument("--frozen-dir", default=None)
    rp.add_argument("--processed-dir", default=None)
    rp.add_argument("--streams", default=None, help="CSV SYMBOL:TIMEFRAME (default: four paper streams)")
    rp.add_argument("--folds", type=int, default=5)
    rp.add_argument("--embargo", type=int, default=10)
    rp.add_argument("--min-train", type=int, default=200)
    rp.add_argument("--min-test", type=int, default=50)
    rp.add_argument("--min-confidence", type=float, default=0.45)
    rp.add_argument("--vp-window", type=int, default=200)
    rp.add_argument("--vp-bins", type=int, default=80)
    rp.add_argument("--by", default="learning_job")

    sp = sub.add_parser("paper-status", help="Show paper evidence and promotion requests.")
    sp.add_argument("--streams", default=None)

    ac = sub.add_parser("activate", help="Admin only: activate an approved promotion.")
    ac.add_argument("request_id")
    ac.add_argument("--by", required=True, help="Admin user name")
    ac.add_argument("--role", required=True, help="Admin role: admin or owner")

    sh = sub.add_parser("shadow", help="Admin only: run a candidate model in Shadow Mode (no orders).")
    sh.add_argument("model_id")
    sh.add_argument("--by", required=True, help="Admin user name")
    sh.add_argument("--role", required=True, help="Admin role: admin or owner")

    args = ap.parse_args(argv)
    storage.init_db()

    if args.cmd == "shadow":
        try:
            res = activate_shadow(args.model_id, activated_by=args.by, role=args.role)
        except (PermissionError, ValueError) as exc:
            print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
            return 1
        print(json.dumps(res, indent=2, default=str))
        return 0

    if args.cmd == "paper-status":
        from trading_runner import parse_streams
        streams = parse_streams(args.streams)
        outcomes = storage.list_trade_outcomes(limit=100000)
        readiness = paper_readiness(outcomes, streams=streams)
        print(json.dumps({
            "paper_readiness": readiness,
            "promotion_requests": storage.list_promotion_requests(limit=20),
            "models": storage.list_models(limit=10),
        }, indent=2, default=str))
        return 0

    if args.cmd == "activate":
        try:
            res = activate_promotion(args.request_id, activated_by=args.by, role=args.role)
        except (PermissionError, ValueError) as exc:
            print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
            return 1
        print(json.dumps(res, indent=2, default=str))
        return 0

    from trading_runner import parse_streams
    streams = parse_streams(args.streams)
    res = run_learning_job(
        streams=streams, source=args.source, frozen_dir=args.frozen_dir,
        processed_dir=args.processed_dir, n_folds=args.folds, embargo=args.embargo,
        min_train=args.min_train, min_test=args.min_test, min_confidence=args.min_confidence,
        vp_window=args.vp_window, vp_bins=args.vp_bins, created_by=args.by,
    )
    show = {k: v for k, v in res.items() if k not in ("report",)}
    print(json.dumps(show, indent=2, default=str))
    print()
    print(res.get("report") or "")
    return 1 if res.get("status") == "failed" else 0


if __name__ == "__main__":
    sys.exit(main())
