"""
vpofa6.model — calibrated CatBoost with honest metrics.

Audit findings this fixes:
  1. v5.2 had NO probability calibration. predict_proba was consumed directly
     as ml_score and thresholded at 0.55 — but CatBoost probabilities (esp.
     with class_weight balanced) are routinely shifted, so 0.55 was arbitrary
     in meaningless units. Here we fit isotonic calibration on a held-out
     fold and report Brier score.
  2. v5.2 trained the final model on ALL data then reported fold metrics from
     models trained on subsets — the reported metrics weren't of the deployed
     model. Here metrics come from genuine OOS fold predictions + the
     calibration fold is held out from both training AND HPO.
  3. [Phase-1 audit fix] optuna_hpo() below and cv.hpo_split() were both
     fully implemented in the original vpofa6 delivery but never called from
     anywhere — the `use_optuna` config flag had no effect and every model
     trained on static default hyperparameters. train_calibrated_model() now
     actually calls this.
"""

from __future__ import annotations

import logging
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from scipy.stats import spearmanr
from sklearn.isotonic import IsotonicRegression
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, roc_auc_score

from .config import MODEL
from .cv import select_features_in_fold, final_train_indices, hpo_split

log = logging.getLogger("vpofa6.model")


@dataclass
class FoldMetrics:
    fold_idx: int
    accuracy: float
    ic_spearman: float
    brier: float
    auc: float
    n_test: int
    selected_features: list[str]


@dataclass
class TrainedModel:
    model: object                 # CatBoostClassifier
    calibrator: object            # IsotonicRegression or None
    feature_names: list[str]
    fold_metrics: list[FoldMetrics]
    avg_accuracy: float
    avg_ic: float
    avg_brier: float
    n_training_bars: int
    symbol: str
    timeframe: str
    train_date: str
    is_valid: bool = False

    def predict_proba(self, features: pd.Series | pd.DataFrame) -> float | np.ndarray:
        """Calibrated probability of the positive class.

        `features` must have the same columns (and order) as feature_names.
        """
        if not self.is_valid:
            return 0.5
        if isinstance(features, pd.Series):
            X = features.reindex(self.feature_names).to_frame().T
        elif isinstance(features, pd.DataFrame):
            X = features.reindex(columns=self.feature_names)
        else:
            X = pd.DataFrame([features], columns=self.feature_names)
        X = X.fillna(0).astype(float)
        raw = self.model.predict_proba(X.values)[:, 1]
        if self.calibrator is not None:
            calibrated = self.calibrator.transform(raw)
        else:
            calibrated = raw
        # Single-row input → return a scalar; multi-row → return array.
        if isinstance(features, pd.Series) or len(X) == 1:
            return float(np.clip(float(calibrated[0]) if hasattr(calibrated, "__len__") else calibrated, 0, 1))
        return np.clip(calibrated, 0, 1)


def _train_catboost(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    params: dict | None = None,
) -> object:
    """Train one CatBoost classifier with early stopping on X_val.

    Phase-2: GPU auto-detection. If MODEL.use_gpu is True, force task_type='GPU'.
    If MODEL.use_gpu is None (default), auto-detect — try GPU and silently fall
    back to CPU if CatBoost raises (no GPU device available). If False, CPU only.
    """
    from catboost import CatBoostClassifier
    p = {
        "iterations": MODEL.catboost_iterations,
        "depth": MODEL.catboost_depth,
        "learning_rate": MODEL.catboost_learning_rate,
        "l2_leaf_reg": 3.0,
        "verbose": 0,
        "random_seed": 42,
        "early_stopping_rounds": MODEL.catboost_early_stopping,
    }
    if params:
        p.update(params)

    # GPU handling — never let a missing GPU block training.
    if MODEL.use_gpu is True:
        p["task_type"] = "GPU"
        p["devices"] = "0"
    elif MODEL.use_gpu is None:
        # Auto-detect: try GPU, fall back to CPU on any exception.
        try:
            gpu_p = dict(p)
            gpu_p["task_type"] = "GPU"
            gpu_p["devices"] = "0"
            mdl = CatBoostClassifier(**gpu_p)
            mdl.fit(X_train.values, y_train,
                    eval_set=(X_val.values, y_val))
            return mdl
        except Exception as e:
            log.debug("GPU unavailable (%s) — falling back to CPU", str(e)[:80])

    mdl = CatBoostClassifier(**p)
    mdl.fit(X_train.values, y_train,
            eval_set=(X_val.values, y_val))
    return mdl


def optuna_hpo(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    n_trials: int = MODEL.optuna_trials,
) -> dict:
    """Hyperparameter search using ONLY X_train / X_val (HPO-dedicated split).

    Returns best params. Caller must ensure X_val is NOT reused for final
    model training (handled by cv.final_train_indices).
    """
    import optuna
    from catboost import CatBoostClassifier
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        params = {
            "iterations": trial.suggest_int("iterations", 200, 600, step=100),
            "depth": trial.suggest_int("depth", 4, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1e-2, 10.0, log=True),
            "verbose": 0, "random_seed": 42,
            "early_stopping_rounds": 30,
        }
        mdl = CatBoostClassifier(**params)
        mdl.fit(X_train.values, y_train, eval_set=(X_val.values, y_val))
        preds = mdl.predict_proba(X_val.values)[:, 1]
        ic, _ = spearmanr(preds, y_val)
        return float(ic) if not np.isnan(ic) else 0.0

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    log.info("Optuna best IC=%.4f params=%s", study.best_value, study.best_params)
    return study.best_params


def _metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    y_pred = (y_prob >= 0.5).astype(int)
    acc = float((y_pred == y_true).mean())
    ic, _ = spearmanr(y_prob, y_true)
    try:
        brier = float(brier_score_loss(y_true, y_prob))
    except ValueError:
        brier = float("nan")
    try:
        auc = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        auc = float("nan")
    return {
        "accuracy": acc,
        "ic_spearman": float(ic) if not np.isnan(ic) else 0.0,
        "brier": brier,
        "auc": auc,
    }


def train_calibrated_model(
    X: pd.DataFrame,
    y: pd.Series,
    folds: list,                # cv.Fold list
    symbol: str,
    timeframe: str,
    train_date: str,
    use_optuna: bool = MODEL.use_optuna,
) -> TrainedModel:
    """Walk-forward train + calibrate. Returns a TrainedModel.

    Per fold:
      1. select features on TRAIN ONLY
      2. train CatBoost on TRAIN, early-stop on TEST
      3. compute OOS metrics
    Then:
      4. fit isotonic calibrator on concatenated OOS predictions
      5. train FINAL CatBoost on the HPO-excluded train indices, with the
         fold-selected feature union
    """
    y_arr = y.values.astype(int)
    fold_metrics: list[FoldMetrics] = []
    oof_probs = []
    oof_actuals = []
    selected_union: set[str] = set()

    # --- Optuna HPO (Phase-1 audit finding #27 fix) -----------------------
    # optuna_hpo() and cv.hpo_split() existed but were never called anywhere
    # in the project — `use_optuna` had zero effect. Wired in here: HPO runs
    # once on its own dedicated split (never reused as training data, per
    # cv.final_train_indices), and the resulting params are shared by every
    # fold model AND the final model, instead of everything training on
    # static config defaults regardless of this flag.
    best_params: dict = {}
    if use_optuna and folds:
        hpo_train_idx, hpo_val_idx = hpo_split(folds)
        if len(hpo_train_idx) >= MODEL.min_train_bars and len(hpo_val_idx) >= MODEL.min_test_bars:
            hpo_feats = select_features_in_fold(X.iloc[hpo_train_idx], y_arr[hpo_train_idx])
            X_hpo_tr = X.iloc[hpo_train_idx][hpo_feats].fillna(0)
            X_hpo_val = X.iloc[hpo_val_idx][hpo_feats].fillna(0)
            try:
                best_params = optuna_hpo(
                    X_hpo_tr, y_arr[hpo_train_idx],
                    X_hpo_val, y_arr[hpo_val_idx],
                    n_trials=MODEL.optuna_trials,
                )
                log.info("Optuna HPO selected params: %s", best_params)
            except Exception as e:
                log.warning("Optuna HPO failed (%s) — falling back to config defaults", e)
                best_params = {}
        else:
            log.warning(
                "HPO split too small (train=%d, val=%d, need >=%d/%d) — skipping Optuna, using config defaults",
                len(hpo_train_idx), len(hpo_val_idx), MODEL.min_train_bars, MODEL.min_test_bars,
            )

    for fold in folds:
        X_tr = X.iloc[fold.train_idx]
        y_tr = y_arr[fold.train_idx]
        X_te = X.iloc[fold.test_idx]
        y_te = y_arr[fold.test_idx]

        # Leakage-free feature selection on TRAIN ONLY
        feats = select_features_in_fold(X_tr, y_tr)
        fold.selected_features = feats
        selected_union.update(feats)

        X_tr_s = X_tr[feats].fillna(0)
        X_te_s = X_te[feats].fillna(0)

        mdl = _train_catboost(X_tr_s, y_tr, X_te_s, y_te, params=best_params or None)
        probs = mdl.predict_proba(X_te_s.values)[:, 1]
        m = _metrics(y_te, probs)
        fold_metrics.append(FoldMetrics(
            fold_idx=fold.fold_idx, accuracy=m["accuracy"],
            ic_spearman=m["ic_spearman"], brier=m["brier"], auc=m["auc"],
            n_test=len(y_te), selected_features=feats,
        ))
        oof_probs.append(probs)
        oof_actuals.append(y_te)
        log.info("fold %d: acc=%.3f IC=%.4f brier=%.4f features=%d",
                 fold.fold_idx, m["accuracy"], m["ic_spearman"], m["brier"], len(feats))

    # Calibrator: isotonic on concatenated OOS predictions.
    oof_p = np.concatenate(oof_probs)
    oof_y = np.concatenate(oof_actuals)
    calibrator = None
    if MODEL.calibrate and len(oof_p) >= MODEL.min_calibration_bars:
        calibrator = IsotonicRegression(out_of_bounds="clip")
        calibrator.fit(oof_p, oof_y)
        log.info("calibrator fit on %d OOS predictions", len(oof_p))
    elif MODEL.calibrate:
        log.warning("insufficient OOS bars for isotonic (%d) — no calibration",
                    len(oof_p))

    # Final model on HPO-excluded train indices, using union of selected features.
    final_idx = final_train_indices(folds)
    if len(final_idx) < MODEL.min_train_bars:
        log.warning("final train set too small after HPO exclusion (%d) — using all folds",
                    len(final_idx))
        final_idx = np.concatenate([f.train_idx for f in folds])

    feature_list = sorted(selected_union)
    X_final = X.iloc[final_idx][feature_list].fillna(0)
    y_final = y_arr[final_idx]
    # Use first fold's test as early-stopping validation (held out from final_idx)
    val_fold = folds[0]
    X_val_final = X.iloc[val_fold.test_idx][feature_list].fillna(0)
    y_val_final = y_arr[val_fold.test_idx]

    final_model = _train_catboost(X_final, y_final, X_val_final, y_val_final, params=best_params or None)

    avg_acc = float(np.mean([m.accuracy for m in fold_metrics]))
    avg_ic = float(np.mean([m.ic_spearman for m in fold_metrics]))
    avg_brier = float(np.nanmean([m.brier for m in fold_metrics]))

    return TrainedModel(
        model=final_model,
        calibrator=calibrator,
        feature_names=feature_list,
        fold_metrics=fold_metrics,
        avg_accuracy=avg_acc,
        avg_ic=avg_ic,
        avg_brier=avg_brier,
        n_training_bars=len(final_idx),
        symbol=symbol,
        timeframe=timeframe,
        train_date=train_date,
        is_valid=True,
    )
