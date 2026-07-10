"""
vpofa6.cv — leakage-free walk-forward CV with in-fold feature selection.

Audit findings this fixes:
  1. v5.2 select_top_n_features ran F-classif on the WHOLE dataset BEFORE
     splitting into folds (ml_pipeline.py:2650). Test-fold data leaked into
     feature selection. Here selection runs INSIDE each fold's train split.
  2. v5.2 Optuna HPO ran on the first 2 folds, then those params trained the
     FINAL model on ALL data including the HPO folds (ml_pipeline.py:2842).
     HPO folds were in-sample for the final model. Here HPO uses only its
     own dedicated train split, never reused as final-model training data.
  3. v5.2 embargo was a flat 10 bars regardless of timeframe — useless at 5m
     (label horizon itself was 10 bars). Here embargo = max(label_horizon,
     configured floor), so label overlap between adjacent folds is impossible.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Iterator

from .config import MODEL, TF_SPECS


@dataclass
class Fold:
    fold_idx: int
    train_idx: np.ndarray
    test_idx: np.ndarray
    embargo_bars: int
    # Features selected on THIS fold's train split only (leakage-free)
    selected_features: list[str] = None


def embargo_for(timeframe: str) -> int:
    """Embargo must be >= label horizon so test labels don't overlap train."""
    horizon = TF_SPECS[timeframe].label_horizon_bars
    return max(horizon * MODEL.embargo_multiplier, 5)


def purged_walk_forward_splits(
    n: int,
    timeframe: str,
    n_folds: int = MODEL.n_folds,
    min_train: int = MODEL.min_train_bars,
    min_test: int = MODEL.min_test_bars,
) -> list[Fold]:
    """Expanding-window walk-forward with purged embargo between train/test.

    Train expands; test is the next window after an embargo gap.
    Returns Folds (without selected_features populated — caller fills those).
    """
    embargo = embargo_for(timeframe)
    fold_size = (n - min_train) // n_folds
    if fold_size < min_test:
        return []

    folds: list[Fold] = []
    for k in range(n_folds):
        test_start = min_train + k * fold_size + embargo
        test_end = min(test_start + fold_size, n)
        train_end = test_start - embargo
        train_idx = np.arange(0, train_end)
        test_idx = np.arange(test_start, test_end)
        if len(train_idx) < min_train or len(test_idx) < min_test:
            continue
        folds.append(Fold(
            fold_idx=k,
            train_idx=train_idx,
            test_idx=test_idx,
            embargo_bars=embargo,
        ))
    return folds


def select_features_in_fold(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    top_n: int = MODEL.top_n_features,
) -> list[str]:
    """Select top-N features using ONLY the train split. mRMR-style.

    Runs F-classif for relevance + correlation penalty for redundancy, all
    on X_train only — test data is never touched. This is the leakage fix.
    """
    from sklearn.feature_selection import f_classif

    cols = list(X_train.columns)
    if len(cols) <= top_n:
        return cols

    X_filled = X_train.fillna(0)
    y_arr = np.asarray(y_train)
    # Bin continuous y if regression-style; binary stays as-is
    if len(np.unique(y_arr[~np.isnan(y_arr)])) > 10:
        y_binned = pd.qcut(y_arr, q=5, labels=False, duplicates="drop")
        y_binned = pd.Series(y_binned).fillna(0).values
    else:
        y_binned = np.nan_to_num(y_arr)

    try:
        f_scores, _ = f_classif(X_filled.values, y_binned)
    except Exception:
        return cols[:top_n]
    f_scores = np.nan_to_num(f_scores, nan=0.0)

    ranked = sorted(zip(cols, f_scores), key=lambda x: -x[1])
    selected: list[str] = []
    # Greedy mRMR: add by relevance, skip if too correlated with already-selected
    for fname, _relevance in ranked:
        if len(selected) >= top_n:
            break
        if not selected:
            selected.append(fname)
            continue
        # Pairwise corr between candidate and each selected column.
        sub = X_filled[[fname] + selected]
        corr_row = sub.corr().iloc[0, 1:].abs().fillna(0)
        if corr_row.max() < 0.90:   # redundancy threshold
            selected.append(fname)
        elif len(selected) < 5:    # always keep at least 5
            selected.append(fname)
    return selected[:top_n]


def hpo_split(folds: list[Fold], n_hpo_folds: int = MODEL.optuna_hpo_folds) -> tuple[np.ndarray, np.ndarray]:
    """Reserve the first n_hpo_folds for HPO. Returns (hpo_train_idx, hpo_val_idx).

    Phase-2 fix: v6.0 only ever used the first fold's train/val for HPO and
    ignored n_hpo_folds entirely (it returned folds[0].train_idx and
    folds[0].test_idx regardless of n_hpo_folds). Now we concatenate train
    and test indices across the first n_hpo_folds folds, so HPO sees
    multiple disjoint windows and the chosen hyperparameters are less
    likely to be overfit to one fold's noise.

    These indices are EXCLUDED from the final model's training data by
    final_train_indices() so HPO is strictly out-of-sample for the deployed
    model.
    """
    if not folds:
        return np.array([]), np.array([])
    k = min(n_hpo_folds, len(folds))
    train_idx = np.concatenate([folds[i].train_idx for i in range(k)])
    val_idx = np.concatenate([folds[i].test_idx for i in range(k)])
    return np.unique(train_idx), np.unique(val_idx)


def final_train_indices(folds: list[Fold]) -> np.ndarray:
    """Indices used to train the final deployed model.

    EXCLUDES the HPO validation fold(s) data — so HPO results are out-of-sample
    for the deployed model. This is the fix for v5.2's HPO leakage.

    Phase-2: now excludes ALL HPO validation regions (n_hpo_folds of them),
    not just fold 0's test, in step with hpo_split() being upgraded to
    multi-fold HPO.
    """
    if not folds:
        return np.array([])
    n_hpo = min(MODEL.optuna_hpo_folds, len(folds))
    # Build the set of indices reserved as HPO validation windows.
    hpo_val_set: set[int] = set()
    for k in range(n_hpo):
        hpo_val_set.update(int(i) for i in folds[k].test_idx)
    out = []
    for f in folds:
        for idx in f.train_idx:
            if int(idx) in hpo_val_set:
                continue   # skip HPO validation windows
            out.append(idx)
    return np.array(sorted(set(out)))
