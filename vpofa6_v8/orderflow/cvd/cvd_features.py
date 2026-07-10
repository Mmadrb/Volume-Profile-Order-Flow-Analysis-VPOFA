"""
VPOFA6 V8 — CVD feature extractor.

Converts a CVD series + price series into a compact feature dict for
ML models and rule-based strategies.

Features
--------
* ``cvd_slope``                   — linear regression slope over the last N bars.
* ``cvd_divergence_score``        — +1..-1 strength of recent divergence.
* ``cvd_momentum``                — first difference of CVD (rate of change).
* ``cvd_acceleration``            — second difference of CVD.
* ``cvd_vs_price_correlation``    — rolling Pearson correlation between
                                    CVD and price (positive => trend-confirmed,
                                    negative => divergence).
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class CVDFeatureExtractor:
    """Extract features from a CVD series + aligned price series."""

    def __init__(
        self,
        lookback: int = 20,
        momentum_window: int = 5,
        correlation_window: int = 50,
    ) -> None:
        self.lookback: int = lookback
        self.momentum_window: int = momentum_window
        self.correlation_window: int = correlation_window

    # ── public API ───────────────────────────────────────────────────────
    def extract(self, cvd: pd.Series, price: pd.Series) -> dict[str, float]:
        """
        Extract features at the latest timestamp of ``cvd``.

        ``cvd`` and ``price`` must share an index. The function returns a
        flat dict with all features evaluated at the most recent point.
        """
        if cvd.empty or price.empty:
            return self._empty_features()
        common = cvd.index.intersection(price.index)
        if len(common) < 2:
            return self._empty_features()
        cvd = cvd.loc[common].astype(np.float64)
        price = price.loc[common].astype(np.float64)

        # Slope of CVD over the last ``lookback`` bars
        cvd_slope = self._slope(cvd.tail(self.lookback).values)
        # Momentum = first difference, smoothed over ``momentum_window``
        cvd_diff = cvd.diff().fillna(0.0)
        cvd_momentum = float(cvd_diff.tail(self.momentum_window).mean())
        # Acceleration = second difference
        cvd_acceleration = float(cvd_diff.diff().tail(self.momentum_window).mean())
        # Divergence score: rolling correlation over ``correlation_window``
        cvd_vs_price_corr = self._rolling_corr(
            cvd, price, self.correlation_window
        )
        cvd_divergence_score = -float(cvd_vs_price_corr)  # negative corr => divergence

        return {
            "cvd_slope": cvd_slope,
            "cvd_momentum": cvd_momentum,
            "cvd_acceleration": cvd_acceleration,
            "cvd_vs_price_correlation": float(cvd_vs_price_corr),
            "cvd_divergence_score": cvd_divergence_score,
            "cvd_last": float(cvd.iloc[-1]),
            "price_last": float(price.iloc[-1]),
        }

    def extract_frame(
        self, cvd: pd.Series, price: pd.Series
    ) -> pd.DataFrame:
        """Extract a per-timestamp feature DataFrame over the whole series."""
        common = cvd.index.intersection(price.index)
        if len(common) < 2:
            return pd.DataFrame()
        cvd = cvd.loc[common].astype(np.float64)
        price = price.loc[common].astype(np.float64)
        rows = []
        for i in range(len(common)):
            cvd_slice = cvd.iloc[:i + 1]
            price_slice = price.iloc[:i + 1]
            feats = self.extract(cvd_slice, price_slice)
            feats["ts"] = common[i]
            rows.append(feats)
        df = pd.DataFrame(rows).set_index("ts")
        return df

    # ── private helpers ──────────────────────────────────────────────────
    @staticmethod
    def _slope(y: np.ndarray) -> float:
        if len(y) < 2:
            return 0.0
        x = np.arange(len(y), dtype=np.float64)
        denom = (x * x).sum() - x.sum() ** 2 / len(x)
        if denom == 0:
            return 0.0
        return float(((x * y).sum() - x.sum() * y.sum() / len(y)) / denom)

    @staticmethod
    def _rolling_corr(a: pd.Series, b: pd.Series, window: int) -> float:
        if len(a) < 2 or len(b) < 2:
            return 0.0
        if len(a) < window:
            window = len(a)
        if window < 2:
            return 0.0
        a_tail = a.tail(window).values
        b_tail = b.tail(window).values
        a_std = float(a_tail.std())
        b_std = float(b_tail.std())
        if a_std < 1e-12 or b_std < 1e-12:
            return 0.0
        return float(np.corrcoef(a_tail, b_tail)[0, 1])

    @staticmethod
    def _empty_features() -> dict[str, float]:
        return {
            "cvd_slope": 0.0,
            "cvd_momentum": 0.0,
            "cvd_acceleration": 0.0,
            "cvd_vs_price_correlation": 0.0,
            "cvd_divergence_score": 0.0,
            "cvd_last": 0.0,
            "price_last": 0.0,
        }


__all__ = ["CVDFeatureExtractor"]
