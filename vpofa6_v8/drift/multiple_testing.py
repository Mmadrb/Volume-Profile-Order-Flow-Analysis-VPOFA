"""
Multiple-testing correction for drift detection.

When testing N features simultaneously for drift, the family-wise error
rate (FWER) inflates. We implement four standard corrections:

  - Bonferroni (1936): simplest, most conservative. FWER ≤ α.
  - Holm-Bonferroni (1979): step-down; uniformly more powerful than Bonferroni.
  - Benjamini-Hochberg (1995): controls FDR (False Discovery Rate).
  - Benjamini-Yekutieli (2001): BH with dependency-robust correction.

Each method takes a list of p-values and returns a list of booleans
(True = reject the null = drift detected), in the original order.
"""
from __future__ import annotations

import logging
from typing import Sequence

import numpy as np

logger = logging.getLogger(__name__)


class MultipleTestingCorrection:
    """
    Multiple-testing corrections for simultaneous drift tests.

    All methods return a `list[bool]` of the same length as the input
    p-values, where True = reject H0 (drift detected).
    """

    # ── Bonferroni ─────────────────────────────────────────────────────────
    @staticmethod
    def bonferroni(p_values: Sequence[float], alpha: float = 0.05) -> list[bool]:
        """
        Bonferroni correction: reject H0_i if p_i ≤ α / N.

        Reference: Bonferroni (1936); Dunn (1961).
        """
        n = len(p_values)
        if n == 0:
            return []
        threshold = alpha / n
        return [bool(p <= threshold) for p in p_values]

    # ── Benjamini-Hochberg ─────────────────────────────────────────────────
    @staticmethod
    def benjamini_hochberg(p_values: Sequence[float], alpha: float = 0.05) -> list[bool]:
        """
        BH (FDR-control) procedure:

            1. Order p-values: p_(1) ≤ p_(2) ≤ ... ≤ p_(N).
            2. Find the largest k such that p_(k) ≤ k * α / N.
            3. Reject all H_(i) for i ≤ k.

        Reference: Benjamini & Hochberg (1995).
        """
        n = len(p_values)
        if n == 0:
            return []
        p_arr = np.asarray(p_values, dtype=float)
        # Sort with original indices
        order = np.argsort(p_arr)
        sorted_p = p_arr[order]
        # Find largest k where p_(k) <= k*alpha/N
        ks = np.arange(1, n + 1)
        thresholds = ks * alpha / n
        reject_sorted = sorted_p <= thresholds
        # If any reject, find the cutoff k
        if not reject_sorted.any():
            return [False] * n
        k_max = int(np.max(np.where(reject_sorted)[0]))
        # Reject all p with rank ≤ k_max + 1 (1-indexed → 0-indexed = k_max)
        reject_flags_sorted = np.zeros(n, dtype=bool)
        reject_flags_sorted[: k_max + 1] = True
        # Un-sort
        reject_flags = np.zeros(n, dtype=bool)
        reject_flags[order] = reject_flags_sorted
        return reject_flags.tolist()

    # ── Holm-Bonferroni ────────────────────────────────────────────────────
    @staticmethod
    def holm_bonferroni(p_values: Sequence[float], alpha: float = 0.05) -> list[bool]:
        """
        Holm step-down procedure:

            1. Order p-values ascending.
            2. For i = 1..N: if p_(i) > α / (N - i + 1), stop; reject all earlier.

        Reference: Holm (1979).
        """
        n = len(p_values)
        if n == 0:
            return []
        p_arr = np.asarray(p_values, dtype=float)
        order = np.argsort(p_arr)
        sorted_p = p_arr[order]
        reject_flags_sorted = np.zeros(n, dtype=bool)
        for i in range(n):
            threshold = alpha / (n - i)
            if sorted_p[i] <= threshold:
                reject_flags_sorted[i] = True
            else:
                break
        # Un-sort
        reject_flags = np.zeros(n, dtype=bool)
        reject_flags[order] = reject_flags_sorted
        return reject_flags.tolist()

    # ── Benjamini-Yekutieli ────────────────────────────────────────────────
    @staticmethod
    def benjamini_yekutieli(p_values: Sequence[float], alpha: float = 0.05) -> list[bool]:
        """
        BY procedure (dependency-robust FDR control):

            Same as BH but with α' = α / H_N, where H_N = Σ_{i=1}^{N} 1/i
            is the N-th harmonic number.

        Reference: Benjamini & Yekutieli (2001).
        """
        n = len(p_values)
        if n == 0:
            return []
        # Harmonic number H_N
        H_N = float(np.sum(1.0 / np.arange(1, n + 1)))
        return MultipleTestingCorrection.benjamini_hochberg(p_values, alpha=alpha / H_N)


__all__ = ["MultipleTestingCorrection"]
