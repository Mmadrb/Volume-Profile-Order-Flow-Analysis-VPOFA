"""
Concept Drift Detection — streaming algorithms for distributional change
in the model's *error* stream (or any univariate stream).

Algorithms implemented:
  - ADWIN (Adaptive Windowing) — Bifet & Gavaldà (2007),
    "Learning from Time-Changing Data with Adaptive Windowing".
    Reference: https://www.cs.upc.edu/~abifet/ADWIN/ADWIN.html
  - Page-Hinkley test — Page (1954), "Continuous Inspection Schemes".
    Used by scikit-multiflow; the original is a sequential CUSUM test.
  - DDM (Drift Detection Method) — Gama et al. (2004),
    "Learning with Drift Detection".
  - EDDM (Early Drift Detection Method) — Baena-García et al. (2006),
    "Early Drift Detection Method".

Each algorithm returns a list of drift point indices (and optionally warning
indices) on the input stream.

The stream is expected to be a sequence of *error* values (e.g. 0/1
misclassification flags, or signed residuals). Lower = better.
"""
from __future__ import annotations

import logging
import math
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


class ConceptDriftDetector:
    """
    Streaming concept-drift algorithms.

    All methods are static and operate on a `list[float]` (or `np.ndarray`)
    stream. They return a list of integer indices where drift was detected,
    plus optionally a list of warning indices (see `adwin_with_warnings`).
    """

    # ── ADWIN ──────────────────────────────────────────────────────────────
    @staticmethod
    def adwin(stream: list[float], delta: float = 0.002) -> list[int]:
        """
        ADWIN (Adaptive Windowing).

        Maintains a variable-length window W of recent observations. For
        every split of W into W0 (older) and W1 (newer), tests whether the
        means of W0 and W1 differ by more than a threshold ε derived from
        the Hoeffding bound with confidence `delta`. If so, drop W0 and
        continue; the split point is reported as a drift.

        Args:
            stream: list of floats (typically per-sample errors).
            delta: confidence parameter (default 0.002). Smaller = stricter.

        Returns:
            List of indices at which drift was detected.

        Reference: Bifet & Gavaldà (2007).
        """
        stream = np.asarray(stream, dtype=float)
        n = len(stream)
        if n < 2:
            return []
        window: list[float] = []
        drifts: list[int] = []
        for i, x in enumerate(stream):
            window.append(float(x))
            # Try to shrink: find a split point where |μ_0 - μ_1| > ε.
            while len(window) > 1:
                # Use a single split at the midpoint for efficiency (true ADWIN
                # uses a compressed bucket representation; this is the conceptual
                # algorithm).
                split = len(window) // 2
                w0 = window[:split]
                w1 = window[split:]
                n0, n1 = len(w0), len(w1)
                if n0 < 2 or n1 < 2:
                    break
                mu0 = float(np.mean(w0))
                mu1 = float(np.mean(w1))
                # Hoeffding-style bound
                n_total = n0 + n1
                eps = math.sqrt(
                    (1.0 / (2.0 * n_total)) * math.log(2.0 / delta)
                )
                if abs(mu0 - mu1) > eps:
                    drifts.append(i - len(w1) + 1)
                    # Drop the older half
                    window = w1
                else:
                    break
        return drifts

    # ── Page-Hinkley ───────────────────────────────────────────────────────
    @staticmethod
    def page_hinkley(stream: list[float], threshold: float = 50.0,
                      lambda_: float = 50.0, alpha: float = 0.9999) -> list[int]:
        """
        Page-Hinkley sequential test (CUSUM-based).

        Tracks the cumulative sum of deviations from the running mean:
            m_t = Σ_{i=1}^{t} (x_i - μ_i - λ)
            PH_t = m_t - min_{i ≤ t} m_i

        Drift is flagged at the first index where PH_t > `threshold`.

        Args:
            stream: input values.
            threshold: detection threshold (default 50).
            lambda_: drift magnitude floor (default 50, as in scikit-multiflow).
            alpha: forgetting factor for the running mean (default 0.9999).

        Returns:
            List of drift indices.

        Reference: Page (1954); Maidi et al. (2013) for the trading-application
        variant.
        """
        stream = np.asarray(stream, dtype=float)
        n = len(stream)
        if n < 2:
            return []
        drifts: list[int] = []
        mean = float(stream[0])
        m_t = 0.0
        m_min = 0.0
        for i, x in enumerate(stream):
            mean = alpha * mean + (1 - alpha) * float(x)
            m_t += float(x) - mean - lambda_
            m_min = min(m_min, m_t)
            ph = m_t - m_min
            if ph > threshold:
                drifts.append(i)
                # Reset accumulators so we don't double-fire.
                m_t = 0.0
                m_min = 0.0
        return drifts

    # ── DDM ────────────────────────────────────────────────────────────────
    @staticmethod
    def ddm(stream: list[float], warning_level: float = 2.0,
            drift_level: float = 3.0) -> tuple[list[int], list[int]]:
        """
        Drift Detection Method (Gama et al., 2004).

        Tracks the running mean p_i and std s_i of a Bernoulli error stream.
        Defaults: p_i = error rate, s_i = sqrt(p_i(1-p_i)/i).

        Warning when p_i + warning_level * s_i < p_min + warning_level * s_min
        Drift   when p_i + drift_level   * s_i < p_min + drift_level   * s_min

        Args:
            stream: list of 0/1 errors (or continuous values which are treated
                    as Bernoulli probabilities).
            warning_level: default 2.0.
            drift_level: default 3.0.

        Returns:
            (drift_indices, warning_indices).

        Reference: Gama et al. (2004).
        """
        stream = np.asarray(stream, dtype=float)
        n = len(stream)
        if n < 2:
            return [], []
        drifts: list[int] = []
        warnings: list[int] = []
        p_i = float(stream[0])
        s_i = math.sqrt(p_i * (1 - p_i)) if 0 < p_i < 1 else 0.0
        p_min, s_min = p_i, s_i
        for i in range(1, n):
            x = float(stream[i])
            # Online mean
            p_i = (p_i * i + x) / (i + 1)
            s_i = math.sqrt(p_i * (1 - p_i) / (i + 1)) if 0 < p_i < 1 else 0.0
            if p_i + s_i < p_min + s_min:
                p_min, s_min = p_i, s_i
            if p_i + s_i > p_min + drift_level * s_min and s_min > 0:
                drifts.append(i)
                # Reset minimums after a drift detection.
                p_min, s_min = p_i, s_i
            elif p_i + s_i > p_min + warning_level * s_min and s_min > 0:
                warnings.append(i)
        return drifts, warnings

    # ── EDDM ───────────────────────────────────────────────────────────────
    @staticmethod
    def eddm(stream: list[float], alpha: float = 0.95, beta: float = 0.90) -> tuple[list[int], list[int]]:
        """
        Early Drift Detection Method (Baena-García et al., 2006).

        Tracks the distance between consecutive errors. The running mean (p_i)
        and std (s_i) of these distances characterize model performance:
        - If p_i + 2*s_i stays constant, no drift.
        - If (p_i + 2*s_i) / (p_max + 2*s_max) < β → drift.
        - If ratio < α → warning.

        Args:
            stream: list of 0/1 errors.
            alpha: warning threshold (default 0.95).
            beta: drift threshold (default 0.90).

        Returns:
            (drift_indices, warning_indices).

        Reference: Baena-García et al. (2006).
        """
        stream = np.asarray(stream, dtype=float)
        n = len(stream)
        if n < 5:
            return [], []
        # Find error indices
        err_idx = np.where(stream > 0.5)[0]
        if len(err_idx) < 2:
            return [], []
        # Distances between consecutive errors
        distances = np.diff(err_idx).astype(float)
        drifts: list[int] = []
        warnings: list[int] = []
        p_i = float(distances[0])
        s_i = 0.0
        p_max, s_max = p_i, s_i
        for i in range(1, len(distances)):
            d = float(distances[i])
            # Online mean and std
            new_p = p_i + (d - p_i) / (i + 1)
            s_i = s_i + (d - p_i) * (d - new_p)
            p_i = new_p
            s_i = math.sqrt(s_i / (i + 1)) if i > 0 else 0.0
            if p_i + 2 * s_i > p_max + 2 * s_max:
                p_max, s_max = p_i, s_i
            denom = p_max + 2 * s_max
            if denom <= 0:
                continue
            ratio = (p_i + 2 * s_i) / denom
            if ratio < beta:
                drifts.append(int(err_idx[i]))
                p_max, s_max = p_i, s_i
            elif ratio < alpha:
                warnings.append(int(err_idx[i]))
        return drifts, warnings

    # ── dispatch ───────────────────────────────────────────────────────────
    @staticmethod
    def detect(stream: list[float], method: str = "adwin",
                **kwargs) -> tuple[list[int], list[int]]:
        """
        Convenience dispatcher.

        Returns (drifts, warnings). For methods that don't produce warnings
        (ADWIN, Page-Hinkley), the warnings list is empty.
        """
        method = method.lower()
        if method == "adwin":
            return ConceptDriftDetector.adwin(stream, **kwargs), []
        if method in ("page_hinkley", "ph"):
            return ConceptDriftDetector.page_hinkley(stream, **kwargs), []
        if method == "ddm":
            return ConceptDriftDetector.ddm(stream, **kwargs)
        if method == "eddm":
            return ConceptDriftDetector.eddm(stream, **kwargs)
        raise ValueError(f"unknown concept-drift method: {method}")


__all__ = ["ConceptDriftDetector"]
