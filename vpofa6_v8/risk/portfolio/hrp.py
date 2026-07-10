"""
Hierarchical Risk Parity (HRP) — López de Prado (2016).

HRP is a robust portfolio construction algorithm that addresses the
instability of Markowitz optimization on ill-conditioned covariance
matrices. The algorithm has three stages:

  1. **Tree clustering** — convert the correlation-distance matrix into
     a hierarchical tree via scipy's linkage routine.
  2. **Quasi-diagonalization** — reorder the covariance matrix so the
     largest elements lie along the diagonal (the tree leaf order).
  3. **Recursive bisection** — walk the tree top-down, splitting each
     cluster into two sub-clusters and allocating capital between them
     in inverse proportion to cluster variance (the "equal risk"
     allocation step).

The result is a portfolio that distributes risk without inverting the
covariance matrix — making it numerically robust even when Σ is
singular or near-singular.

References
----------
* López de Prado, M. (2016). "Building Diversified Portfolios that
  Outperform Out of Sample," *Journal of Portfolio Management*,
  42(4), 59–69.
* Burdakov, P. & Mao, F. (2020). "A Note on Hierarchical Risk
  Parity," *SSRN*.
* Bailey & López de Prado (2021). *Machine Learning for Asset
  Managers*, Cambridge University Press, ch. 3.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, to_tree
from scipy.spatial.distance import squareform

logger = logging.getLogger(__name__)


class HierarchicalRiskParityOptimizer:
    """López de Prado's HRP portfolio optimizer.

    Parameters
    ----------
    linkage_method : str, default "single"
        SciPy linkage method. ``"single"`` (original HRP) tends to
        produce the most diversified portfolios; ``"ward"`` and
        ``"complete"`` are common alternatives.
    """

    def __init__(self, linkage_method: str = "single") -> None:
        if linkage_method not in (
            "single", "complete", "average", "weighted", "ward",
            "centroid", "median",
        ):
            raise ValueError(f"Unsupported linkage_method: {linkage_method!r}")
        self.linkage_method = linkage_method

    # ───────────────────────────────────────────────────────────────────
    # Public API
    # ───────────────────────────────────────────────────────────────────
    def optimize(self, returns: pd.DataFrame) -> np.ndarray:
        """Compute HRP weights.

        Parameters
        ----------
        returns : DataFrame
            Asset returns sample (one column per asset).

        Returns
        -------
        ndarray
            HRP weights summing to 1.
        """
        if not isinstance(returns, pd.DataFrame):
            returns = pd.DataFrame(returns)
        labels = list(returns.columns)
        cov, corr = self._estimate_moments(returns)
        if cov.shape[0] == 1:
            return np.array([1.0])

        # 1. Tree clustering.
        dist = self._correlation_distance(corr)
        link = linkage(squareform(dist, checks=False), method=self.linkage_method)

        # 2. Quasi-diagonalization — reorder to tree-leaf order.
        order = self._quasi_diag(link, n_leaves=cov.shape[0])

        # 3. Recursive bisection.
        weights = self._recursive_bisection(cov, order, labels)
        return weights

    # ───────────────────────────────────────────────────────────────────
    # Stage implementations
    # ───────────────────────────────────────────────────────────────────
    @staticmethod
    def _estimate_moments(returns: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Estimate covariance and correlation matrices from returns."""
        arr = returns.to_numpy(dtype=float)
        arr = arr[np.isfinite(arr).all(axis=1)]
        if arr.shape[0] < 2:
            raise ValueError("Need ≥ 2 observations to estimate Σ")
        cov = np.cov(arr, rowvar=False)
        cov = 0.5 * (cov + cov.T) + 1e-12 * np.eye(cov.shape[0])
        d = np.sqrt(np.diag(cov))
        d_safe = np.where(d == 0.0, 1.0, d)
        corr = cov / np.outer(d_safe, d_safe)
        np.fill_diagonal(corr, 1.0)
        return cov, corr

    @staticmethod
    def _correlation_distance(corr: np.ndarray) -> np.ndarray:
        """Distance metric of López de Prado (2016):

            d[i, j] = √(0.5 · (1 - ρ[i, j]))

        Maps correlations ∈ [−1, 1] to distances ∈ [0, 1], satisfying
        the metric axioms. Returns a symmetric, zero-diagonal distance
        matrix.
        """
        d = np.sqrt(np.clip(0.5 * (1.0 - corr), 0.0, 1.0))
        np.fill_diagonal(d, 0.0)
        # Symmetrize for numerical stability.
        d = 0.5 * (d + d.T)
        return d

    @staticmethod
    def _quasi_diag(link: np.ndarray, n_leaves: int) -> list[int]:
        """Reorder assets to follow the tree leaf order (quasi-diag).

        Converts the scipy linkage matrix into a tree and returns the
        depth-first traversal of leaves.
        """
        tree = to_tree(link, rd=False)
        order: list[int] = []

        def walk(node) -> None:
            if node.is_leaf():
                order.append(int(node.id))
            else:
                walk(node.left)
                walk(node.right)

        walk(tree)
        # scipy assigns leaf ids == index in the original matrix.
        # Guard against the unlikely case where ids exceed n_leaves.
        return [i for i in order if i < n_leaves]

    @staticmethod
    def _recursive_bisection(
        cov: np.ndarray, order: list[int], labels: list[str]
    ) -> np.ndarray:
        """Top-down recursive bisection.

        Start with all assets in a single cluster, weight = 1.
        Recursively split each cluster into its two sub-clusters (in
        the order returned by tree-leaf traversal) and reallocate
        capital between them in inverse proportion to each
        sub-cluster's variance.
        """
        n = cov.shape[0]
        w = np.ones(n)
        # Map from original asset index → position in `order`.
        clusters: list[list[int]] = [list(order)]

        while clusters:
            # Pop a cluster and try to split it.
            cluster = clusters.pop(0)
            if len(cluster) <= 1:
                continue
            # Split into the two halves defined by the quasi-diag order.
            mid = len(cluster) // 2
            left, right = cluster[:mid], cluster[mid:]
            # Cluster variance: w' Σ w with equal weights inside the cluster.
            var_left = HierarchicalRiskParityOptimizer._cluster_var(cov, left)
            var_right = HierarchicalRiskParityOptimizer._cluster_var(cov, right)
            # Inverse-variance allocation between the two sub-clusters.
            alpha = 1.0 - var_left / (var_left + var_right) if (var_left + var_right) > 0 else 0.5
            for i in left:
                w[i] *= alpha
            for i in right:
                w[i] *= (1.0 - alpha)
            # Schedule sub-clusters for further splitting.
            if len(left) > 1:
                clusters.append(left)
            if len(right) > 1:
                clusters.append(right)

        # Normalize.
        total = w.sum()
        if total > 0:
            w = w / total
        logger.debug("HRP weights: %s", np.round(w, 4))
        return w

    @staticmethod
    def _cluster_var(cov: np.ndarray, indices: list[int]) -> float:
        """Variance of an equal-weighted sub-cluster.

        Var(w) = (1/n²) · 1' Σ_sub 1   (equal weights inside cluster).
        """
        if not indices:
            return 0.0
        sub = cov[np.ix_(indices, indices)]
        ivp = np.ones(len(indices)) / len(indices)
        return float(ivp @ sub @ ivp)
