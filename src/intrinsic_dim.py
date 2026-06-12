"""Intrinsic dimension estimators.

TWO-NN: Facco et al. (2017), "Estimating the intrinsic dimension of datasets
        by a minimal neighborhood information."  Uses the ratio of distances
        to the 1st and 2nd nearest neighbours; insensitive to local density.

MLE:    Levina & Bickel (2005), "Maximum Likelihood Estimation of Intrinsic
        Dimension."

Both implementations are pure numpy and require only ``sklearn.neighbors``.
"""

from __future__ import annotations

import numpy as np
from sklearn.neighbors import NearestNeighbors


def estimate_intrinsic_dim_twonn(
    points: np.ndarray,
    discard_fraction: float = 0.1,
) -> float:
    """TWO-NN estimator (Facco et al. 2017).

    Algorithm:
      1. For each point, find distances r1 ≤ r2 to its 1st and 2nd NN.
      2. Form μ_i = r2_i / r1_i.
      3. Under the local-uniformity assumption μ has CDF P(μ) = 1 − μ^{−d},
         so (μ ≥ 1) ⇒ −log(1 − F(μ)) = d · log(μ).  Empirical CDF
         F(μ_i) = (i − 0.5) / N (sorted ascending).
      4. Linear fit through the origin of  −log(1 − F)  on  log(μ),
         using the lower (1 − discard_fraction) of points (drop tail
         outliers, drop the largest μ where 1 − F → 0).

    Args:
        points: ``[n_points, ambient_dim]``.
        discard_fraction: fraction of largest μ to drop before fitting.

    Returns:
        intrinsic dimension (float).
    """
    pts = np.asarray(points, dtype=np.float64)
    nn = NearestNeighbors(n_neighbors=3).fit(pts)
    dists, _ = nn.kneighbors(pts)  # [n, 3], col 0 is the point itself
    r1 = dists[:, 1]
    r2 = dists[:, 2]
    valid = r1 > 0
    mu = np.sort(r2[valid] / r1[valid])
    n = mu.size
    n_use = max(2, int((1.0 - discard_fraction) * n))
    mu_fit = mu[:n_use]
    # F_i = (i − 0.5) / N, i = 1..n_use, ensuring 1 − F > 0 even at the tail.
    i = np.arange(1, n_use + 1, dtype=np.float64)
    f_emp = (i - 0.5) / n
    y = -np.log(1.0 - f_emp)
    x = np.log(mu_fit)
    # Fit y = d · x through the origin: d = (Σ x y) / (Σ x²).
    denom = float(np.dot(x, x))
    if denom <= 0:
        return float("nan")
    return float(np.dot(x, y) / denom)


def estimate_intrinsic_dim_mle(
    points: np.ndarray,
    k: int = 10,
) -> float:
    """Levina–Bickel MLE estimator.

    For each point compute
        m_k(x) = [(1 / (k − 1)) Σ_{j=1}^{k-1} log(T_k(x) / T_j(x))]^{-1}
    and average over points.

    Args:
        points: ``[n_points, ambient_dim]``.
        k: number of nearest neighbours to use (excluding self).

    Returns:
        intrinsic dimension (float).
    """
    pts = np.asarray(points, dtype=np.float64)
    n = pts.shape[0]
    if k >= n:
        raise ValueError(f"k={k} must be < n_points={n}")
    nn = NearestNeighbors(n_neighbors=k + 1).fit(pts)
    dists, _ = nn.kneighbors(pts)  # [n, k+1] incl. self at col 0
    # T_j(x) for j = 1..k (1-indexed in the paper); columns 1..k.
    t = dists[:, 1 : k + 1]
    t_k = t[:, -1:]  # [n, 1]
    log_ratio = np.log(np.clip(t_k / np.clip(t, 1e-300, None), 1.0, None))
    # Sum over j = 1 .. k-1 (i.e., drop the last column which is log(1) = 0).
    s = log_ratio[:, :-1].sum(axis=1)  # [n]
    valid = s > 0
    m_k = (k - 1) / s[valid]
    return float(m_k.mean())
