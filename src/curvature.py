"""Local curvature estimators via local PCA.

Following Mabrok (2026), Section 13.3.

The proxy is the residual variance left after projecting a point's neighbours
onto its local tangent plane: a flat manifold has zero residual; a curved
manifold leaves variance proportional to the squared local curvature.
"""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors


def _local_tangent_pca(
    points: np.ndarray,
    k_neighbors: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Helper: per-point neighbour indices and centred coordinates.

    Returns:
        nn_indices: ``[n, k]``
        centred:    ``[n, k, d]`` neighbour offsets relative to each point
        spectra:    ``[n, min(d, k)]`` PCA singular values, sorted descending
    """
    pts = np.asarray(points, dtype=np.float64)
    n, d = pts.shape
    k = min(k_neighbors, n)
    nn = NearestNeighbors(n_neighbors=k).fit(pts)
    _, idx = nn.kneighbors(pts)  # [n, k]
    centred = pts[idx] - pts[:, None, :]  # [n, k, d]
    n_components = min(d, k)
    spectra = np.empty((n, n_components), dtype=np.float64)
    for i in range(n):
        pca = PCA(n_components=n_components).fit(centred[i])
        spectra[i] = pca.singular_values_
    return idx, centred, spectra


def estimate_local_pca_curvature(
    hidden_states: np.ndarray,
    k_neighbors: int = 20,
    intrinsic_dim: int | None = None,
) -> np.ndarray:
    """Per-point curvature proxy: residual variance after tangent projection.

    Args:
        hidden_states: ``[n_points, d]``.
        k_neighbors: neighbourhood size.
        intrinsic_dim: explicit k (tangent dim). If None, use spectral elbow:
            largest gap in normalised singular value spectrum.

    Returns:
        curvatures: ``[n_points]`` float64. 0 = locally flat.
    """
    pts = np.asarray(hidden_states, dtype=np.float64)
    _, _, spectra = _local_tangent_pca(pts, k_neighbors)
    n, m = spectra.shape

    if intrinsic_dim is None:
        # Elbow: argmax of (s_i - s_{i+1}) per point, fallback to m // 2.
        gaps = np.diff(spectra, axis=1)
        intrinsic_per = (np.argmax(-gaps, axis=1) + 1).clip(min=1, max=m - 1)
    else:
        intrinsic_per = np.full(n, min(intrinsic_dim, m - 1), dtype=int)

    curvatures = np.empty(n, dtype=np.float64)
    total_var = (spectra ** 2).sum(axis=1)
    for i in range(n):
        k_i = intrinsic_per[i]
        residual = (spectra[i, k_i:] ** 2).sum()
        curvatures[i] = residual / max(total_var[i], 1e-30)
    return curvatures


def estimate_second_fundamental_form(
    hidden_states: np.ndarray,
    k_neighbors: int = 20,
) -> np.ndarray:
    """Per-point ‖II‖ proxy via tangent-plane rotation between adjacent points.

    For each point we estimate its tangent plane (top-2 PCA components of the
    neighbourhood) and compute the principal angles to the tangent plane of
    its nearest neighbour. Larger angles → larger second fundamental form.

    Args:
        hidden_states: ``[n_points, d]``.
        k_neighbors: neighbourhood size for tangent estimation.

    Returns:
        sff_norms: ``[n_points]`` float64 (sin of largest principal angle).
    """
    pts = np.asarray(hidden_states, dtype=np.float64)
    n, d = pts.shape
    k = min(k_neighbors, n)
    nn = NearestNeighbors(n_neighbors=k).fit(pts)
    _, idx = nn.kneighbors(pts)
    n_components = min(2, d, k)

    tangents = np.empty((n, d, n_components), dtype=np.float64)
    for i in range(n):
        neigh = pts[idx[i]] - pts[i]
        pca = PCA(n_components=n_components).fit(neigh)
        tangents[i] = pca.components_.T  # [d, k]

    sff = np.empty(n, dtype=np.float64)
    for i in range(n):
        nbr = idx[i, 1] if k > 1 else i
        # Principal angles via SVD of T_i^T T_j; sin(θ_max) ≈ √(1 − σ_min²).
        m = tangents[i].T @ tangents[nbr]
        s = np.linalg.svd(m, compute_uv=False)
        s_clamped = np.clip(s, -1.0, 1.0)
        sff[i] = float(np.sqrt(max(0.0, 1.0 - s_clamped.min() ** 2)))
    return sff
