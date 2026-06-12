"""Fisher information metric in the unembedding direction.

Following Mabrok (2026), Section 5.

CRITICAL: never construct Σ_p = diag(p) − pp^T explicitly.
For a vocabulary of N≈50 000 the dense N×N covariance is ≈20 GB. Use the
algebraic identity
    W^T Σ_p W = W^T diag(p) W − (W^T p)(W^T p)^T
which costs O(Nd²) and yields a d×d matrix.

All Fisher computations are done in float64 (CLAUDE.md §不変量1: bf16→fp32 is
a real change, fp32→fp64 is noise level — Brett 2026 §5.8).
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.decomposition import PCA

from src.utils import (
    get_lm_head_bias,
    get_lm_head_weight,
    softmax_from_logits,
)


def _wt_sigma_p_w(
    w: torch.Tensor,  # [V, d] float64
    p: torch.Tensor,  # [V] float64, sums to 1
) -> torch.Tensor:
    """Compute W^T Σ_p W with the rank-1-correction decomposition.

    W^T Σ_p W = W^T diag(p) W − (W^T p)(W^T p)^T
              = ((p[:, None] * W).T @ W) − outer(W^T p, W^T p)
    """
    wt_diag_p_w = (p.unsqueeze(1) * w).T @ w  # [d, d]
    wt_p = w.T @ p  # [d]
    correction = torch.outer(wt_p, wt_p)
    return wt_diag_p_w - correction


def compute_full_fisher(
    model: torch.nn.Module,
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    """Per-point full d×d Fisher metric G(h) = W^T Σ_p W.

    Memory note: returns ``[n_points, d, d]`` float64. For d=2048, n=1000 this
    is 32 GB. Callers must batch over n_points.

    Args:
        model: HF-like model with lm_head/embed_out.
        hidden_states: ``[n_points, d]``.

    Returns:
        G: ``[n_points, d, d]`` float64 (CPU torch tensor).
    """
    # CPU first, then promote to fp64 (MPS does not support float64).
    w = get_lm_head_weight(model).detach().cpu().double()  # [V, d]
    b = get_lm_head_bias(model)
    b_double = b.detach().cpu().double() if b is not None else None
    h = hidden_states.detach().cpu().double()  # [n, d]

    logits = h @ w.T  # [n, V] float64
    if b_double is not None:
        logits = logits + b_double
    probs = softmax_from_logits(logits, dim=-1, dtype=torch.float64)  # [n, V]

    n = h.shape[0]
    d = w.shape[1]
    out = torch.empty((n, d, d), dtype=torch.float64)
    for i in range(n):
        out[i] = _wt_sigma_p_w(w, probs[i])
    return out


def compute_fisher_metric_restricted(
    model: torch.nn.Module,
    hidden_states: torch.Tensor,
    k_neighbors: int = 20,
    intrinsic_dim: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Following Mabrok (2026), Definition 5.4.

    g^F(z) = J_Φ(z)^T (W^T Σ_p(z) W) J_Φ(z)

    Steps:
      1. Estimate the local tangent basis J_Φ ∈ R^{d×k} via local PCA over
         k_neighbors nearest neighbours of each point.
      2. Compute the d×d Fisher block in fp64 using the decomposition.
      3. Project: g_F = J^T G J  →  k×k.

    Args:
        hidden_states: ``[n_points, d]``.
        k_neighbors: neighbourhood size for local PCA.
        intrinsic_dim: explicit k. If None, fall back to min(d, k_neighbors // 2).

    Returns:
        fisher_metrics: ``[n_points, k, k]`` float64.
        intrinsic_dims: ``[n_points]`` int64 (k repeated, since we use a uniform k).
    """
    h_t = hidden_states.detach().cpu().double()
    n, d = h_t.shape
    h_np = h_t.numpy()

    k = intrinsic_dim if intrinsic_dim is not None else max(1, min(d, k_neighbors // 2))

    # Full d×d Fisher per point (caller owns memory budget).
    g_full = compute_full_fisher(model, hidden_states).numpy()  # [n, d, d]

    out = np.empty((n, k, k), dtype=np.float64)
    intrinsic = np.full(n, k, dtype=np.int64)

    # Local PCA: nearest neighbours by Euclidean distance.
    from sklearn.neighbors import NearestNeighbors

    nn = NearestNeighbors(n_neighbors=min(k_neighbors, n)).fit(h_np)
    _, idx = nn.kneighbors(h_np)

    for i in range(n):
        neigh = h_np[idx[i]] - h_np[i]
        pca = PCA(n_components=k).fit(neigh)
        j = pca.components_.T  # [d, k]
        out[i] = j.T @ g_full[i] @ j

    return out, intrinsic


def compute_fisher_dual_norm_full(
    model: torch.nn.Module,
    hidden_states: torch.Tensor,
    top_tokens: np.ndarray,
    runner_up_tokens: np.ndarray,
    batch_size: int = 50,
    rcond: float = 1e-6,
) -> np.ndarray:
    """Following Mabrok (2026), §5 (information-geometric boundary distance, full).

    Returns ``sqrt(v_i^T G(h_i)^+ v_i)`` for each i, where
        v_i = w_{t*_i} − w_{t**_i}                          ([d])
        G(h_i) = W^T diag(p_i) W − (W^T p_i)(W^T p_i)^T     ([d, d] fp64)
    and ``^+`` is the Moore–Penrose pseudo-inverse (truncated SVD via ``rcond``).

    Memory note: ``G[d, d]`` fp64 ≈ ``d² · 8`` bytes is materialised one point
    at a time — never ``[n, d, d]`` simultaneously. For d=2048 that is 32 MB
    per point; combined with the streaming ``[batch_size, V]`` logits buffer
    (≈ 20 MB at V=50k, batch=50) the peak is well under 1 GB even on the
    largest models in this project.

    Args:
        model: HF-like, exposing ``lm_head`` or ``embed_out``.
        hidden_states: ``[n, d]`` (any dtype/device).
        top_tokens, runner_up_tokens: ``[n]`` integer arrays.
        batch_size: number of points whose logits/probs are computed together.
        rcond: relative singular-value cutoff for ``np.linalg.pinv``.

    Returns:
        ``[n]`` float64; entries are ≥ 0.
    """
    w = get_lm_head_weight(model).detach().cpu().double()  # [V, d]
    b = get_lm_head_bias(model)
    b_d = b.detach().cpu().double() if b is not None else None
    h = hidden_states.detach().cpu().double()  # [n, d]
    n = int(h.shape[0])

    top = torch.as_tensor(np.asarray(top_tokens), dtype=torch.long)
    runner = torch.as_tensor(np.asarray(runner_up_tokens), dtype=torch.long)
    v_all = (w[top] - w[runner]).numpy()  # [n, d] fp64

    out = np.empty(n, dtype=np.float64)
    for s in range(0, n, batch_size):
        e = min(n, s + batch_size)
        logits = h[s:e] @ w.T  # [b, V] fp64
        if b_d is not None:
            logits = logits + b_d
        probs = softmax_from_logits(logits, dim=-1, dtype=torch.float64)  # [b, V]
        for j in range(e - s):
            G = _wt_sigma_p_w(w, probs[j]).numpy()  # [d, d]
            G_pinv = np.linalg.pinv(G, rcond=rcond, hermitian=True)
            v = v_all[s + j]
            quad = float(v @ G_pinv @ v)
            out[s + j] = float(np.sqrt(max(quad, 0.0)))
    return out


def compute_fisher_dual_norm_restricted(
    model: torch.nn.Module,
    hidden_states: torch.Tensor,
    top_tokens: np.ndarray,
    runner_up_tokens: np.ndarray,
    k_neighbors: int = 20,
    intrinsic_dim: int | None = None,
    rcond: float = 1e-6,
) -> np.ndarray:
    """Following Mabrok (2026), Definition 5.4 (tangent-restricted dual norm).

    For each point i:
      1. Local PCA over k_neighbors → tangent basis ``J ∈ R^{d×k}``.
      2. Restricted Fisher ``G_T = J^T G(h_i) J ∈ R^{k×k}`` (fp64).
      3. ``v_T = J^T (w_{t*} − w_{t**}) ∈ R^{k}``.
      4. Returns ``sqrt(v_T^T G_T^+ v_T)``.

    Reuses the local-PCA logic from :func:`compute_fisher_metric_restricted`
    (we duplicate the PCA pass because that helper does not return ``J``;
    rerunning is cheap at the boundary subset sizes used in Phase 2D).

    Args:
        hidden_states: ``[n, d]``.
        top_tokens, runner_up_tokens: ``[n]`` integer arrays.
        k_neighbors: neighbours used for local PCA.
        intrinsic_dim: explicit ``k``. ``None`` falls back to
            ``max(1, min(d, k_neighbors // 2))``.
        rcond: pseudo-inverse cutoff.

    Returns:
        ``[n]`` float64 ≥ 0.
    """
    from sklearn.neighbors import NearestNeighbors

    h_t = hidden_states.detach().cpu().double()
    h_np = h_t.numpy()
    n, d = h_np.shape
    k = intrinsic_dim if intrinsic_dim is not None else max(1, min(d, k_neighbors // 2))

    w = get_lm_head_weight(model).detach().cpu().double()
    b = get_lm_head_bias(model)
    b_d = b.detach().cpu().double() if b is not None else None

    top = torch.as_tensor(np.asarray(top_tokens), dtype=torch.long)
    runner = torch.as_tensor(np.asarray(runner_up_tokens), dtype=torch.long)
    v_all = (w[top] - w[runner]).numpy()  # [n, d] fp64

    nn = NearestNeighbors(n_neighbors=min(k_neighbors, n)).fit(h_np)
    _, idx = nn.kneighbors(h_np)

    logits_all = h_t @ w.T
    if b_d is not None:
        logits_all = logits_all + b_d
    probs = softmax_from_logits(logits_all, dim=-1, dtype=torch.float64)  # [n, V]

    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        neigh = h_np[idx[i]] - h_np[i]
        pca = PCA(n_components=k).fit(neigh)
        j_basis = pca.components_.T  # [d, k]
        g_full = _wt_sigma_p_w(w, probs[i]).numpy()  # [d, d]
        g_t = j_basis.T @ g_full @ j_basis  # [k, k]
        v_t = j_basis.T @ v_all[i]  # [k]
        g_t_pinv = np.linalg.pinv(g_t, rcond=rcond, hermitian=True)
        quad = float(v_t @ g_t_pinv @ v_t)
        out[i] = float(np.sqrt(max(quad, 0.0)))
    return out


def fisher_rao_distance_lower_bound(
    p: np.ndarray,
    q: np.ndarray,
    eps: float = 1e-12,
) -> float:
    """Following Mabrok (2026), Proposition 8.3.

    For categorical distributions the Fisher–Rao geodesic distance satisfies
        d_g(p, q) ≥ 2 · arccos(BC(p, q)),  BC(p, q) = Σ √(p_i q_i).

    Args:
        p, q: ``[V]`` non-negative arrays summing to 1 (clipped at ``eps``).

    Returns:
        Lower bound (scalar in [0, π]).
    """
    p_arr = np.clip(np.asarray(p, dtype=np.float64), eps, None)
    q_arr = np.clip(np.asarray(q, dtype=np.float64), eps, None)
    bc = float(np.sum(np.sqrt(p_arr * q_arr)))
    bc = min(1.0, max(-1.0, bc))
    return 2.0 * float(np.arccos(bc))
