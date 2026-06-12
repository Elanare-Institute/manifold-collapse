"""Tests for src/fisher.py.

Headline test: the decomposition  W^T Σ_p W = W^T diag(p) W − (W^T p)(W^T p)^T
must agree with the naive  W^T (diag(p) − pp^T) W  to fp64 precision on a small
vocabulary (V=10, d=4).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from src.fisher import (
    compute_fisher_dual_norm_full,
    compute_fisher_dual_norm_restricted,
    compute_fisher_metric_restricted,
    compute_full_fisher,
    fisher_rao_distance_lower_bound,
)
from src.utils import softmax_from_logits

from tests._fakes import FakeLMHeadModel


def _naive_fisher(w_np: np.ndarray, p_np: np.ndarray) -> np.ndarray:
    """Reference implementation: build the full V×V Σ_p (only safe for tiny V)."""
    sigma = np.diag(p_np) - np.outer(p_np, p_np)  # [V, V]
    return w_np.T @ sigma @ w_np  # [d, d]


def test_fisher_decomposition_matches_naive_for_small_v() -> None:
    """V=10, d=4: decomposition (used in compute_full_fisher) must agree with naive."""
    rng = np.random.default_rng(42)
    w_np = rng.standard_normal((10, 4)).astype(np.float64)
    h_np = rng.standard_normal((3, 4)).astype(np.float64)

    model = FakeLMHeadModel(torch.from_numpy(w_np))
    h = torch.from_numpy(h_np)

    g_decomp = compute_full_fisher(model, h).numpy()  # [3, 4, 4]

    # Compute reference per-point in fp64.
    logits = torch.from_numpy(h_np @ w_np.T)
    probs = softmax_from_logits(logits, dim=-1, dtype=torch.float64).numpy()
    for i in range(3):
        g_ref = _naive_fisher(w_np, probs[i])
        np.testing.assert_allclose(g_decomp[i], g_ref, rtol=1e-10, atol=1e-12)


def test_fisher_metric_is_positive_semidefinite() -> None:
    """G must be PSD: eigenvalues ≥ -tol."""
    rng = np.random.default_rng(0)
    w = torch.from_numpy(rng.standard_normal((20, 5)).astype(np.float64))
    h = torch.from_numpy(rng.standard_normal((4, 5)).astype(np.float64))
    model = FakeLMHeadModel(w)

    g = compute_full_fisher(model, h).numpy()
    for i in range(g.shape[0]):
        eigvals = np.linalg.eigvalsh(g[i])
        assert eigvals.min() >= -1e-10, f"min eigenvalue {eigvals.min()} not PSD"


def test_fisher_metric_symmetric() -> None:
    rng = np.random.default_rng(0)
    w = torch.from_numpy(rng.standard_normal((15, 6)).astype(np.float64))
    h = torch.from_numpy(rng.standard_normal((2, 6)).astype(np.float64))
    g = compute_full_fisher(FakeLMHeadModel(w), h).numpy()
    for i in range(g.shape[0]):
        np.testing.assert_allclose(g[i], g[i].T, atol=1e-12)


def test_fisher_rao_distance_zero_for_identical_distributions() -> None:
    p = np.array([0.2, 0.3, 0.5])
    assert fisher_rao_distance_lower_bound(p, p) == pytest.approx(0.0, abs=1e-10)


def test_fisher_rao_distance_pi_for_disjoint_supports() -> None:
    """p and q with disjoint supports → BC = 0 → distance = 2·arccos(0) = π."""
    p = np.array([1.0, 0.0, 0.0])
    q = np.array([0.0, 1.0, 0.0])
    d = fisher_rao_distance_lower_bound(p, q)
    assert d == pytest.approx(np.pi, rel=1e-3)


def test_fisher_metric_restricted_shape() -> None:
    """Restricted metric returns [n, k, k]."""
    rng = np.random.default_rng(0)
    w = torch.from_numpy(rng.standard_normal((30, 8)).astype(np.float64))
    h = torch.from_numpy(rng.standard_normal((25, 8)).astype(np.float64))
    g_restricted, dims = compute_fisher_metric_restricted(
        FakeLMHeadModel(w),
        h,
        k_neighbors=10,
        intrinsic_dim=3,
    )
    assert g_restricted.shape == (25, 3, 3)
    assert dims.shape == (25,)
    assert (dims == 3).all()


# ---------------------------------------------------------------------------
# Phase 2D: Fisher dual-norm helpers
# ---------------------------------------------------------------------------


def test_fisher_dual_norm_full_matches_explicit_pinv() -> None:
    """V=10, d=4: dual norm matches a hand-built pinv to fp64 precision."""
    rng = np.random.default_rng(42)
    w_np = rng.standard_normal((10, 4)).astype(np.float64)
    h_np = rng.standard_normal((3, 4)).astype(np.float64)
    top = np.array([0, 2, 5], dtype=np.int64)
    runner = np.array([1, 3, 6], dtype=np.int64)

    model = FakeLMHeadModel(torch.from_numpy(w_np))
    out = compute_fisher_dual_norm_full(model, torch.from_numpy(h_np), top, runner)

    # Reference: build G(h) explicitly and apply pinv directly.
    logits = torch.from_numpy(h_np @ w_np.T)
    probs = softmax_from_logits(logits, dim=-1, dtype=torch.float64).numpy()
    for i in range(3):
        sigma = np.diag(probs[i]) - np.outer(probs[i], probs[i])
        g_ref = w_np.T @ sigma @ w_np
        v = w_np[top[i]] - w_np[runner[i]]
        ref = float(np.sqrt(v @ np.linalg.pinv(g_ref, rcond=1e-6, hermitian=True) @ v))
        assert out[i] == pytest.approx(ref, rel=1e-8, abs=1e-12)


def test_fisher_dual_norm_full_handles_singular_G() -> None:
    """Near-one-hot p collapses G to rank ≈ 1; pinv must still return finite."""
    rng = np.random.default_rng(0)
    w_np = rng.standard_normal((4, 3)).astype(np.float64)
    h = torch.tensor([[100.0, 0.0, 0.0]], dtype=torch.float64)  # near one-hot logits
    out = compute_fisher_dual_norm_full(
        FakeLMHeadModel(torch.from_numpy(w_np)),
        h,
        np.array([0]),
        np.array([1]),
        rcond=1e-6,
    )
    assert np.isfinite(out[0])
    assert out[0] >= 0.0


def test_fisher_dual_norm_restricted_shape_and_nonnegative() -> None:
    rng = np.random.default_rng(0)
    w = torch.from_numpy(rng.standard_normal((30, 8)).astype(np.float64))
    h = torch.from_numpy(rng.standard_normal((25, 8)).astype(np.float64))
    top = rng.integers(0, 30, 25).astype(np.int64)
    runner = ((top + 1) % 30).astype(np.int64)
    out = compute_fisher_dual_norm_restricted(
        FakeLMHeadModel(w), h, top, runner, k_neighbors=10, intrinsic_dim=3,
    )
    assert out.shape == (25,)
    assert (out >= 0).all()
    assert out.dtype == np.float64


def test_fisher_dual_norm_full_vs_restricted_correlation() -> None:
    """Full and restricted dual norms should be Spearman-correlated > 0.5.

    They are NOT expected to agree numerically — restricted only sees the
    tangent component of v — but they should rank points the same way often
    enough to confirm they measure the same underlying signal.
    """
    from scipy.stats import spearmanr

    rng = np.random.default_rng(7)
    w = torch.from_numpy(rng.standard_normal((40, 6)).astype(np.float64))
    h = torch.from_numpy(rng.standard_normal((50, 6)).astype(np.float64))
    top = rng.integers(0, 40, 50).astype(np.int64)
    runner = ((top + rng.integers(1, 40, 50)) % 40).astype(np.int64)
    model = FakeLMHeadModel(w)
    full = compute_fisher_dual_norm_full(model, h, top, runner)
    rest = compute_fisher_dual_norm_restricted(
        model, h, top, runner, k_neighbors=8, intrinsic_dim=3,
    )
    rho, _ = spearmanr(full, rest)
    assert rho > 0.5, f"expected Spearman > 0.5, got {rho}"
