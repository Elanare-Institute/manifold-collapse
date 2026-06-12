"""Tests for src/voronoi.py.

Headline tests:
  - 2-token handcalc on the identity unembedding (margin = |a - b|).
  - loglog_regression recovers slope = 1 from a uniform margin distribution.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from src.voronoi import (
    compute_boundary_distance_euclidean,
    compute_expressibility_gap,
    compute_margin_gradient,
    compute_voronoi_margins,
    estimate_coarea_density,
    fit_coarea_exponent,
    loglog_regression,
)

from tests._fakes import FakeLMHeadModel


def test_two_token_margin_handcalc(fake_lm_head_2tok_2d: FakeLMHeadModel) -> None:
    """W = I, h = [3, 1] → logits = [3, 1] → margin = 2, top = 0, runner = 1."""
    h = torch.tensor([[3.0, 1.0]])
    margins, top, runner = compute_voronoi_margins(fake_lm_head_2tok_2d, h)
    assert margins[0] == 2.0
    assert top[0] == 0
    assert runner[0] == 1


def test_two_token_margin_negative_diff(fake_lm_head_2tok_2d: FakeLMHeadModel) -> None:
    """h = [-2, 5] → top = 1, runner = 0, margin = 7."""
    h = torch.tensor([[-2.0, 5.0]])
    margins, top, runner = compute_voronoi_margins(fake_lm_head_2tok_2d, h)
    assert margins[0] == 7.0
    assert top[0] == 1
    assert runner[0] == 0


def test_compute_margin_gradient_tied_weights_norm(
    fake_lm_head_2tok_2d: FakeLMHeadModel,
) -> None:
    """W rows = e_0, e_1 → ‖w_0 − w_1‖ = √2 for any (top, runner) pair (0, 1)."""
    h = torch.tensor([[3.0, 1.0], [-2.0, 5.0]])
    margins, top, runner = compute_voronoi_margins(fake_lm_head_2tok_2d, h)
    grads = compute_margin_gradient(fake_lm_head_2tok_2d, h, margins, top, runner)
    np.testing.assert_allclose(grads, np.sqrt(2.0), rtol=1e-6)


def test_expressibility_gap_monotonic() -> None:
    rng = np.random.default_rng(0)
    margins = rng.uniform(0.0, 1.0, size=10_000)
    eps, eta = compute_expressibility_gap(margins, n_bins=200)
    assert eps.shape == (200,)
    assert eta.shape == (200,)
    # η must be non-decreasing in ε.
    assert np.all(np.diff(eta) >= -1e-12)
    # Bounded in [0, 1].
    assert eta.min() >= 0.0
    assert eta.max() <= 1.0


def test_loglog_regression_recovers_known_slope() -> None:
    """For margins ~ Uniform(0, 1), η(ε) = ε on (0, 1] → slope β = 1."""
    rng = np.random.default_rng(0)
    margins = rng.uniform(0.0, 1.0, size=200_000)
    eps, eta = compute_expressibility_gap(margins, n_bins=500)
    slope, intercept, r2 = loglog_regression(eps, eta, fit_range=(0.01, 0.5))
    assert abs(slope - 1.0) < 0.05, f"expected slope ≈ 1, got {slope}"
    assert r2 >= 0.999, f"expected R² ≥ 0.999, got {r2}"
    # When η = ε exactly, intercept = 0 (log η - 1·log ε = 0).
    assert abs(intercept) < 0.05


def test_loglog_regression_raises_when_no_points_in_range() -> None:
    """If fit_range excludes all positive η, regression must error explicitly."""
    margins = np.array([1.0, 1.0, 1.0])  # all margins identical → η(ε<1) = 0
    eps, eta = compute_expressibility_gap(margins, n_bins=50, eps_min=0.001, eps_max=0.5)
    # All eta should be zero in this range; regression cannot fit log 0.
    import pytest

    with pytest.raises(ValueError, match="Not enough points"):
        loglog_regression(eps, eta, fit_range=(0.001, 0.5))


def test_compute_voronoi_margins_uses_fp32_recompute() -> None:
    """Even with bf16 hidden states the returned margins are float64."""
    rng = np.random.default_rng(0)
    w = torch.from_numpy(rng.standard_normal((20, 4)).astype(np.float32))
    model = FakeLMHeadModel(w)
    h = torch.from_numpy(rng.standard_normal((10, 4)).astype(np.float32)).bfloat16()
    margins, top, runner = compute_voronoi_margins(model, h)
    assert margins.dtype == np.float64
    assert top.dtype == np.int64
    assert runner.dtype == np.int64
    # Margins must be non-negative.
    assert (margins >= 0).all()


# ---------------------------------------------------------------------------
# Phase 2D: compute_boundary_distance_euclidean
# ---------------------------------------------------------------------------


def test_compute_boundary_distance_euclidean_handcalc() -> None:
    """d_E = m / g (eps negligible at this scale)."""
    m = np.array([2.0, 4.0, 1.5], dtype=np.float64)
    g = np.array([1.0, 2.0, 0.5], dtype=np.float64)
    d = compute_boundary_distance_euclidean(m, g)
    np.testing.assert_allclose(d, [2.0, 2.0, 3.0], rtol=1e-9)


def test_compute_boundary_distance_euclidean_handles_zero_gradient() -> None:
    """eps clamps the divisor to avoid division by zero."""
    m = np.array([1.0])
    g = np.array([0.0])
    d = compute_boundary_distance_euclidean(m, g, eps=1e-9)
    assert np.isfinite(d[0])
    assert d[0] == pytest.approx(1e9, rel=1e-6)


def test_compute_boundary_distance_returns_float64() -> None:
    """fp32 inputs are promoted to fp64 (consistent with margin precision)."""
    m = np.array([1.0], dtype=np.float32)
    g = np.array([1.0], dtype=np.float32)
    assert compute_boundary_distance_euclidean(m, g).dtype == np.float64


def test_compute_boundary_distance_rejects_negative_gradient() -> None:
    """Caller error: gradient norms must be non-negative."""
    with pytest.raises(ValueError, match="non-negative"):
        compute_boundary_distance_euclidean(np.array([1.0]), np.array([-0.1]))


def test_compute_boundary_distance_rejects_shape_mismatch() -> None:
    with pytest.raises(ValueError, match="shape mismatch"):
        compute_boundary_distance_euclidean(np.array([1.0, 2.0]), np.array([1.0]))


# ---------------------------------------------------------------------------
# Phase 2E: estimate_coarea_density / fit_coarea_exponent
# ---------------------------------------------------------------------------


def test_estimate_coarea_density_uniform_returns_constant_A() -> None:
    """m ~ Uniform(0, 1) → A_hat ≈ 1 (PDF of the uniform on (0, 1))."""
    rng = np.random.default_rng(0)
    margins = rng.uniform(0.0, 1.0, size=200_000)
    s, a, counts = estimate_coarea_density(
        margins, n_bins=200, eps_min=0.05, eps_max=0.95,
    )
    assert s.shape == (200,)
    assert a.shape == (200,)
    assert counts.shape == (200,)
    # Median A_hat over the interior of (0,1) should be near 1.
    interior = (s > 0.1) & (s < 0.9)
    assert 0.9 < float(np.median(a[interior])) < 1.1


def test_estimate_coarea_density_handles_empty_margins() -> None:
    with pytest.raises(ValueError, match="non-positive"):
        estimate_coarea_density(np.zeros(10, dtype=np.float64))


def test_fit_coarea_exponent_recovers_known_alpha() -> None:
    """Synthetic A(s) = C s^{-α} with α = 0.3 should recover within 0.05."""
    s = np.logspace(-3, 0, 200)
    alpha_true = 0.3
    a = 2.0 * s ** (-alpha_true)
    counts = np.full_like(s, 1000.0, dtype=np.int64)
    alpha, log_c, r2, predicted_beta = fit_coarea_exponent(
        s, a, counts=counts, fit_range=(0.01, 0.5),
    )
    assert abs(alpha - alpha_true) < 0.05
    assert r2 >= 0.99
    assert abs(predicted_beta - (1.0 - alpha_true)) < 0.05
    assert abs(log_c - np.log(2.0)) < 0.05


def test_fit_coarea_exponent_uniform_returns_alpha_zero() -> None:
    """Constant A(s) → α ≈ 0 → predicted_β ≈ 1.

    R² is *expected* to be near 0 for a flat distribution: with slope ≈ 0,
    the model explains none of the (already negligible) variance. We only
    check the slope itself.
    """
    rng = np.random.default_rng(1)
    margins = rng.uniform(0.0, 1.0, size=300_000)
    s, a, counts = estimate_coarea_density(
        margins, n_bins=200, eps_min=0.01, eps_max=0.5,
    )
    alpha, _, _, predicted_beta = fit_coarea_exponent(
        s, a, counts=counts, fit_range=(0.01, 0.5),
    )
    assert abs(alpha) < 0.05
    assert abs(predicted_beta - 1.0) < 0.05


def test_fit_coarea_exponent_rejects_empty_fit_range() -> None:
    s = np.array([0.001, 0.002, 0.003])
    a = np.array([1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="Not enough bins"):
        fit_coarea_exponent(s, a, fit_range=(10.0, 100.0))
