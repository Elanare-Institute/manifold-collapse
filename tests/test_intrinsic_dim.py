"""Tests for src/intrinsic_dim.py.

Known geometric ground truths:
  - Unit circle S¹ ⊂ R²:    intrinsic dim = 1
  - Unit sphere S² ⊂ R³:    intrinsic dim = 2
  - Random R⁵ Gaussian:     intrinsic dim = 5
"""

from __future__ import annotations

import numpy as np
from src.intrinsic_dim import estimate_intrinsic_dim_mle, estimate_intrinsic_dim_twonn


def test_twonn_unit_circle_dim_is_one(circle_uniform_2d: np.ndarray) -> None:
    d = estimate_intrinsic_dim_twonn(circle_uniform_2d)
    assert abs(d - 1.0) < 0.3, f"expected ID ≈ 1, got {d}"


def test_twonn_sphere_dim_is_two(sphere_points_3d: np.ndarray) -> None:
    d = estimate_intrinsic_dim_twonn(sphere_points_3d)
    assert abs(d - 2.0) < 0.5, f"expected ID ≈ 2, got {d}"


def test_mle_circle_dim_is_close_to_one(circle_uniform_2d: np.ndarray) -> None:
    d = estimate_intrinsic_dim_mle(circle_uniform_2d, k=10)
    assert abs(d - 1.0) < 0.5, f"expected ID ≈ 1, got {d}"


def test_mle_sphere_dim_is_close_to_two(sphere_points_3d: np.ndarray) -> None:
    d = estimate_intrinsic_dim_mle(sphere_points_3d, k=10)
    assert abs(d - 2.0) < 0.6, f"expected ID ≈ 2, got {d}"


def test_mle_full_rank_data_dim_close_to_ambient() -> None:
    rng = np.random.default_rng(0)
    pts = rng.standard_normal((1000, 5)).astype(np.float64)
    d = estimate_intrinsic_dim_mle(pts, k=15)
    # MLE is known to underestimate slightly; tolerate 30%.
    assert abs(d - 5.0) < 1.5, f"expected ID ≈ 5, got {d}"
