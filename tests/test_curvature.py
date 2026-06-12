"""Tests for src/curvature.py.

Sphere is curved (residual variance > 0); a flat plane has near-zero residual.
"""

from __future__ import annotations

import numpy as np
from src.curvature import estimate_local_pca_curvature, estimate_second_fundamental_form


def test_sphere_curvature_is_positive(sphere_points_3d: np.ndarray) -> None:
    """The sphere has nonzero curvature; mean residual should be > 0."""
    c = estimate_local_pca_curvature(sphere_points_3d, k_neighbors=20, intrinsic_dim=2)
    assert c.mean() > 1e-3, f"sphere should be curved, mean residual = {c.mean()}"
    assert (c >= 0).all()


def test_plane_curvature_near_zero(plane_points_3d: np.ndarray) -> None:
    """The z=0 plane is flat; residual variance should be tiny."""
    c = estimate_local_pca_curvature(plane_points_3d, k_neighbors=20, intrinsic_dim=2)
    assert c.mean() < 1e-3, f"plane should be flat, mean residual = {c.mean()}"


def test_curvature_returns_per_point_array(sphere_points_3d: np.ndarray) -> None:
    c = estimate_local_pca_curvature(sphere_points_3d, k_neighbors=15, intrinsic_dim=2)
    assert c.shape == (sphere_points_3d.shape[0],)
    assert c.dtype == np.float64


def test_second_fundamental_form_sphere_nonzero(sphere_points_3d: np.ndarray) -> None:
    """SFF should be non-zero on a sphere (tangent planes rotate)."""
    sff = estimate_second_fundamental_form(sphere_points_3d, k_neighbors=20)
    assert sff.shape == (sphere_points_3d.shape[0],)
    assert sff.mean() > 1e-3
    assert (sff >= 0).all()


def test_second_fundamental_form_plane_near_zero(plane_points_3d: np.ndarray) -> None:
    """All tangent planes coincide on a flat plane → SFF ≈ 0."""
    sff = estimate_second_fundamental_form(plane_points_3d, k_neighbors=20)
    assert sff.mean() < 1e-2
