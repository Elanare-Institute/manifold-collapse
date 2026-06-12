"""Shared pytest fixtures.

The autouse seed fixture guarantees that any test creating random tensors does
so deterministically. Geometric fixtures (sphere, circle, torus) provide
manifolds with known intrinsic dimension, curvature, and Betti numbers — these
are the analytic ground truths that src/ functions are tested against.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from src.constants import DEFAULT_SEED
from src.utils import set_global_seed

from tests._fakes import FakeLMHeadModel


@pytest.fixture(autouse=True)
def _seed_everything() -> None:
    """Reset all RNGs before each test."""
    set_global_seed(DEFAULT_SEED)


@pytest.fixture
def device_cpu() -> torch.device:
    """Tests run on CPU for CI reproducibility."""
    return torch.device("cpu")


@pytest.fixture
def fake_lm_head_2tok_2d() -> FakeLMHeadModel:
    """Hand-calculable model: V=2, d=2, identity unembedding, no bias.

    With W = I, logits = h, so:
      h = [a, b]  →  margin = |a - b|, top = argmax(a, b), runner = the other.
    """
    weight = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)
    return FakeLMHeadModel(weight)


@pytest.fixture
def fake_lm_head_random_v50_d8() -> FakeLMHeadModel:
    """Larger fake for tests that need realistic shapes (V=50, d=8)."""
    rng = np.random.default_rng(DEFAULT_SEED)
    w = rng.standard_normal((50, 8)).astype(np.float32)
    return FakeLMHeadModel(torch.from_numpy(w))


@pytest.fixture
def sphere_points_3d() -> np.ndarray:
    """500 points uniformly on the unit sphere S² ⊂ R³.

    Known: intrinsic dim = 2, Gaussian curvature = 1, locally non-flat.
    """
    rng = np.random.default_rng(DEFAULT_SEED)
    pts = rng.standard_normal(size=(500, 3))
    pts /= np.linalg.norm(pts, axis=1, keepdims=True)
    return pts.astype(np.float64)


@pytest.fixture
def plane_points_3d() -> np.ndarray:
    """500 points on the z=0 plane in R³.

    Known: intrinsic dim = 2, curvature = 0.
    """
    rng = np.random.default_rng(DEFAULT_SEED)
    xy = rng.uniform(-1.0, 1.0, size=(500, 2))
    return np.concatenate([xy, np.zeros((500, 1))], axis=1).astype(np.float64)


@pytest.fixture
def circle_points_2d() -> np.ndarray:
    """100 equispaced points on the unit circle S¹ ⊂ R².

    Used for topology tests where exact betti numbers are checked (H₀=1, H₁=1).
    For density-sensitive estimators (TWO-NN, MLE) prefer ``circle_uniform_2d``.
    """
    n = 100
    theta = np.linspace(0.0, 2 * np.pi, n, endpoint=False)
    return np.stack([np.cos(theta), np.sin(theta)], axis=1).astype(np.float64)


@pytest.fixture
def circle_uniform_2d() -> np.ndarray:
    """500 angle-uniform random points on the unit circle.

    Same topology as ``circle_points_2d`` (H₀=1, H₁=1) but with the random
    spacing required for valid TWO-NN / MLE intrinsic dimension estimation.
    """
    rng = np.random.default_rng(DEFAULT_SEED)
    theta = rng.uniform(0.0, 2 * np.pi, size=500)
    return np.stack([np.cos(theta), np.sin(theta)], axis=1).astype(np.float64)


@pytest.fixture
def two_clusters_2d() -> np.ndarray:
    """Two well-separated Gaussian clusters in R².

    Known: betti[0] = 2.
    """
    rng = np.random.default_rng(DEFAULT_SEED)
    a = rng.standard_normal((50, 2)) * 0.05 + np.array([0.0, 0.0])
    b = rng.standard_normal((50, 2)) * 0.05 + np.array([5.0, 5.0])
    return np.concatenate([a, b], axis=0).astype(np.float64)


@pytest.fixture
def torus_points_4d() -> np.ndarray:
    """800 points on the flat torus T² embedded in R⁴ via (cos u, sin u, cos v, sin v).

    Known: H₀ = 1 and H₁ = 2 (the two independent 1-cycles). Computing H₂ for
    a torus via Vietoris–Rips is expensive at this sample size, so the
    accompanying test only checks H₀ and H₁.
    """
    rng = np.random.default_rng(DEFAULT_SEED)
    u = rng.uniform(0, 2 * np.pi, size=800)
    v = rng.uniform(0, 2 * np.pi, size=800)
    return np.stack([np.cos(u), np.sin(u), np.cos(v), np.sin(v)], axis=1).astype(np.float64)
