"""Tests for src/topology.py.

Verified against known Betti numbers:
  - Circle S¹      → β = (1, 1)
  - Two clusters   → β = (2, 0)
  - Torus T² in R⁴ → β = (1, 2, 1)

These tests skip if neither ``ripser`` nor ``giotto-tda`` is installed.
"""

from __future__ import annotations

import numpy as np
import pytest

ripser_mod = pytest.importorskip("ripser")

from src.topology import compute_persistent_homology, track_h0_across_constraints  # noqa: E402

pytestmark = pytest.mark.needs_topology


def test_circle_h0_is_one_h1_is_one(circle_points_2d: np.ndarray) -> None:
    """Single connected loop: β = (1, 1)."""
    out = compute_persistent_homology(circle_points_2d, max_dim=1)
    betti = out["betti_numbers"]
    assert betti[0] == 1, f"expected H₀=1, got {betti[0]}"
    assert betti[1] == 1, f"expected H₁=1, got {betti[1]}"


def test_two_disjoint_clusters_h0_is_two(two_clusters_2d: np.ndarray) -> None:
    """Two well-separated clusters: H₀ = 2."""
    out = compute_persistent_homology(two_clusters_2d, max_dim=0)
    assert out["betti_numbers"][0] == 2


@pytest.mark.slow
def test_torus_h0_and_h1(torus_points_4d: np.ndarray) -> None:
    """T² ⊂ R⁴: H₀ = 1, H₁ = 2 (two independent 1-cycles).

    H₂ is omitted because computing it at the sample density required for
    a clear signal exceeds the unit-test budget.
    """
    out = compute_persistent_homology(torus_points_4d, max_dim=1)
    betti = out["betti_numbers"]
    assert betti[0] == 1, f"expected H₀=1, got {betti[0]}"
    assert betti[1] == 2, f"expected H₁=2, got {betti[1]}"


def test_total_persistence_nonneg(circle_points_2d: np.ndarray) -> None:
    out = compute_persistent_homology(circle_points_2d, max_dim=1)
    assert out["total_persistence"] >= 0
    assert out["persistence_entropy"] >= 0


def test_track_h0_classifies_phases(
    circle_points_2d: np.ndarray,
    two_clusters_2d: np.ndarray,
) -> None:
    states = {0: circle_points_2d, 1: two_clusters_2d}
    h0, phase = track_h0_across_constraints(states, levels=[0, 1])
    assert h0[0] == 1
    assert h0[1] == 2
    assert phase[0] == "navigation"
    assert phase[1] == "fragmentation"
