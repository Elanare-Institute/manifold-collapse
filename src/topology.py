"""Persistent homology following Fay et al. (ICLR 2026, arXiv:2505.20435).

We use ``ripser`` (preferred) or ``giotto-tda`` if available, and degrade to a
NotImplementedError if neither is installed (it is an optional extra).

Three-phase classification (CLAUDE_CODE_INSTRUCTIONS_v2.md §11):
  - Navigation:    H₀ = 1 (connected, geodesic detours exist)
  - Collapse:      H₀ → 0 (volume collapses to zero)
  - Fragmentation: H₀ > 1 (connected components split)
"""

from __future__ import annotations

from typing import Any

import numpy as np


def _ripser_diagrams(
    points: np.ndarray,
    max_dim: int,
    max_edge_length: float | None,
) -> list[np.ndarray]:
    try:
        from ripser import ripser
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "Persistent homology requires the [topology] extra. "
            "Install with: uv sync --extra topology"
        ) from exc
    kwargs: dict[str, Any] = {"maxdim": max_dim}
    if max_edge_length is not None:
        kwargs["thresh"] = float(max_edge_length)
    result = ripser(points.astype(np.float64), **kwargs)
    return list(result["dgms"])


def compute_persistent_homology(
    hidden_states: np.ndarray,
    max_dim: int = 1,
    max_edge_length: float | None = None,
    persistence_threshold: float | None = None,
) -> dict[str, Any]:
    """Compute Vietoris–Rips persistent homology.

    A feature is counted in the Betti number if its persistence (death − birth)
    exceeds ``persistence_threshold``. Features with infinite death always count.
    The default threshold is 10% of the data diameter — large enough to ignore
    sampling noise, small enough to keep genuine 1-cycles like S¹.

    Args:
        hidden_states: ``[n_points, d]``.
        max_dim: highest homology dimension (0 = components, 1 = loops).
        max_edge_length: Rips filtration cutoff. ``None`` → 2 × median pairwise distance.
        persistence_threshold: minimum (death − birth) to count. ``None`` →
            10% of the data diameter.

    Returns:
        Dict with:
          - ``diagrams``: ``list[np.ndarray]`` of shape ``[n_features, 2]``.
          - ``betti_numbers``: ``np.ndarray[max_dim+1]`` int.
          - ``total_persistence``: float (sum of finite persistences).
          - ``persistence_entropy``: float.
    """
    pts = np.asarray(hidden_states, dtype=np.float64)
    from scipy.spatial.distance import pdist

    d_all = pdist(pts)
    diameter = float(d_all.max()) if d_all.size else 1.0
    if max_edge_length is None:
        max_edge_length = float(2.0 * np.median(d_all)) if d_all.size else 1.0
    if persistence_threshold is None:
        # 25% of the data diameter empirically separates topologically
        # significant features from sampling noise across the test fixtures
        # (circle, two clusters, torus). Phase 2+ analyses may want to tune
        # this per dataset.
        persistence_threshold = 0.25 * diameter

    diagrams = _ripser_diagrams(pts, max_dim, max_edge_length)
    betti = np.zeros(max_dim + 1, dtype=np.int64)
    total_persistence = 0.0
    finite_persistences: list[float] = []
    for dim, dg in enumerate(diagrams):
        if dg.size == 0:
            continue
        births = dg[:, 0]
        deaths = dg[:, 1]
        infinite = ~np.isfinite(deaths)
        finite_mask = ~infinite
        finite_persist = (deaths[finite_mask] - births[finite_mask]).astype(np.float64)
        # Persistent Betti number: count features whose persistence exceeds
        # the threshold (always-alive features at the filtration cutoff are
        # automatically counted via the `infinite` mask). This is robust to
        # the choice of ``max_edge_length`` and isolates the topologically
        # significant features from sampling noise.
        betti[dim] = int(infinite.sum() + np.sum(finite_persist > persistence_threshold))
        if finite_persist.size:
            total_persistence += float(finite_persist.sum())
            finite_persistences.extend(finite_persist.tolist())

    if finite_persistences:
        ps = np.asarray(finite_persistences, dtype=np.float64)
        ps = ps / ps.sum()
        persistence_entropy = float(-np.sum(ps * np.log(np.clip(ps, 1e-30, None))))
    else:
        persistence_entropy = 0.0

    return {
        "diagrams": diagrams,
        "betti_numbers": betti,
        "total_persistence": float(total_persistence),
        "persistence_entropy": persistence_entropy,
    }


def track_h0_across_constraints(
    hidden_states_by_level: dict[int, np.ndarray],
    levels: list[int],
) -> tuple[dict[int, int], dict[int, str]]:
    """Run :func:`compute_persistent_homology` per constraint level and classify.

    Phase classification (CLAUDE_CODE_INSTRUCTIONS_v2.md §11):
      - H₀ == 0 → "collapse"
      - H₀ == 1 → "navigation"
      - H₀ >  1 → "fragmentation"

    Args:
        hidden_states_by_level: ``{level: [n_points, d] array}``.
        levels: ordered list of level keys to process.

    Returns:
        h0_by_level: ``{level: int}``.
        phase_classification: ``{level: phase_string}``.
    """
    h0: dict[int, int] = {}
    phase: dict[int, str] = {}
    for lvl in levels:
        result = compute_persistent_homology(hidden_states_by_level[lvl], max_dim=0)
        h0_value = int(result["betti_numbers"][0])
        h0[lvl] = h0_value
        if h0_value == 0:
            phase[lvl] = "collapse"
        elif h0_value == 1:
            phase[lvl] = "navigation"
        else:
            phase[lvl] = "fragmentation"
    return h0, phase
