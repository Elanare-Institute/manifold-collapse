"""Composite λ→0 collapse detector.

Combines three signals from earlier modules into a single boolean verdict:
  - margin gradient lower bound (estimate of λ via 5th-percentile of ‖∇m‖)
  - 95th-percentile curvature divergence
  - H₀ collapse (zero connected components)

The default thresholds are placeholders; calibration against the empirical
results of Experiments 4–6 belongs to Phase 2+.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class CollapseSignal:
    lambda_estimate: float
    curvature_p95: float
    h0: int
    is_collapsed: bool
    reasons: list[str] = field(default_factory=list)


def detect_collapse(
    margin_gradient_norms: np.ndarray,
    curvatures: np.ndarray,
    h0: int,
    lambda_threshold: float = 1e-3,
    curvature_threshold: float = 1e2,
) -> CollapseSignal:
    """Return a composite collapse verdict.

    Args:
        margin_gradient_norms: ``[n]`` ‖∇m(h_i)‖ from voronoi.compute_margin_gradient.
        curvatures: ``[n]`` per-point curvature from curvature.estimate_local_pca_curvature.
        h0: integer connected-component count from topology.compute_persistent_homology.
        lambda_threshold: λ below this value is treated as a collapse signal.
        curvature_threshold: 95th-percentile curvature above this value is a signal.

    Returns:
        ``CollapseSignal`` with the three statistics, the boolean verdict, and
        a list of human-readable reasons triggered.
    """
    grads = np.asarray(margin_gradient_norms, dtype=np.float64)
    curv = np.asarray(curvatures, dtype=np.float64)

    lambda_est = float(np.percentile(grads, 5)) if grads.size else 0.0
    curv_p95 = float(np.percentile(curv, 95)) if curv.size else 0.0

    reasons: list[str] = []
    if lambda_est < lambda_threshold:
        reasons.append(f"lambda={lambda_est:.3e} < {lambda_threshold:.3e}")
    if curv_p95 > curvature_threshold:
        reasons.append(f"curvature_p95={curv_p95:.3e} > {curvature_threshold:.3e}")
    if h0 == 0:
        reasons.append("h0=0 (volume collapse)")

    return CollapseSignal(
        lambda_estimate=lambda_est,
        curvature_p95=curv_p95,
        h0=h0,
        is_collapsed=bool(reasons),
        reasons=reasons,
    )
