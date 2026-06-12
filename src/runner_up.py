"""Runner-up rotation analysis following Brett (2026), Section 4.6.

In a healthy manifold ~25% of positions show top-1 invariance with a
runner-up swap (the "natural rotation" along Fisher-metric geodesics).
Manifold Collapse destabilises this rotation pattern.
"""

from __future__ import annotations

import numpy as np


def analyze_runner_up_rotation(
    margins_baseline: np.ndarray,
    margins_conflict: np.ndarray,
    top_tokens_baseline: np.ndarray,
    top_tokens_conflict: np.ndarray,
    runner_up_baseline: np.ndarray,
    runner_up_conflict: np.ndarray,
) -> dict[str, float]:
    """Compare runner-up token assignments between baseline and conflict.

    Args:
        margins_baseline / margins_conflict: ``[n_positions]`` float arrays.
        top_tokens_baseline / top_tokens_conflict: ``[n_positions]`` int arrays.
        runner_up_baseline / runner_up_conflict: ``[n_positions]`` int arrays.

    Returns:
        Dict with:
          - ``rotation_rate``      — fraction of positions where runner-up changed.
          - ``wider_margin_rate``  — among rotated positions, fraction with margin growth.
          - ``mean_margin_delta``  — mean margin change among rotated positions.
          - ``top1_preserved_rate`` — fraction of positions with same top-1.
    """
    m_b = np.asarray(margins_baseline, dtype=np.float64)
    m_c = np.asarray(margins_conflict, dtype=np.float64)
    top_b = np.asarray(top_tokens_baseline)
    top_c = np.asarray(top_tokens_conflict)
    ru_b = np.asarray(runner_up_baseline)
    ru_c = np.asarray(runner_up_conflict)

    n = len(m_b)
    if not (n == len(m_c) == len(top_b) == len(top_c) == len(ru_b) == len(ru_c)):
        raise ValueError("All input arrays must have the same length.")
    if n == 0:
        return {
            "rotation_rate": 0.0,
            "wider_margin_rate": 0.0,
            "mean_margin_delta": 0.0,
            "top1_preserved_rate": 0.0,
        }

    rotated = ru_b != ru_c
    rotation_rate = float(rotated.mean())
    top1_preserved_rate = float((top_b == top_c).mean())

    if rotated.any():
        delta = m_c[rotated] - m_b[rotated]
        wider_margin_rate = float((delta > 0).mean())
        mean_margin_delta = float(delta.mean())
    else:
        wider_margin_rate = 0.0
        mean_margin_delta = 0.0

    return {
        "rotation_rate": rotation_rate,
        "wider_margin_rate": wider_margin_rate,
        "mean_margin_delta": mean_margin_delta,
        "top1_preserved_rate": top1_preserved_rate,
    }
