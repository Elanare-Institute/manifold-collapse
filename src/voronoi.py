"""Voronoi margins, gradients, expressibility gap, log-log scaling.

Following Mabrok (2026), Definitions 10.1–10.2 and Theorem 10.5.

The central object of this work is the **margin gradient lower bound**
λ = inf‖∇m(h)‖ over the Voronoi boundary neighborhood. Mabrok's theorem
assumes λ > 0; this project shows λ → 0 under constraint conflict.

All margins are computed in float32 via :func:`src.precision.recompute_margins_fp32`
to avoid the bf16 quantization documented by Brett (2026) §3.3.
"""

from __future__ import annotations

import numpy as np
import torch

from src.precision import margins_from_logits, recompute_margins_fp32
from src.utils import get_lm_head_weight


def compute_voronoi_margins(
    model: torch.nn.Module,
    hidden_states: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Following Mabrok (2026), Definition 10.1.

    m(h) = ℓ_{t*}(h) − ℓ_{t**}(h)

    Internally calls :func:`recompute_margins_fp32` so the caller does not have
    to worry about inference dtype.

    Args:
        model: HF model (lm_head or embed_out).
        hidden_states: ``[n_points, d]`` tensor.

    Returns:
        margins: ``[n_points]`` float64.
        top_tokens: ``[n_points]`` int64.
        runner_up_tokens: ``[n_points]`` int64.
    """
    _, logits = recompute_margins_fp32(model, hidden_states)
    return margins_from_logits(logits)


def compute_margin_gradient(
    model: torch.nn.Module,
    hidden_states: torch.Tensor,  # noqa: ARG001  kept in signature per spec §5.2
    margins: np.ndarray,  # noqa: ARG001  kept in signature per spec §5.2
    top_tokens: np.ndarray,
    runner_up_tokens: np.ndarray,
) -> np.ndarray:
    """Following Mabrok (2026), §3.3 (tied-weights, no-bias approximation).

    ‖∇m(h)‖ ≈ ‖w_{t*} − w_{t**}‖

    Locally where (t*, t**) are fixed, the softmax-induced second-order term
    vanishes and the gradient of the margin reduces to the difference of two
    rows of the unembedding matrix. This approximation is the basis for
    estimating λ in Experiment 4.

    Args:
        model: HF model.
        hidden_states: kept in the signature for API stability with §5.2.
        margins: kept in the signature for API stability with §5.2.
        top_tokens: ``[n_points]`` int.
        runner_up_tokens: ``[n_points]`` int.

    Returns:
        gradient_norms: ``[n_points]`` float64.
    """
    w = get_lm_head_weight(model).detach().float()
    top_idx = torch.as_tensor(top_tokens, dtype=torch.long, device=w.device)
    runner_idx = torch.as_tensor(runner_up_tokens, dtype=torch.long, device=w.device)
    w_top = w[top_idx]  # [n, d]
    w_runner = w[runner_idx]  # [n, d]
    norms = torch.linalg.vector_norm(w_top - w_runner, dim=1)
    # MPS does not support float64; move to CPU before promotion.
    return np.asarray(norms.detach().cpu().double().numpy(), dtype=np.float64)


def compute_boundary_distance_euclidean(
    margins: np.ndarray,
    gradient_norms: np.ndarray,
    eps: float = 1e-10,
) -> np.ndarray:
    """Following Mabrok (2026), §3.3 (Euclidean / tied-weight boundary distance).

    d_E(h) = m(h) / ‖∇m(h)‖_2 ≈ m(h) / ‖w_{t*} − w_{t**}‖_2.

    Under the tied-weight approximation this measures how close ``h`` is to the
    Voronoi boundary in the **ambient** metric. Compare against
    :func:`src.fisher.compute_fisher_dual_norm_full` for the Fisher (information-
    geometric) version that respects local context — d_E only depends on the
    (top-1, runner-up) pair, while d_F also depends on h via G(h).

    Args:
        margins: ``[n_points]`` (any non-negative dtype, cast to fp64).
        gradient_norms: ``[n_points]`` strictly non-negative gradient magnitudes.
        eps: lower clamp added to ``gradient_norms`` to avoid division by zero.

    Returns:
        ``[n_points]`` float64.

    Raises:
        ValueError: shape mismatch or any ``gradient_norms`` < 0.
    """
    margins_arr = np.asarray(margins, dtype=np.float64)
    grads_arr = np.asarray(gradient_norms, dtype=np.float64)
    if margins_arr.shape != grads_arr.shape:
        raise ValueError(
            f"shape mismatch: margins={margins_arr.shape} gradient_norms={grads_arr.shape}"
        )
    if (grads_arr < 0).any():
        raise ValueError("gradient_norms must be non-negative")
    return margins_arr / (grads_arr + eps)


def compute_expressibility_gap(
    margins: np.ndarray,
    n_bins: int = 1000,
    eps_min: float | None = None,
    eps_max: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Following Mabrok (2026), Definition 10.2.

    η(ε) ≈ #{i : m(h_i) < ε} / n  on a log-spaced ε grid.

    Args:
        margins: ``[n_points]`` float (any non-negative values; negatives clipped to 0).
        n_bins: number of ε grid points.
        eps_min, eps_max: bounds. Default: 1st and 99th percentile of positive margins.

    Returns:
        epsilons: ``[n_bins]`` float64, log-spaced.
        eta: ``[n_bins]`` float64, monotonically non-decreasing in ε.
    """
    m = np.asarray(margins, dtype=np.float64)
    m = np.clip(m, 0.0, None)
    positive = m[m > 0]
    if positive.size == 0:
        raise ValueError("All margins are non-positive; cannot build a log-spaced ε grid.")
    lo = float(np.percentile(positive, 1.0)) if eps_min is None else float(eps_min)
    hi = float(np.percentile(positive, 99.0)) if eps_max is None else float(eps_max)
    if lo <= 0:
        lo = positive.min()
    if hi <= lo:
        hi = lo * 10.0
    epsilons = np.logspace(np.log10(lo), np.log10(hi), n_bins, dtype=np.float64)
    # η(ε) = fraction of margins below ε.
    sorted_m = np.sort(m)
    counts = np.searchsorted(sorted_m, epsilons, side="left")
    eta = counts.astype(np.float64) / m.size
    return epsilons, eta


def estimate_coarea_density(
    margins: np.ndarray,
    n_bins: int = 200,
    eps_min: float | None = None,
    eps_max: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Empirical coarea density A_C(s) on a log-spaced grid.

    Following the coarea formula μ({0 < m < ε}) = ∫₀^ε A(s) ds, the empirical
    A_hat(s) reduces to the PDF of the margin distribution under the
    tied-weight approximation (the gradient norm depends only on the
    (top-1, runner-up) pair, which is roughly constant locally).

    Args:
        margins: ``[n_points]`` non-negative.
        n_bins: number of log-spaced bins.
        eps_min, eps_max: bin range. Default: 1st / 99th percentile of
            positive margins.

    Returns:
        s_centers: ``[n_bins]`` float64 (geometric centre of each bin).
        A_hat: ``[n_bins]`` float64 (count / n_total / ds).
        counts: ``[n_bins]`` int64 (raw bin occupancy).

    Raises:
        ValueError: all margins are non-positive (no log-spaced grid possible).
    """
    m = np.asarray(margins, dtype=np.float64)
    m = np.clip(m, 0.0, None)
    positive = m[m > 0]
    if positive.size == 0:
        raise ValueError("All margins are non-positive; cannot build a log-spaced grid.")
    lo = float(np.percentile(positive, 1.0)) if eps_min is None else float(eps_min)
    hi = float(np.percentile(positive, 99.0)) if eps_max is None else float(eps_max)
    if lo <= 0:
        lo = float(positive.min())
    if hi <= lo:
        hi = lo * 10.0
    edges = np.logspace(np.log10(lo), np.log10(hi), n_bins + 1, dtype=np.float64)
    counts, _ = np.histogram(m, bins=edges)
    counts = counts.astype(np.int64)
    ds = np.diff(edges)
    n_total = int(m.size)
    a_hat = counts.astype(np.float64) / n_total / ds
    s_centers = np.sqrt(edges[:-1] * edges[1:])
    return s_centers, a_hat, counts


def fit_coarea_exponent(
    s_centers: np.ndarray,
    a_hat: np.ndarray,
    counts: np.ndarray | None = None,
    fit_range: tuple[float, float] = (0.01, 0.5),
) -> tuple[float, float, float, float]:
    """Fit log A = -α log s + log C on the restricted s range.

    Uses bin counts as weights (sqrt(count)) so high-occupancy bins dominate
    the fit. Empty bins (A_hat == 0) are excluded.

    Args:
        s_centers: ``[n_bins]`` log-spaced bin centres.
        a_hat: ``[n_bins]`` empirical density (≥ 0).
        counts: ``[n_bins]`` optional raw bin counts for weighting.
        fit_range: (s_lo, s_hi) — Mabrok linear-regime range.

    Returns:
        alpha: float (singularity exponent; > 0 for collapse cells).
        log_C: float (intercept on log scale).
        r_squared: float.
        predicted_beta: float (= 1 - alpha).

    Raises:
        ValueError: insufficient bins after fit_range / A_hat > 0 mask.
    """
    s = np.asarray(s_centers, dtype=np.float64)
    a = np.asarray(a_hat, dtype=np.float64)
    mask = (a > 0) & (s >= fit_range[0]) & (s <= fit_range[1])
    if mask.sum() < 2:
        raise ValueError(
            f"Not enough bins in fit_range={fit_range} with A>0 (got {int(mask.sum())})."
        )
    log_s = np.log(s[mask])
    log_a = np.log(a[mask])
    if counts is None:
        slope, intercept = np.polyfit(log_s, log_a, deg=1)
    else:
        c = np.asarray(counts, dtype=np.float64)[mask]
        w = np.sqrt(np.maximum(c, 0.0))
        slope, intercept = np.polyfit(log_s, log_a, deg=1, w=w)
    alpha = -float(slope)
    log_c = float(intercept)
    pred = slope * log_s + intercept
    ss_res = float(np.sum((log_a - pred) ** 2))
    ss_tot = float(np.sum((log_a - log_a.mean()) ** 2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    predicted_beta = 1.0 - alpha
    return alpha, log_c, float(r_squared), float(predicted_beta)


def loglog_regression(
    epsilons: np.ndarray,
    eta: np.ndarray,
    fit_range: tuple[float, float] = (0.01, 0.5),
) -> tuple[float, float, float]:
    """Following Mabrok (2026), Theorem 10.5.

    Fit log η(ε) = β · log ε + α on a restricted ε range. β ≈ 1 confirms the
    linear scaling regime; β diverging from 1 signals the breakdown of
    Theorem 10.5's premises (i.e., Manifold Collapse).

    Filtering: only points with η > 0 (avoid log 0) and ε ∈ fit_range are used.

    Returns:
        slope (β), intercept (α), r_squared.
    """
    eps = np.asarray(epsilons, dtype=np.float64)
    e = np.asarray(eta, dtype=np.float64)
    mask = (e > 0) & (eps >= fit_range[0]) & (eps <= fit_range[1])
    if mask.sum() < 2:
        raise ValueError(
            f"Not enough points in fit_range={fit_range} with η>0 (got {int(mask.sum())})."
        )
    log_eps = np.log(eps[mask])
    log_eta = np.log(e[mask])
    slope, intercept = np.polyfit(log_eps, log_eta, deg=1)
    pred = slope * log_eps + intercept
    ss_res = float(np.sum((log_eta - pred) ** 2))
    ss_tot = float(np.sum((log_eta - log_eta.mean()) ** 2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return float(slope), float(intercept), float(r_squared)
