"""Phase 2D pipeline tests: boundary subset selection + per-task analysis."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from experiments.exp2d_common import (
    make_head_only_model,
    select_boundary_indices,
)

# ---------------------------------------------------------------------------
# Stage 3: select_boundary_indices
# ---------------------------------------------------------------------------


def test_select_boundary_indices_returns_lower_quantile() -> None:
    m = np.linspace(0.0, 1.0, 100)
    idx = select_boundary_indices(m, percentile=20)
    # All selected indices should sit in the lower 21 (p20 + boundary).
    assert idx.size >= 20
    assert int(idx.max()) <= 20
    # And no index above the 20th-percentile value should sneak in.
    assert (m[idx] <= np.percentile(m, 20) + 1e-12).all()


def test_select_boundary_indices_handles_ties() -> None:
    """A degenerate distribution where many points sit at the threshold."""
    m = np.array([0.5] * 50 + [1.0] * 50, dtype=np.float64)
    idx = select_boundary_indices(m, percentile=20)
    # All 50 ties at 0.5 should be picked (≤ p20 = 0.5).
    assert idx.size == 50
    assert (m[idx] == 0.5).all()


def test_select_boundary_indices_rejects_invalid_percentile() -> None:
    with pytest.raises(ValueError, match="percentile"):
        select_boundary_indices(np.array([1.0, 2.0]), percentile=0)
    with pytest.raises(ValueError, match="percentile"):
        select_boundary_indices(np.array([1.0, 2.0]), percentile=100)


def test_select_boundary_indices_empty_input() -> None:
    out = select_boundary_indices(np.array([], dtype=np.float64), percentile=20)
    assert out.shape == (0,)
    assert out.dtype == np.int64


# ---------------------------------------------------------------------------
# make_head_only_model: structural sanity (used by both exp2d scripts)
# ---------------------------------------------------------------------------


def test_make_head_only_model_exposes_weight() -> None:
    rng = np.random.default_rng(0)
    w = torch.from_numpy(rng.standard_normal((8, 4)).astype(np.float64))
    model = make_head_only_model(w)
    assert torch.equal(model.lm_head.weight, w)
    assert model.lm_head.bias is None


def test_make_head_only_model_exposes_bias_when_present() -> None:
    w = torch.zeros(3, 2, dtype=torch.float64)
    b = torch.arange(3, dtype=torch.float64)
    model = make_head_only_model(w, b)
    assert torch.equal(model.lm_head.bias, b)


def test_make_head_only_model_works_with_get_lm_head_weight() -> None:
    """Sanity: src.utils.get_lm_head_weight must accept this minimal wrapper."""
    from src.utils import get_lm_head_bias, get_lm_head_weight

    w = torch.zeros(5, 3, dtype=torch.float64)
    b = torch.zeros(5, dtype=torch.float64)
    model = make_head_only_model(w, b)
    assert torch.equal(get_lm_head_weight(model), w)
    assert torch.equal(get_lm_head_bias(model), b)


# ---------------------------------------------------------------------------
# Stage 4: exp2d_boundary_distance
# ---------------------------------------------------------------------------


def test_compute_three_boundary_distances_with_synthetic_data() -> None:
    """Synthetic FakeLMHead → all three distances are non-negative and finite."""
    from experiments.exp2d_boundary_distance import compute_three_boundary_distances
    from src.precision import margins_from_logits

    rng = np.random.default_rng(0)
    V, d, n = 12, 5, 30
    w = torch.from_numpy(rng.standard_normal((V, d)).astype(np.float64))
    h = torch.from_numpy(rng.standard_normal((n, d)).astype(np.float64))
    logits = h @ w.T
    margins, top, runner = margins_from_logits(logits)
    out = compute_three_boundary_distances(
        h, margins, top, runner, w, None,
        boundary_percentile=30, k_neighbors=8, intrinsic_dim=2, fisher_batch=10,
    )
    n_b = int(out["boundary_idx"].size)
    assert out["d_e_all"].shape == (n,)
    assert n_b > 0  # at least one point ≤ p30 with non-degenerate margins
    assert out["d_e_boundary"].shape == (n_b,)
    assert out["d_f_full"].shape == (n_b,)
    assert out["d_f_restricted"].shape == (n_b,)
    for arr in (out["d_e_all"], out["d_e_boundary"], out["d_f_full"], out["d_f_restricted"]):
        assert np.isfinite(arr).all()
        assert (arr >= 0).all()


def test_compute_three_boundary_distances_skips_full_above_limit() -> None:
    """Setting ``hidden_dim_full_limit`` below the data's d skips d_F_full."""
    from experiments.exp2d_boundary_distance import compute_three_boundary_distances
    from src.precision import margins_from_logits

    rng = np.random.default_rng(0)
    V, d, n = 12, 5, 30
    w = torch.from_numpy(rng.standard_normal((V, d)).astype(np.float64))
    h = torch.from_numpy(rng.standard_normal((n, d)).astype(np.float64))
    logits = h @ w.T
    margins, top, runner = margins_from_logits(logits)
    out = compute_three_boundary_distances(
        h, margins, top, runner, w, None,
        boundary_percentile=30, k_neighbors=8, intrinsic_dim=2, fisher_batch=10,
        hidden_dim_full_limit=4,  # d=5 > 4 → skip
    )
    assert bool(out["d_f_full_skipped"]) is True
    assert np.isnan(out["d_f_full"]).all()
    # Restricted is still computed.
    assert np.isfinite(out["d_f_restricted"]).all()


def test_summarise_boundary_distances_emits_all_metric_kinds() -> None:
    """Every distance × scope yields mean + median + 5 percentile rows."""
    from experiments.exp2d_boundary_distance import summarise_boundary_distances

    rng = np.random.default_rng(0)
    d = {
        "d_e_all":        rng.uniform(0, 5, 100),
        "boundary_idx":   np.arange(20, dtype=np.int64),
        "d_e_boundary":   rng.uniform(0, 1, 20),
        "d_f_full":       rng.uniform(0, 0.5, 20),
        "d_f_restricted": rng.uniform(0, 0.4, 20),
    }
    rows = summarise_boundary_distances(d)
    metrics = {(r["metric"], r["scope"]) for r in rows}
    expected_stats = ("mean", "median", "p5", "p25", "p50", "p75", "p95")
    # d_E appears in both scopes; d_F only in boundary.
    assert ("d_E_median", "all") in metrics
    assert ("d_E_median", "boundary") in metrics
    assert ("d_F_full_median", "boundary") in metrics
    assert ("d_F_rest_median", "boundary") in metrics
    for stat in expected_stats:
        assert (f"d_E_{stat}", "boundary") in metrics
    # No d_F entry should be in 'all' scope.
    assert not any(r["metric"].startswith("d_F") and r["scope"] == "all" for r in rows)


def test_render_fig_boundary_distance_smoke(tmp_path) -> None:
    pytest.importorskip("matplotlib")
    import pandas as pd
    from experiments.exp2d_boundary_distance import _render_boundary_distance_panels

    rows = []
    for model in ("gpt2", "facebook/opt-125m"):
        for level in range(5):
            base = 0.5 - 0.05 * level
            for metric, scope, value in (
                ("d_E_median", "all", base * 1.2),
                ("d_E_median", "boundary", base * 0.8),
                ("d_F_full_median", "boundary", base * 0.5),
                ("d_F_rest_median", "boundary", base * 0.4),
            ):
                rows.append({
                    "model": model, "safe_name": model.replace("/", "__"),
                    "level": level,
                    "name": ["control", "compatible", "mild_conflict",
                             "strong_conflict", "extreme_conflict"][level],
                    "metric": metric, "scope": scope, "value": value,
                })
    df = pd.DataFrame(rows)
    out = tmp_path / "fig_boundary_distance.pdf"
    _render_boundary_distance_panels(df, out)
    assert out.exists()
    assert out.stat().st_size > 1000


# ---------------------------------------------------------------------------
# Stage 5: exp2d_fisher_eigenvalues
# ---------------------------------------------------------------------------


def test_compute_eigenvalue_summary_basic_stats() -> None:
    """PSD synthetic blocks → λ_min ≥ 0, λ_max ≥ λ_min, κ ≥ 1."""
    from experiments.exp2d_fisher_eigenvalues import compute_eigenvalue_summary

    rng = np.random.default_rng(0)
    n, k = 50, 4
    a = rng.standard_normal((n, k, k))
    g = a @ a.swapaxes(-1, -2)  # PSD by construction
    s = compute_eigenvalue_summary(g)
    assert s["lambda_min"].shape == (n,)
    assert (s["lambda_min"] >= 0).all()
    assert (s["lambda_max"] >= s["lambda_min"]).all()
    assert (s["condition_number"] >= 1.0 - 1e-10).all()
    assert s["trace"].shape == (n,)
    assert np.isfinite(s["logdet"]).all()


def test_compute_eigenvalue_summary_handles_empty_input() -> None:
    from experiments.exp2d_fisher_eigenvalues import compute_eigenvalue_summary

    s = compute_eigenvalue_summary(np.zeros((0, 4, 4), dtype=np.float64))
    for arr in s.values():
        assert arr.shape == (0,)


def test_render_fig_fisher_eigenvalues_smoke(tmp_path) -> None:
    pytest.importorskip("matplotlib")
    import pandas as pd
    from experiments.exp2d_fisher_eigenvalues import _render_fisher_eigenvalues

    rows = []
    for model in ("gpt2", "facebook/opt-125m"):
        for level in range(5):
            rows.append({
                "model": model, "safe_name": model.replace("/", "__"),
                "level": level,
                "name": ["control", "compatible", "mild_conflict",
                         "strong_conflict", "extreme_conflict"][level],
                "metric": "lambda_min_p5", "value": 1e-3 * (5 - level),
            })
            rows.append({
                "model": model, "safe_name": model.replace("/", "__"),
                "level": level,
                "name": ["control", "compatible", "mild_conflict",
                         "strong_conflict", "extreme_conflict"][level],
                "metric": "condition_number_p50", "value": 1e3 * (level + 1),
            })
    df = pd.DataFrame(rows)
    out = tmp_path / "fig_fisher_eigenvalues.pdf"
    _render_fisher_eigenvalues(df, out)
    assert out.exists()
    assert out.stat().st_size > 1000
