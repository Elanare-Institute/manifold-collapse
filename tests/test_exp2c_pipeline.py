"""Phase 2C tests: common loaders + per-task analysis helpers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from experiments.exp2c_common import (
    Exp2NpzView,
    iter_exp2_npz,
    margins_from_npz_view,
    stream_per_position_logp,
)
from src.precision import margins_from_logits, recompute_logits_fp32_from_weights

# ---------------------------------------------------------------------------
# Stage 1: exp2c_common
# ---------------------------------------------------------------------------


def _write_synth_exp2_npz(
    safe_dir: Path,
    *,
    model_name: str,
    levels: list[int],
    n_pass: int = 2,
    needle_n: int = 5,
    n_layers: int = 1,
    hidden_dim: int = 4,
    needle_lengths: np.ndarray | None = None,
) -> None:
    """Create a minimal Exp 2-style ``{safe}/level_*/hidden_states.npz`` set."""
    safe_dir.mkdir(parents=True, exist_ok=True)
    (safe_dir / "config.json").write_text(
        json.dumps(
            {
                "experiment": "exp2_constraint_conflict",
                "model_name": model_name,
                "model_safe_name": safe_dir.name,
                "n_layers": n_layers,
                "hidden_dim": hidden_dim,
                "vocab_size": 8,
            }
        )
    )
    rng = np.random.default_rng(0)
    if needle_lengths is None:
        needle_lengths = np.full(n_pass, needle_n, dtype=np.int32)
    for lvl in levels:
        d = safe_dir / f"level_{lvl}"
        d.mkdir()
        arrays = {
            f"layer_{layer_idx}":
                rng.standard_normal((n_pass, needle_n, hidden_dim)).astype(np.float16)
            for layer_idx in range(n_layers + 1)
        }
        arrays["token_ids"] = rng.integers(0, 8, (n_pass, needle_n)).astype(np.int32)
        arrays["needle_starts"] = np.zeros(n_pass, dtype=np.int32)
        arrays["needle_lengths"] = needle_lengths.astype(np.int32)
        np.savez(d / "hidden_states.npz", **arrays)


def test_iter_exp2_npz_yields_one_view_per_level(tmp_path: Path) -> None:
    _write_synth_exp2_npz(tmp_path / "fake-model", model_name="fake-model", levels=[0, 2])
    views = list(iter_exp2_npz(tmp_path))
    assert len(views) == 2
    assert {v.level for v in views} == {0, 2}
    assert all(v.final_layer_hidden.shape == (2, 5, 4) for v in views)
    assert all(v.n_layers == 1 for v in views)


def test_iter_exp2_npz_filters_models(tmp_path: Path) -> None:
    _write_synth_exp2_npz(tmp_path / "model-a", model_name="org/model-a", levels=[0])
    _write_synth_exp2_npz(tmp_path / "model-b", model_name="org/model-b", levels=[0])
    views = list(iter_exp2_npz(tmp_path, models=["org/model-a"]))
    assert {v.model_name for v in views} == {"org/model-a"}


def test_margins_from_npz_view_matches_recompute(tmp_path: Path) -> None:
    """Synthetic view + raw lm_head → margins identical to direct call."""
    rng = np.random.default_rng(0)
    h = rng.standard_normal((2, 5, 4)).astype(np.float16)
    needle_lengths = np.array([5, 3], dtype=np.int32)  # second is padded
    W = torch.from_numpy(rng.standard_normal((8, 4)).astype(np.float32))
    view = Exp2NpzView(
        model_name="fake",
        safe_name="fake",
        level=0,
        name="control",
        n_layers=1,
        hidden_dim=4,
        needle_lengths=needle_lengths,
        token_ids=np.zeros((2, 5), dtype=np.int32),
        final_layer_hidden=h,
    )
    margins, top, runner = margins_from_npz_view(view, W, None)
    assert margins.shape == (8,)  # 5 + 3, padding excluded
    assert top.shape == (8,)
    assert runner.shape == (8,)
    assert margins.dtype == np.float64

    # Reference: rebuild logits manually for the masked rows.
    pieces = [h[0, :5].astype(np.float32), h[1, :3].astype(np.float32)]
    h_cat = torch.from_numpy(np.concatenate(pieces, axis=0))
    logits_ref = recompute_logits_fp32_from_weights(h_cat, W, None)
    margins_ref, top_ref, runner_ref = margins_from_logits(logits_ref)
    np.testing.assert_allclose(margins, margins_ref, rtol=1e-6)
    np.testing.assert_array_equal(top, top_ref)
    np.testing.assert_array_equal(runner, runner_ref)


def test_margins_from_npz_view_handles_all_zero_lengths(tmp_path: Path) -> None:
    h = np.zeros((2, 5, 4), dtype=np.float16)
    view = Exp2NpzView(
        model_name="fake", safe_name="fake", level=0, name="control",
        n_layers=1, hidden_dim=4,
        needle_lengths=np.array([0, 0], dtype=np.int32),
        token_ids=np.zeros((2, 5), dtype=np.int32),
        final_layer_hidden=h,
    )
    W = torch.zeros((3, 4))
    margins, top, runner = margins_from_npz_view(view, W, None)
    assert margins.size == 0
    assert top.size == 0
    assert runner.size == 0


def test_stream_per_position_logp_shapes_align() -> None:
    rng = np.random.default_rng(0)
    h = rng.standard_normal((3, 4, 4)).astype(np.float16)
    view = Exp2NpzView(
        model_name="fake", safe_name="fake", level=0, name="control",
        n_layers=1, hidden_dim=4,
        needle_lengths=np.array([4, 4, 2], dtype=np.int32),
        token_ids=np.zeros((3, 4), dtype=np.int32),
        final_layer_hidden=h,
    )
    W = torch.from_numpy(rng.standard_normal((6, 4)).astype(np.float32))
    margins, entropies, V = stream_per_position_logp(view, W, None)
    assert margins.shape == (4 + 4 + 2,)
    assert entropies.shape == margins.shape
    assert V == 6
    assert (entropies >= 0).all()


# ---------------------------------------------------------------------------
# Stage 2: exp2c_margin_table
# ---------------------------------------------------------------------------

from experiments.exp2c_margin_table import (  # noqa: E402
    _render_margin_stats_heatmap,
    compute_ks_vs_control,
    compute_margin_summary,
)


def test_compute_margin_summary_basic_stats() -> None:
    rng = np.random.default_rng(0)
    m = rng.uniform(0, 5, 1000)
    s = compute_margin_summary(m)
    assert s["n"] == 1000
    assert 0 < s["median"] < 5
    assert s["p5"] < s["median"] < s["p95"]
    assert 0 <= s["Pr_lt_0_5"] <= 1
    assert s["distribution_entropy"] > 0


def test_compute_margin_summary_handles_zero_variance() -> None:
    s = compute_margin_summary(np.full(100, 0.5))
    assert s["mean"] == 0.5
    assert s["distribution_entropy"] >= 0.0
    # Pr(m < 0.5) on the boundary should not include the value itself.
    assert s["Pr_lt_0_5"] == 0.0


def test_compute_margin_summary_handles_empty_input() -> None:
    s = compute_margin_summary(np.array([], dtype=np.float64))
    assert s["n"] == 0
    assert np.isnan(s["mean"])


def test_compute_ks_vs_control_returns_one_for_self() -> None:
    rng = np.random.default_rng(0)
    m = rng.uniform(0, 5, 1000)
    res = compute_ks_vs_control({0: m, 1: m.copy()})
    assert res[0] == (0.0, 1.0)
    assert res[1][0] == 0.0
    assert res[1][1] == pytest.approx(1.0, rel=1e-3)


def test_compute_ks_vs_control_detects_shift() -> None:
    rng = np.random.default_rng(0)
    control = rng.uniform(0, 1, 2000)
    shifted = rng.uniform(0.5, 1.5, 2000)
    res = compute_ks_vs_control({0: control, 1: shifted})
    stat, pval = res[1]
    assert stat > 0.3
    assert pval < 1e-50


def test_render_margin_stats_heatmap_smoke(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    import pandas as pd

    rows = []
    for model in ("gpt2", "facebook/opt-125m"):
        for name in ("control", "compatible", "extreme_conflict"):
            for metric, value in (
                ("mean", 1.0),
                ("median", 0.7),
                ("p5", 0.05),
                ("p95", 3.0),
                ("Pr_lt_0_5", 0.4),
                ("Pr_lt_0_1", 0.1),
                ("distribution_entropy", 3.2),
                ("ks_statistic_vs_control", 0.0 if name == "control" else 0.1),
            ):
                rows.append({"model": model, "name": name, "metric": metric, "value": value})
    df = pd.DataFrame(rows)
    out = tmp_path / "h.pdf"
    _render_margin_stats_heatmap(df, out)
    assert out.exists()
    assert out.stat().st_size > 1000


# ---------------------------------------------------------------------------
# Stage 3: exp2c_slope_ci (★ paper-critical)
# ---------------------------------------------------------------------------

from experiments.exp2c_slope_ci import (  # noqa: E402
    _render_slope_ci_panels,
    bootstrap_slope_ci,
)


def test_bootstrap_slope_ci_yields_finite_ci_for_well_behaved_margins() -> None:
    rng = np.random.default_rng(0)
    # Uniform-on-(0,1) margins → η(ε) ≈ ε on (0,1] → slope ≈ 1.
    margins = rng.uniform(0.001, 1.0, size=2000)
    res = bootstrap_slope_ci(margins, n_boot=100)
    assert np.isfinite(res["slope_median"])
    assert res["slope_p2_5"] <= res["slope_median"] <= res["slope_p97_5"]
    # Slope should be within the [0.5, 1.5] tolerance band.
    assert 0.5 < res["slope_median"] < 1.5
    assert res["n_failed"] < 20


def test_bootstrap_slope_ci_handles_degenerate_margins() -> None:
    # All-equal margins → compute_expressibility_gap raises ValueError.
    res = bootstrap_slope_ci(np.full(100, 0.5), n_boot=10)
    assert res["n_failed"] == 10
    assert np.isnan(res["slope_median"])


def test_bootstrap_slope_ci_handles_tiny_input() -> None:
    res = bootstrap_slope_ci(np.array([0.5], dtype=np.float64), n_boot=10)
    assert res["n_failed"] == 10
    assert np.isnan(res["slope_median"])


def test_render_slope_ci_panels_smoke(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    import pandas as pd

    rows = []
    for model in ("gpt2", "facebook/opt-125m"):
        for level in range(5):
            median = 1.0 - 0.05 * level
            rows.append({
                "model": model,
                "safe_name": model.replace("/", "__"),
                "level": level,
                "name": ["control", "compatible", "mild_conflict",
                         "strong_conflict", "extreme_conflict"][level],
                "n_margins": 1800,
                "n_boot": 100,
                "slope_median": median,
                "slope_mean": median,
                "slope_std": 0.02,
                "slope_p2_5": median - 0.04,
                "slope_p97_5": median + 0.04,
                "ci_excludes_one": (median + 0.04 < 1.0) or (median - 0.04 > 1.0),
                "n_failed": 0,
            })
    df = pd.DataFrame(rows)
    out = tmp_path / "fig4b.pdf"
    _render_slope_ci_panels(df, out)
    assert out.exists()
    assert out.stat().st_size > 1000


# ---------------------------------------------------------------------------
# Stage 4: exp2c_ambiguity_width
# ---------------------------------------------------------------------------

from experiments.exp2c_ambiguity_width import (  # noqa: E402
    _render_ambiguity_width,
    compute_ambiguity_width,
)


def test_compute_ambiguity_width_counts_negative_layers() -> None:
    rho = {0: 0.1, 1: -0.2, 2: -0.3, 3: 0.05, 4: -0.1, 5: 0.0}
    res = compute_ambiguity_width(rho)
    assert res["shallowest"] == 1
    assert res["deepest"] == 4
    assert res["width"] == 3
    assert res["normalized_width"] == pytest.approx(3 / 6)
    assert res["n_layers"] == 6


def test_compute_ambiguity_width_no_negative_layers() -> None:
    res = compute_ambiguity_width({0: 0.1, 1: 0.2, 2: 0.0})
    assert res["width"] == 0
    assert res["shallowest"] == -1
    assert res["deepest"] == -1
    assert res["normalized_width"] == 0.0
    assert res["n_layers"] == 3


def test_compute_ambiguity_width_handles_empty_input() -> None:
    res = compute_ambiguity_width({})
    assert res["width"] == 0
    assert res["n_layers"] == 0


def test_compute_ambiguity_width_ignores_nan() -> None:
    rho = {0: float("nan"), 1: -0.2, 2: float("nan")}
    res = compute_ambiguity_width(rho)
    assert res["width"] == 1
    assert res["shallowest"] == 1
    assert res["n_layers"] == 3


def test_render_ambiguity_width_smoke(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    import pandas as pd

    rows = []
    for model in ("gpt2", "facebook/opt-125m"):
        for level in range(5):
            rows.append({
                "model": model,
                "safe_name": model.replace("/", "__"),
                "level": level,
                "name": ["control", "compatible", "mild_conflict",
                         "strong_conflict", "extreme_conflict"][level],
                "n_layers": 13,
                "shallowest": 1,
                "deepest": 12,
                "width": 4 + level,
                "normalized_width": (4 + level) / 13,
            })
    df = pd.DataFrame(rows)
    out = tmp_path / "fig9b.pdf"
    _render_ambiguity_width(df, out)
    assert out.exists()
    assert out.stat().st_size > 1000


# ---------------------------------------------------------------------------
# Stage 5: exp2c_entropy_corr
# ---------------------------------------------------------------------------

from experiments.exp2c_entropy_corr import (  # noqa: E402
    _render_entropy_margin_corr,
    compute_entropy_margin_corr,
)


def test_compute_entropy_margin_corr_negative_for_inversely_related() -> None:
    rng = np.random.default_rng(0)
    margins = rng.uniform(0, 5, 200)
    entropies = -margins + rng.normal(scale=0.01, size=200)  # ρ ≈ -1
    res = compute_entropy_margin_corr(margins, entropies)
    assert res["spearman_rho"] < -0.95
    assert res["spearman_p"] < 1e-50


def test_compute_entropy_margin_corr_handles_zero_variance() -> None:
    res = compute_entropy_margin_corr(
        np.full(100, 1.0), np.arange(100, dtype=float)
    )
    assert np.isnan(res["spearman_rho"])
    assert res["n"] == 100


def test_compute_entropy_margin_corr_handles_size_mismatch() -> None:
    res = compute_entropy_margin_corr(np.zeros(5), np.zeros(3))
    assert np.isnan(res["spearman_rho"])


def test_render_entropy_margin_corr_smoke(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    import pandas as pd

    rows = []
    for model in ("gpt2", "facebook/opt-125m", "EleutherAI/pythia-160m"):
        for level in range(5):
            rows.append({
                "model": model, "safe_name": model.replace("/", "__"),
                "level": level,
                "name": ["control", "compatible", "mild_conflict",
                         "strong_conflict", "extreme_conflict"][level],
                "n": 1800, "spearman_rho": -0.7 + 0.05 * level,
                "spearman_p": 1e-100,
            })
    df = pd.DataFrame(rows)
    out = tmp_path / "fig_entropy.pdf"
    _render_entropy_margin_corr(df, out)
    assert out.exists()
    assert out.stat().st_size > 1000


# ---------------------------------------------------------------------------
# Stage 6: exp2c_curvature_redo
# ---------------------------------------------------------------------------

from experiments.exp2c_curvature_redo import (  # noqa: E402
    _render_curvature_redo,
    _summarise_curvature,
)


def test_summarise_curvature_returns_finite_for_well_behaved_input() -> None:
    rng = np.random.default_rng(0)
    curv = rng.uniform(0, 1, 200)
    s = _summarise_curvature(curv)
    assert s["n"] == 200
    assert s["p5"] < s["p50"] < s["p95"]
    assert 0 < s["mean"] < 1


def test_summarise_curvature_handles_empty() -> None:
    s = _summarise_curvature(np.array([]))
    assert s["n"] == 0
    assert np.isnan(s["mean"])


def test_render_curvature_redo_smoke(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    import pandas as pd

    rows = []
    for model in ("gpt2", "facebook/opt-1.3b"):
        for level in range(5):
            base = 0.01 * (level + 1)
            rows.append({
                "model": model, "safe_name": model.replace("/", "__"),
                "level": level,
                "name": ["control", "compatible", "mild_conflict",
                         "strong_conflict", "extreme_conflict"][level],
                "k_neighbors": 20, "intrinsic_dim": 10, "n": 600,
                "p5": base * 0.2, "p25": base * 0.5, "p50": base,
                "p75": base * 1.5, "p95": base * 3, "mean": base,
                "std": base * 0.3,
            })
    df = pd.DataFrame(rows)
    out = tmp_path / "fig5c.pdf"
    _render_curvature_redo(df, out)
    assert out.exists()
    assert out.stat().st_size > 1000
