"""Phase 2D task 2: boundary distance d_E and d_F per (model, level).

For each (model, level) we recompute the full margin set from Phase 2B .npz,
then compute three boundary-distance scalars:

  d_E      = m / ‖w_{t*} − w_{t**}‖_2                    (Euclidean / tied-weight)
  d_F_full = m / sqrt(v^T G(h)^+ v)   with G full d×d    (Fisher full)
  d_F_rest = m / sqrt(v_T^T G_T^+ v_T) with G_T = J^T G J (Fisher restricted)

Statistics are reported on the boundary-proximal subset (margins ≤ p20 per
(model, level)). d_E is also reported on the full set for reference. d_F
is the central quantity for the "λ → 0" hypothesis: it depends on h via
G(h) and so should respond to constraint-conflict context, unlike the
tied-weight Euclidean version.

Output:
  data/processed/boundary_distance_table.csv
  figures/fig_boundary_distance.pdf
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from src.constants import CONSTRAINT_PAIRS, MODEL_COLORS
from src.fisher import (
    compute_fisher_dual_norm_full,
    compute_fisher_dual_norm_restricted,
)
from src.precision import margins_from_logits, recompute_logits_fp32_from_weights
from src.utils import get_device, set_global_seed
from src.voronoi import compute_boundary_distance_euclidean

from experiments._cli import ExpArgs, parse_common_args
from experiments.exp2_constraint_conflict import _apply_paper_rcparams, _short_name
from experiments.exp2c_common import (
    _concat_needle_positions,
    iter_exp2_npz,
    load_lm_head_only,
)
from experiments.exp2d_common import (
    EXP2D_BOUNDARY_PERCENTILE,
    EXP2D_FISHER_BATCH,
    EXP2D_INTRINSIC_DIM,
    EXP2D_K_NEIGHBORS,
    EXP2D_RCOND,
    make_head_only_model,
    select_boundary_indices,
)

_PERCENTILES = (5, 25, 50, 75, 95)


def _v_norms_euclidean(
    w: torch.Tensor, top: np.ndarray, runner: np.ndarray
) -> np.ndarray:
    """Per-point ‖w[top] - w[runner]‖_2 in fp64 (CPU)."""
    w_d = w.detach().cpu().double()
    t = torch.as_tensor(np.asarray(top), dtype=torch.long)
    r = torch.as_tensor(np.asarray(runner), dtype=torch.long)
    return np.asarray(
        torch.linalg.vector_norm(w_d[t] - w_d[r], dim=1).numpy(),
        dtype=np.float64,
    )


EXP2D_FULL_HIDDEN_DIM_LIMIT: int = 1024
"""Above this hidden_dim ``compute_fisher_dual_norm_full`` is skipped.

The full pseudo-inverse on a 2048×2048 fp64 matrix takes minutes per point
on CPU (Apple M-series), making the 30-cell × 360-point full sweep
multi-hour. The tangent-restricted variant (``d_F_rest``) covers the same
cells in seconds and is highly correlated with the full version (Spearman
ρ > 0.5 in unit tests; reproduced empirically on small models).
"""


def compute_three_boundary_distances(
    h_cat: torch.Tensor,
    margins: np.ndarray,
    top: np.ndarray,
    runner: np.ndarray,
    lm_head_weight: torch.Tensor,
    lm_head_bias: torch.Tensor | None,
    *,
    boundary_percentile: int = EXP2D_BOUNDARY_PERCENTILE,
    k_neighbors: int = EXP2D_K_NEIGHBORS,
    intrinsic_dim: int = EXP2D_INTRINSIC_DIM,
    fisher_batch: int = EXP2D_FISHER_BATCH,
    rcond: float = EXP2D_RCOND,
    hidden_dim_full_limit: int = EXP2D_FULL_HIDDEN_DIM_LIMIT,
) -> dict[str, np.ndarray]:
    """Compute d_E (full set) and d_E / d_F_full / d_F_restricted (boundary subset).

    For hidden dimensions above ``hidden_dim_full_limit`` (default 1024) the
    full Fisher pseudo-inverse is too expensive to run on every point, so
    ``d_f_full`` is filled with NaN and only the restricted version is
    reported. The threshold is chosen so gpt2/opt-125m/pythia-160m (d=768)
    keep the full computation while gpt2-xl (d=1600) and opt-1.3b /
    pythia-1b (d=2048) skip it.

    Returns a dict with keys:
        ``d_e_all``       [n] float64 — Euclidean d_E on every point
        ``boundary_idx``  [n_b] int64  — sorted indices of margins ≤ p20
        ``d_e_boundary``  [n_b] float64
        ``d_f_full``      [n_b] float64 — uses full d×d G(h)^+ (NaN if skipped)
        ``d_f_restricted``[n_b] float64 — uses tangent-restricted G_T^+
        ``d_f_full_skipped`` bool — whether d_F_full was skipped (too large)
    """
    grad_norms = _v_norms_euclidean(lm_head_weight, top, runner)
    d_e_all = compute_boundary_distance_euclidean(margins, grad_norms)

    boundary_idx = select_boundary_indices(margins, percentile=boundary_percentile)
    if boundary_idx.size == 0:
        empty = np.zeros(0, dtype=np.float64)
        return {
            "d_e_all": d_e_all,
            "boundary_idx": boundary_idx,
            "d_e_boundary": empty,
            "d_f_full": empty,
            "d_f_restricted": empty,
            "d_f_full_skipped": np.array(False),
        }

    h_b = h_cat[torch.as_tensor(boundary_idx, dtype=torch.long)]
    top_b = np.asarray(top)[boundary_idx]
    runner_b = np.asarray(runner)[boundary_idx]
    m_b = margins[boundary_idx]
    hidden_dim = int(h_b.shape[1])

    head_model = make_head_only_model(lm_head_weight, lm_head_bias)

    full_skipped = hidden_dim > hidden_dim_full_limit
    if full_skipped:
        d_f_full = np.full(boundary_idx.size, np.nan, dtype=np.float64)
    else:
        d_f_full_dual = compute_fisher_dual_norm_full(
            head_model, h_b, top_b, runner_b,
            batch_size=fisher_batch, rcond=rcond,
        )
        d_f_full = m_b / np.maximum(d_f_full_dual, 1e-30)

    d_f_rest_dual = compute_fisher_dual_norm_restricted(
        head_model, h_b, top_b, runner_b,
        k_neighbors=min(k_neighbors, max(2, h_b.shape[0] - 1)),
        intrinsic_dim=min(intrinsic_dim, h_b.shape[1] - 1),
        rcond=rcond,
    )
    d_f_restricted = m_b / np.maximum(d_f_rest_dual, 1e-30)

    return {
        "d_e_all": d_e_all,
        "boundary_idx": boundary_idx,
        "d_e_boundary": d_e_all[boundary_idx],
        "d_f_full": d_f_full,
        "d_f_restricted": d_f_restricted,
        "d_f_full_skipped": np.array(full_skipped),
    }


def summarise_boundary_distances(
    d: dict[str, np.ndarray],
) -> list[dict[str, Any]]:
    """Yield (metric, scope, value) records for every distribution we care about."""
    rows: list[dict[str, Any]] = []

    def stats(arr: np.ndarray, name: str, scope: str) -> None:
        if arr.size == 0 or not np.isfinite(arr).any():
            for stat in ("mean", "median", *(f"p{p}" for p in _PERCENTILES)):
                rows.append({"metric": f"{name}_{stat}", "scope": scope, "value": float("nan")})
            return
        rows.append({"metric": f"{name}_mean", "scope": scope, "value": float(np.nanmean(arr))})
        rows.append({"metric": f"{name}_median", "scope": scope, "value": float(np.nanmedian(arr))})
        for p in _PERCENTILES:
            rows.append({"metric": f"{name}_p{p}", "scope": scope, "value": float(np.nanpercentile(arr, p))})

    stats(d["d_e_all"], "d_E", "all")
    stats(d["d_e_boundary"], "d_E", "boundary")
    stats(d["d_f_full"], "d_F_full", "boundary")
    stats(d["d_f_restricted"], "d_F_rest", "boundary")
    return rows


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------


def _grid_dims(n_models: int) -> tuple[int, int]:
    rows = 1 if n_models <= 3 else 2
    cols = min(3, max(1, n_models)) if n_models <= 3 else 3
    return rows, cols


def _render_boundary_distance_panels(df: pd.DataFrame, out: Path) -> None:
    import matplotlib.pyplot as plt

    models = list(df["model"].drop_duplicates())
    rows, cols = _grid_dims(len(models))
    fig, axes = plt.subplots(rows, cols, figsize=(13, 7), squeeze=False)
    axes_flat = list(axes.flat)
    for ax, model in zip(axes_flat, models, strict=False):
        sub = df[df.model == model]
        primary_color = MODEL_COLORS.get(_short_name(model), "tab:blue")
        for metric, color, marker, label in (
            ("d_E_median", primary_color, "o", r"$d_E$ (boundary)"),
            ("d_F_full_median", "tab:red", "s", r"$d_F^{\mathrm{full}}$"),
            ("d_F_rest_median", "tab:green", "^", r"$d_F^{\mathrm{rest}}$"),
        ):
            line = sub[(sub.metric == metric) & (sub.scope == "boundary")].sort_values("level")
            if line.empty:
                continue
            ax.plot(line.level, line.value, marker=marker, color=color, label=label)
        ax2 = ax.twinx()
        ref = sub[(sub.metric == "d_E_median") & (sub.scope == "all")].sort_values("level")
        if not ref.empty:
            ax2.plot(
                ref.level, ref.value, ":", color="gray",
                label=r"$d_E$ (all)", alpha=0.6,
            )
            ax2.set_ylabel(r"$d_E$ all (dashed)", fontsize=7, color="gray")
        ax.set_xticks(range(5))
        ax.set_xticklabels(
            [c["name"] for c in CONSTRAINT_PAIRS],
            rotation=30, ha="right", fontsize=7,
        )
        ax.set_ylabel("boundary distance (median)")
        ax.set_yscale("log")
        ax.set_title(_short_name(model))
        ax.grid(True, alpha=0.3, which="both")
        ax.legend(fontsize=7, loc="best")
    for ax in axes_flat[len(models):]:
        ax.set_visible(False)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, format="pdf")
    plt.close(fig)


def _print_summary(df: pd.DataFrame) -> None:
    print()
    print("=== Phase 2D task 2: boundary distance medians (boundary scope) ===")
    pivot = df[df.scope == "boundary"].pivot_table(
        index=["model", "name"], columns="metric", values="value",
    ).reindex(columns=["d_E_median", "d_F_full_median", "d_F_rest_median"])
    if not pivot.empty:
        with pd.option_context(
            "display.max_rows", None,
            "display.width", 140,
            "display.float_format", lambda v: f"{v:>9.4f}",
        ):
            print(pivot.to_string())
    print()


# ---------------------------------------------------------------------------
# CLI orchestration
# ---------------------------------------------------------------------------


def run_analysis(args: ExpArgs) -> None:
    set_global_seed(args.seed)
    input_dir = args.input or Path("data/raw/exp2")
    out_dir = (args.output or Path("data/processed")).resolve()
    fig_dir = args.figures or Path("figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    device = get_device()

    by_model: dict[str, list] = {}
    for view in iter_exp2_npz(input_dir, models=args.models or None):
        by_model.setdefault(view.model_name, []).append(view)
    if not by_model:
        print(
            f"[exp2d-boundary-distance] no exp2 data under {input_dir}",
            file=sys.stderr,
        )
        return

    rows: list[dict[str, Any]] = []
    for model_name, views in by_model.items():
        print(f"[exp2d-boundary-distance] {model_name}: loading lm_head", flush=True)
        w, b = load_lm_head_only(model_name, device=device)
        for view in views:
            h_cat = _concat_needle_positions(view)  # [N, d] fp32
            if h_cat.shape[0] == 0:
                continue
            logits = recompute_logits_fp32_from_weights(h_cat, w, b).cpu()
            margins, top, runner = margins_from_logits(logits)
            d = compute_three_boundary_distances(
                h_cat, margins, top, runner, w, b,
            )
            for r in summarise_boundary_distances(d):
                rows.append({
                    "model": model_name,
                    "safe_name": view.safe_name,
                    "level": view.level,
                    "name": view.name,
                    "n_total": int(margins.size),
                    "n_boundary": int(d["boundary_idx"].size),
                    "boundary_percentile": EXP2D_BOUNDARY_PERCENTILE,
                    **r,
                })
            n_b = int(d["boundary_idx"].size)
            full_skipped = bool(d["d_f_full_skipped"])
            d_e_med = float(np.nanmedian(d["d_e_boundary"])) if n_b else float("nan")
            d_f_full_med = float(np.nanmedian(d["d_f_full"])) if n_b and not full_skipped else float("nan")
            d_f_rest_med = float(np.nanmedian(d["d_f_restricted"])) if n_b else float("nan")
            print(
                f"  L{view.level} ({view.name:>17}) "
                f"n_b={n_b} "
                f"d_E_med(b)={d_e_med:.4f} "
                f"d_F_full_med={d_f_full_med:.4f}"
                f"{' [SKIP]' if full_skipped else ''} "
                f"d_F_rest_med={d_f_rest_med:.4f}",
                flush=True,
            )
        del w, b

    df = pd.DataFrame(rows)
    csv_path = out_dir / "boundary_distance_table.csv"
    df.to_csv(csv_path, index=False)
    print(f"[exp2d-boundary-distance] wrote {csv_path}")

    _apply_paper_rcparams()
    fig_path = fig_dir / "fig_boundary_distance.pdf"
    _render_boundary_distance_panels(df, fig_path)
    print(f"[exp2d-boundary-distance] wrote {fig_path}")

    _print_summary(df)


def main() -> int:
    args = parse_common_args(__doc__ or "")
    run_analysis(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
