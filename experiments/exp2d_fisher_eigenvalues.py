"""Phase 2D task 3: Fisher metric eigenvalue spectrum on boundary-proximal points.

For each (model, level) we restrict to the same boundary subset used by
``exp2d_boundary_distance.py`` (margins ≤ p20) and compute the eigenvalue
spectrum of the tangent-restricted Fisher metric ``G_T = J^T G(h) J`` per
point. Summary statistics on ``λ_min``, ``λ_max``, the condition number
``κ = λ_max / λ_min``, the trace and the log-determinant let us check
whether the Fisher metric *itself* degenerates under constraint conflict —
additional evidence beyond the slope CI of Phase 2C.

Output:
  data/processed/fisher_eigenvalues.csv
  figures/fig_fisher_eigenvalues.pdf
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from src.constants import CONSTRAINT_PAIRS, MODEL_COLORS
from src.fisher import compute_fisher_metric_restricted
from src.precision import margins_from_logits, recompute_logits_fp32_from_weights
from src.utils import get_device, set_global_seed

from experiments._cli import ExpArgs, parse_common_args
from experiments.exp2_constraint_conflict import _apply_paper_rcparams, _short_name
from experiments.exp2c_common import (
    _concat_needle_positions,
    iter_exp2_npz,
    load_lm_head_only,
)
from experiments.exp2d_common import (
    EXP2D_BOUNDARY_PERCENTILE,
    EXP2D_INTRINSIC_DIM,
    EXP2D_K_NEIGHBORS,
    make_head_only_model,
    select_boundary_indices,
)

# Cap on the number of boundary points used for the per-point d×d Fisher
# computation. ``compute_fisher_metric_restricted`` materialises ``[n, d, d]``
# fp64, so for d=2048 each point is 32 MB; without this cap a 360-point cell
# would peak above 11 GB and take ~25 min on CPU. Empirically 100 points
# preserve the percentile statistics (p5/p50/p95) we report.
EXP2D_EIGEN_SUBSAMPLE_FULL: int = 360
EXP2D_EIGEN_SUBSAMPLE_LARGE: int = 100
EXP2D_EIGEN_HIDDEN_DIM_LIMIT: int = 1024


def compute_eigenvalue_summary(
    g_restricted: np.ndarray,
    eps: float = 1e-30,
) -> dict[str, np.ndarray]:
    """Per-point eigenvalue summary of restricted Fisher blocks.

    Args:
        g_restricted: ``[n, k, k]`` symmetric PSD matrices (typically from
            :func:`src.fisher.compute_fisher_metric_restricted`).
        eps: lower clamp for log/division stability.

    Returns:
        dict with arrays of length n:
            ``lambda_min``, ``lambda_max``, ``condition_number``,
            ``trace``, ``logdet``.
    """
    eigvals = np.linalg.eigvalsh(g_restricted)  # [n, k] sorted ascending
    eigvals = np.clip(eigvals, 0.0, None)  # PSD truncation against numerical noise
    lambda_min = eigvals[:, 0]
    lambda_max = eigvals[:, -1]
    condition_number = lambda_max / np.maximum(lambda_min, eps)
    trace = eigvals.sum(axis=1)
    logdet = np.log(eigvals + eps).sum(axis=1)
    return {
        "lambda_min": lambda_min,
        "lambda_max": lambda_max,
        "condition_number": condition_number,
        "trace": trace,
        "logdet": logdet,
    }


def _stat_rows(arrays: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    """Convert per-point arrays to (metric, value) rows with p5/p50/p95."""
    rows: list[dict[str, Any]] = []
    for name, arr in arrays.items():
        if arr.size == 0:
            for stat in ("p5", "p50", "p95"):
                rows.append({"metric": f"{name}_{stat}", "value": float("nan")})
            continue
        for stat, p in (("p5", 5), ("p50", 50), ("p95", 95)):
            rows.append({"metric": f"{name}_{stat}", "value": float(np.percentile(arr, p))})
    return rows


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------


def _render_fisher_eigenvalues(df: pd.DataFrame, out: Path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), squeeze=False)

    ax = axes[0, 0]
    for model in df["model"].drop_duplicates():
        sub = df[(df.model == model) & (df.metric == "lambda_min_p5")].sort_values("level")
        if sub.empty:
            continue
        ax.plot(
            sub.level, np.maximum(sub.value, 1e-30),
            marker="o",
            color=MODEL_COLORS.get(_short_name(model), "tab:gray"),
            label=_short_name(model),
        )
    ax.set_yscale("log")
    ax.set_ylabel(r"$\lambda_{\min}$ (5th percentile, boundary)")
    ax.set_xticks(range(5))
    ax.set_xticklabels(
        [c["name"] for c in CONSTRAINT_PAIRS],
        rotation=30, ha="right", fontsize=7,
    )
    ax.set_title(r"smallest Fisher eigenvalue collapse?")
    ax.grid(True, alpha=0.3, which="both")
    ax.legend(fontsize=7)

    ax = axes[0, 1]
    for model in df["model"].drop_duplicates():
        sub = df[(df.model == model) & (df.metric == "condition_number_p50")].sort_values("level")
        if sub.empty:
            continue
        ax.plot(
            sub.level, np.log10(np.maximum(sub.value, 1e-30)),
            marker="s",
            color=MODEL_COLORS.get(_short_name(model), "tab:gray"),
            label=_short_name(model),
        )
    ax.set_ylabel(r"$\log_{10}(\kappa)$ (median, boundary)")
    ax.set_xticks(range(5))
    ax.set_xticklabels(
        [c["name"] for c in CONSTRAINT_PAIRS],
        rotation=30, ha="right", fontsize=7,
    )
    ax.set_title("Fisher condition number")
    ax.grid(True, alpha=0.3, which="both")
    ax.legend(fontsize=7)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, format="pdf")
    plt.close(fig)


def _print_summary(df: pd.DataFrame) -> None:
    print()
    print("=== Phase 2D task 3: Fisher eigenvalues (boundary scope) ===")
    pivot = df.pivot_table(
        index=["model", "name"], columns="metric", values="value",
    ).reindex(columns=[
        "lambda_min_p5", "lambda_min_p50", "lambda_max_p50",
        "condition_number_p50", "logdet_p50",
    ])
    if not pivot.empty:
        with pd.option_context(
            "display.max_rows", None,
            "display.width", 140,
            "display.float_format", lambda v: f"{v:>12.4g}",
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
        print(f"[exp2d-fisher-eigenvalues] no exp2 data under {input_dir}", file=sys.stderr)
        return

    rows: list[dict[str, Any]] = []
    for model_name, views in by_model.items():
        print(f"[exp2d-fisher-eigenvalues] {model_name}: loading lm_head", flush=True)
        w, b = load_lm_head_only(model_name, device=device)
        head_model = make_head_only_model(w, b)
        for view in views:
            h_cat = _concat_needle_positions(view)
            if h_cat.shape[0] == 0:
                continue
            logits = recompute_logits_fp32_from_weights(h_cat, w, b).cpu()
            margins, _, _ = margins_from_logits(logits)
            boundary_idx = select_boundary_indices(margins, percentile=EXP2D_BOUNDARY_PERCENTILE)
            n_b = int(boundary_idx.size)
            hidden_dim = int(h_cat.shape[1])
            cap = (
                EXP2D_EIGEN_SUBSAMPLE_LARGE
                if hidden_dim > EXP2D_EIGEN_HIDDEN_DIM_LIMIT
                else EXP2D_EIGEN_SUBSAMPLE_FULL
            )
            if n_b > cap:
                # Deterministic stride-pick to avoid an extra rng dependency.
                stride = n_b // cap
                boundary_idx = boundary_idx[::stride][:cap]
                n_b = int(boundary_idx.size)

            if n_b == 0:
                summary: dict[str, np.ndarray] = {
                    k: np.zeros(0, dtype=np.float64)
                    for k in ("lambda_min", "lambda_max", "condition_number", "trace", "logdet")
                }
            else:
                h_b = h_cat[torch.as_tensor(boundary_idx, dtype=torch.long)]
                k_eff = min(EXP2D_K_NEIGHBORS, max(2, h_b.shape[0] - 1))
                idim_eff = min(EXP2D_INTRINSIC_DIM, h_b.shape[1] - 1)
                g_restricted, _ = compute_fisher_metric_restricted(
                    head_model, h_b,
                    k_neighbors=k_eff, intrinsic_dim=idim_eff,
                )  # [n_b, idim, idim]
                summary = compute_eigenvalue_summary(g_restricted)
            for r in _stat_rows(summary):
                rows.append({
                    "model": model_name,
                    "safe_name": view.safe_name,
                    "level": view.level,
                    "name": view.name,
                    "n_boundary": n_b,
                    "k_neighbors": EXP2D_K_NEIGHBORS,
                    "intrinsic_dim": EXP2D_INTRINSIC_DIM,
                    "boundary_percentile": EXP2D_BOUNDARY_PERCENTILE,
                    **r,
                })
            if n_b > 0:
                print(
                    f"  L{view.level} ({view.name:>17}) "
                    f"n_b={n_b} "
                    f"λ_min_p5={float(np.percentile(summary['lambda_min'], 5)):.4g} "
                    f"κ_p50={float(np.percentile(summary['condition_number'], 50)):.4g}",
                    flush=True,
                )
        del w, b, head_model

    df = pd.DataFrame(rows)
    csv_path = out_dir / "fisher_eigenvalues.csv"
    df.to_csv(csv_path, index=False)
    print(f"[exp2d-fisher-eigenvalues] wrote {csv_path}")

    _apply_paper_rcparams()
    fig_path = fig_dir / "fig_fisher_eigenvalues.pdf"
    _render_fisher_eigenvalues(df, fig_path)
    print(f"[exp2d-fisher-eigenvalues] wrote {fig_path}")

    _print_summary(df)


def main() -> int:
    args = parse_common_args(__doc__ or "")
    run_analysis(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
