"""Phase 2C task 5 (optional): re-run local-PCA curvature with intrinsic_dim=10.

Phase 2B reported curvature_p50 ≈ 0 across most levels because the auto
intrinsic-dim selection produced a near-perfect tangent fit. Here we fix
``intrinsic_dim=10`` (k=20 neighbours) on two representative models — gpt2
(strongest slope-decay signal) and OPT-1.3B (largest reduction in slope) —
to test whether the curvature signal can be recovered.

Reads only the .npz hidden states (no model load needed).

Output:
  data/processed/curvature_redo.csv
  figures/fig5c_curvature_redo.pdf
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from src.constants import CONSTRAINT_PAIRS
from src.curvature import estimate_local_pca_curvature
from src.utils import set_global_seed

from experiments._cli import ExpArgs, parse_common_args
from experiments.exp2_constraint_conflict import _apply_paper_rcparams, _short_name
from experiments.exp2c_common import _concat_needle_positions, iter_exp2_npz

TARGET_MODELS_REDO = ("gpt2", "facebook/opt-1.3b")
DEFAULT_K_NEIGHBORS = 20
DEFAULT_INTRINSIC_DIM = 10
DEFAULT_SUBSAMPLE = 600


def _summarise_curvature(curv: np.ndarray) -> dict[str, float]:
    if curv.size == 0:
        nan = float("nan")
        return {k: nan for k in ("p5", "p25", "p50", "p75", "p95", "mean", "std")} \
               | {"n": 0}
    return {
        "p5": float(np.percentile(curv, 5)),
        "p25": float(np.percentile(curv, 25)),
        "p50": float(np.percentile(curv, 50)),
        "p75": float(np.percentile(curv, 75)),
        "p95": float(np.percentile(curv, 95)),
        "mean": float(np.mean(curv)),
        "std": float(np.std(curv)),
        "n": int(curv.size),
    }


def _render_curvature_redo(df: pd.DataFrame, out: Path) -> None:
    import matplotlib.pyplot as plt

    models = list(df["model"].drop_duplicates())
    cols = max(1, len(models))
    fig, axes = plt.subplots(1, cols, figsize=(5.5 * cols, 4.5), squeeze=False)
    for ax, model in zip(axes.flat, models, strict=False):
        sub = df[df.model == model].sort_values("level")
        x = sub.level.to_numpy(dtype=float)
        ax.fill_between(x, sub.p5, sub.p95, alpha=0.3, color="tab:blue", label="5–95%")
        ax.fill_between(x, sub.p25, sub.p75, alpha=0.5, color="tab:blue", label="25–75%")
        ax.plot(x, sub.p50, marker="o", color="tab:blue", label="median")
        ax.set_xticks(range(5))
        ax.set_xticklabels(
            [c["name"] for c in CONSTRAINT_PAIRS],
            rotation=30, ha="right", fontsize=7,
        )
        ax.set_ylabel(f"local-PCA curvature (k={DEFAULT_INTRINSIC_DIM})")
        ax.set_title(_short_name(model))
        ax.set_yscale("symlog", linthresh=1e-4)
        ax.grid(True, alpha=0.3, which="both")
        ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, format="pdf")
    plt.close(fig)


def _print_summary(df: pd.DataFrame) -> None:
    print()
    print(f"=== Phase 2C task 5: curvature redo (intrinsic_dim={DEFAULT_INTRINSIC_DIM}) ===")
    cols = ["model", "level", "name", "n", "p5", "p50", "p95", "mean"]
    with pd.option_context(
        "display.max_rows", None,
        "display.width", 140,
        "display.float_format", lambda v: f"{v:>9.5f}",
    ):
        print(df[cols].sort_values(["model", "level"]).to_string(index=False))
    print()


def run_analysis(args: ExpArgs) -> None:
    set_global_seed(args.seed)
    input_dir = args.input or Path("data/raw/exp2")
    out_dir = (args.output or Path("data/processed")).resolve()
    fig_dir = args.figures or Path("figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    target_models = list(args.models) if args.models else list(TARGET_MODELS_REDO)
    rng = np.random.default_rng(args.seed)

    rows: list[dict[str, Any]] = []
    for view in iter_exp2_npz(input_dir, models=target_models):
        h = _concat_needle_positions(view).numpy()  # [N, d] fp32
        if h.shape[0] == 0:
            continue
        k = min(DEFAULT_K_NEIGHBORS, h.shape[0] - 1)
        if k < 2:
            continue
        n_sub = min(DEFAULT_SUBSAMPLE, h.shape[0])
        sub_idx = rng.choice(h.shape[0], n_sub, replace=False)
        idim = min(DEFAULT_INTRINSIC_DIM, h.shape[1] - 1)
        curv = estimate_local_pca_curvature(
            h[sub_idx], k_neighbors=k, intrinsic_dim=idim,
        )
        summary = _summarise_curvature(curv)
        rows.append({
            "model": view.model_name,
            "safe_name": view.safe_name,
            "level": view.level,
            "name": view.name,
            "k_neighbors": k,
            "intrinsic_dim": idim,
            **summary,
        })
        print(
            f"[exp2c-curv-redo] {view.model_name} L{view.level} "
            f"({view.name:>17}): p50={summary['p50']:.5f} p95={summary['p95']:.5f}",
            flush=True,
        )

    if not rows:
        print(f"[exp2c-curv-redo] no exp2 data found under {input_dir} for "
              f"{target_models}", file=sys.stderr)
        return

    df = pd.DataFrame(rows)
    csv_path = out_dir / "curvature_redo.csv"
    df.to_csv(csv_path, index=False)
    print(f"[exp2c-curv-redo] wrote {csv_path}")

    _apply_paper_rcparams()
    fig_path = fig_dir / "fig5c_curvature_redo.pdf"
    _render_curvature_redo(df, fig_path)
    print(f"[exp2c-curv-redo] wrote {fig_path}")

    _print_summary(df)


def main() -> int:
    args = parse_common_args(__doc__ or "")
    run_analysis(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
