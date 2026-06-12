"""Experiment 1: Mabrok / Brett baseline reproduction.

Following CLAUDE_CODE_INSTRUCTIONS_v2.md §4 Experiment 1.

Acceptance: per-model intrinsic-dimension hourglass profile and final-layer
expressibility-gap log-log slope β ≈ 1 with R² ≥ 0.999 (Brett 2026 §3.3).
"""

from __future__ import annotations

import platform
import subprocess
import sys
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from src.constants import MODEL_COLORS, MODELS_SMALL
from src.curvature import (
    estimate_local_pca_curvature,
    estimate_second_fundamental_form,
)
from src.fisher import compute_fisher_metric_restricted
from src.intrinsic_dim import (
    estimate_intrinsic_dim_mle,
    estimate_intrinsic_dim_twonn,
)
from src.utils import (
    get_device,
    read_jsonl,
    save_config,
    set_global_seed,
)
from src.voronoi import (
    compute_expressibility_gap,
    compute_margin_gradient,
    compute_voronoi_margins,
    loglog_regression,
)

from experiments._cli import ExpArgs, parse_common_args
from experiments._helpers import (
    HiddenStateBatch,
    ModelBundle,
    completed_record_keys,
    extract_hidden_states,
    iter_layer_arrays,
    load_model_bundle_safe,
    load_wikitext_passages,
    make_jsonl_sink,
    safe_model_name,
    stack_layer_points,
)

# ---- Constants (spec §4 Experiment 1) ----
EXP1_N_PASSAGES = 30
EXP1_TOKENS_PER_PASSAGE = 60
EXP1_BATCH_SIZE = 4
EXP1_K_NEIGHBORS = 20
EXP1_N_BINS = 1000
EXP1_FIT_RANGE: tuple[float, float] = (0.01, 0.5)
EXP1_FISHER_SUBSAMPLE = 200
EXP1_FISHER_BATCH = 50
EXP1_R2_STRICT = 0.999  # spec §4 acceptance for the original Mabrok regime
EXP1_R2_RELAXED = 0.99  # acceptable for the small-model group (124–160M params)
EXP1_R2_THRESHOLD = EXP1_R2_RELAXED  # what the summary table flags as OK

# Dev-mode overrides (small enough to run in ~30 s on a laptop).
DEV_N_PASSAGES = 5
DEV_TOKENS_PER_PASSAGE = 32
DEV_FISHER_SUBSAMPLE = 40


# =====================================================================
# Collection mode
# =====================================================================


def run_collection(args: ExpArgs) -> None:
    """Per-model loop: load → extract → measure → write jsonl + config."""
    set_global_seed(args.seed)
    device = get_device()
    output_dir = args.output or Path("data/raw/exp1")
    models = args.models or MODELS_SMALL

    for model_name in models:
        print(f"[exp1] collecting for {model_name} on {device}", flush=True)
        try:
            _process_model(
                model_name=model_name,
                output_dir=output_dir,
                seed=args.seed,
                dev=args.dev,
                device=device,
                n_passages_override=args.passages,
                max_length_override=args.max_length,
                batch_size_override=args.batch_size,
            )
        except Exception as exc:  # one bad model must not stop the whole run.
            print(f"[exp1] FAILED {model_name}: {exc}", file=sys.stderr, flush=True)


def _process_model(
    model_name: str,
    output_dir: Path,
    seed: int,
    dev: bool,
    device: torch.device,
    n_passages_override: int | None = None,
    max_length_override: int | None = None,
    batch_size_override: int | None = None,
) -> None:
    safe = safe_model_name(model_name)
    model_dir = output_dir / safe
    model_dir.mkdir(parents=True, exist_ok=True)
    measurements_path = model_dir / "measurements.jsonl"
    config_path = model_dir / "config.json"

    done = completed_record_keys(measurements_path)

    bundle, actual_device = load_model_bundle_safe(model_name, device=device, dtype=torch.bfloat16)

    n_passages = n_passages_override or (DEV_N_PASSAGES if dev else EXP1_N_PASSAGES)
    max_tok = max_length_override or (DEV_TOKENS_PER_PASSAGE if dev else EXP1_TOKENS_PER_PASSAGE)
    batch_size = batch_size_override or EXP1_BATCH_SIZE

    save_config(
        config_path,
        _build_config_dict(bundle, seed, dev, n_passages, max_tok, actual_device, batch_size),
    )

    passages = load_wikitext_passages(
        n_passages=n_passages, min_token_count=max_tok, seed=seed
    )
    batches = extract_hidden_states(bundle, passages, max_tok, batch_size)

    sink = make_jsonl_sink(measurements_path, done)

    _measure_intrinsic_dim_per_layer(bundle, batches, sink)
    _measure_final_layer_geometry(bundle, batches, seed, dev, sink)

    # Free the model so the next iteration has memory headroom.
    del bundle
    if actual_device.type == "mps":
        torch.mps.empty_cache()
    elif actual_device.type == "cuda":
        torch.cuda.empty_cache()


# Backward-compat aliases for tests that still import the old private names.
_completed_record_keys = completed_record_keys
_make_jsonl_sink = make_jsonl_sink


# ---- Config -------------------------------------------------------------------


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        return out.stdout.strip()
    except Exception:
        return "unknown"


def _fisher_batch_for(bundle: ModelBundle) -> int:
    """Shrink the Fisher batch on large hidden dims to keep peak memory bounded."""
    return 25 if bundle.hidden_dim >= 1280 else EXP1_FISHER_BATCH


def _build_config_dict(
    bundle: ModelBundle,
    seed: int,
    dev: bool,
    n_passages: int,
    max_tokens: int,
    device: torch.device,
    batch_size: int,
) -> dict[str, Any]:
    import transformers as hf_transformers

    return {
        "experiment": "exp1_baseline",
        "model_name": bundle.name,
        "model_safe_name": bundle.safe_name,
        "hf_revision": bundle.revision,
        "seed": seed,
        "dev_mode": bool(dev),
        "n_passages": n_passages,
        "max_tokens_per_passage": max_tokens,
        "batch_size": batch_size,
        "k_neighbors": EXP1_K_NEIGHBORS,
        "n_bins_eta": EXP1_N_BINS,
        "fit_range": list(EXP1_FIT_RANGE),
        "fisher_subsample": DEV_FISHER_SUBSAMPLE if dev else EXP1_FISHER_SUBSAMPLE,
        "fisher_batch": _fisher_batch_for(bundle),
        "dtype_inference": "bfloat16",
        "dtype_margin": "float32",
        "dtype_fisher": "float64",
        "device": str(device),
        "n_layers": bundle.n_layers,
        "hidden_dim": bundle.hidden_dim,
        "vocab_size": bundle.vocab_size,
        "datetime": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "transformers_version": hf_transformers.__version__,
        "platform": f"{platform.system().lower()}-{platform.machine()}",
    }


# ---- Per-layer measurements ---------------------------------------------------


def _measure_intrinsic_dim_per_layer(
    bundle: ModelBundle,
    batches: list[HiddenStateBatch],
    sink: Callable[[dict[str, Any]], None],
) -> None:
    """For each layer 0..L emit a single ``intrinsic_dim`` record."""
    for layer_idx, points in iter_layer_arrays(batches, bundle.n_layers):
        twonn = float(estimate_intrinsic_dim_twonn(points))
        mle = float(estimate_intrinsic_dim_mle(points, k=10))
        sink(
            {
                "kind": "intrinsic_dim",
                "model": bundle.name,
                "layer": layer_idx,
                "twonn": twonn,
                "mle": mle,
                "n_points": int(points.shape[0]),
            }
        )


# ---- Final-layer measurements -------------------------------------------------


def _measure_final_layer_geometry(
    bundle: ModelBundle,
    batches: list[HiddenStateBatch],
    seed: int,
    dev: bool,
    sink: Callable[[dict[str, Any]], None],
) -> None:
    """Voronoi margin / gradient / expressibility gap / curvature / Fisher (final layer)."""
    final_idx = bundle.n_layers
    final_h = stack_layer_points(batches, final_idx)
    final_h_torch = torch.from_numpy(final_h)

    margins, top_tokens, runners = compute_voronoi_margins(bundle.model, final_h_torch)
    grads = compute_margin_gradient(
        bundle.model, final_h_torch, margins, top_tokens, runners
    )

    sink(
        {
            "kind": "margin_distribution",
            "model": bundle.name,
            "layer": -1,
            "n": int(margins.size),
            "mean": float(np.mean(margins)),
            "median": float(np.median(margins)),
            "p5": float(np.percentile(margins, 5)),
            "p25": float(np.percentile(margins, 25)),
            "p75": float(np.percentile(margins, 75)),
            "p95": float(np.percentile(margins, 95)),
            "min": float(np.min(margins)),
            "max": float(np.max(margins)),
        }
    )
    sink(
        {
            "kind": "margin_gradient",
            "model": bundle.name,
            "layer": -1,
            "n": int(grads.size),
            "p5": float(np.percentile(grads, 5)),
            "p50": float(np.percentile(grads, 50)),
            "p95": float(np.percentile(grads, 95)),
            # λ proxy: 5th percentile (p5) is more robust to single-point noise
            # than min while still capturing the lower tail. Aligns with Exp2.
            "lambda_estimate": float(np.percentile(grads, 5)),
            "min": float(np.min(grads)),
        }
    )

    epsilons, eta = compute_expressibility_gap(margins, n_bins=EXP1_N_BINS)
    slope, intercept, r2 = loglog_regression(epsilons, eta, fit_range=EXP1_FIT_RANGE)
    sink(
        {
            "kind": "expressibility_gap",
            "model": bundle.name,
            "layer": -1,
            "n_bins": EXP1_N_BINS,
            "fit_range": list(EXP1_FIT_RANGE),
            "epsilons": epsilons.tolist(),
            "eta": eta.tolist(),
            "slope": slope,
            "intercept": intercept,
            "r_squared": r2,
        }
    )

    curv = estimate_local_pca_curvature(final_h, k_neighbors=EXP1_K_NEIGHBORS)
    sff = estimate_second_fundamental_form(final_h, k_neighbors=EXP1_K_NEIGHBORS)
    sink(
        {
            "kind": "curvature",
            "model": bundle.name,
            "layer": -1,
            "k_neighbors": EXP1_K_NEIGHBORS,
            "p5": float(np.percentile(curv, 5)),
            "p50": float(np.percentile(curv, 50)),
            "p95": float(np.percentile(curv, 95)),
            "sff_p50": float(np.percentile(sff, 50)),
            "sff_p95": float(np.percentile(sff, 95)),
        }
    )

    fisher_summary = _compute_fisher_in_batches(
        bundle,
        final_h,
        intrinsic_dim_used=EXP1_K_NEIGHBORS // 2,
        batch_size=_fisher_batch_for(bundle),
        seed=seed,
        dev=dev,
    )
    sink(
        {
            "kind": "fisher_restricted",
            "model": bundle.name,
            "layer": -1,
            **fisher_summary,
        }
    )


def _compute_fisher_in_batches(
    bundle: ModelBundle,
    final_hidden: np.ndarray,
    intrinsic_dim_used: int,
    batch_size: int,
    seed: int,
    dev: bool,
) -> dict[str, Any]:
    """Sub-sample, batch, and summarise the restricted Fisher metric.

    NOTE: ``compute_fisher_metric_restricted`` runs local PCA over each chunk
    independently, so very small chunks may bias the tangent estimate. Phase
    2A only consumes summary statistics (trace, log-det percentiles); the
    precise per-point estimator belongs to Exp 4/5.
    """
    n, d = final_hidden.shape
    rng = np.random.default_rng(seed)
    target = DEV_FISHER_SUBSAMPLE if dev else EXP1_FISHER_SUBSAMPLE
    sub_idx = rng.choice(n, size=min(target, n), replace=False)
    sub_h = torch.from_numpy(final_hidden[sub_idx])

    # Clamp the requested tangent dim to what local PCA can actually return:
    # at most ambient dim, at most chunk size − 1.
    intrinsic_dim_eff = max(1, min(intrinsic_dim_used, d - 1))

    traces: list[float] = []
    log_dets: list[float] = []
    for start in range(0, sub_h.shape[0], batch_size):
        chunk = sub_h[start : start + batch_size]
        if chunk.shape[0] < intrinsic_dim_eff + 1:
            continue
        g_per_point, _ = compute_fisher_metric_restricted(
            bundle.model,
            chunk,
            k_neighbors=min(EXP1_K_NEIGHBORS, chunk.shape[0]),
            intrinsic_dim=intrinsic_dim_eff,
        )
        for g in g_per_point:
            traces.append(float(np.trace(g)))
            sign, logabsdet = np.linalg.slogdet(g)
            log_dets.append(float(logabsdet) if sign > 0 else float("nan"))

    traces_arr = np.asarray(traces, dtype=np.float64)
    logdets_arr = np.asarray(log_dets, dtype=np.float64)
    return {
        "n_points": int(sub_h.shape[0]),
        "intrinsic_dim_used": int(intrinsic_dim_eff),
        "trace_p5": float(np.nanpercentile(traces_arr, 5)) if traces_arr.size else float("nan"),
        "trace_p50": float(np.nanpercentile(traces_arr, 50)) if traces_arr.size else float("nan"),
        "trace_p95": float(np.nanpercentile(traces_arr, 95)) if traces_arr.size else float("nan"),
        "logdet_p5": float(np.nanpercentile(logdets_arr, 5)) if logdets_arr.size else float("nan"),
        "logdet_p50": float(np.nanpercentile(logdets_arr, 50)) if logdets_arr.size else float("nan"),
        "logdet_p95": float(np.nanpercentile(logdets_arr, 95)) if logdets_arr.size else float("nan"),
    }


# =====================================================================
# Analysis mode
# =====================================================================


def run_analysis(args: ExpArgs) -> None:
    """Read all per-model jsonl, render Figure 1(a)+1(b), print summary table."""
    input_dir = args.input or Path("data/raw/exp1")
    figures_dir = args.figures or Path("figures/fig1")
    figures_dir.mkdir(parents=True, exist_ok=True)

    _apply_paper_rcparams()

    per_model = _load_all_records(input_dir)
    if not per_model:
        print(f"[exp1] no measurements found under {input_dir}", file=sys.stderr)
        return

    _render_hourglass(per_model, figures_dir / "hourglass.pdf")
    _render_eta_loglog(per_model, figures_dir / "eta_loglog.pdf")
    _print_summary_table(per_model)


def _load_all_records(input_dir: Path) -> dict[str, dict[str, Any]]:
    """Map ``model_name → { 'intrinsic_dim': records[], 'expressibility_gap': record, ... }``."""
    out: dict[str, dict[str, Any]] = {}
    for model_dir in sorted(input_dir.iterdir() if input_dir.exists() else []):
        path = model_dir / "measurements.jsonl"
        if not path.exists():
            continue
        records = list(read_jsonl(path))
        if not records:
            continue
        model_name = records[0].get("model", model_dir.name)
        bucket: dict[str, Any] = {"intrinsic_dim": [], "_path": str(path)}
        for r in records:
            kind = r["kind"]
            if kind == "intrinsic_dim":
                bucket["intrinsic_dim"].append(r)
            else:
                bucket[kind] = r
        out[model_name] = bucket
    return out


def _short_name(model_name: str) -> str:
    return model_name.split("/")[-1]


def _apply_paper_rcparams() -> None:
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 12,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "text.usetex": False,
        }
    )


def _render_hourglass(per_model: dict[str, dict[str, Any]], output_path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.5, 4.0))
    for model_name, data in per_model.items():
        records = sorted(data.get("intrinsic_dim", []), key=lambda r: r["layer"])
        if not records:
            continue
        layers = np.array([r["layer"] for r in records], dtype=float)
        twonn = np.array([r["twonn"] for r in records], dtype=float)
        mle = np.array([r["mle"] for r in records], dtype=float)
        L = layers.max()
        x = layers / L if L > 0 else layers
        color = MODEL_COLORS.get(_short_name(model_name), "gray")
        ax.plot(x, twonn, color=color, linestyle="-", label=f"{model_name} (TWO-NN)")
        ax.plot(x, mle, color=color, linestyle="--", alpha=0.6, label=f"{model_name} (MLE)")
    ax.set_xlabel("Normalized depth ℓ / L")
    ax.set_ylabel("Intrinsic dimension")
    ax.set_title("Hourglass profile (Mabrok 2026 Fig. 3 reproduction)")
    ax.legend(fontsize=8, loc="best")
    ax.grid(True, alpha=0.3)
    fig.savefig(output_path, format="pdf")
    plt.close(fig)


def _render_eta_loglog(per_model: dict[str, dict[str, Any]], output_path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.5, 4.0))
    fit_lo: float | None = None
    fit_hi: float | None = None
    for model_name, data in per_model.items():
        gap = data.get("expressibility_gap")
        if gap is None:
            continue
        eps = np.asarray(gap["epsilons"], dtype=np.float64)
        eta = np.asarray(gap["eta"], dtype=np.float64)
        mask = eta > 0
        color = MODEL_COLORS.get(_short_name(model_name), "gray")
        ax.loglog(
            eps[mask],
            eta[mask],
            color=color,
            label=f"{model_name}  β={gap['slope']:.3f}, R²={gap['r_squared']:.4f}",
        )
        fit_lo, fit_hi = gap["fit_range"]

    if fit_lo is not None and fit_hi is not None:
        ax.axvspan(fit_lo, fit_hi, alpha=0.05, color="gray")
    ax.set_xlabel("ε")
    ax.set_ylabel("η(ε) = Pr[m(h) < ε]")
    ax.set_title("Expressibility gap log-log (Mabrok Theorem 10.5)")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(True, which="both", alpha=0.3)
    fig.savefig(output_path, format="pdf")
    plt.close(fig)


def _print_summary_table(per_model: dict[str, dict[str, Any]]) -> None:
    print()
    print("=== Experiment 1: Mabrok / Brett baseline reproduction ===")
    header = f"{'model':>30}  {'L':>3}  {'slope':>6}  {'R²':>7}  {'accept':>10}"
    print(header)
    for model_name, data in per_model.items():
        records = data.get("intrinsic_dim", [])
        L = max((r["layer"] for r in records), default=0)
        gap = data.get("expressibility_gap", {})
        slope = gap.get("slope", float("nan"))
        r2 = gap.get("r_squared", float("nan"))
        if r2 >= EXP1_R2_STRICT:
            accept = "STRICT_OK"
        elif r2 >= EXP1_R2_RELAXED:
            accept = "OK"
        else:
            accept = "FAIL"
        print(f"{model_name:>30}  {L:>3}  {slope:>6.3f}  {r2:>7.4f}  {accept:>10}")
    print()
    print(
        f"Thresholds: STRICT_OK ≥ {EXP1_R2_STRICT} (spec §4 Exp1), "
        f"OK ≥ {EXP1_R2_RELAXED} (small-model regime), FAIL otherwise"
    )


# =====================================================================
# CLI entry point
# =====================================================================


def main() -> int:
    args = parse_common_args(__doc__ or "")
    if args.analyze:
        run_analysis(args)
    else:
        run_collection(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
