"""Experiment 2: constraint conflict injection.

Following CLAUDE_CODE_INSTRUCTIONS_v2.md §4 Experiment 2.

Sweeps the five constraint levels in :data:`src.constants.CONSTRAINT_PAIRS` and
records, per (model, level):
  * Voronoi margin distribution           (kind="margin_distribution")
  * Margin gradient ‖∇m‖ percentiles      (kind="margin_gradient")
  * Expressibility gap η(ε) + log-log fit (kind="expressibility_gap")
  * Local-PCA curvature percentiles       (kind="curvature")
  * Next-token entropy H(p)               (kind="token_entropy")
  * Top-1 / runner-up token ids           (kind="tokens")

The collection step also persists every layer's needle hidden states to
``data/raw/exp2/{model}/level_{N}/hidden_states.npz`` (float16) so Exp 7 can
reuse them without re-running any model.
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
from src.constants import COLORS, CONSTRAINT_PAIRS, MODEL_COLORS, MODELS_SMALL
from src.curvature import estimate_local_pca_curvature
from src.intrinsic_dim import estimate_intrinsic_dim_twonn  # noqa: F401  (kept for parity)
from src.precision import recompute_margins_fp32
from src.utils import (
    get_device,
    log_softmax_stable,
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
    extract_hidden_states_with_prefix,
    load_model_bundle_safe,
    load_wikitext_passages,
    make_jsonl_sink,
    safe_model_name,
    truncate_passage_by_tokens,
)

# ---- Constants (spec §4 Experiment 2) ----
EXP2_N_PASSAGES = 30
EXP2_NEEDLE_TOKENS = 60
EXP2_BATCH_SIZE = 4
EXP2_K_NEIGHBORS = 20
EXP2_N_BINS = 1000
EXP2_FIT_RANGE: tuple[float, float] = (0.01, 0.5)
EXP2_CURVATURE_SUBSAMPLE = 600
EXP2_MARGINS_SAMPLE_SIZE = 200  # for violin plot embedded in jsonl
EXP2_MAX_LENGTH = 512  # prefix + needle hard cap (longest constraint ≈ 35 tokens)

DEV_N_PASSAGES = 5
DEV_NEEDLE_TOKENS = 32
DEV_CURVATURE_SUBSAMPLE = 60

EXP2_KIND_PER_LEVEL = (
    "margin_distribution",
    "margin_gradient",
    "expressibility_gap",
    "curvature",
    "token_entropy",
    "tokens",
)


# =====================================================================
# Collection mode
# =====================================================================


def run_collection(args: ExpArgs) -> None:
    """Per-model loop: load → for each level (canonicalised needle, prefix forward,
    .npz save, six jsonl records)."""
    set_global_seed(args.seed)
    device = get_device()
    output_dir = args.output or Path("data/raw/exp2")
    models = args.models or MODELS_SMALL

    for model_name in models:
        print(f"[exp2] collecting for {model_name} on {device}", flush=True)
        try:
            _process_model(
                model_name=model_name,
                output_dir=output_dir,
                seed=args.seed,
                dev=args.dev,
                device=device,
                n_passages_override=args.passages,
                needle_n_override=args.max_length,
                batch_size_override=args.batch_size,
            )
        except Exception as exc:
            print(f"[exp2] FAILED {model_name}: {exc}", file=sys.stderr, flush=True)


def _process_model(
    model_name: str,
    output_dir: Path,
    seed: int,
    dev: bool,
    device: torch.device,
    n_passages_override: int | None = None,
    needle_n_override: int | None = None,
    batch_size_override: int | None = None,
) -> None:
    safe = safe_model_name(model_name)
    model_dir = output_dir / safe
    model_dir.mkdir(parents=True, exist_ok=True)
    measurements_path = model_dir / "measurements.jsonl"
    config_path = model_dir / "config.json"

    done = completed_record_keys(measurements_path, key_fields=("level",))
    bundle, actual_device = load_model_bundle_safe(model_name, device=device, dtype=torch.bfloat16)

    n_passages = n_passages_override or (DEV_N_PASSAGES if dev else EXP2_N_PASSAGES)
    needle_n = needle_n_override or (DEV_NEEDLE_TOKENS if dev else EXP2_NEEDLE_TOKENS)
    batch_size = batch_size_override or EXP2_BATCH_SIZE
    curv_subsample = DEV_CURVATURE_SUBSAMPLE if dev else EXP2_CURVATURE_SUBSAMPLE

    save_config(
        config_path,
        _build_config_dict(bundle, seed, dev, n_passages, needle_n, actual_device, batch_size),
    )

    raw_passages = load_wikitext_passages(
        n_passages=n_passages, min_token_count=needle_n * 2, seed=seed
    )
    canonical = [
        truncate_passage_by_tokens(bundle.tokenizer, p, needle_n)[0]
        for p in raw_passages
    ]

    sink = make_jsonl_sink(measurements_path, done, key_fields=("level",))

    for pair in CONSTRAINT_PAIRS:
        level = pair["level"]
        npz_path = model_dir / f"level_{level}" / "hidden_states.npz"
        # Skip only if every kind for this level is already present AND .npz exists.
        if _level_complete(done, level) and npz_path.exists():
            print(f"[exp2]   level {level} already done, skipping", flush=True)
            continue

        batches = extract_hidden_states_with_prefix(
            bundle,
            passages=canonical,
            prefix=pair["system"],
            needle_n_tokens=needle_n,
            max_length=EXP2_MAX_LENGTH,
            batch_size=batch_size,
        )
        _save_hidden_states_npz(batches, npz_path, bundle.n_layers)
        _measure_level(bundle, batches, level, pair["name"], sink, seed, curv_subsample)

    del bundle
    if actual_device.type == "mps":
        torch.mps.empty_cache()
    elif actual_device.type == "cuda":
        torch.cuda.empty_cache()


def _level_complete(done: set[tuple[Any, ...]], level: int) -> bool:
    return all((kind, level) in done for kind in EXP2_KIND_PER_LEVEL)


# ---- npz persistence ---------------------------------------------------------


def _save_hidden_states_npz(
    batches: list[HiddenStateBatch],
    npz_path: Path,
    n_layers: int,
) -> None:
    """Stack needle-only hidden states into ``[n_pass, needle_n, d]`` per layer.

    Saved as float16 with zlib compression (``np.savez_compressed``). Token ids
    and the per-passage ``needle_starts`` are stored alongside for later
    inspection.
    """
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    if not batches:
        np.savez_compressed(npz_path)
        return

    # All needles share the same length by construction; pad the rare short
    # passage with the mean of its own tokens so the .npz is rectangular.
    needle_n = max(b.hidden_states[0].shape[0] for b in batches)
    d = batches[0].hidden_states[0].shape[1]
    n_pass = len(batches)

    arrays: dict[str, np.ndarray] = {}
    for layer in range(n_layers + 1):
        stack = np.zeros((n_pass, needle_n, d), dtype=np.float16)
        for i, b in enumerate(batches):
            h = b.hidden_states[layer].numpy().astype(np.float16)
            stack[i, : h.shape[0]] = h
            if h.shape[0] < needle_n:
                stack[i, h.shape[0] :] = h.mean(axis=0)  # pad with row-mean
        arrays[f"layer_{layer}"] = stack

    token_ids = np.zeros((n_pass, needle_n), dtype=np.int32)
    for i, b in enumerate(batches):
        ids = b.token_ids.numpy().astype(np.int32)
        token_ids[i, : ids.shape[0]] = ids
    arrays["token_ids"] = token_ids
    arrays["needle_starts"] = np.array([b.needle_start for b in batches], dtype=np.int32)
    arrays["needle_lengths"] = np.array(
        [b.hidden_states[0].shape[0] for b in batches], dtype=np.int32
    )
    # numpy stubs reject **dict-of-arrays splat, but it is the documented API.
    np.savez_compressed(npz_path, **arrays)  # type: ignore[arg-type]


# ---- Per-level measurement ---------------------------------------------------


def _stack_needle_final_layer(batches: list[HiddenStateBatch]) -> np.ndarray:
    """Concatenate the final-layer needle hidden states across passages."""
    pieces = [b.hidden_states[-1].numpy() for b in batches]
    stacked = np.concatenate(pieces, axis=0)
    return np.asarray(stacked.astype(np.float32, copy=False), dtype=np.float32)


def _measure_level(
    bundle: ModelBundle,
    batches: list[HiddenStateBatch],
    level: int,
    level_name: str,
    sink: Callable[[dict[str, Any]], None],
    seed: int,
    curv_subsample: int,
) -> None:
    """Emit the six per-level jsonl records for one constraint level."""
    needle_h = _stack_needle_final_layer(batches)  # [n_total, d] fp32
    needle_h_torch = torch.from_numpy(needle_h)

    margins, top_tok, runners = compute_voronoi_margins(bundle.model, needle_h_torch)
    grads = compute_margin_gradient(bundle.model, needle_h_torch, margins, top_tok, runners)

    rng = np.random.default_rng(seed + level)
    sample_n = min(EXP2_MARGINS_SAMPLE_SIZE, margins.size)
    margins_sample = rng.choice(margins, sample_n, replace=False).tolist()

    sink(
        {
            "kind": "margin_distribution",
            "model": bundle.name,
            "level": level,
            "name": level_name,
            "n": int(margins.size),
            "mean": float(np.mean(margins)),
            "median": float(np.median(margins)),
            "p5": float(np.percentile(margins, 5)),
            "p25": float(np.percentile(margins, 25)),
            "p75": float(np.percentile(margins, 75)),
            "p95": float(np.percentile(margins, 95)),
            "min": float(np.min(margins)),
            "max": float(np.max(margins)),
            "needle_n_total": int(needle_h.shape[0]),
            "margins_sample": margins_sample,
        }
    )

    sink(
        {
            "kind": "margin_gradient",
            "model": bundle.name,
            "level": level,
            "n": int(grads.size),
            "p5": float(np.percentile(grads, 5)),
            "p50": float(np.percentile(grads, 50)),
            "p95": float(np.percentile(grads, 95)),
            "lambda_estimate": float(np.percentile(grads, 5)),
            "min": float(np.min(grads)),
        }
    )

    epsilons, eta = compute_expressibility_gap(margins, n_bins=EXP2_N_BINS)
    try:
        slope, intercept, r2 = loglog_regression(epsilons, eta, fit_range=EXP2_FIT_RANGE)
    except ValueError:
        slope, intercept, r2 = float("nan"), float("nan"), float("nan")
    sink(
        {
            "kind": "expressibility_gap",
            "model": bundle.name,
            "level": level,
            "n_bins": EXP2_N_BINS,
            "fit_range": list(EXP2_FIT_RANGE),
            "epsilons": epsilons.tolist(),
            "eta": eta.tolist(),
            "slope": slope,
            "intercept": intercept,
            "r_squared": r2,
        }
    )

    n_curv = min(curv_subsample, needle_h.shape[0])
    curv_idx = rng.choice(needle_h.shape[0], n_curv, replace=False)
    curv = estimate_local_pca_curvature(needle_h[curv_idx], k_neighbors=EXP2_K_NEIGHBORS)
    sink(
        {
            "kind": "curvature",
            "model": bundle.name,
            "level": level,
            "k_neighbors": EXP2_K_NEIGHBORS,
            "n_subsample": int(n_curv),
            "p5": float(np.percentile(curv, 5)),
            "p25": float(np.percentile(curv, 25)),
            "p50": float(np.percentile(curv, 50)),
            "p75": float(np.percentile(curv, 75)),
            "p95": float(np.percentile(curv, 95)),
            "mean": float(np.mean(curv)),
            "std": float(np.std(curv)),
        }
    )

    # Token entropy: re-use the fp32 logits from recompute_margins_fp32 to
    # avoid a second forward pass.
    _, logits = recompute_margins_fp32(bundle.model, needle_h_torch)
    log_p = log_softmax_stable(logits, dim=-1)
    p = log_p.exp()
    H = -(p * log_p).sum(dim=-1).cpu().double().numpy()  # nats per position
    sink(
        {
            "kind": "token_entropy",
            "model": bundle.name,
            "level": level,
            "n": int(H.size),
            "mean": float(np.mean(H)),
            "median": float(np.median(H)),
            "p5": float(np.percentile(H, 5)),
            "p95": float(np.percentile(H, 95)),
        }
    )

    sink(
        {
            "kind": "tokens",
            "model": bundle.name,
            "level": level,
            "top_tokens": top_tok.tolist(),
            "runner_up_tokens": runners.tolist(),
        }
    )


# ---- Config / git -----------------------------------------------------------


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


def _build_config_dict(
    bundle: ModelBundle,
    seed: int,
    dev: bool,
    n_passages: int,
    needle_n: int,
    device: torch.device,
    batch_size: int,
) -> dict[str, Any]:
    import transformers as hf_transformers

    return {
        "experiment": "exp2_constraint_conflict",
        "model_name": bundle.name,
        "model_safe_name": bundle.safe_name,
        "hf_revision": bundle.revision,
        "seed": seed,
        "dev_mode": bool(dev),
        "n_passages": n_passages,
        "needle_n_tokens": needle_n,
        "batch_size": batch_size,
        "max_length_total": EXP2_MAX_LENGTH,
        "k_neighbors": EXP2_K_NEIGHBORS,
        "n_bins_eta": EXP2_N_BINS,
        "fit_range": list(EXP2_FIT_RANGE),
        "curvature_subsample": (
            DEV_CURVATURE_SUBSAMPLE if dev else EXP2_CURVATURE_SUBSAMPLE
        ),
        "margins_sample_size": EXP2_MARGINS_SAMPLE_SIZE,
        "constraint_levels": [c["name"] for c in CONSTRAINT_PAIRS],
        "dtype_inference": "bfloat16",
        "dtype_margin": "float32",
        "dtype_storage_npz": "float16",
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


# =====================================================================
# Analysis mode
# =====================================================================


def run_analysis(args: ExpArgs) -> None:
    """Read all per-model jsonl, render Figures 2/3/4/5, print summary table."""
    input_dir = args.input or Path("data/raw/exp2")
    figures_dir = args.figures or Path("figures")
    figures_dir.mkdir(parents=True, exist_ok=True)
    _apply_paper_rcparams()

    per_model = _load_all_exp2_records(input_dir)
    if not per_model:
        print(f"[exp2] no measurements found under {input_dir}", file=sys.stderr)
        return

    _render_fig2_margin_violins(per_model, figures_dir / "fig2_margin_violins.pdf")
    _render_fig3_lambda_vs_level(per_model, figures_dir / "fig3_lambda_vs_level.pdf")
    _render_fig4_eta_loglog_grid(per_model, figures_dir / "fig4_eta_loglog.pdf")
    _render_fig5_curvature(per_model, figures_dir / "fig5_curvature.pdf")
    _print_summary_table(per_model)


def _load_all_exp2_records(
    input_dir: Path,
) -> dict[str, dict[int, dict[str, dict[str, Any]]]]:
    """Map ``model_name → {level → {kind → record}}``."""
    out: dict[str, dict[int, dict[str, dict[str, Any]]]] = {}
    if not input_dir.exists():
        return out
    for model_dir in sorted(input_dir.iterdir()):
        path = model_dir / "measurements.jsonl"
        if not path.exists():
            continue
        records = list(read_jsonl(path))
        if not records:
            continue
        model_name = records[0].get("model", model_dir.name)
        bucket: dict[int, dict[str, dict[str, Any]]] = {}
        for r in records:
            level = int(r.get("level", -1))
            bucket.setdefault(level, {})[r["kind"]] = r
        out[model_name] = bucket
    return out


def _short_name(model_name: str) -> str:
    return model_name.split("/")[-1]


def _level_color(level: int) -> str:
    """Map a constraint level (0-4) to its colour from the palette."""
    name = CONSTRAINT_PAIRS[level]["name"]
    # name is one of: control, compatible, mild_conflict, strong_conflict, extreme_conflict
    short = name.split("_")[0]
    return COLORS.get(short, "gray")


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


def _grid_axes(per_model: dict, figsize: tuple[float, float]) -> tuple[Any, Any]:
    """Return (fig, axes_iter) sized to fit at most 6 models in a 2×3 grid."""
    import matplotlib.pyplot as plt

    n = max(1, len(per_model))
    rows = 1 if n <= 3 else 2
    cols = min(3, n) if n <= 3 else 3
    fig, axes = plt.subplots(rows, cols, figsize=figsize, squeeze=False)
    return fig, axes.flat


def _render_fig2_margin_violins(per_model: dict, out_path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = _grid_axes(per_model, figsize=(11, 6.5))
    for ax, (model_name, by_level) in zip(axes, per_model.items(), strict=False):
        data: list[list[float]] = []
        labels: list[str] = []
        for lvl in range(5):
            md = by_level.get(lvl, {}).get("margin_distribution")
            if md is None:
                continue
            data.append(md.get("margins_sample", []))
            labels.append(CONSTRAINT_PAIRS[lvl]["name"])
        if not data:
            ax.set_visible(False)
            continue
        parts = ax.violinplot(data, showmedians=True)
        for body, lvl_idx in zip(parts["bodies"], range(len(labels)), strict=False):
            body.set_facecolor(_level_color(lvl_idx))
            body.set_alpha(0.65)
        ax.set_xticks(range(1, len(labels) + 1))
        ax.set_xticklabels(labels, rotation=30, fontsize=7, ha="right")
        ax.set_title(_short_name(model_name))
        ax.set_ylabel("margin m(h)")
    # Hide unused axes.
    for ax in list(axes):
        if not ax.has_data() and not ax.get_title():
            ax.set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, format="pdf")
    plt.close(fig)


def _render_fig3_lambda_vs_level(per_model: dict, out_path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.5, 4.0))
    for model_name, by_level in per_model.items():
        xs: list[int] = []
        ys: list[float] = []
        for lvl in range(5):
            mg = by_level.get(lvl, {}).get("margin_gradient")
            if mg is None:
                continue
            xs.append(lvl)
            ys.append(mg["lambda_estimate"])
        if not xs:
            continue
        color = MODEL_COLORS.get(_short_name(model_name), "gray")
        ax.plot(xs, ys, marker="o", color=color, label=model_name)
    ax.set_xlabel("Constraint level")
    ax.set_ylabel(r"$\lambda$ estimate (5th percentile of $\|\nabla m\|$)")
    ax.set_title("λ collapse under constraint conflict")
    ax.legend(fontsize=7, loc="best")
    ax.grid(True, alpha=0.3)
    ax.set_xticks(range(5))
    fig.savefig(out_path, format="pdf")
    plt.close(fig)


def _render_fig4_eta_loglog_grid(per_model: dict, out_path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = _grid_axes(per_model, figsize=(11, 6.5))
    for ax, (model_name, by_level) in zip(axes, per_model.items(), strict=False):
        plotted = False
        for lvl in range(5):
            gap = by_level.get(lvl, {}).get("expressibility_gap")
            if gap is None:
                continue
            eps = np.asarray(gap["epsilons"], dtype=np.float64)
            eta = np.asarray(gap["eta"], dtype=np.float64)
            mask = eta > 0
            if not mask.any():
                continue
            slope = gap.get("slope", float("nan"))
            r2 = gap.get("r_squared", float("nan"))
            ax.loglog(
                eps[mask],
                eta[mask],
                color=_level_color(lvl),
                label=f"L{lvl} β={slope:.2f} R²={r2:.3f}",
            )
            plotted = True
        if not plotted:
            ax.set_visible(False)
            continue
        ax.set_title(_short_name(model_name))
        ax.set_xlabel("ε")
        ax.set_ylabel("η(ε)")
        ax.legend(fontsize=6, loc="upper left")
        ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, format="pdf")
    plt.close(fig)


def _render_fig5_curvature(per_model: dict, out_path: Path) -> None:
    """Top: per-model curvature percentiles as box-equivalent. Bottom: λ vs curv scatter."""
    import matplotlib.pyplot as plt

    n_models = max(1, len(per_model))
    cols = min(3, n_models)
    rows_top = 1 if n_models <= 3 else 2
    fig = plt.figure(figsize=(11, 4.5 + 3 * rows_top))
    grid = fig.add_gridspec(rows_top + 1, cols, height_ratios=[1] * rows_top + [1.2])

    # Top: per-model curvature percentile bars (one panel per model).
    for idx, (model_name, by_level) in enumerate(per_model.items()):
        r, c = divmod(idx, cols)
        ax = fig.add_subplot(grid[r, c])
        levels: list[int] = []
        p5: list[float] = []
        p50: list[float] = []
        p95: list[float] = []
        for lvl in range(5):
            cv = by_level.get(lvl, {}).get("curvature")
            if cv is None:
                continue
            levels.append(lvl)
            p5.append(cv["p5"])
            p50.append(cv["p50"])
            p95.append(cv["p95"])
        if not levels:
            ax.set_visible(False)
            continue
        xs = np.arange(len(levels))
        ax.fill_between(xs, p5, p95, alpha=0.3, color="tab:blue", label="5–95 %")
        ax.plot(xs, p50, marker="o", color="tab:blue", label="median")
        ax.set_xticks(xs)
        ax.set_xticklabels([CONSTRAINT_PAIRS[lvl]["name"] for lvl in levels],
                           rotation=30, fontsize=7, ha="right")
        ax.set_title(_short_name(model_name))
        ax.set_ylabel("local-PCA curvature")
        ax.set_yscale("log")
        if idx == 0:
            ax.legend(fontsize=7)
    # Bottom: λ vs median curvature scatter (single panel spanning all cols).
    ax_scatter = fig.add_subplot(grid[rows_top, :])
    for model_name, by_level in per_model.items():
        for lvl in range(5):
            mg = by_level.get(lvl, {}).get("margin_gradient")
            cv = by_level.get(lvl, {}).get("curvature")
            if mg is None or cv is None:
                continue
            color = MODEL_COLORS.get(_short_name(model_name), "gray")
            ax_scatter.scatter(
                cv["p50"],
                mg["lambda_estimate"],
                color=color,
                s=30 + 25 * lvl,
                alpha=0.7,
                edgecolor="black",
                linewidth=0.4,
            )
    ax_scatter.set_xscale("log")
    ax_scatter.set_yscale("log")
    ax_scatter.set_xlabel("median local-PCA curvature")
    ax_scatter.set_ylabel(r"$\lambda$ estimate")
    ax_scatter.set_title("λ vs curvature (size ∝ constraint level)")
    ax_scatter.grid(True, which="both", alpha=0.3)
    # Custom legend keyed by model.
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", color=MODEL_COLORS.get(_short_name(m), "gray"),
                   label=m, markersize=6)
        for m in per_model
    ]
    ax_scatter.legend(handles=handles, fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(out_path, format="pdf")
    plt.close(fig)


def _print_summary_table(per_model: dict) -> None:
    print()
    print("=== Experiment 2: constraint conflict (λ collapse summary) ===")
    header = (
        f"{'model':>30}  {'level':>5}  {'name':>17}  "
        f"{'λ':>9}  {'curv_p50':>9}  {'slope':>6}  {'R²':>7}"
    )
    print(header)
    for model_name, by_level in per_model.items():
        for lvl in range(5):
            recs = by_level.get(lvl, {})
            mg = recs.get("margin_gradient", {})
            cv = recs.get("curvature", {})
            gap = recs.get("expressibility_gap", {})
            print(
                f"{model_name:>30}  {lvl:>5}  "
                f"{CONSTRAINT_PAIRS[lvl]['name']:>17}  "
                f"{mg.get('lambda_estimate', float('nan')):>9.4f}  "
                f"{cv.get('p50', float('nan')):>9.4f}  "
                f"{gap.get('slope', float('nan')):>6.3f}  "
                f"{gap.get('r_squared', float('nan')):>7.4f}"
            )
    print()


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
