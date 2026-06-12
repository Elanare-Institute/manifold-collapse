"""Experiment 3: context length vs needle margin (Chroma 2025 re-interpretation).

Following CLAUDE_CODE_INSTRUCTIONS_v2.md §4 Experiment 3.

For each ``(model, needle_position, haystack_len, passage)`` we:
  1. tokenize a 60-token canonical needle and a haystack of the requested length;
  2. assemble the input by placing the needle at beginning / middle / end of the
     haystack (token-id splice, no detokenize round-trip);
  3. forward through the model and recompute the **needle slice** margins via
     fp32 lm_head projection.

Phase 2C scope: small group (gpt2 / opt-125m / pythia-160m) only. Haystack
lengths are capped at the smallest small-group context window (gpt2 = 1024).

Output:
  data/raw/exp3/{model_safe}/{measurements.jsonl, config.json}
  figures/fig6_context_length.pdf
"""

from __future__ import annotations

import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from src.constants import MODEL_COLORS, MODELS_SMALL
from src.precision import recompute_logits_fp32_from_weights
from src.utils import (
    get_device,
    get_lm_head_bias,
    get_lm_head_weight,
    read_jsonl,
    save_config,
    set_global_seed,
    write_jsonl,
)
from src.voronoi import compute_margin_gradient

from experiments._cli import ExpArgs, parse_common_args
from experiments._helpers import (
    ModelBundle,
    load_model_bundle_safe,
    load_wikitext_passages,
    safe_model_name,
    truncate_passage_by_tokens,
)
from experiments.exp2_constraint_conflict import _apply_paper_rcparams, _short_name

# ---- Constants (spec §4 Exp3 + small-group cap) ----
EXP3_NEEDLE_TOKENS = 60
EXP3_PASSAGES = 5
EXP3_HAYSTACK_LENS: tuple[int, ...] = (0, 100, 250, 500, 800)
EXP3_NEEDLE_POSITIONS: tuple[str, ...] = ("beginning", "middle", "end")
EXP3_BATCH_SIZE = 1
EXP3_MAX_LENGTH_HARD_CAP = 1024  # smaller of gpt2/opt/pythia context windows

DEV_PASSAGES = 1
DEV_HAYSTACK_LENS: tuple[int, ...] = (0, 100, 250)
DEV_MAX_LENGTH = 256


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=5, check=True,
        )
        return out.stdout.strip()
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# Token-id composition (no detokenize round-trip)
# ---------------------------------------------------------------------------


def _compose_context(
    tokenizer: Any,
    needle_text: str,
    haystack_text: str,
    needle_position: str,
    needle_n_tokens: int,
    max_length: int,
) -> tuple[torch.Tensor, int, int]:
    """Build the input id tensor with the needle at the requested position.

    Returns:
        input_ids: ``[1, T]`` int64 torch.Tensor.
        needle_start: token index where the needle begins inside the input.
        needle_n_used: actual needle length after capping at ``max_length``.
    """
    needle_ids = tokenizer(needle_text, add_special_tokens=False)["input_ids"][:needle_n_tokens]
    haystack_ids = tokenizer(haystack_text, add_special_tokens=False)["input_ids"]

    # Reserve room for the needle inside max_length; truncate haystack first.
    haystack_budget = max(0, max_length - len(needle_ids))
    if needle_position == "beginning":
        haystack_ids = haystack_ids[:haystack_budget]
        full_ids = needle_ids + haystack_ids
        needle_start = 0
    elif needle_position == "middle":
        haystack_ids = haystack_ids[:haystack_budget]
        mid = len(haystack_ids) // 2
        full_ids = haystack_ids[:mid] + needle_ids + haystack_ids[mid:]
        needle_start = mid
    elif needle_position == "end":
        haystack_ids = haystack_ids[:haystack_budget]
        full_ids = haystack_ids + needle_ids
        needle_start = len(haystack_ids)
    else:
        raise ValueError(f"unknown needle_position={needle_position!r}")

    full_ids = full_ids[:max_length]
    needle_end = min(needle_start + len(needle_ids), len(full_ids))
    needle_n_used = max(0, needle_end - needle_start)
    return torch.tensor(full_ids, dtype=torch.long).unsqueeze(0), needle_start, needle_n_used


# ---------------------------------------------------------------------------
# Forward pass that returns the needle slice
# ---------------------------------------------------------------------------


@torch.no_grad()
def _forward_input_ids_and_extract_needle(
    bundle: ModelBundle,
    input_ids: torch.Tensor,
    needle_start: int,
    needle_n_used: int,
) -> torch.Tensor:
    """Forward ``[1, T]`` ids → return final-layer needle slice ``[needle_n_used, d]`` fp32 cpu."""
    if needle_n_used <= 0:
        return torch.zeros((0, bundle.hidden_dim), dtype=torch.float32)
    out = bundle.model(
        input_ids=input_ids.to(bundle.device),
        output_hidden_states=True,
    )
    h_final: torch.Tensor = out.hidden_states[-1][
        0, needle_start:needle_start + needle_n_used
    ].float().cpu().contiguous()
    if bundle.device.type == "mps":
        torch.mps.empty_cache()
    elif bundle.device.type == "cuda":
        torch.cuda.empty_cache()
    return h_final


# ---------------------------------------------------------------------------
# Per-condition measurement
# ---------------------------------------------------------------------------


def _measure_one(
    bundle: ModelBundle,
    lm_head_weight: torch.Tensor,
    lm_head_bias: torch.Tensor | None,
    needle_text: str,
    haystack_text: str,
    needle_position: str,
    haystack_len: int,
    passage_idx: int,
    needle_n_tokens: int,
    max_length: int,
) -> dict[str, Any]:
    input_ids, needle_start, needle_n_used = _compose_context(
        bundle.tokenizer, needle_text, haystack_text,
        needle_position=needle_position,
        needle_n_tokens=needle_n_tokens,
        max_length=max_length,
    )
    h_needle = _forward_input_ids_and_extract_needle(
        bundle, input_ids, needle_start, needle_n_used,
    )
    if h_needle.shape[0] == 0:
        return {
            "kind": "context_length_margin",
            "model": bundle.name,
            "haystack_len": int(haystack_len),
            "needle_position": needle_position,
            "passage_idx": int(passage_idx),
            "needle_n": 0,
            "needle_n_used": 0,
            "n_total_tokens": int(input_ids.shape[1]),
            "needle_start": int(needle_start),
            "margin_mean": float("nan"),
            "margin_median": float("nan"),
            "margin_p5": float("nan"),
            "margin_p25": float("nan"),
            "margin_p75": float("nan"),
            "margin_p95": float("nan"),
            "Pr_lt_0_5": float("nan"),
            "lambda_p5": float("nan"),
        }

    logits = recompute_logits_fp32_from_weights(h_needle, lm_head_weight, lm_head_bias).cpu()
    top2 = torch.topk(logits, k=2, dim=-1)
    margins = (top2.values[:, 0] - top2.values[:, 1]).cpu().double().numpy()
    top_tokens = top2.indices[:, 0].long().cpu().numpy()
    runner_tokens = top2.indices[:, 1].long().cpu().numpy()

    # Margin gradient via the tied-weight approximation against the *bundle*
    # model so we re-use the same lm_head reference.
    grad_norms = compute_margin_gradient(
        bundle.model, h_needle, margins, top_tokens, runner_tokens,
    )

    return {
        "kind": "context_length_margin",
        "model": bundle.name,
        "haystack_len": int(haystack_len),
        "needle_position": needle_position,
        "passage_idx": int(passage_idx),
        "needle_n": int(needle_n_tokens),
        "needle_n_used": int(h_needle.shape[0]),
        "n_total_tokens": int(input_ids.shape[1]),
        "needle_start": int(needle_start),
        "margin_mean": float(np.mean(margins)),
        "margin_median": float(np.median(margins)),
        "margin_p5": float(np.percentile(margins, 5)),
        "margin_p25": float(np.percentile(margins, 25)),
        "margin_p75": float(np.percentile(margins, 75)),
        "margin_p95": float(np.percentile(margins, 95)),
        "Pr_lt_0_5": float(np.mean(margins < 0.5)),
        "lambda_p5": float(np.percentile(grad_norms, 5)),
    }


# ---------------------------------------------------------------------------
# Resume logic
# ---------------------------------------------------------------------------


def _completed_keys(jsonl_path: Path) -> set[tuple[int, str, int]]:
    """Returns the set of (haystack_len, needle_position, passage_idx) already done."""
    keys: set[tuple[int, str, int]] = set()
    if not jsonl_path.exists():
        return keys
    for rec in read_jsonl(jsonl_path):
        if rec.get("kind") != "context_length_margin":
            continue
        keys.add((
            int(rec["haystack_len"]),
            str(rec["needle_position"]),
            int(rec["passage_idx"]),
        ))
    return keys


# ---------------------------------------------------------------------------
# Per-model orchestration
# ---------------------------------------------------------------------------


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

    bundle, actual_device = load_model_bundle_safe(model_name, device=device, dtype=torch.bfloat16)

    n_passages = n_passages_override or (DEV_PASSAGES if dev else EXP3_PASSAGES)
    max_length = max_length_override or (DEV_MAX_LENGTH if dev else EXP3_MAX_LENGTH_HARD_CAP)
    haystack_lens = DEV_HAYSTACK_LENS if dev else EXP3_HAYSTACK_LENS

    save_config(config_path, _build_config_dict(
        bundle, seed, dev, n_passages, haystack_lens, max_length, actual_device,
    ))

    # Need both needles and a separate haystack pool. We sample more than n_passages
    # so haystack texts come from disjoint positions.
    raw_passages = load_wikitext_passages(
        n_passages=n_passages * 4, min_token_count=200, seed=seed,
    )
    needle_passages = raw_passages[:n_passages]
    haystack_pool = " ".join(raw_passages[n_passages:])
    needle_texts = [
        truncate_passage_by_tokens(bundle.tokenizer, p, EXP3_NEEDLE_TOKENS)[0]
        for p in needle_passages
    ]

    done = _completed_keys(measurements_path)

    w = get_lm_head_weight(bundle.model).detach().float().cpu().contiguous()
    b = get_lm_head_bias(bundle.model)
    b_cpu = b.detach().float().cpu().contiguous() if b is not None else None

    for haystack_len in haystack_lens:
        if haystack_len == 0:
            haystack_text = ""
        else:
            haystack_ids = bundle.tokenizer(
                haystack_pool, add_special_tokens=False,
            )["input_ids"][:haystack_len]
            haystack_text = bundle.tokenizer.decode(
                haystack_ids, skip_special_tokens=False,
            )
        for needle_position in EXP3_NEEDLE_POSITIONS:
            for p_idx, needle_text in enumerate(needle_texts):
                key = (int(haystack_len), needle_position, int(p_idx))
                if key in done:
                    continue
                rec = _measure_one(
                    bundle, w, b_cpu,
                    needle_text=needle_text,
                    haystack_text=haystack_text,
                    needle_position=needle_position,
                    haystack_len=haystack_len,
                    passage_idx=p_idx,
                    needle_n_tokens=EXP3_NEEDLE_TOKENS,
                    max_length=max_length,
                )
                rec["done_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
                write_jsonl(measurements_path, [rec], append=True)
                done.add(key)
                print(
                    f"[exp3] {model_name} h={haystack_len:>4} pos={needle_position:>9} "
                    f"p={p_idx} → median={rec['margin_median']:.4f}",
                    flush=True,
                )

    del bundle, w, b_cpu
    if actual_device.type == "mps":
        torch.mps.empty_cache()
    elif actual_device.type == "cuda":
        torch.cuda.empty_cache()


def _build_config_dict(
    bundle: ModelBundle,
    seed: int,
    dev: bool,
    n_passages: int,
    haystack_lens: tuple[int, ...],
    max_length: int,
    device: torch.device,
) -> dict[str, Any]:
    import transformers as hf_transformers

    return {
        "experiment": "exp3_context_length",
        "model_name": bundle.name,
        "model_safe_name": bundle.safe_name,
        "hf_revision": bundle.revision,
        "seed": seed,
        "dev_mode": bool(dev),
        "n_passages": int(n_passages),
        "needle_n_tokens": EXP3_NEEDLE_TOKENS,
        "haystack_lens": list(haystack_lens),
        "needle_positions": list(EXP3_NEEDLE_POSITIONS),
        "max_length": int(max_length),
        "batch_size": EXP3_BATCH_SIZE,
        "dtype_inference": "bfloat16",
        "dtype_margin": "float32",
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


# ---------------------------------------------------------------------------
# Collection / Analysis CLI entry points
# ---------------------------------------------------------------------------


def run_collection(args: ExpArgs) -> None:
    set_global_seed(args.seed)
    device = get_device()
    output_dir = args.output or Path("data/raw/exp3")
    models = args.models or MODELS_SMALL
    for model_name in models:
        print(f"[exp3] collecting for {model_name} on {device}", flush=True)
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
        except Exception as exc:
            print(f"[exp3] FAILED {model_name}: {exc}", file=sys.stderr, flush=True)


def _load_all_exp3_records(input_dir: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if not input_dir.exists():
        return pd.DataFrame()
    for model_dir in sorted(input_dir.iterdir()):
        path = model_dir / "measurements.jsonl"
        if not path.exists():
            continue
        for rec in read_jsonl(path):
            if rec.get("kind") == "context_length_margin":
                rows.append(rec)
    return pd.DataFrame(rows)


def _render_fig6(df: pd.DataFrame, out: Path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(11, 4), squeeze=False, sharey=True)
    for ax, position in zip(axes.flat, EXP3_NEEDLE_POSITIONS, strict=False):
        sub = df[df.needle_position == position]
        for model, m_sub in sub.groupby("model"):
            agg = (
                m_sub.groupby("haystack_len")["margin_median"]
                .agg(["median", "min", "max"])
                .sort_index()
            )
            color = MODEL_COLORS.get(_short_name(str(model)), "gray")
            ax.plot(agg.index, agg["median"], marker="o", color=color, label=_short_name(str(model)))
            ax.fill_between(agg.index, agg["min"], agg["max"], color=color, alpha=0.2)
        ax.set_xscale("symlog", linthresh=100)
        ax.set_title(f"needle position: {position}")
        ax.set_xlabel("haystack length (tokens)")
        ax.grid(True, alpha=0.3, which="both")
    axes.flat[0].set_ylabel("needle margin (median over needle positions)")
    axes.flat[0].legend(fontsize=7, loc="best")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, format="pdf")
    plt.close(fig)


def run_analysis(args: ExpArgs) -> None:
    input_dir = args.input or Path("data/raw/exp3")
    fig_dir = args.figures or Path("figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    _apply_paper_rcparams()
    df = _load_all_exp3_records(input_dir)
    if df.empty:
        print(f"[exp3] no measurements under {input_dir}", file=sys.stderr)
        return
    out = fig_dir / "fig6_context_length.pdf"
    _render_fig6(df, out)
    print(f"[exp3] wrote {out}")
    print()
    pivot = df.pivot_table(
        index=["model", "needle_position"], columns="haystack_len",
        values="margin_median", aggfunc="median",
    )
    print("=== Experiment 3: needle median margin (median across passages) ===")
    with pd.option_context(
        "display.max_rows", None,
        "display.width", 140,
        "display.float_format", lambda v: f"{v:>9.4f}",
    ):
        print(pivot.to_string())
    print()


def main() -> int:
    args = parse_common_args(__doc__ or "")
    if args.analyze:
        run_analysis(args)
    else:
        run_collection(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
