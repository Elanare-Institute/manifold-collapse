"""Experiment 4: λ (margin gradient) tracking.

Following CLAUDE_CODE_INSTRUCTIONS_v2.md §4 Experiment 4.

This experiment has no collection step of its own — it consumes the
``margin_gradient`` records produced by Exp 2 and emits Figure 3.
"""

from __future__ import annotations

import sys
from pathlib import Path

from experiments._cli import ExpArgs, parse_common_args
from experiments.exp2_constraint_conflict import (
    _apply_paper_rcparams,
    _load_all_exp2_records,
    _render_fig3_lambda_vs_level,
)


def run_collection(args: ExpArgs) -> None:
    print(
        "[exp4] no collection step; reads exp2 jsonl in --analyze mode",
        file=sys.stderr,
        flush=True,
    )


def run_analysis(args: ExpArgs) -> None:
    input_dir = args.input or Path("data/raw/exp2")
    figures_dir = args.figures or Path("figures")
    figures_dir.mkdir(parents=True, exist_ok=True)
    _apply_paper_rcparams()
    per_model = _load_all_exp2_records(input_dir)
    if not per_model:
        print(f"[exp4] no exp2 measurements found under {input_dir}", file=sys.stderr)
        return
    out = figures_dir / "fig3_lambda_vs_level.pdf"
    _render_fig3_lambda_vs_level(per_model, out)
    print(f"[exp4] wrote {out}")


def main() -> int:
    args = parse_common_args(__doc__ or "")
    if args.analyze:
        run_analysis(args)
    else:
        run_collection(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
