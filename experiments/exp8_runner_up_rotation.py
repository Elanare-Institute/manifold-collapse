"""Experiment 8: runner-up rotation under constraint conflict.

Following CLAUDE_CODE_INSTRUCTIONS_v2.md §4 Experiment 8. Extension of
Brett (2026) §4.6.

Status: SKELETON ONLY (Phase 1). Reads Exp 1 (baseline) and Exp 2 (conflict)
margin / token outputs.
"""

from __future__ import annotations

import sys

from experiments._cli import ExpArgs, parse_common_args


def run_collection(args: ExpArgs) -> None:
    raise NotImplementedError("Phase 2: implement runner-up rotation collection")


def run_analysis(args: ExpArgs) -> None:
    raise NotImplementedError("Phase 2: implement rotation stability analysis (Figure 10)")


def main() -> int:
    args = parse_common_args(__doc__ or "")
    if args.analyze:
        run_analysis(args)
    else:
        run_collection(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
