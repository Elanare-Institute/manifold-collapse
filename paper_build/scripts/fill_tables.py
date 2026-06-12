"""Fill table data placeholders in manifold_collapse_draft.tex from processed CSVs.

Reads the 5 processed CSV files under data/processed/ and emits LaTeX
table bodies (Table 1-5), then splices them into the .tex file between
sentinel comments.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data" / "processed"
TEX = REPO / "paper_build" / "manifold_collapse_draft.tex"

# Canonical model display order (matches Section 6 / Table 1 ordering).
MODEL_ORDER = [
    ("gpt2",                      "GPT-2"),
    ("facebook/opt-125m",         "OPT-125M"),
    ("EleutherAI/pythia-160m",    "Pythia-160M"),
    ("gpt2-xl",                   "GPT-2-XL"),
    ("facebook/opt-1.3b",         "OPT-1.3B"),
    ("EleutherAI/pythia-1b",      "Pythia-1B"),
]
LEVEL_NAMES = ["Control", "Compatible", "Mild", "Strong", "Extreme"]


# --------------------------------------------------------------------------- #
# Helpers                                                                     #
# --------------------------------------------------------------------------- #
def lookup(df: pd.DataFrame, model: str, level: int, metric: str,
           scope: str | None = None) -> float:
    mask = (df["model"] == model) & (df["level"] == level) & (df["metric"] == metric)
    if scope is not None and "scope" in df.columns:
        mask &= df["scope"] == scope
    sub = df.loc[mask, "value"]
    if sub.empty:
        return float("nan")
    return float(sub.iloc[0])


def fmt_sci(x: float, digits: int = 2) -> str:
    if pd.isna(x):
        return "---"
    return f"${x:.{digits}e}$".replace("e-0", r"\times 10^{-").replace("e+0", r"\times 10^{") \
        .replace("e-", r"\times 10^{-").replace("e+", r"\times 10^{").replace("$", "$") \
        .replace(r"\times 10^{", r"\times 10^{") + "}$"


def fmt_sci_clean(x: float) -> str:
    """Render as $a.bc \\times 10^{-k}$."""
    if pd.isna(x):
        return "---"
    s = f"{x:.2e}"          # e.g. "1.46e-04"
    mantissa, exp = s.split("e")
    return rf"${mantissa}\times 10^{{{int(exp)}}}$"


# --------------------------------------------------------------------------- #
# Table 1: Baseline metrics (control row per model)                           #
# --------------------------------------------------------------------------- #
def build_table1(slope: pd.DataFrame, margin: pd.DataFrame) -> str:
    specs = {
        "gpt2":                     ("124M", 768,  12),
        "facebook/opt-125m":        ("125M", 768,  12),
        "EleutherAI/pythia-160m":   ("160M", 768,  12),
        "gpt2-xl":                  ("1.5B", 1600, 48),
        "facebook/opt-1.3b":        ("1.3B", 2048, 24),
        "EleutherAI/pythia-1b":     ("1.0B", 2048, 16),
    }
    lines = []
    for model, label in MODEL_ORDER:
        params, d, L = specs[model]
        beta_row = slope[(slope["model"] == model) & (slope["level"] == 0)]
        if beta_row.empty:
            beta_str = "---"
        else:
            beta_str = f"{beta_row['slope_median'].iloc[0]:.2f}"
        med = lookup(margin, model, 0, "median")
        pr  = lookup(margin, model, 0, "Pr_lt_0_5")
        med_str = "---" if pd.isna(med) else f"{med:.2f}"
        pr_str  = "---" if pd.isna(pr)  else f"{pr:.2f}"
        lines.append(f"{label} & {params} & {d} & {L} & {beta_str} & {med_str} & {pr_str} \\\\")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Table 2: 30-cell slope β + 95% CI (with star)                                #
# --------------------------------------------------------------------------- #
def build_table2(slope: pd.DataFrame) -> str:
    lines = []
    for model, label in MODEL_ORDER:
        cells = [label]
        for lvl in range(5):
            row = slope[(slope["model"] == model) & (slope["level"] == lvl)]
            if row.empty:
                cells.append("---")
                continue
            b  = row["slope_median"].iloc[0]
            lo = row["slope_p2_5"].iloc[0]
            hi = row["slope_p97_5"].iloc[0]
            star = r"$^{\star}$" if bool(row["ci_excludes_one"].iloc[0]) else ""
            cells.append(f"{b:.2f} [{lo:.2f}, {hi:.2f}]{star}")
        lines.append(" & ".join(cells) + r" \\")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Table 3: Coarea fit α_fit, predicted β, observed β, |Δβ|, R²                 #
# --------------------------------------------------------------------------- #
def build_table3(coarea: pd.DataFrame, slope: pd.DataFrame) -> str:
    """Show: 6 control rows + every non-control cell with ci_excludes_one==True.

    Control cells where CI excludes 1 (e.g. OPT-1.3B) are not repeated in the
    collapse-cell block; they already appear in the control block and the
    caption notes the asterisk.
    """
    selected = []
    seen: set[tuple[str, int]] = set()
    # Always include control row per model.
    for model, label in MODEL_ORDER:
        row = coarea[(coarea["model"] == model) & (coarea["level"] == 0)]
        if not row.empty:
            selected.append((label, "Control", row.iloc[0]))
            seen.add((model, 0))
    # Then collapse cells (CI excludes 1) ordered by model, skipping already-shown rows.
    for model, label in MODEL_ORDER:
        rows = coarea[(coarea["model"] == model) & (coarea["ci_excludes_one"] == True)]
        for _, r in rows.iterrows():
            key = (model, int(r["level"]))
            if key in seen:
                continue
            seen.add(key)
            lvl_name = LEVEL_NAMES[int(r["level"])]
            selected.append((label, lvl_name, r))

    lines = []
    for label, lvl_name, r in selected:
        alpha = r["alpha_fit"]
        pred  = r["predicted_beta"]
        obs   = r["observed_beta"]
        d     = r["delta_beta"]
        r2    = r["r_squared_coarea"]
        lines.append(
            f"{label} & {lvl_name} & {alpha:+.3f} & {pred:.3f} & {obs:.3f} & "
            f"{abs(d):.3f} & {r2:+.3f} \\\\"
        )
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Table 4: Fisher boundary distance + eigenvalue metrics                       #
# --------------------------------------------------------------------------- #
def build_table4(bdist: pd.DataFrame, eig: pd.DataFrame,
                 slope: pd.DataFrame) -> str:
    """For each model: Control row + the conflict level with strongest Fisher
    boundary contraction (minimum d_F_full_median among levels >= 1).

    This matches the text's narrative — Section 7.4 quotes the maximum
    Fisher d_F contraction per model, not the maximum slope deviation.
    """
    lines = []
    for model, label in MODEL_ORDER:
        # Choose conflict level by minimum d_F_full_median (boundary scope).
        sub = bdist[(bdist["model"] == model)
                    & (bdist["scope"] == "boundary")
                    & (bdist["metric"] == "d_F_full_median")
                    & (bdist["level"] >= 1)
                    & bdist["value"].notna()]
        if not sub.empty:
            worst_level = int(sub.loc[sub["value"].idxmin(), "level"])
        else:
            # Full Fisher unavailable (memory) — pick the level with smallest
            # 5th-percentile lambda_min from the restricted Fisher metric.
            eig_sub = eig[(eig["model"] == model)
                          & (eig["metric"] == "lambda_min_p5")
                          & (eig["level"] >= 1)
                          & eig["value"].notna()]
            if not eig_sub.empty:
                worst_level = int(eig_sub.loc[eig_sub["value"].idxmin(), "level"])
            else:
                slope_sub = slope[(slope["model"] == model) & (slope["level"] >= 1)]
                if slope_sub.empty:
                    continue
                worst_level = int(slope_sub.loc[slope_sub["slope_median"].idxmin(), "level"])
        for lvl, lvl_label in [(0, "Control"), (worst_level, LEVEL_NAMES[worst_level])]:
            dE   = lookup(bdist, model, lvl, "d_E_median",       scope="boundary")
            dFf  = lookup(bdist, model, lvl, "d_F_full_median",  scope="boundary")
            dFr  = lookup(bdist, model, lvl, "d_F_rest_median",  scope="boundary")
            kap  = lookup(eig,   model, lvl, "condition_number_p50")
            lmin = lookup(eig,   model, lvl, "lambda_min_p5")
            dE_s   = "---" if pd.isna(dE)   else f"{dE:.3f}"
            dFf_s  = "---" if pd.isna(dFf)  else f"{dFf:.4f}"
            dFr_s  = "---" if pd.isna(dFr)  else f"{dFr:.4f}"
            kap_s  = "---" if pd.isna(kap)  else f"{kap:.2f}"
            lmin_s = fmt_sci_clean(lmin)
            lines.append(
                f"{label} & {lvl_label} & {dE_s} & {dFf_s} & {dFr_s} & "
                f"{kap_s} & {lmin_s} \\\\"
            )
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Table 5: Entropy-margin Spearman ρ (30 cells)                                #
# --------------------------------------------------------------------------- #
def build_table5(em: pd.DataFrame) -> str:
    lines = []
    for model, label in MODEL_ORDER:
        cells = [label]
        for lvl in range(5):
            row = em[(em["model"] == model) & (em["level"] == lvl)]
            if row.empty:
                cells.append("---")
                continue
            r = row["spearman_rho"].iloc[0]
            cells.append(f"${r:+.3f}$")
        lines.append(" & ".join(cells) + r" \\")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Splicer                                                                     #
# --------------------------------------------------------------------------- #
def splice(tex: str, marker: str, body: str) -> str:
    """Replace the body of a tabular environment that follows a marker line."""
    # marker is the LaTeX label of the table (e.g. "tab:baseline")
    pattern = re.compile(
        r"(\\label\{" + re.escape(marker) + r"\}.*?\\midrule\n)(.*?)(\\bottomrule)",
        re.DOTALL,
    )
    if not pattern.search(tex):
        raise RuntimeError(f"Marker {marker!r} not found in tex")
    return pattern.sub(lambda m: m.group(1) + body + "\n" + m.group(3), tex)


# --------------------------------------------------------------------------- #
# Main                                                                        #
# --------------------------------------------------------------------------- #
def main() -> None:
    slope  = pd.read_csv(DATA / "slope_bootstrap.csv")
    margin = pd.read_csv(DATA / "margin_summary_table.csv")
    coarea = pd.read_csv(DATA / "coarea_fit_summary.csv")
    bdist  = pd.read_csv(DATA / "boundary_distance_table.csv")
    eig    = pd.read_csv(DATA / "fisher_eigenvalues.csv")
    em     = pd.read_csv(DATA / "entropy_margin_corr.csv")

    t1 = build_table1(slope, margin)
    t2 = build_table2(slope)
    t3 = build_table3(coarea, slope)
    t4 = build_table4(bdist, eig, slope)
    t5 = build_table5(em)

    print("=== Table 2 (slopes) ===")
    print(t2)
    print()
    print("=== Table 3 (coarea) ===")
    print(t3)
    print()

    tex = TEX.read_text()
    tex = splice(tex, "tab:baseline",      t1)
    tex = splice(tex, "tab:slope",         t2)
    tex = splice(tex, "tab:fisher",        t4)
    tex = splice(tex, "tab:entropy-margin", t5)
    # Table 3 is new — splice if marker exists, otherwise rely on edits.
    if "tab:coarea" in tex:
        tex = splice(tex, "tab:coarea", t3)
    TEX.write_text(tex)
    print(f"Wrote {TEX}")


if __name__ == "__main__":
    main()
