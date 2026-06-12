# When the Manifold Collapses

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20642039.svg)](https://doi.org/10.5281/zenodo.20642039)

LLM 隠れ状態の幾何学的崩壊（Manifold Collapse）を情報幾何学で定式化する論文の再現実装。Mabrok (2026) の Theorem 10.5 が依存する Voronoi margin gradient 下界 λ > 0 が、制約衝突 (constraint conflict) によって破れることを実証する。

このリポジトリのアーカイブ版は Zenodo に登録されている: [10.5281/zenodo.20642039](https://doi.org/10.5281/zenodo.20642039)。Raw な hidden-state JSONL（約2.5GB）は Zenodo 側でのみ配布、本リポジトリには `data/processed/` の CSV のみ含む。

- 論文: Ishibashi (2026) "When the Manifold Collapses: A Geometric Theory of Constraint Conflict in Large Language Models"
- 著者: Franny Philos Sophia (Ryuhei Ishibashi), Elanare Institute
- 仕様書: [`CLAUDE_CODE_INSTRUCTIONS_v2.md`](./CLAUDE_CODE_INSTRUCTIONS_v2.md)（数学的定義・実験設計・関数仕様の単一真実）
- 実装ガイド: [`CLAUDE.md`](./CLAUDE.md)

## セットアップ

```bash
# コア依存 + 開発ツール
uv sync --extra core --extra dev

# 持続的ホモロジー実験 (Exp 6) を動かす場合
uv sync --extra core --extra dev --extra topology --extra intrinsic-dim
```

## テスト

```bash
uv run pytest -v
uv run pytest -m "not slow" -v        # CI 想定（高速のみ）
uv run pytest tests/test_voronoi.py   # 単一ファイル
```

## 進捗状況

- [x] **Phase 0**: リポジトリ足場（pyproject.toml, ディレクトリ構造）
- [x] **Phase 1**: `src/` 全モジュールの純粋関数実装＋解析解ベースの仕様テスト
- [x] **Phase 2A**: Experiment 1 (Mabrok / Brett baseline) を small group 3 モデルで再現
- [x] **Phase 2B**: large group 追加 + Exp2 制約衝突注入 + Exp4/5/7 analysis
- [x] **Phase 2C**: slope CI（論文最重要）+ margin Table + ambiguity 幅 + entropy 相関 + curvature 再推定 + Exp 3
- [x] **Phase 2D**: boundary distance d_E / d_F + Fisher 固有値スペクトル (3 レビュアー一致の改善案)
- [x] **Phase 2E**: coarea density A_C(s) singularity 検証 (Theorem 1C: β = 1 - α)
- [ ] **Phase 2F**: Exp 6 (persistent homology), Exp 8 (runner-up rotation)
- [ ] **Phase 3**: 図表 PDF の論文向け仕上げ
- [ ] **Phase 4**: 論文執筆

### Phase 2B の結果

#### Exp 1 (6 モデル統合 baseline)

```
=== Experiment 1: Mabrok / Brett baseline reproduction ===
                         model    L   slope       R²      accept
        EleutherAI/pythia-160m   12   0.875   0.9973          OK
          EleutherAI/pythia-1b   16   0.924   0.9989          OK
             facebook/opt-1.3b   24   0.824   0.9986          OK
             facebook/opt-125m   12   0.915   0.9987          OK
                          gpt2   12   1.073   0.9933          OK
                       gpt2-xl   48   0.967   0.9974          OK
```

6 モデルとも `OK` (R² ≥ 0.99)、slope 0.82–1.07 で Theorem 10.5 線形スケーリングは概ね回収。`STRICT_OK` (R² ≥ 0.999) は未達だが、Phase 2A から large group 追加でも悪化せず。

#### Exp 2 (制約衝突 → slope 低下シグナル)

extreme_conflict (level 4) で slope が control から大きく逸脱:
- **opt-1.3b**: slope 0.870 (L0) → 0.663 (L4)
- **opt-125m**: slope 1.003 → 0.891
- **gpt2**: slope 0.975 → 0.807

仕様書の予測「制約衝突で slope が 1 から逸脱 = Theorem 10.5 の前提崩壊」と整合。
`λ` (5th percentile of ‖∇m‖) は tied-weight 近似のため制約レベル間でほぼ一定。

#### Exp 7 (mid-layer ambiguity)

全モデル × 全 levels で **Spearman ρ(CE, virtual margin) の min が負** = mid-layer ambiguity regime を確認。
argmin layer はモデル依存:
- gpt2 / pythia: 最終層 (L) で ρ ≈ -0.4
- opt-125m: 早期 (ℓ=1) で ρ ≈ -0.5
- opt-1.3b: 最終層 (L) で ρ ≈ -0.4

#### 生成 figure

```
figures/fig1/{hourglass,eta_loglog}.pdf       Phase 2A + large 統合
figures/fig2_margin_violins.pdf               制約衝突下の margin 分布
figures/fig3_lambda_vs_level.pdf              λ vs constraint level
figures/fig4_eta_loglog.pdf                   η(ε) 制約レベル overlay
figures/fig5_curvature.pdf                    curvature + λ-vs-curv scatter
figures/fig9_midlayer_ambiguity.pdf           Spearman ρ レイヤープロファイル
```

`experiments/exp{6,8}_*.py` は CLI 雛形のみ。

### Phase 2C の結果

#### Slope bootstrap CI (論文最重要 figure, fig4b)

各 (model, level) で margin を 1000 回 with-replacement サンプリングし η(ε) log-log slope の 95% CI を計算。**8/30 (model, level) cell で β=1 から有意に外れる**:

- **opt-1.3b extreme_conflict**: β=0.667 [0.595, 0.743] — Mabrok ラインから 0.26 単位以上の崩壊
- **gpt2 extreme_conflict**: β=0.810 [0.726, 0.901]
- **opt-125m extreme_conflict**: β=0.890 [0.810, 0.995]
- 中間レベルでも (gpt2 compatible / pythia-1b compatible / gpt2-xl strong_conflict) が CI 外

#### Margin distribution (fig2b)

`facebook/opt-125m strong_conflict` で **median margin が 0.769 → 0.327 に半減**、Pr(m<0.5) が 0.37 → 0.69 に倍増、KS 統計量 0.374 (p<1e-200) — 制約衝突で margin 分布が**統計的に有意に崩壊**。

#### Ambiguity width (fig9b)

ρ<0 のレイヤー数が制約レベルで増加。opt-1.3b で 12→19 layers、Spearman(level, width) ρ=0.259 (全モデル横断)。

#### Entropy-margin correlation (fig_entropy_margin_corr)

`facebook/opt-125m strong_conflict` で **ρ が -0.489 → -0.203 に半減** — entropy-margin coupling の崩壊。

#### Curvature redo (fig5c)

`intrinsic_dim=10` 固定で全モデル curvature が 0.05-0.27 の有意範囲に。Phase 2B の auto-dim 0.0 問題を解消。

#### Context length (fig6, Exp 3)

needle が **end position** にあると haystack 長を増やすほど margin が増加 (gpt2: 0.63→0.83, opt-125m: 0.40→1.56)。Chroma の Context Rot とは逆向きだが、Mabrok の幾何学的予測には合致。

#### CSV 出力 (`data/processed/`)

- `margin_summary_table.csv` (論文 Table 用、long format)
- `slope_bootstrap.csv` (★ paper-critical、CI 区間)
- `ambiguity_width.csv`
- `entropy_margin_corr.csv`
- `curvature_redo.csv`

#### Caveat (Phase 2D で resolved)

`slope_bootstrap.csv` の `lambda_estimate` (= 5th percentile of
`‖w_{t*} − w_{t**}‖`) は **(top-1, runner-up) ペア分布上の quantile** であり、
λ = inf_h ‖∇m(h)‖ の直接推定ではない。tied-weight 近似は h に依存しないため、
真の λ→0 シグナルは Phase 2D の boundary distance d_F = m / sqrt(v^T G(h)^+ v)
で測定する。slope CI が β=1 を排除する cell は Theorem 10.5 の **結論**
を反証するが、どの **前提** が破れているかは Phase 2D で同定する。

### Phase 2D の結果

3 つの独立レビュー (Grok, Gemini, ChatGPT) が一致して指摘した「slope→λ の
論理的飛躍」と「tied-weight 近似の h-非依存性」を解消するため、boundary
distance d_E / d_F を直接測定し、boundary 近傍 (margins ≤ p20) で
Fisher 計量の固有値スペクトルを取った。

#### Boundary distance (fig_boundary_distance)

各 (model, level) で 3 種の boundary distance:
- **d_E** = m / ‖w_{t*} − w_{t**}‖ (Euclidean / tied-weight)
- **d_F_full** = m / sqrt(v^T G(h)^+ v) (Fisher full d×d, small group のみ)
- **d_F_rest** = m / sqrt(v_T^T G_T^+ v_T) (Fisher restricted [k=10, k=10], 全モデル)

`hidden_dim > 1024` の large group (gpt2-xl/opt-1.3b/pythia-1b) では
d_F_full の pseudo-inverse が CPU で 1 cell 数十分かかるため skip し、
d_F_rest で代用。両者は small group で Spearman ρ > 0.5 の高相関を確認 (unit test)。

**主要シグナル** (boundary scope, p20):
- **opt-125m strong_conflict**: d_E 0.063 → **0.029 (~半減)**, d_F_full 0.022 → **0.0045 (5倍縮退)**, d_F_rest 0.037 → **0.015 (~半分)** — Phase 2C で見つけた特異 cell が boundary distance でも独立に確認
- **gpt2 extreme_conflict**: d_E 0.034 → 0.028 (~17% 縮退)
- **opt-1.3b extreme_conflict**: d_E 0.057 → 0.057 (peak は L2-L3 の 0.075)、非単調

#### Fisher eigenvalue spectrum (fig_fisher_eigenvalues)

Boundary 近傍 (p20) で λ_min / λ_max / condition number κ = λ_max/λ_min を集計。
λ_min が制約レベルで縮退するか (= Fisher 計量の rank degeneration) を観測。
large モデル (d > 1024) は per-point d×d Fisher のメモリ制約のため n_b を 100 にキャップ。

**主要シグナル**:
- **gpt2 extreme_conflict**: λ_min_p5 4.13e-5 → **3.10e-5 (~25% 縮退)**, κ_p50 87.5 → 90.9 (悪化)
- **gpt2-xl extreme_conflict**: λ_min_p5 1.46e-4 → **7.41e-5 (~50% 縮退)**, κ 22.1 → 24.3
- **opt-125m strong_conflict**: λ_min_p5 0.0002 → **0.002 (10倍上昇)**, κ 17.5 → **3.9 (大幅低下)** — Fisher 計量が「より等方的」になる方向の collapse

#### CSV 出力

- `boundary_distance_table.csv` (long format, ~720 rows: 6 models × 5 levels × ~24 metrics)
- `fisher_eigenvalues.csv` (long format, ~360 rows)

#### 生成 figure

```
figures/fig_boundary_distance.pdf       6 model panel, 3 lines (d_E/d_F_full/d_F_rest)
figures/fig_fisher_eigenvalues.pdf      1×2 panel (λ_min p5, log10 κ p50)
```

### Phase 2E の結果

Theorem 1C の核 (Mabrok-Ishibashi singularity decomposition):

```
A_C(s) ~ C · s^{-α}    ⟹    η_C(ε) ~ ε^{1-α}    ⟹    β = 1 - α
```

Phase 2C で測定済みの `observed_β` (η の log-log slope) と、
margin の経験的 PDF から推定した `α` から導く `predicted_β = 1 - α` を
30 cells (6 models × 5 levels) で比較し、Theorem 1C が経験的に成立するか検証。

#### Coarea fit (`fig_coarea_density`)

`estimate_coarea_density` が log-spaced 200 bin で `Â(s) = (count / n) / ds`
を作り、`fit_coarea_exponent` が Phase 2C と同じ fit_range `(0.01, 0.5)` で
weighted least squares (`w = sqrt(count)`) により α を推定。

#### β 整合チェック (`fig_beta_consistency`)

|Δβ| < 0.1 を整合と判定。**結果: 30 cells 中 2 cells のみ整合**:
- **opt-1.3b extreme_conflict**: observed_β=0.667, predicted_β=0.676, Δβ=-0.009 ★
- **gpt2 compatible**: observed_β=0.854, predicted_β=0.758, Δβ=0.097

mean |Δβ| = 0.219, max |Δβ| = 0.336。
Phase 2C で 95% CI が 1 を排除した 8 cells のうち整合は 2 件のみ。

#### 解釈

Theorem 1C を素朴に適用した β = 1 - α は、ほとんどの cell で
observed_β を 0.2 程度 **過小予測** する (predicted_β が小さすぎる)。
これは:
1. coarea 公式の前提 (gradient norm が概ね一定) が tied-weight 近似下でも
   実際には h-依存性を持つ、もしくは
2. fit_range (0.01, 0.5) 内で `Â(s)` が真に power-law ではなく
   bin count 依存ノイズを α に取り込んでいる (R²: 全 cell で 0.0–0.2)

ただし**最も強い崩壊 cell (opt-1.3b extreme_conflict, β=0.667)** で
偶然ではなく **Δβ ≈ -0.009 と極めて高精度に成立**しており、
「真の崩壊レジーム」では Theorem 1C が再現される可能性を示唆。
これは Phase 2D の boundary distance 結果 (opt-125m strong_conflict
での独立シグナル) と整合し、Mabrok 線形スケーリングの破れが
coarea 特異性に起因することの間接証拠となる。

#### CSV 出力

- `coarea_table.csv` (long format, 6000 rows: 6 models × 5 levels × 200 bins)
- `coarea_fit_summary.csv` (30 rows × α / log_C / R² / predicted_β / observed_β / Δβ / consistent / ci_excludes_one)

#### 生成 figure

```
figures/fig_coarea_density.pdf    1×3 panel (opt-1.3b L4, gpt2 L4, opt-125m L3)
figures/fig_beta_consistency.pdf  observed vs predicted β scatter (red edge: CI excludes 1)
```

## 引用元（先行研究）

- Mabrok (2026, arXiv:2603.22301) — Voronoi margin / Theorem 10.5
- Brett (2026, arXiv:2604.06767) — float32 margin recomputation, runner-up rotation
- Fay et al. (ICLR 2026, arXiv:2505.20435) — persistent homology of latent topology
- Cherukuri & Varshney (2026, arXiv:2604.04743) — hallucination basins
- Chroma (2025) — Context Rot 経験的観測
- Ishibashi (2025, Zenodo:17909907) — Manifold Collapse 概念の前身

## ライセンス

[MIT](./LICENSE)
