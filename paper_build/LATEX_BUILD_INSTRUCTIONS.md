# Claude Code 指示書: 論文 LaTeX 統合・PDF 生成

## プロジェクト
"When the Manifold Collapses: A Geometric Theory of Constraint Conflict in Large Language Models"

## 概要
9つのセクション（markdown）を1本のLaTeX論文に統合し、PDFを生成する。

## 入力ファイル
以下のmarkdownファイルがリポジトリまたは `/mnt/user-data/outputs/` に存在する：

```
04_sec1_introduction.md
04_sec2_background.md
04_sec3_scaling_transition.md   # Theorems 1A, 1B, 1C + Tightness + Fisher remark
04_sec4_fisher_degeneration.md  # Definitions 1-3 + Theorem 2
04_sec5_collapse_condition.md   # Definitions 4-5 + Theorems 3A, 3B
04_sec6_setup.md
04_sec7_results.md
04_sec8_discussion.md           # Proposition 4
04_sec9_conclusion.md
```

各ファイルの末尾に `## Notes (not for publication)` セクションがある。LaTeX変換時に**削除**する。

## 出力
```
/mnt/user-data/outputs/manifold_collapse_draft.tex   # LaTeX ソース
/mnt/user-data/outputs/manifold_collapse_draft.pdf   # コンパイル済みPDF
```

## LaTeX テンプレート

Neural Computation 向けフォーマット。article class、amsmath/amssymb/amsthm パッケージ使用。

```latex
\documentclass[12pt]{article}

% --- Packages ---
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{amsmath,amssymb,amsthm}
\usepackage{mathtools}
\usepackage{hyperref}
\usepackage{booktabs}
\usepackage{graphicx}
\usepackage{natbib}
\usepackage[margin=1in]{geometry}
\usepackage{enumitem}
\usepackage{xcolor}

% --- Theorem environments ---
\newtheorem{theorem}{Theorem}[section]
\newtheorem{proposition}[theorem]{Proposition}
\newtheorem{definition}[theorem]{Definition}
\newtheorem{remark}[theorem]{Remark}

% --- Custom commands ---
\newcommand{\R}{\mathbb{R}}
\newcommand{\E}{\mathbb{E}}
\newcommand{\Var}{\operatorname{Var}}
\newcommand{\vol}{\operatorname{vol}}
\newcommand{\diag}{\operatorname{diag}}
\newcommand{\JS}{\operatorname{JS}}
\newcommand{\KL}{D_{\mathrm{KL}}}
\newcommand{\Haus}{\mathcal{H}}

% --- Document ---
\title{When the Manifold Collapses:\\
A Geometric Theory of Constraint Conflict\\
in Large Language Models}

\author{Franny Philos Sophia\\
Elanare Institute\\
\texttt{franny.philos.sophia@elanare.jp}\\
ORCID: 0009-0004-7089-5265}

\date{}

\begin{document}
\maketitle

\begin{abstract}
% [ABSTRACT HERE — ~250 words]
\end{abstract}

% [SECTIONS 1-9 HERE]

\bibliographystyle{plainnat}
\bibliography{references}

\appendix
% [APPENDIX A-D HERE]

\end{document}
```

## Markdown → LaTeX 変換ルール

### 見出し
- `# Section N: Title` → `\section{Title}`
- `## N.M Subtitle` → `\subsection{Subtitle}`

### 定理・証明
- `**Theorem 1A** (Title). *statement*` → `\begin{theorem}[Title]\label{thm:1a} statement \end{theorem}`
- `**Proof.**` → `\begin{proof}`
- `$\square$` → `\end{proof}`（`\qed` は amsthm が自動挿入）
- `**Definition N** (Title).` → `\begin{definition}[Title]\label{def:N}`
- `**Proposition** (Title).` → `\begin{proposition}[Title]`

### 数式（重要: 以下の修正を適用すること）

**修正1: 疑似逆行列の上付き文字**
```
G(h)^+  →  G(h)^{+}
```
該当箇所: sec2 (2箇所), sec3 (1箇所), sec4 (2箇所), sec6 (1箇所)

**修正2: Section 4 line 102 の因果チェーン**
元:
```latex
$$\text{Constraint conflict} \xrightarrow{\text{Def. 3}} K\text{-diffusion} \xrightarrow{\text{Thm. 2}} ...$$
```
修正（align環境で複数行に分割）:
```latex
\begin{align*}
&\text{Constraint conflict} \xrightarrow{\text{Def.~3}} K\text{-diffusion} \xrightarrow{\text{Thm.~2}} \Sigma_p \text{ shrinks} \\
&\quad \xrightarrow{} G(h) \text{ degenerates} \xrightarrow{} \rho_C \text{ concentrates near } \partial V \\
&\quad \xrightarrow{\text{Thm.~1C}} \alpha_C > 0 \xrightarrow{} \beta_C < 1.
\end{align*}
```

**修正3: Fisher dual norm の二重上付き**
```
|dm|_{g_F^*}^2  →  \|dm\|_{g_F^*}^{2}
```

**修正4: ノルム記号の統一**
- ベクトルのユークリッドノルム: `\|w_a - w_b\|` （二重バー）
- metric-induced ノルム: `|\nabla m|_g` （単一バー+下付き）— これは微分幾何学の慣例なのでOK
- 一貫性チェック: 同じ量に対して `|...|` と `\|...\|` が混在していないか確認

**修正5: 集合の波括弧**
```
\{\tau : \beta_\tau < 1\}  — LaTeXではOK、そのまま
```

### インライン数式
- `$...$` → `$...$`（そのまま）
- `$$...$$` → `\begin{equation*}...\end{equation*}` または `\[...\]`
- 番号付き式が必要な場合は `\begin{equation}...\end{equation}` + `\label{eq:...}`

### テキスト書式
- `**bold**` → `\textbf{bold}` （ただし定理環境名では不要）
- `*italic*` → `\textit{italic}` （定理のstatement部分はamsthmが自動イタリック）
- `> blockquote` → `\begin{quote}...\end{quote}`
- `---` (horizontal rule) → 削除

### Table/Figure プレースホルダ
markdownファイルに `**[Table N: ...]**` や `**[Figure N: ...]**` の形式でプレースホルダがある。
これらを以下に変換:

```latex
\begin{table}[htbp]
\centering
\caption{...}
\label{tab:N}
% TODO: Insert data from data/processed/*.csv
\begin{tabular}{...}
\toprule
...
\bottomrule
\end{tabular}
\end{table}
```

```latex
\begin{figure}[htbp]
\centering
% \includegraphics[width=\textwidth]{figures/figN/...pdf}
\caption{...}
\label{fig:N}
% TODO: Insert figure from figures/*.pdf
\end{figure}
```

figureのPDFファイルはリポジトリの `figures/` ディレクトリにある。存在するファイルは `\includegraphics` で参照し、存在しないものは TODO コメントを残す。

## Abstract（変換時に挿入）

```
Mabrok (2026) proved that the expressibility gap of LLM hidden-state manifolds 
obeys a linear volume scaling law under regularity conditions including a positive 
margin gradient lower bound. We prove that this regularity fails under contextual 
constraint conflict. Using the Riemannian coarea formula, we show that when the 
empirical coarea density becomes singular near the Voronoi boundary --- 
$A_C(s) \sim s^{-\alpha}$ with $\alpha > 0$ --- the linear scaling 
$\eta(\varepsilon) \sim \varepsilon$ transitions to a sub-linear power law 
$\eta(\varepsilon) \sim \varepsilon^{1-\alpha}$ (Theorem 1). We prove that 
constraint conflict induces Fisher metric degeneration along margin-relevant 
directions, with Fisher sensitivity bounded by $O(1/K)$ when probability mass 
diffuses across $K$ competing alternatives (Theorem 2). Experiments on six 
transformer architectures (124M--1.5B parameters) across five constraint conflict 
levels confirm the theory: 4/6 models exhibit statistically significant scaling 
collapse ($\beta < 1$ with 95\% bootstrap CI excluding 1), with the strongest 
deviation at $\beta = 0.667$ [0.595, 0.743] for OPT-1.3B. Fisher boundary distance 
contracts fivefold and Fisher metric eigenvalues contract by 50\% under strong 
conflict. We propose a three-phase classification of manifold response to 
constraint conflict: Navigation (connected, enriching), Collapse (degenerate), 
and Fragmentation (disconnected, hallucinatory).
```

## References

BibTeXファイル `references.bib` を作成する。以下の文献を含める（最低限）:

```bibtex
@article{mabrok2026latent,
  author = {Mabrok, Mohamed},
  title = {Latent Semantic Manifolds in Large Language Models},
  journal = {arXiv preprint arXiv:2603.22301},
  year = {2026}
}

@article{brett2026geometric,
  author = {Brett, Marshall},
  title = {Geometric Properties of the {V}oronoi Tessellation in Latent Semantic Manifolds of Large Language Models},
  journal = {arXiv preprint arXiv:2604.06767},
  year = {2026}
}

@misc{ishibashi2025beyond,
  author = {Ishibashi, Ryuhei},
  title = {Beyond the Parrot: Engineering the Solution Space of Natural Language {VM}s},
  howpublished = {Zenodo},
  doi = {10.5281/zenodo.17909907},
  year = {2025}
}

@misc{chroma2025context,
  author = {Hong, Jeff and Troynikov, Anton and Huber, Luke},
  title = {Context Rot: Evaluating {LLM} Performance Degradation with Increasing Input Tokens},
  howpublished = {Chroma Technical Report},
  year = {2025}
}

@article{paulsen2025mecw,
  author = {Paulsen, Ari},
  title = {Context Is What You Need: The Maximum Effective Context Window for Real World Limits of {LLM}s},
  journal = {arXiv preprint arXiv:2509.21361},
  year = {2025}
}

@article{geng2025control,
  author = {Geng, Yuxin and others},
  title = {Control Illusion: The Failure of Instruction Hierarchies in Large Language Models},
  journal = {arXiv preprint arXiv:2502.15851},
  year = {2025}
}

@article{cherukuri2026hallucination,
  author = {Cherukuri, Aditya and Varshney, Lav R.},
  title = {Hallucination Basins: A Dynamic Framework for Understanding and Controlling {LLM} Hallucinations},
  journal = {arXiv preprint arXiv:2604.04743},
  year = {2026}
}

@article{mikinka2025ucl,
  author = {Mikinka, Michael},
  title = {Universal Conditional Logic: A Formal Language for Prompt Engineering},
  journal = {arXiv preprint arXiv:2601.00880},
  year = {2025}
}

@article{valeriani2023geometry,
  author = {Valeriani, Lorenzo and others},
  title = {The Geometry of Hidden Representations of Large Transformer Models},
  journal = {Advances in Neural Information Processing Systems},
  volume = {36},
  year = {2023}
}

@article{ansuini2019intrinsic,
  author = {Ansuini, Alessio and Laio, Alessandro and Macke, Jakob H. and Zoccolan, Davide},
  title = {Intrinsic Dimension of Data Representations in Deep Neural Networks},
  journal = {Advances in Neural Information Processing Systems},
  volume = {32},
  year = {2019}
}

@article{robinson2025token,
  author = {Robinson, Joshua and Matic, Milos and Doimo, Diego and Laio, Alessandro},
  title = {Token Embeddings Violate the Manifold Hypothesis},
  journal = {arXiv preprint arXiv:2504.01002},
  year = {2025}
}

@article{wallace2024instruction,
  author = {Wallace, Eric and others},
  title = {The Instruction Hierarchy: Training {LLM}s to Prioritize Privileged Instructions},
  journal = {arXiv preprint arXiv:2404.13208},
  year = {2024}
}

@article{fay2026shape,
  author = {Fay, Dominik and Garc\'{\i}a-Redondo, Rub\'{e}n and Wang, Bei and Dubossarsky, Haim and Monod, Anthea},
  title = {The Shape of Adversarial Influence: Characterizing {LLM} Latent Spaces with Persistent Homology},
  journal = {International Conference on Learning Representations},
  year = {2026}
}

@book{amari2016information,
  author = {Amari, Shun-ichi},
  title = {Information Geometry and Its Applications},
  publisher = {Springer},
  year = {2016}
}

@article{merity2017pointer,
  author = {Merity, Stephen and Xiong, Caiming and Bradbury, James and Socher, Richard},
  title = {Pointer Sentinel Mixture Models},
  journal = {International Conference on Learning Representations},
  year = {2017}
}
```

本文中の `(Author, Year)` 形式の引用を `\citep{key}` に変換する。
`Author (Year)` 形式は `\citet{key}` に変換する。

## LaTeX コンパイル手順

```bash
# texlive がインストールされていない場合
apt-get update && apt-get install -y texlive-full || apt-get install -y texlive-latex-extra texlive-fonts-recommended texlive-science

# コンパイル
cd /home/claude/paper_build/
pdflatex manifold_collapse_draft.tex
bibtex manifold_collapse_draft
pdflatex manifold_collapse_draft.tex
pdflatex manifold_collapse_draft.tex

# 出力コピー
cp manifold_collapse_draft.pdf /mnt/user-data/outputs/
cp manifold_collapse_draft.tex /mnt/user-data/outputs/
```

## 実行手順まとめ

1. markdownファイルを全て読む
2. `## Notes (not for publication)` セクションを削除
3. 上記の変換ルール + 数式修正5件を適用してLaTeXに変換
4. テンプレートに埋め込む
5. Abstract を挿入
6. references.bib を作成
7. Table/Figure プレースホルダを変換（データが手元にあれば埋める、なければ TODO）
8. コンパイル（3回 + bibtex 1回）
9. `/mnt/user-data/outputs/` にPDFとTeXをコピー

## 注意事項

- 数式修正5件は必ず適用すること（上記「修正1」〜「修正5」）
- `\qed` や `$\square$` は amsthm の proof 環境では不要（自動挿入）。markdown上の `$\square$` は proof 環境の `\end{proof}` に変換
- `\url{...}` は hyperref パッケージで処理される
- texlive-full が入らない場合は texlive-latex-extra + texlive-fonts-recommended + texlive-science で最低限カバー
- コンパイルエラーが出たら、エラーメッセージを確認して修正。よくあるのは: 未定義の制御シーケンス（`\xrightarrow` は amsmath で定義済み）、パッケージ不足、特殊文字のエスケープ漏れ
