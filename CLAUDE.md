# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## プロジェクトの本質

**"When the Manifold Collapses: A Geometric Theory of Constraint Conflict in LLMs"** の再現可能な実装リポジトリ。Mabrok (2026, arXiv:2603.22301) の Theorem 10.5（Voronoi margin gradient λ > 0 を前提とする expressibility gap の線形スケーリング）の **前提が破れる条件** を情報幾何学的に特定し、Context Rot 現象（Chroma 2025）に幾何学的説明を与える研究。

このリポジトリのコードは「論文の主張を生成した手続き」そのものであり、仕様（数学的定義）→ 実装 → 図表 のトレーサビリティが最重要。`CLAUDE_CODE_INSTRUCTIONS_v2.md` がプロジェクトの完全な仕様書（数学的定義、実験設計、関数シグネチャ、図表仕様まで含む）。**新しい関数・実験を実装する前に必ず該当セクションを参照すること。**

## アーキテクチャ（big picture）

データフローは一方向：

```
HuggingFace model + WikiText-103
    ↓ (extract hidden states, src/...)
hidden_states [n_layers, n_tokens, d]   ← bfloat16で抽出
    ↓ (src/precision.py で float32 再計算)
logits_fp32, margins
    ↓ (src/voronoi.py, src/fisher.py, src/curvature.py, src/topology.py, src/runner_up.py)
幾何量: m(h), ‖∇m‖, λ, curvature, H₀, rotation rate
    ↓ (experiments/exp*.py が条件をスイープして集約)
data/raw/exp{N}/*.jsonl
    ↓ (--analyze モードで集約)
data/processed/, figures/*.pdf
```

**不変量として守るべき設計**:

1. **数値精度の階層は仕様の一部**。bfloat16 で margin を計算してはいけない（Brett 2026 が R²=0.927 への劣化を実証）。`src/precision.py::recompute_margins_fp32` を必ず通す。Fisher 計量は float64（CLAUDE_CODE_INSTRUCTIONS_v2.md §8 数値精度）。
2. **`src/` は純粋関数、`experiments/` がオーケストレーション**。`src/` の関数は (model, hidden_states) → 幾何量、副作用なし。`experiments/exp*.py` がモデルロード・条件スイープ・jsonl 保存を担当。
3. **実験は中間結果を `.jsonl` でストリーム保存**し、途中で落ちても再開可能にする。実験ごとに `config.json`（シード、モデル revision、ハイパーパラメータ）を保存。
4. **Mabrok の数学的定義はコード内コメントで明示参照**（`# Following Mabrok (2026), Definition X.Y` 形式）。新規定義は `# Novel definition (this work)` とマーク。

**実験間の依存関係**:
- Exp 1（Mabrok 再現）は Exp 2-8 のベースライン。R² ≥ 0.999 を達成しないと後続実験の解釈が成立しない。
- Exp 2 の制約レベル定義（Level 0-4）は Exp 4, 5, 6, 7, 8 すべてで共通。`CONSTRAINT_PAIRS` を変更したら全実験に波及する。
- Exp 6-8 は Brett (2026) / Fay et al. (ICLR 2026) の手法を借用しており、それぞれの論文の定義を踏襲する責任がある。

## 開発コマンド

Python は **uv を必ず使う**（CLAUDE.md グローバル指示）。

```bash
# 環境構築（uv 推奨）
uv sync

# 単一実験
uv run python experiments/exp1_baseline.py --models all --output data/raw/exp1/
uv run python experiments/exp1_baseline.py --analyze --input data/raw/exp1/ --figures figures/fig1/

# 軽量テスト（小モデルのみ、開発時）
uv run python experiments/exp2_constraint_conflict.py --models gpt2 --output data/raw/exp2_dev/

# テスト
uv run pytest tests/ -v
uv run pytest tests/test_fisher.py::test_known_distribution -v   # 単一テスト
```

## 仕様とテストの規律（重要）

CLAUDE.md グローバル指示に従う：

- **実装方針が決まったら仕様を書く** — 新しい幾何量や実験を追加するときは、まず `CLAUDE_CODE_INSTRUCTIONS_v2.md` の該当セクション（§3 数学的定義、§4 実験詳細、§5 関数仕様）を更新してから実装する。
- **テストが従うべきは実装ではなく仕様** — `tests/` は数学的定義（Mabrok の Definition、Brett の手法）に対するテストであり、実装の現状をそのまま固定するスナップショットではない。実装にバグがあればテストが落ちるべき。
- **仕様が変更されたらテストも変更する** — CONSTRAINT_PAIRS や数値精度の方針を変えたら、関連テストも同期させる。
- **純粋関数を多用** — `src/` の関数は (input) → output、グローバル状態に触らない。

## ハマりやすい落とし穴

- **GPT-2 / OPT / Pythia は system prompt 非対応**。制約注入は prepend 方式のみ（`src/constraints.py::inject_constraints`）。chat template を呼ぶと壊れる。
- **bfloat16 で margin を見ると Manifold Collapse の兆候を見逃す**。実験スクリプトは推論を bf16/fp16 で行ってよいが、margin 計算は必ず `recompute_margins_fp32` を経由する。
- **Fisher 計量を素朴に `Σ_p = diag(p) - pp^T`（N×N、N≈50000）で構築するとメモリ爆発する**。`W^T diag(p) W - (W^T p)(W^T p)^T` に分解して O(Nd²) で計算する（§3.1, §5.1）。
- **Hardware Uncertainty Principle はこの論文では扱わない**（§10）。He et al. (Thinking Machines, 2025) が反論済みで、触ると査読が荒れる。非決定性に言及する場合は別論文に分離。
- **乱数シードは全実験で固定**（`torch.manual_seed(42)`, `np.random.seed(42)`）。

## 著者・引用

著者: Franny Philos Sophia (Ryuhei Ishibashi), Elanare Institute。先行研究の借用元と差分は `CLAUDE_CODE_INSTRUCTIONS_v2.md §1.2` の表に整理されている。Mabrok / Brett / Fay / Cherukuri & Varshney との関係を曖昧にしないこと。
