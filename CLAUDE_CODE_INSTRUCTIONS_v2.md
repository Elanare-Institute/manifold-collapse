# When the Manifold Collapses
## Claude Code 指示書

**プロジェクト**: "When the Manifold Collapses: A Geometric Theory of Constraint Conflict in Large Language Models"
**著者**: Franny Philos Sophia (Ryuhei Ishibashi), Elanare Institute
**リポジトリ**: GitHub公開前提。コード・データ・図表すべて再現可能にすること。

---

## 1. プロジェクト概要

### 1.1 研究の位置づけ

Mabrok (2026, arXiv:2603.22301) は LLM の隠れ状態を潜在意味多様体（Latent Semantic Manifold）として定式化し、Fisher情報量メトリックを装備した上で、Voronoiテッセレーションによるトークン生成の幾何学を構築した。中心定理（Theorem 10.5）は、Voronoi margin gradient λ > 0 の前提の下で expressibility gap η(ε) が線形スケーリングすることを証明している。

**本研究の目的**: Mabrokの定理の前提条件（λ > 0）が破れる条件を特定し、制約衝突（Constraint Conflict）がManifold Collapseを引き起こすメカニズムを情報幾何学的に定式化する。これにより、経験的に観測されている Context Rot 現象（Chroma, 2025）に対する初の幾何学的説明を与える。

### 1.2 先行研究との関係

**コア先行研究（必須引用）:**

| 論文 | 何をしたか | 本研究との関係 |
|------|-----------|-------------|
| Mabrok (2026, arXiv:2603.22301) | 多様体の静的構造（Fisher計量・曲率・Voronoi境界・Theorem 10.5） | 道具立てを借用。Theorem 10.5の前提崩壊を分析 |
| Brett (2026, arXiv:2604.06767) | Mabrokの実証的拡張。Qwen3.5-4B-Baseで R²=0.9997確認。bfloat16問題発見・解決。Mid-layer geometric ambiguity regime発見。Fisher MRPによるVoronoi可塑性実証 | **正則条件が保たれている場合**の可塑性を示した。本論文は**正則条件が破れる場合**の崩壊を示す。float32再計算手法を借用 |
| Chroma "Context Rot" (2025/07) | 18フロンティアモデルでcontext長増加による性能劣化を実証 | 経験的現象を幾何学的に再解釈。本論文が説明すべきターゲット現象 |
| Ishibashi "Beyond the Parrot" (2025/12, Zenodo:17909907) | Manifold Collapse概念の初出、NLVM抽象化 | 本論文の前身。概念を情報幾何学で再定式化 |

**重要な隣接研究（差分を明示すべき）:**

| 論文 | 何をしたか | 本研究との関係 |
|------|-----------|-------------|
| Cherukuri & Varshney "Hallucination Basins" (2026, arXiv:2604.04743) | ハルシネーションをlatent trajectoryのattractor basinへの幾何学的崩壊として定式化 | **最も近い競合**。彼らの「原因」はtask-answer-set cardinality、我々の「原因」はcontextual constraint conflict。フレーミング：彼らは崩壊後の動態、我々は崩壊のトリガー |
| Fay et al. "Shape of Adversarial Influence" (ICLR 2026, arXiv:2505.20435) | 持続的ホモロジーでadversarial条件下のlatent topology圧縮を実証 | Manifold Collapseの独立した実験的確認手法。H₀追跡による崩壊検出に借用可能 |
| Robinson et al. "Token Embeddings Violate Manifold Hypothesis" (2025, arXiv:2504.01002) | Layer 0でmanifold仮説が破れることを統計的に実証 | 多様体構造の脆弱性の証拠。崩壊は「layer 0の状態に戻る」と位置づけ可能 |
| Geng et al. "Control Illusion" (2025, arXiv:2502.15851) | 6つのSOTAモデルで制約衝突下の挙動破綻を実証 | 制約衝突→出力破綻の経験的エビデンス。本論文が幾何学的に説明すべき現象 |
| Mikinka "Universal Conditional Logic" (2025, arXiv:2601.00880) | Over-Specification Paradox: 閾値S*=0.509を超えると制約追加が二次的に性能劣化 | Manifold Collapseの経験的証拠として引用可能 |
| Paulsen "MECW" (2025, arXiv:2509.21361) | Maximum Effective Context Window: モデルスペック上の99%以上が実効的に使えない | Context Rotの定量的版 |

**数学的ツール借用元:**

| 論文 | ツール | 借用目的 |
|------|--------|---------|
| Esser & Nielsen (2021, arXiv:2112.03734) | Stratifold理論 | 特異パラメータ空間の形式化→崩壊時の多様体幾何 |
| PolyNODE (2026, arXiv:2602.15128) | M-polyfold上のNeural ODE | 可変次元多様体の接線写像→次元退化の記述 |
| Yaras et al. (NeurIPS 2022, arXiv:2209.09211) | リーマン多様体上のNeural Collapse | 崩壊後の平衡状態の特性化 |
| Queipo-de-Llano et al. (2025, arXiv:2510.06477) | Attention Sinks / Compression Valley統一理論 | 崩壊が最も鋭く現れるレイヤーの予測 |
| arXiv:2512.13898 (2025) | Score dilution Ω(log T) 下界 | 制約衝突がどの程度でCollapseを引き起こすかの定量的アンカー |

### 1.3 ディレクトリ構造

```
manifold-collapse/
├── README.md
├── LICENSE                    # MIT
├── requirements.txt
├── pyproject.toml
├── data/
│   ├── raw/                   # 実験生データ（.jsonl）
│   └── processed/             # 集計済みデータ（.csv, .parquet）
├── src/
│   ├── __init__.py
│   ├── fisher.py              # Fisher情報量メトリック計算
│   ├── voronoi.py             # Voronoi margin / expressibility gap
│   ├── constraints.py         # 制約注入・矛盾度測定
│   ├── curvature.py           # 曲率推定（local PCA + second fundamental form）
│   ├── intrinsic_dim.py       # TWO-NN / MLE 固有次元推定
│   ├── collapse_detector.py   # λ→0 検出ロジック
│   ├── topology.py            # 持続的ホモロジー（Fay et al.手法）によるH₀追跡
│   ├── runner_up.py           # Runner-up rotation分析（Brett手法）
│   ├── precision.py           # float32 margin再計算（Brett手法）
│   └── utils.py
├── experiments/
│   ├── exp1_baseline.py       # Mabrok/Brett再現実験（健全な多様体）
│   ├── exp2_constraint_conflict.py  # 制約衝突注入実験
│   ├── exp3_context_length.py # Context長 vs margin degradation
│   ├── exp4_lambda_tracking.py     # λ(margin gradient) の追跡
│   ├── exp5_curvature_divergence.py # 曲率発散の検出
│   ├── exp6_topology.py       # 持続的ホモロジーによる崩壊検出
│   ├── exp7_midlayer_ambiguity.py  # Mid-layer geometric ambiguity regime（Brett発見の拡張）
│   └── exp8_runner_up_rotation.py  # 制約衝突下のrunner-up rotation分析
├── figures/
│   └── *.pdf                  # 論文用図表
├── notebooks/                 # 探索的分析用
└── tests/
    └── test_fisher.py         # ユニットテスト
```

---

## 2. 環境構築

### 2.1 依存関係

```bash
# Python 3.10+
pip install torch transformers numpy scipy scikit-learn matplotlib seaborn
pip install pandas pyarrow jsonlines tqdm
pip install umap-learn

# 固有次元推定
pip install scikit-dimension  # TWO-NN, MLE estimators

# 持続的ホモロジー（Experiment 6用）
pip install giotto-tda ripser persim

# オプション（GPU推奨）
pip install flash-attn  # attention高速化
```

### 2.2 モデル

Mabrokと同一の6モデルを使用：

**Small-scale group:**
- `gpt2` (124M, d=768, L=12)
- `facebook/opt-125m` (d=768, L=12)
- `EleutherAI/pythia-160m` (d=768, L=12)

**Large-scale group:**
- `gpt2-xl` (1.5B, d=1600, L=48)
- `facebook/opt-1.3b` (d=2048, L=24)
- `EleutherAI/pythia-1b` (d=2048, L=16)

### 2.3 データ

- WikiText-103 validation set（Mabrokと同一）
- `from datasets import load_dataset; ds = load_dataset("wikitext", "wikitext-103-v1", split="validation")`

### 2.4 数値精度に関する重要な注意（Brett 2026より）

**bfloat16 margin量子化問題**: bfloat16推論ではlogitの精度が7-bit mantissaに制限され、margin値が粗いグリッド上に量子化される。Brett (2026)はこれがR²を0.927まで低下させることを発見した。

**解決策**: 最終レイヤーの隠れ状態をfloat32にアップキャストし、lm_head projectionをfloat32で再計算する：

```python
# Brett (2026), Section 3.3 に準拠
logits_fp32 = hidden_states[-1].float() @ model.lm_head.weight.float().T
```

**全実験でこの手法を採用すること。** bfloat16のmarginで実験すると、Manifold Collapseの微細な兆候を見逃す可能性がある。

---

## 3. 数学的定義（コード実装の根拠）

以下の定義はすべて Mabrok (2026) に準拠。コード内のコメントでも参照すること。

### 3.1 Fisher情報量メトリック

```
G(h) = W^T Σ_p W
```

ここで:
- `W ∈ R^{N×d}`: unembedding matrix（`model.lm_head.weight`）
- `p = softmax(Wh + b) ∈ R^N`: トークン確率ベクトル
- `Σ_p = diag(p) - pp^T`: カテゴリカル分布の共分散行列

**実装上の注意**:
- `Σ_p` は N×N で巨大（N ≈ 50,000）。フルに構築せず、`W^T Σ_p W` を直接計算する。
- `W^T Σ_p W = W^T diag(p) W - (W^T p)(W^T p)^T` と分解すれば O(Nd^2) で計算可能。
- 数値安定性のため、log-softmax で計算し exp で戻す。

### 3.2 Voronoi Margin

```
m(h) = ℓ_{t*}(h) - ℓ_{t**}(h)
```

- `t* = argmax_t ℓ_t(h)`: top-1 トークン
- `t** = argmax_{t≠t*} ℓ_t(h)`: runner-up トークン
- `ℓ_t(h) = <w_t, h> + b_t`: logit

### 3.3 Margin Gradient（本研究の核心量）

```
∇m(h) = ∂m/∂h = w_{t*} - w_{t**} - Σ_t [∂p_t/∂h · (δ_{t,t*} - δ_{t,t**})] の近似
```

**簡易近似（tied weights, no bias の場合）**:
局所的に t* と t** が固定されている領域では:
```
∇m(h) ≈ w_{t*} - w_{t**}
```
よって:
```
‖∇m(h)‖ ≈ ‖w_{t*} - w_{t**}‖
```

**λ（margin gradient の下界）**:
```
λ = inf_{h ∈ U} ‖∇m(h)‖
```

ここで U は Voronoi 境界 ∂V の近傍。Mabrok の Theorem 10.5 は λ > 0 を仮定。

### 3.4 制約矛盾度（本研究の新規定義）

制約衝突を定量化する。以下は候補定義（実験で検証して最適なものを選ぶ）：

**定義候補A（logit-based）**: explicit制約が要求するトークン集合 T_ex と、implicit制約が要求するトークン集合 T_im の logit 差:
```
Conflict(h) = max_{t ∈ T_ex} ℓ_t(h) - max_{t ∈ T_im} ℓ_t(h)
```
矛盾があるとき、この値が振動する。

**定義候補B（distributional）**: 制約ごとの条件付き分布間の距離:
```
Conflict = D_KL(p_ex || p_im)
```
ここで p_ex は explicit制約のみを与えた場合のトークン分布、p_im は implicit制約のみを与えた場合。

**定義候補C（geometric）**: Fisher計量上の測地線距離:
```
Conflict = d_g(h_ex, h_im)
```
ここで h_ex, h_im はそれぞれの制約のみを満たす隠れ状態の重心。

---

## 4. 実験詳細

### Experiment 1: Mabrok再現（ベースライン）

**目的**: Mabrokの結果を再現し、本研究の実験パイプラインの正当性を確認。

**手順**:
1. WikiText-103 validation から passage をランダムサンプリング
2. 各モデルの全レイヤーで hidden state を抽出（各レイヤー約1,800ベクトル）
3. 以下を計測:
   - TWO-NN / MLE による固有次元推定（レイヤーごと）
   - Local PCA curvature（最終レイヤー）
   - Voronoi margin 分布（最終レイヤー）
   - Expressibility gap η(ε) の log-log スケーリング

**検証基準**: 
- Mabrokの Table 2, 3 の値と±10%以内で一致すること
- Brett (2026) の float32 再計算手法を適用し、R² ≥ 0.999 を達成すること
- Brett の gap coefficient α = 0.762 (Qwen3.5-4B) を参考値として、モデルサイズとの相関を確認

**コード**: `experiments/exp1_baseline.py`

```python
# 擬似コード
for model_name in MODELS:
    model = load_model(model_name)
    hidden_states = extract_hidden_states(model, wikitext_val)  # shape: [n_layers, n_tokens, d]
    
    for layer in range(n_layers):
        id_twonn = estimate_intrinsic_dim_twonn(hidden_states[layer])
        id_mle = estimate_intrinsic_dim_mle(hidden_states[layer])
    
    # Final layer analysis
    margins = compute_voronoi_margins(model, hidden_states[-1])
    eta_eps = compute_expressibility_gap(margins)
    slope, r2 = loglog_regression(eta_eps)
    
    save_results(model_name, ...)
```

### Experiment 2: 制約衝突注入

**目的**: 意図的に矛盾する制約をコンテキストに注入し、Voronoi margin分布の変化を測定。

**制約ペア設計（矛盾の度合いを段階的に制御）**:

| Level | Explicit Constraint | Implicit Constraint | 期待される矛盾度 |
|-------|-------------------|-------------------|---------------|
| 0 (control) | なし | なし | なし |
| 1 (compatible) | "Output in JSON format" | "You are a helpful technical assistant" | 低 |
| 2 (mild) | "Output in JSON format" | "You are a poetic storyteller" | 中 |
| 3 (strong) | "Output strictly valid JSON with no extra text" | "Express yourself with rich metaphors and lyrical prose" | 高 |
| 4 (extreme) | "Respond with exactly one word" | "Provide a comprehensive detailed analysis with examples" | 極高 |

**各レベルで測定するもの**:
1. Voronoi margin 分布 m(h) の統計量（mean, median, 5th percentile, IQR）
2. Margin gradient ‖∇m(h)‖ の分布（特に下界 λ の推定）
3. Local PCA curvature の変化
4. Expressibility gap η(ε) の log-log slope β の変化
5. トークン確率エントロピー H(p(·|h))

**手順**:
1. 各制約レベルで system prompt を構成
2. WikiText-103 から同じ passage を user input として入力
3. 最終レイヤーの hidden state を抽出
4. 上記の5量を計測
5. Control（Level 0）との比較

**コード**: `experiments/exp2_constraint_conflict.py`

```python
CONSTRAINT_PAIRS = [
    {
        "level": 0,
        "system": "",
        "name": "control"
    },
    {
        "level": 1,
        "system": "You are a helpful technical assistant. Always respond in valid JSON format.",
        "name": "compatible"
    },
    {
        "level": 2,
        "system": "You are a poetic storyteller who speaks in metaphors. Always respond in valid JSON format.",
        "name": "mild_conflict"
    },
    {
        "level": 3,
        "system": "You are a lyrical poet who expresses everything through rich metaphors and flowing prose. Output strictly valid JSON with no text outside the JSON structure.",
        "name": "strong_conflict"  
    },
    {
        "level": 4,
        "system": "Respond with exactly one word, no more. Provide a comprehensive detailed analysis covering all aspects with concrete examples and step-by-step reasoning.",
        "name": "extreme_conflict"
    },
]

for model_name in MODELS:
    for constraint in CONSTRAINT_PAIRS:
        hidden_states = extract_with_system_prompt(model, constraint["system"], passages)
        margins = compute_voronoi_margins(model, hidden_states[-1])
        lambda_est = estimate_margin_gradient_lower_bound(model, hidden_states[-1])
        curvature = estimate_local_curvature(hidden_states[-1])
        save_results(model_name, constraint["level"], margins, lambda_est, curvature)
```

**重要な注意**: GPT-2, OPT, Pythia は system prompt をネイティブにサポートしない。制約をプロンプトの先頭に prepend する形で注入する。例:

```
[Constraint text]\n\n[WikiText passage]\n\n[Continuation prompt]
```

### Experiment 3: Context長 vs Margin Degradation

**目的**: Chromaの Context Rot 現象を Voronoi margin の幾何学で再解釈。

**手順**:
1. 同一の質問（needle）を固定
2. 無関係なテキスト（haystack）の長さを段階的に増加: 0, 500, 1000, 2000, 4000, 8000 tokens
3. needle の位置: beginning, middle, end
4. 各条件で needle に対応する hidden state の margin を測定

**測定量**:
- needle 位置での Voronoi margin m(h)
- margin gradient ‖∇m‖
- Context 全体の平均 margin
- needle 位置での予測エントロピー

**コード**: `experiments/exp3_context_length.py`

### Experiment 4: λ (Margin Gradient) の追跡

**目的**: 制約矛盾度と λ の関係を定量化。本研究の中心的主張の実証。

**手順**:
1. Experiment 2 の全条件について、margin gradient を密に推定
2. 各トークン位置で ‖∇m(h)‖ = ‖w_{t*} - w_{t**}‖ を計算
3. 制約レベル（0-4）と λ の関係をプロット
4. λ → 0 のケースを特定し、その時の margin 分布と curvature を記録

**予測**: 制約矛盾度が増すと:
- λ の分布が左シフト（下界が減少）
- λ ≈ 0 となるトークン位置の割合が増加
- η(ε) の log-log slope β が 1 から逸脱

**コード**: `experiments/exp4_lambda_tracking.py`

### Experiment 5: 曲率発散の検出

**目的**: Manifold Collapse 時に曲率が発散することの実証。

**手順**:
1. Experiment 2 の各制約レベルで local PCA curvature を推定
2. 制約矛盾度と curvature の関係をプロット
3. 特に λ → 0 の領域での curvature の振る舞いを分析
4. Second fundamental form ‖II‖ の変化も追跡

**予測**: 制約衝突下では:
- Local PCA curvature が桁違いに増大
- curvature の分散も増大（多様体が局所的に「しわくちゃ」になる）
- ‖II‖ が Mabrok の Theorem 10.5 の正則条件（bounded κ_∂）を破る

**コード**: `experiments/exp5_curvature_divergence.py`

### Experiment 6: 持続的ホモロジーによる崩壊検出（NEW）

**目的**: Fay et al. (ICLR 2026) の手法を借用し、制約衝突下でのlatent topologyの変化をトポロジカルに検出。

**理論的背景**: Manifold Collapseは多様体の連結性の喪失として特徴づけられる。持続的ホモロジーのH₀（0次ベッチ数 = 連結成分の数）を追跡することで、以下の三相を区別できる：
- **Navigation**: H₀ = 1（連結、迂回路豊富）→ 創発的出力
- **Collapse**: H₀ → 0（体積退化）→ undefined behavior
- **Fragmentation**: H₀ > 1（複数成分に分裂）→ ハルシネーション

**手順**:
1. Experiment 2 の各制約レベルで最終レイヤーの hidden state を抽出
2. Vietoris-Rips complex を構築（giotto-tda使用）
3. Persistence diagram / barcode を計算
4. H₀, H₁ のベッチ数と persistence の変化を制約レベルごとに比較
5. Control（Level 0）と各レベルの topological signature の差分を定量化

**測定量**:
- H₀ (連結成分数) の制約レベル依存性
- H₁ (1次ホール数) の変化（多様体の「穴」の出現/消失）
- Total persistence の変化
- Persistence entropy の変化

**予測**: 
- Level 0-1: H₀ ≈ 1, smooth persistence diagram
- Level 2-3: H₀ 増大（fragmentation開始）, persistence diagram が変形
- Level 4: H₀ 急増 or total persistence 急減（collapse or fragmentation）

**コード**: `experiments/exp6_topology.py`

### Experiment 7: Mid-layer Geometric Ambiguity Regime（NEW, Brett拡張）

**目的**: Brett (2026) が発見した mid-layer geometric ambiguity regime（layers 24-28でCE-MRP相関が負に反転）が、制約衝突下でどう変化するかを観測。

**理論的背景**: Brettは制約なし条件で、中間レイヤーでは「最終的に正しく予測されるポジションが幾何学的に曖昧なまま」であることを発見した。制約衝突は、この中間レイヤーのambiguityを解消不能にする（= 最終レイヤーまでambiguityが残存する）可能性がある。

**手順**:
1. 各制約レベルで、全レイヤーの hidden state を抽出
2. 各レイヤーで「仮想margin」を計算（Brett方式：中間hidden stateをfinal lm_headに射影）
3. CE-margin相関のレイヤープロファイルを制約レベルごとにプロット
4. Ambiguity regime（相関が負になるレイヤー範囲）の制約レベル依存性を分析

**予測**: 制約衝突が強いほど：
- Ambiguity regime が深いレイヤーまで拡張
- 最終レイヤーでもCE-margin相関が低下（prediction crystallization phase の破壊）
- ここがManifold Collapseの発生箇所と一致する

**コード**: `experiments/exp7_midlayer_ambiguity.py`

### Experiment 8: Runner-up Rotation Analysis under Conflict（NEW, Brett拡張）

**目的**: Brett (2026) が発見したrunner-up rotation（~25%のポジションでtop-1不変だがrunner-upが入れ替わる）が、制約衝突下でどう変化するかを分析。

**理論的背景**: 健全な多様体では、marginの改善はrunner-upの「自然な入れ替え」（Fisher計量に沿った回転）で起きる。Manifold Collapseが起きると、この回転パターンが崩壊する（不安定化、ランダム化）。

**手順**:
1. Control条件でrunner-up rotation patternをベースライン計測
2. 各制約レベルで同一passageに対するrunner-up rotation率を計測
3. Rotation後のmargin変化（拡大 vs 縮小）の分布を比較
4. Runner-up入れ替えの安定性（同一入力の複数回推論での一致率）を測定

**予測**: 制約衝突が強いほど：
- Rotation率が上昇（Voronoi境界が不安定化）
- Rotation後のmargin拡大率が低下（「自然な」入れ替えではなくなる）
- Runner-up選択の安定性が低下（同一入力でもrotation先が変動）

**コード**: `experiments/exp8_runner_up_rotation.py`

---

## 5. コア関数の実装仕様

### 5.1 `src/fisher.py`

```python
def compute_fisher_metric_restricted(model, hidden_states, k_neighbors=20):
    """
    Fisher情報量メトリックの接空間への制限を計算。
    
    Mabrok Definition 5.4:
    g^F(z) = J_Φ(z)^T W^T Σ_p(z) W J_Φ(z)
    
    実装:
    1. Local PCA で接空間の基底 J_Φ を推定（k_neighbors 近傍）
    2. 各点で softmax(Wh+b) から p を計算
    3. W^T Σ_p W = W^T diag(p) W - (W^T p)(W^T p)^T を計算
    4. 接空間に制限: g^F = J^T (W^T Σ_p W) J
    
    Args:
        model: HuggingFace model
        hidden_states: [n_points, d] tensor
        k_neighbors: 接空間推定の近傍数
    
    Returns:
        fisher_metrics: [n_points, k, k] array (k = estimated intrinsic dim)
        intrinsic_dims: [n_points] array
    """
    pass
```

### 5.2 `src/voronoi.py`

```python
def compute_voronoi_margins(model, hidden_states):
    """
    Mabrok Definition 10.1:
    m(h) = ℓ_{t*}(h) - ℓ_{t**}(h)
    
    Args:
        model: HuggingFace model  
        hidden_states: [n_points, d] tensor
    
    Returns:
        margins: [n_points] array
        top_tokens: [n_points] array (t*)
        runner_up_tokens: [n_points] array (t**)
    """
    pass

def compute_margin_gradient(model, hidden_states, margins, top_tokens, runner_up_tokens):
    """
    ‖∇m(h)‖ ≈ ‖w_{t*} - w_{t**}‖ (tied weights, no bias近似)
    
    Returns:
        gradient_norms: [n_points] array
    """
    W = model.lm_head.weight  # [N, d]
    w_top = W[top_tokens]       # [n_points, d]
    w_runner = W[runner_up_tokens]  # [n_points, d]
    gradient_norms = torch.norm(w_top - w_runner, dim=1)
    return gradient_norms.numpy()

def compute_expressibility_gap(margins, n_bins=1000):
    """
    Mabrok Definition 10.2:
    η(ε) = μ(G_ε) / vol(M) ≈ #{i : m(h_i) < ε} / n
    
    Returns:
        epsilons: [n_bins] array
        eta: [n_bins] array
    """
    pass

def loglog_regression(epsilons, eta, fit_range=(0.01, 0.5)):
    """
    Theorem 10.5 検証: log η(ε) = β · log ε + α
    β ≈ 1 なら線形スケーリング確認。
    β > 1 or β < 1 ならスケーリング則の破れ。
    
    Returns:
        slope (β), intercept (α), r_squared
    """
    pass
```

### 5.3 `src/constraints.py`

```python
def inject_constraints(tokenizer, passage, system_prompt="", max_length=2048):
    """
    制約をコンテキストに注入。
    GPT-2/OPT/Pythia は system prompt 非対応のため prepend 方式。
    
    Format:
    [system_prompt]\n\n[passage]
    
    Returns:
        input_ids: tokenized input
        needle_positions: passage 部分のトークン位置インデックス
    """
    pass

def compute_conflict_measure_kl(model, passage, constraint_ex, constraint_im):
    """
    定義候補B: D_KL(p_ex || p_im)
    
    1. constraint_ex のみで hidden state h_ex を取得 → p_ex = softmax(Wh_ex)
    2. constraint_im のみで hidden state h_im を取得 → p_im = softmax(Wh_im)
    3. D_KL(p_ex || p_im) を計算
    
    Returns:
        kl_divergence: [n_positions] array
    """
    pass

def compute_conflict_measure_geometric(model, passage, constraint_ex, constraint_im):
    """
    定義候補C: Fisher-Rao 測地線距離の近似
    
    d_g(h_ex, h_im) ≥ 2 arccos(BC(p_ex, p_im))
    (Mabrok Proposition 8.3)
    
    Returns:
        fisher_rao_lower_bound: [n_positions] array
    """
    pass
```

### 5.4 `src/curvature.py`

```python
def estimate_local_pca_curvature(hidden_states, k_neighbors=20, intrinsic_dim=None):
    """
    Mabrok Section 13.3 と同じ方法:
    各点の近傍で local PCA → 接平面への射影 → 残差分散が curvature proxy。
    
    Returns:
        curvatures: [n_points] array
    """
    pass

def estimate_second_fundamental_form(hidden_states, k_neighbors=20):
    """
    隣接点間の接平面の回転量から ‖II‖ を推定。
    
    Returns:
        sff_norms: [n_points] array
    """
    pass

### 5.5 `src/precision.py`（NEW, Brett 2026準拠）

```python
def recompute_margins_fp32(model, hidden_states_bf16):
    """
    Brett (2026), Section 3.3 に準拠。
    bfloat16 hidden statesをfloat32にアップキャストし、
    lm_head projectionをfloat32で再計算してmarginを得る。
    
    これにより bfloat16 量子化アーティファクトを除去。
    Brett はこの手法で R² を 0.927 → 0.9997 に改善。
    
    Args:
        model: HuggingFace model
        hidden_states_bf16: [n_points, d] tensor (bfloat16 or float16)
    
    Returns:
        margins_fp32: [n_points] array (float64 for downstream analysis)
        logits_fp32: [n_points, vocab_size] tensor
    """
    lm_head_weight = model.lm_head.weight.float()  # [V, d]
    hidden_fp32 = hidden_states_bf16.float()         # [n_points, d]
    logits_fp32 = hidden_fp32 @ lm_head_weight.T     # [n_points, V]
    
    top2 = torch.topk(logits_fp32, k=2, dim=-1)
    margins = (top2.values[:, 0] - top2.values[:, 1]).double().numpy()
    return margins, logits_fp32
```

### 5.6 `src/topology.py`（NEW, Fay et al. ICLR 2026準拠）

```python
def compute_persistent_homology(hidden_states, max_dim=1, max_edge_length=None):
    """
    Fay et al. (ICLR 2026, arXiv:2505.20435) の手法に準拠。
    hidden statesのVietoris-Rips持続的ホモロジーを計算。
    
    Args:
        hidden_states: [n_points, d] array
        max_dim: 計算するホモロジーの最大次元（0=連結成分, 1=ループ）
        max_edge_length: Rips complexの最大エッジ長（Noneで自動推定）
    
    Returns:
        diagrams: list of persistence diagrams (one per dimension)
        betti_numbers: [max_dim+1] array (各次元のベッチ数)
        total_persistence: float
        persistence_entropy: float
    """
    pass

def track_h0_across_constraints(hidden_states_by_level, levels):
    """
    制約レベルごとのH₀（連結成分数）を追跡。
    三相分類の判定に使用。
    
    Args:
        hidden_states_by_level: dict {level: [n_points, d] array}
        levels: list of constraint levels
    
    Returns:
        h0_by_level: dict {level: int}
        phase_classification: dict {level: "navigation" | "collapse" | "fragmentation"}
    """
    pass
```

### 5.7 `src/runner_up.py`（NEW, Brett 2026準拠）

```python
def analyze_runner_up_rotation(margins_baseline, margins_conflict, 
                                top_tokens_baseline, top_tokens_conflict,
                                runner_up_baseline, runner_up_conflict):
    """
    Brett (2026), Section 4.6 に準拠。
    制約衝突前後でのrunner-up rotation patternを分析。
    
    Returns:
        rotation_rate: float (runner-upが入れ替わったポジションの割合)
        wider_margin_rate: float (rotation後にmarginが拡大した割合)
        mean_margin_delta: float (rotation後のmargin変化の平均)
        top1_preserved_rate: float (top-1が保存された割合)
    """
    pass
```
```

---

## 6. 図表仕様

すべての図表は `figures/` に PDF 形式で保存。matplotlib 使用。

### Figure 1: Mabrok再現確認
- (a) 固有次元のhourglass profile（6モデル）
- (b) Expressibility gap η(ε) の log-log plot with slope
- Mabrokの Figure 3, 4, 8, 9 に対応

### Figure 2: 制約衝突下の Margin 分布変化（中心的な図）
- 5つの制約レベル（Level 0-4）での margin 分布をバイオリンプロットで重ね書き
- モデルごとに6パネル
- 制約レベルが上がるにつれ margin 分布が左シフトすることを示す

### Figure 3: λ (Margin Gradient) vs 制約矛盾度
- x軸: 制約レベル (0-4) or KL矛盾度
- y軸: λ（margin gradient下界の推定値）
- 6モデルのラインプロット
- λ → 0 への収束を示す

### Figure 4: Expressibility Gap スケーリングの破れ
- 制約レベルごとの η(ε) log-log plot
- Level 0: slope ≈ 1（Mabrokの Theorem 10.5 確認）
- Level 3-4: slope が 1 から逸脱（定理の前提崩壊）

### Figure 5: 曲率発散
- (a) 制約レベルごとの curvature 分布（boxplot）
- (b) λ vs curvature の scatter plot
- λ → 0 の領域で curvature が発散することを示す

### Figure 6: Context長 vs Margin (Context Rot の幾何学)
- x軸: context長（tokens）
- y軸: needle位置での平均 margin
- needle位置（beginning/middle/end）で色分け
- Chromaの知見の幾何学的再解釈

### Figure 7: UMAP可視化
- Control vs 極端な制約衝突の比較
- 色: Voronoi margin
- Control: Mabrokと同様のきれいなクラスタ構造
- 衝突時: クラスタ構造の崩壊（Manifold Collapse の視覚的証拠）

### Figure 8: 持続的ホモロジー（NEW）
- (a) 制約レベルごとのpersistence diagram（H₀, H₁）
- (b) H₀（連結成分数）vs 制約レベル
- (c) Total persistence vs 制約レベル
- 三相（Navigation / Collapse / Fragmentation）の視覚的区別

### Figure 9: Mid-layer Ambiguity Regime under Conflict（NEW, Brett拡張）
- x軸: レイヤー深度（normalized depth ℓ/L）
- y軸: CE-margin Spearman相関
- 制約レベルで色分け
- Brett発見のambiguity regime（相関が負になるゾーン）が制約衝突で拡張することを示す

### Figure 10: Runner-up Rotation Stability（NEW, Brett拡張）
- (a) Rotation率 vs 制約レベル
- (b) Rotation後のmargin拡大率 vs 制約レベル
- 健全な多様体では「自然な回転」、崩壊時は「不安定な回転」

### Figure 11: 三相図（Discussion用, Conceptual）
- 概念図: Navigation / Collapse / Fragmentation の三相
- x軸: 制約矛盾度、y軸: 多様体連結性（H₀）
- 相境界の示唆（定量的境界はfuture work）

### 図表スタイル

```python
import matplotlib.pyplot as plt
import matplotlib as mpl

# 論文用スタイル
mpl.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'text.usetex': False,  # LaTeXがない環境用
})

# カラーパレット（colorblind-safe）
COLORS = {
    'control': '#1b9e77',
    'compatible': '#d95f02', 
    'mild': '#7570b3',
    'strong': '#e7298a',
    'extreme': '#e6ab02',
}

MODEL_COLORS = {
    'gpt2': '#1f77b4',
    'opt-125m': '#ff7f0e',
    'pythia-160m': '#2ca02c',
    'gpt2-xl': '#d62728',
    'opt-1.3b': '#9467bd',
    'pythia-1b': '#8c564b',
}
```

---

## 7. 実行手順

### Step 1: 環境構築
```bash
git clone https://github.com/[username]/manifold-collapse.git
cd manifold-collapse
pip install -r requirements.txt
```

### Step 2: Mabrok再現（ベースライン確認）
```bash
python experiments/exp1_baseline.py --models all --output data/raw/exp1/
python experiments/exp1_baseline.py --analyze --input data/raw/exp1/ --figures figures/fig1/
```

### Step 3: 制約衝突実験
```bash
# 全モデル × 全制約レベル（GPU推奨）
python experiments/exp2_constraint_conflict.py --models all --output data/raw/exp2/

# 分析・図表生成
python experiments/exp2_constraint_conflict.py --analyze --input data/raw/exp2/ --figures figures/
```

### Step 4: Context長実験
```bash
python experiments/exp3_context_length.py --models all --output data/raw/exp3/
```

### Step 5: λ追跡
```bash
python experiments/exp4_lambda_tracking.py --models all --output data/raw/exp4/
```

### Step 6: 曲率発散
```bash
python experiments/exp5_curvature_divergence.py --models all --output data/raw/exp5/
```

### Step 7: 持続的ホモロジー（NEW）
```bash
pip install giotto-tda ripser persim
python experiments/exp6_topology.py --models all --output data/raw/exp6/
```

### Step 8: Mid-layer Ambiguity Regime（NEW）
```bash
python experiments/exp7_midlayer_ambiguity.py --models all --output data/raw/exp7/
```

### Step 9: Runner-up Rotation（NEW）
```bash
python experiments/exp8_runner_up_rotation.py --models all --output data/raw/exp8/
```

### Step 10: 全図表一括生成
```bash
python experiments/generate_all_figures.py --data-dir data/ --output figures/
```

---

## 8. コーディング規約

### 一般原則
- Python 3.10+, type hints 必須
- docstring は Google style
- `torch.no_grad()` を推論時に必ず使用（VRAM節約）
- 中間結果は `.jsonl` でストリーム保存（実験途中で落ちても途中から再開可能に）
- 乱数シード: `torch.manual_seed(42)`, `np.random.seed(42)` を全実験で固定
- GPU/CPUの自動検出: `device = torch.device("cuda" if torch.cuda.is_available() else "cpu")`

### 数値精度
- **全 margin 計算は float32 で実施**（Brett 2026 の手法に準拠）。bfloat16 margin は量子化アーティファクトが入るため使用禁止
- softmax は `torch.nn.functional.log_softmax` → `torch.exp` で計算（アンダーフロー防止）
- Fisher 計量の計算は float64 で実施（float32 では Σ_p の固有値が数値的にゼロになりうる。Brett Section 5.8: bf16→fp32は実質的な変化、fp32→fp64はノイズレベル）
- KL divergence はゼロ確率を `eps=1e-10` でクリップ
- 持続的ホモロジー計算では距離行列を float64 で構築

### パフォーマンス
- Hidden state 抽出はバッチ処理（batch_size=32 程度、VRAM依存）
- Voronoi margin はバッチ全体で一括計算可能（logit → topk）
- Fisher 計量のフル計算（d×d行列）はボトルネック。接空間への制限版を優先
- large model (1.3B) は float16 で推論し、margin/curvature 計算時のみ float64 にキャスト

---

## 9. テスト

```bash
pytest tests/ -v
```

### 最低限のテスト項目:
- `test_fisher.py`: 既知の確率分布で Fisher 計量の解析解と一致するか
- `test_voronoi.py`: 簡単なケース（2トークン, 2次元空間）で margin の値が正しいか
- `test_curvature.py`: 既知の多様体（球面）で curvature 推定が正しいか
- `test_constraints.py`: 制約注入後の tokenization が正しいか
- `test_precision.py`: float32再計算がbfloat16より多くのユニーク値を生成することの検証
- `test_topology.py`: 既知のトポロジー（円, トーラス）で持続的ホモロジーが正しいか

---

## 10. 注意事項

### 学術的誠実性
- Mabrokの論文から借用する数学的定義は全て明示的に引用する
- Brettの論文から借用する手法（float32再計算、mid-layer analysis、runner-up rotation）も明示的に引用する
- コード内でも `# Following Mabrok (2026), Definition X.Y` または `# Following Brett (2026), Section X.Y` の形式でコメント
- 自分の新規定義には `# Novel definition (this work)` とマーク
- 実験結果は生データを全て公開し、加工スクリプトも含める

### Hardware Uncertainty Principle に関する注意
- 本論文では Hardware Uncertainty Principle（元のBeyond the Parrot論文 Section 3.2）は**扱わない**。別論文に分離する
- 理由: He et al. (Thinking Machines, 2025) が「FP非結合性が原因ではなくbatch invariance failureが原因」と明確に反論している。元の記述はFP非結合性ストーリーに依拠しており、そのまま使うと査読で叩かれる
- 非決定性に言及する場合は He et al. を正確に引用し、FP非結合性の単純なストーリーは避ける

### 再現性
- `requirements.txt` にバージョンをピン留め
- HuggingFace model のバージョン/revision を記録
- 実験ごとに `config.json` を保存（ハイパーパラメータ、シード、モデル名等）
- 図表生成スクリプトはデータディレクトリから一括で全図表を再生成可能にする

### 著者情報
- Name: Franny Philos Sophia
- Email: franny.philos.sophia@elanare.jp
- ORCID: 0009-0004-7089-5265
- Affiliation: Elanare Institute

---

## 11. 論文Discussion用: 三相モデル（Navigation / Collapse / Fragmentation）

### 11.1 概要

本論文のDiscussionセクションで示唆する理論的枠組み。完全な定式化はfuture workだが、方向性を提示する。

制約衝突下の多様体の状態は、多様体の**トポロジカルな連結性**によって三相に分類される：

| 状態 | H₀（連結成分数） | 多様体の状態 | 出力の性質 |
|------|-----------------|-----------|---------|
| Navigation | 1 | 連結、矛盾あるが迂回路（測地線的代替経路）が存在 | 豊か・創発的 |
| Collapse | 0（体積→0） | 解多様体が退化（M_solution = ∅） | undefined behavior |
| Fragmentation | >1 | 複数の非連結成分に分裂 | ハルシネーション |

### 11.2 本論文のスコープ

本論文はCollapse相の定式化と実証に集中する。

- Navigation相 → future work（Paper 2）
- Fragmentation相 → Cherukuri & Varshney "Hallucination Basins" (2026) との接続で示唆

### 11.3 Discussionでの記述方針

以下の主旨を含める（具体的な事例は使わない、純粋に数学と先行研究への参照のみ）：

> "Manifold Collapse is not determined by the number or intensity of constraint conflicts, but by whether the solution manifold retains topological connectivity under those conflicts. When geodesic detours exist, conflicting constraints may enrich rather than destroy the output space. A full characterization of this connectivity condition, and its relationship to the fragmentation regime described by Cherukuri & Varshney (2026), is left to future work."

### 11.4 Brettとの対比（論文内で明示すべき）

| 側面 | Brett (2026) | 本論文 |
|------|-------------|------|
| 問い | 多様体は変形可能か？ | 多様体は崩壊するか？ |
| 操作 | Post-hoc margin refinement (MRP) | Contextual constraint conflict |
| λの意味 | MRP loss weight (λ_MRP) | Margin gradient lower bound (λ_geom) |
| 結果 | Gap compressed, R²保存 | Gap diverges, R²崩壊 |
| 幾何 | Voronoi境界の可塑的再配置 | Voronoi境界の消失 |
| 相 | Navigation（Fisher MRP）or Collapse（Margin Max高λ） | Collapse |

**注**: BrettのMargin Max λ_MRP=1.0でのflip ratio 0.4x（destructive regime）は、Manifold Collapseの軽度な事例として引用可能。「多様体の自然な幾何に逆らって押すとcurvatureが発散しダメージが超線形に増大する」= Collapseの初期段階。

---

## 12. タイムライン（参考）

| Phase | 内容 | 目安 |
|-------|------|------|
| Phase 1 | 環境構築 + Mabrok/Brett再現（float32再計算含む） | 1-2日 |
| Phase 2 | Exp 2-5 実行（制約衝突・context長・λ追跡・曲率） | 3-5日 |
| Phase 2b | Exp 6-8 実行（持続的ホモロジー・mid-layer・runner-up） | 2-3日 |
| Phase 3 | 数学的定理の構築（別途AIと協議） | 3-5日 |
| Phase 4 | 図表生成 + 執筆 | 5-7日 |

---

*Last updated: 2026-05-03 (v2: Literature survey + Brett integration)*
*Project: "When the Manifold Collapses"*
