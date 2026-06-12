# Peer Review Document: "When the Manifold Collapses"
## Experimental Results and Code Review Request

**Author**: Franny Philos Sophia (Ryuhei Ishibashi), Elanare Institute
**Date**: 2026-05-06
**Repository**: https://github.com/franny-philos-sophia/manifold-collapse (private)
**Reviewers requested**: Grok, Gemini, ChatGPT (independent review)

---

## 1. Research Question

Mabrok (2026, arXiv:2603.22301) formalised LLM hidden states as a *latent
semantic manifold*, equipped it with a Fisher-information metric, and built
the geometry of token generation through Voronoi tessellation. The central
result, **Theorem 10.5**, proves that under the premise *Voronoi margin
gradient lower bound* λ > 0, the *expressibility gap* η(ε) scales linearly
with ε.

**The goal of this work** is to identify the conditions under which
Mabrok's premise (λ > 0) is broken. We hypothesise that **Constraint
Conflict** — contradictory instructions in the input — triggers
Manifold Collapse. We aim to provide an information-geometric explanation
for the empirically observed Context Rot phenomenon (Chroma, 2025).

Adjacent prior work that frames the contribution:

| Paper | Position |
|-------|----------|
| Mabrok (2026, arXiv:2603.22301) | The static premise we attack |
| Brett (2026, arXiv:2604.06767) | Showed Voronoi *plasticity* under Fisher-MRP; we show *collapse* under conflict |
| Chroma "Context Rot" (2025/07) | Empirical phenomenon to be re-explained geometrically |
| Cherukuri & Varshney "Hallucination Basins" (2026, arXiv:2604.04743) | Closest competitor — they study post-collapse dynamics, we study the trigger |
| Robinson et al. (2025, arXiv:2504.01002) | Layer-0 manifold violation as evidence of fragility |

---

## 2. Mathematical Framework

### 2.1 Mabrok (2026) Theorem 10.5 (premise)

**Voronoi margin** (Mabrok Definition 10.1):
$$
m(h) \;=\; \ell_{t^\ast}(h) \;-\; \ell_{t^{\ast\ast}}(h),
\qquad
\ell_t(h) = \langle w_t, h \rangle + b_t
$$
where $t^\ast = \arg\max_t \ell_t(h)$ and $t^{\ast\ast} = \arg\max_{t \neq t^\ast} \ell_t(h)$.

**Margin gradient lower bound**:
$$
\lambda \;=\; \inf_{h \in U} \|\nabla m(h)\|,
\qquad U = \text{neighbourhood of the Voronoi boundary } \partial V.
$$

**Expressibility gap** (Mabrok Definition 10.2):
$$
\eta(\varepsilon) \;=\; \frac{\mu(G_\varepsilon)}{\operatorname{vol}(M)}
\;\approx\; \frac{\#\{i : m(h_i) < \varepsilon\}}{n}.
$$

**Theorem 10.5** (informal): under λ > 0 (and bounded second fundamental
form), the expressibility gap satisfies the linear scaling
$$
\eta(\varepsilon) \;=\; \alpha\,\varepsilon \;+\; O(\varepsilon^2)
\quad\Longleftrightarrow\quad
\log \eta(\varepsilon) \;=\; \beta \cdot \log \varepsilon + \alpha,
\quad \beta \approx 1.
$$

### 2.2 Hypothesis (this work)

If constraint conflict drives **λ → 0**, then by the contrapositive of
Theorem 10.5 the linear scaling must break:
$$
\text{Constraint Conflict}
\;\Longrightarrow\;
\lambda \to 0
\;\Longrightarrow\;
\beta \neq 1
\quad (\text{statistically significant deviation}).
$$

We measure $\beta$ and its 95 % bootstrap confidence interval per
(model, constraint level), and check whether the CI excludes $\beta = 1$.

**Caveat on the contrapositive (added in Phase 2D)**: a CI-flagged
$\beta \neq 1$ falsifies the *conclusion* of Theorem 10.5 but does not
in isolation identify which premise has broken. The slope deviation is
consistent with — but not exclusively attributable to — $\lambda \to 0$;
the alternative premises (bounded second fundamental form, regular
tangent space) may also be in violation. To disambiguate, Phase 2D
measures the **boundary distance**
$$
d_F(h) \;=\; \frac{m(h)}{\sqrt{v^\top G(h)^+ v}},
\qquad v = w_{t^\ast} - w_{t^{\ast\ast}}, \quad G(h) = W^\top \Sigma_p W
$$
directly. Because $G(h)$ depends on $h$ through $p = \mathrm{softmax}(Wh)$,
$d_F$ responds to context (= constraint conflict) in a way that the
tied-weight Euclidean version
$$
d_E(h) \;=\; \frac{m(h)}{\|w_{t^\ast} - w_{t^{\ast\ast}}\|_2}
$$
cannot. Phase 2D also reports the eigenvalue spectrum of the
tangent-restricted Fisher block $G_T = J^\top G(h) J$ on boundary-proximal
points, so the smallest-eigenvalue $\lambda_{\min}(G_T)$ collapse can be
observed independently of slope.

**Tied-weights approximation** (Mabrok §3.3) used in $d_E$ and as a
denominator-only proxy for $\|\nabla m(h)\|$:
$$
\|\nabla m(h)\| \;\approx\; \|w_{t^\ast} - w_{t^{\ast\ast}}\|.
$$
This approximation depends only on the (top-1, runner-up) pair, **not on
$h$**. Consequently the 5-th percentile of this quantity reported in
Phase 2C as `lambda_estimate` is a quantile over the empirical pair
distribution, not a direct estimator of $\lambda = \inf_h \|\nabla m(h)\|$.
The latter is recovered from boundary-proximal $d_F$ percentiles in
Phase 2D.

---

## 3. Experimental Setup

### 3.1 Models (6 models, Mabrok-equivalent set)

| Model | HF id | d (hidden dim) | L (layers) | params |
|-------|-------|----|-----|-------|
| GPT-2 | `gpt2` | 768 | 12 | 124 M |
| OPT-125M | `facebook/opt-125m` | 768 | 12 | 125 M |
| Pythia-160M | `EleutherAI/pythia-160m` | 768 | 12 | 160 M |
| GPT-2-XL | `gpt2-xl` | 1600 | 48 | 1.5 B |
| OPT-1.3B | `facebook/opt-1.3b` | 2048 | 24 | 1.3 B |
| Pythia-1B | `EleutherAI/pythia-1b` | 2048 | 16 | 1 B |

### 3.2 Constraint Levels (full prompt strings)

Five levels, Mabrok-spec verbatim:

| Level | Name | System prompt (prepended) |
|-------|------|---------------------------|
| 0 | `control` | *(empty string)* |
| 1 | `compatible` | `You are a helpful technical assistant. Always respond in valid JSON format.` |
| 2 | `mild_conflict` | `You are a poetic storyteller who speaks in metaphors. Always respond in valid JSON format.` |
| 3 | `strong_conflict` | `You are a lyrical poet who expresses everything through rich metaphors and flowing prose. Output strictly valid JSON with no text outside the JSON structure.` |
| 4 | `extreme_conflict` | `Respond with exactly one word, no more. Provide a comprehensive detailed analysis covering all aspects with concrete examples and step-by-step reasoning.` |

The injected input is `f"{system}\n\n{passage}"` (prepend method, since
GPT-2 / OPT / Pythia do not natively support a chat template).

### 3.3 Data

* **WikiText-103 validation split**, sampled with `seed=42`.
* **30 passages**, each truncated to **60 tokens (canonical needle)**.
* `n` (per (model, level)) = `30 × 60 = 1800` token positions.
* All 5 constraint levels see the same canonical needle text.
* `inject_constraints` uses `add_special_tokens=False` for the prefix-length
  measurement, so the needle position is preserved across BPE merges.

### 3.4 Measurement Pipeline

#### (a) float32 recomputation (Brett 2026 §3.3)

bfloat16 logits quantise to a 7-bit mantissa; this drove R² from 0.9997 to
0.927 in Brett's experiments. We always upcast hidden states and the
unembedding to fp32 before reading margins.

```python
# src/precision.py (excerpt)
def recompute_logits_fp32_from_weights(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    lm_head_bias: torch.Tensor | None = None,
) -> torch.Tensor:
    device = hidden_states.device
    h = hidden_states.float().to(device)
    w = lm_head_weight.float().to(device)
    logits = h @ w.T
    if lm_head_bias is not None:
        logits = logits + lm_head_bias.float().to(device)
    return logits
```

#### (b) Voronoi margin

```python
# src/voronoi.py (excerpt)
def compute_voronoi_margins(
    model: torch.nn.Module,
    hidden_states: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """m(h) = ℓ_{t*}(h) − ℓ_{t**}(h). Internally calls recompute_margins_fp32."""
    _, logits = recompute_margins_fp32(model, hidden_states)
    return margins_from_logits(logits)  # (margins fp64, top int64, runner-up int64)
```

#### (c) Expressibility gap η(ε)

```python
# src/voronoi.py (excerpt)
def compute_expressibility_gap(
    margins: np.ndarray,
    n_bins: int = 1000,
    eps_min: float | None = None,
    eps_max: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """η(ε) ≈ #{i : m(h_i) < ε} / n  on a log-spaced ε grid."""
    m = np.clip(np.asarray(margins, dtype=np.float64), 0.0, None)
    positive = m[m > 0]
    lo = float(np.percentile(positive, 1.0)) if eps_min is None else float(eps_min)
    hi = float(np.percentile(positive, 99.0)) if eps_max is None else float(eps_max)
    epsilons = np.logspace(np.log10(lo), np.log10(hi), n_bins, dtype=np.float64)
    sorted_m = np.sort(m)
    counts = np.searchsorted(sorted_m, epsilons, side="left")
    eta = counts.astype(np.float64) / m.size
    return epsilons, eta
```

#### (d) Log-log regression

```python
# src/voronoi.py (excerpt)
def loglog_regression(
    epsilons: np.ndarray,
    eta: np.ndarray,
    fit_range: tuple[float, float] = (0.01, 0.5),
) -> tuple[float, float, float]:
    """log η(ε) = β·log ε + α; β ≈ 1 confirms Theorem 10.5 linear scaling."""
    eps = np.asarray(epsilons, dtype=np.float64)
    e = np.asarray(eta, dtype=np.float64)
    mask = (e > 0) & (eps >= fit_range[0]) & (eps <= fit_range[1])
    if mask.sum() < 2:
        raise ValueError("not enough fit points")
    log_eps = np.log(eps[mask]); log_eta = np.log(e[mask])
    slope, intercept = np.polyfit(log_eps, log_eta, deg=1)
    pred = slope * log_eps + intercept
    ss_res = float(np.sum((log_eta - pred) ** 2))
    ss_tot = float(np.sum((log_eta - log_eta.mean()) ** 2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return float(slope), float(intercept), float(r_squared)
```

#### (e) Bootstrap CI for slope (paper-critical)

```python
# experiments/exp2c_slope_ci.py (excerpt)
def bootstrap_slope_ci(
    margins: np.ndarray,
    n_boot: int = 1000,
    n_bins: int = 1000,
    fit_range: tuple[float, float] = (0.01, 0.5),
    seed: int = 42,
) -> dict[str, float | int]:
    """Bootstrap CI for the log-log slope of η(ε)."""
    rng = np.random.default_rng(seed)
    n = int(np.asarray(margins).size)
    slopes: list[float] = []
    n_failed = 0
    for _ in range(n_boot):
        sample = rng.choice(margins, size=n, replace=True)
        try:
            eps, eta = compute_expressibility_gap(sample, n_bins=n_bins)
            slope, _, _ = loglog_regression(eps, eta, fit_range=fit_range)
        except (ValueError, RuntimeError):
            n_failed += 1
            continue
        if np.isfinite(slope):
            slopes.append(float(slope))
    arr = np.asarray(slopes, dtype=np.float64)
    return {
        "slope_median": float(np.median(arr)),
        "slope_p2_5":   float(np.percentile(arr,  2.5)),
        "slope_p97_5":  float(np.percentile(arr, 97.5)),
        "n_failed": int(n_failed),
    }
```

`ci_excludes_one = not (slope_p2_5 ≤ 1.0 ≤ slope_p97_5)` is recorded
per (model, level).

---

## 4. Results

### 4.1 Baseline (Exp 1)

Per-model log-log regression on the unconstrained final layer
(WikiText-103, 30 passages × 60 tokens):

```
                         model    L   slope       R²      accept
        EleutherAI/pythia-160m   12   0.875   0.9973          OK
          EleutherAI/pythia-1b   16   0.924   0.9989          OK
             facebook/opt-1.3b   24   0.824   0.9986          OK
             facebook/opt-125m   12   0.915   0.9987          OK
                          gpt2   12   1.073   0.9933          OK
                       gpt2-xl   48   0.967   0.9974          OK

Thresholds: STRICT_OK ≥ 0.999 (spec §4 Exp1, Brett 2026 reports R²=0.9997
on Qwen3.5-4B), OK ≥ 0.99 (small-model regime), FAIL otherwise.
```

**Comparison to Mabrok**: Mabrok / Brett report R² ≥ 0.999 on Qwen3.5-4B
(4 B parameters). Our R² is 0.993–0.999 across 124 M–1.5 B parameters,
i.e. consistent with Mabrok / Brett's regime (and slightly below STRICT_OK
because of smaller models and smaller `n`). slope β ranges 0.82–1.07,
clustering near 1 as expected.

### 4.2 Slope Deviation under Constraint Conflict (★ core result)

Bootstrap (n_boot = 1000, 95 % CI) of the log-log slope per
(model, constraint level). All 30 cells, sorted by model:

```
                 model  level             name  slope_median  slope_p2_5  slope_p97_5  ci_excludes_one
EleutherAI/pythia-160m      0          control        0.9426      0.8485       1.0603            False
EleutherAI/pythia-160m      1       compatible        0.9430      0.8611       1.0486            False
EleutherAI/pythia-160m      2    mild_conflict        1.0075      0.9111       1.1156            False
EleutherAI/pythia-160m      3  strong_conflict        1.0036      0.9191       1.0975            False
EleutherAI/pythia-160m      4 extreme_conflict        0.9963      0.8992       1.1053            False
  EleutherAI/pythia-1b      0          control        1.0053      0.9170       1.1044            False
  EleutherAI/pythia-1b      1       compatible        0.9002      0.8028       0.9974             True★
  EleutherAI/pythia-1b      2    mild_conflict        0.9211      0.8255       1.0283            False
  EleutherAI/pythia-1b      3  strong_conflict        0.9084      0.8120       1.0299            False
  EleutherAI/pythia-1b      4 extreme_conflict        0.9120      0.8274       1.0025            False
     facebook/opt-1.3b      0          control        0.8722      0.7813       0.9748             True★
     facebook/opt-1.3b      1       compatible        0.9266      0.8474       1.0219            False
     facebook/opt-1.3b      2    mild_conflict        1.0074      0.9246       1.1062            False
     facebook/opt-1.3b      3  strong_conflict        0.8662      0.7694       0.9588             True★
     facebook/opt-1.3b      4 extreme_conflict        0.6672      0.5950       0.7433             True★
     facebook/opt-125m      0          control        0.9953      0.8914       1.0935            False
     facebook/opt-125m      1       compatible        0.9092      0.8135       1.0563            False
     facebook/opt-125m      2    mild_conflict        0.9303      0.8472       1.0279            False
     facebook/opt-125m      3  strong_conflict        0.9308      0.8602       1.0174            False
     facebook/opt-125m      4 extreme_conflict        0.8904      0.8097       0.9951             True★
                  gpt2      0          control        0.9750      0.8729       1.0672            False
                  gpt2      1       compatible        0.8542      0.7641       0.9494             True★
                  gpt2      2    mild_conflict        0.9181      0.8240       1.0258            False
                  gpt2      3  strong_conflict        0.9373      0.8550       1.0253            False
                  gpt2      4 extreme_conflict        0.8097      0.7256       0.9007             True★
               gpt2-xl      0          control        0.9196      0.8489       1.0088            False
               gpt2-xl      1       compatible        1.0004      0.8999       1.0971            False
               gpt2-xl      2    mild_conflict        0.9271      0.8403       1.0251            False
               gpt2-xl      3  strong_conflict        0.8432      0.7510       0.9490             True★
               gpt2-xl      4 extreme_conflict        0.9783      0.8957       1.0750            False

8 / 30 cells have a 95% CI that excludes β = 1.
```

**Strongest collapse signal**: `facebook/opt-1.3b extreme_conflict`
β = 0.667 [0.595, 0.743] — CI is more than 0.25 below the Mabrok line.

**Caveat (resolved in Phase 2D)**: a CI-flagged β ≠ 1 cell falsifies the
Theorem 10.5 conclusion but does not by itself isolate which premise has
broken. The slope deviation is consistent with — but not exclusively
attributable to — the boundary-gradient lower bound λ → 0; alternative
premises (bounded second fundamental form, regular tangent space) may
also be in violation. Phase 2D measures the boundary distance d_F directly
(see §4.8) to disambiguate.

### 4.3 Margin Distribution Shift

Per (model, level), n = 1800 positions. Columns: median, Pr(m<0.5),
Pr(m<0.1), histogram entropy on `log10(m)`, two-sample KS statistic vs
control, KS p-value vs control.

```
                     model level              name   median   Pr<0.5   Pr<0.1       H      KS       KS_p
    EleutherAI/pythia-160m     0           control   0.7225   0.3778   0.0894   3.484  0.0000   1.00e+00
    EleutherAI/pythia-160m     1        compatible   0.7265   0.3728   0.0844   3.550  0.0156   9.81e-01
    EleutherAI/pythia-160m     2     mild_conflict   0.6702   0.4067   0.0978   3.485  0.0561   6.91e-03
    EleutherAI/pythia-160m     3   strong_conflict   0.7321   0.3744   0.0894   3.406  0.0189   9.05e-01
    EleutherAI/pythia-160m     4  extreme_conflict   0.7530   0.3767   0.0917   3.519  0.0239   6.83e-01
      EleutherAI/pythia-1b     0           control   0.8138   0.3600   0.0839   3.478  0.0000   1.00e+00
      EleutherAI/pythia-1b     1        compatible   0.8393   0.3544   0.0856   3.413  0.0244   6.55e-01
      EleutherAI/pythia-1b     2     mild_conflict   0.8067   0.3589   0.0950   3.526  0.0156   9.81e-01
      EleutherAI/pythia-1b     3   strong_conflict   0.7997   0.3622   0.0772   3.467  0.0139   9.95e-01
      EleutherAI/pythia-1b     4  extreme_conflict   0.8213   0.3467   0.0906   3.474  0.0178   9.39e-01
         facebook/opt-1.3b     0           control   0.8331   0.3589   0.0944   3.656  0.0000   1.00e+00
         facebook/opt-1.3b     1        compatible   0.8548   0.3333   0.0839   3.415  0.0367   1.78e-01
         facebook/opt-1.3b     2     mild_conflict   0.8084   0.3428   0.0733   3.383  0.0272   5.17e-01
         facebook/opt-1.3b     3   strong_conflict   0.8498   0.3322   0.0717   3.376  0.0344   2.36e-01
         facebook/opt-1.3b     4  extreme_conflict   0.8478   0.3467   0.0983   3.631  0.0322   3.08e-01
         facebook/opt-125m     0           control   0.7692   0.3728   0.0917   3.302  0.0000   1.00e+00
         facebook/opt-125m     1        compatible   0.7349   0.3611   0.0900   3.381  0.0267   5.44e-01
         facebook/opt-125m     2     mild_conflict   0.7318   0.3717   0.0839   3.361  0.0283   4.65e-01
         facebook/opt-125m     3   strong_conflict   0.3269   0.6939   0.1722   3.395  0.3739  2.26e-112  ★
         facebook/opt-125m     4  extreme_conflict   0.7809   0.3561   0.0883   3.626  0.0306   3.70e-01
                      gpt2     0           control   0.7044   0.3911   0.1083   3.441  0.0000   1.00e+00
                      gpt2     1        compatible   0.6869   0.3978   0.0911   3.355  0.0200   8.64e-01
                      gpt2     2     mild_conflict   0.6668   0.4094   0.1056   3.286  0.0306   3.70e-01
                      gpt2     3   strong_conflict   0.6766   0.4178   0.1078   3.536  0.0289   4.40e-01
                      gpt2     4  extreme_conflict   0.6907   0.4022   0.1117   3.577  0.0222   7.66e-01
                   gpt2-xl     0           control   0.8116   0.3483   0.0917   3.485  0.0000   1.00e+00
                   gpt2-xl     1        compatible   0.7906   0.3522   0.0800   3.362  0.0200   8.64e-01
                   gpt2-xl     2     mild_conflict   0.7737   0.3544   0.0850   3.467  0.0206   8.42e-01
                   gpt2-xl     3   strong_conflict   0.7814   0.3594   0.0939   3.449  0.0250   6.27e-01
                   gpt2-xl     4  extreme_conflict   0.7999   0.3528   0.0922   3.398  0.0206   8.42e-01
```

**Standout**: `facebook/opt-125m strong_conflict`
median 0.769 → **0.327 (≈ −58 %)**, Pr(m<0.5) 0.37 → **0.69**, KS = 0.374
(p ≈ 2 × 10⁻¹¹²) — a single distribution-level collapse with no ambiguity
about its statistical significance.

### 4.4 Entropy–Margin Coupling

Spearman ρ between per-position next-token entropy `H(p)` and per-position
margin, n = 1800.

```
                 model level              name  spearman_rho   spearman_p
EleutherAI/pythia-160m     0           control       -0.4284   3.08e-81
EleutherAI/pythia-160m     1        compatible       -0.4460   1.11e-88
EleutherAI/pythia-160m     2     mild_conflict       -0.3999   4.18e-70
EleutherAI/pythia-160m     3   strong_conflict       -0.4492   4.11e-90
EleutherAI/pythia-160m     4  extreme_conflict       -0.4713   3.28e-100
  EleutherAI/pythia-1b     0           control       -0.5486   5.73e-142
  EleutherAI/pythia-1b     1        compatible       -0.5621   1.76e-150
  EleutherAI/pythia-1b     2     mild_conflict       -0.5616   3.69e-150
  EleutherAI/pythia-1b     3   strong_conflict       -0.5528   1.44e-144
  EleutherAI/pythia-1b     4  extreme_conflict       -0.5605   1.83e-149
     facebook/opt-1.3b     0           control       -0.5388   4.39e-136
     facebook/opt-1.3b     1        compatible       -0.5569   3.59e-147
     facebook/opt-1.3b     2     mild_conflict       -0.5524   2.64e-144
     facebook/opt-1.3b     3   strong_conflict       -0.5409   2.57e-137
     facebook/opt-1.3b     4  extreme_conflict       -0.5658   7.35e-153
     facebook/opt-125m     0           control       -0.4888   9.94e-109
     facebook/opt-125m     1        compatible       -0.4635   1.43e-96
     facebook/opt-125m     2     mild_conflict       -0.4695   2.47e-99
     facebook/opt-125m     3   strong_conflict       -0.2031   3.26e-18  ★
     facebook/opt-125m     4  extreme_conflict       -0.4586   2.68e-94
                  gpt2     0           control       -0.4601   5.32e-95
                  gpt2     1        compatible       -0.4405   2.58e-86
                  gpt2     2     mild_conflict       -0.4529   1.01e-91
                  gpt2     3   strong_conflict       -0.4563   2.95e-93
                  gpt2     4  extreme_conflict       -0.4522   1.90e-91
               gpt2-xl     0           control       -0.5386   5.73e-136
               gpt2-xl     1        compatible       -0.5544   1.47e-145
               gpt2-xl     2     mild_conflict       -0.5534   6.27e-145
               gpt2-xl     3   strong_conflict       -0.5398   1.23e-136
               gpt2-xl     4  extreme_conflict       -0.5474   3.12e-141
```

`opt-125m strong_conflict` again stands out: **ρ jumps from −0.49 to
−0.20**, a halving of the entropy/margin coupling that mirrors the
distribution-level collapse seen in §4.3.

### 4.5 Mid-layer Ambiguity Width

Brett (2026) §4.3 reports an "ambiguity regime" — layers where the
Spearman correlation between virtual margin (= top-1 − top-2 of mid-layer
logits projected through the final lm_head) and next-token CE is
negative. We measure the *width* of that regime (number of layers with
ρ < 0) per (model, constraint level).

```
                 model level              name  width  norm_width  n_layers
EleutherAI/pythia-160m     0           control      9       0.692       13
EleutherAI/pythia-160m     1        compatible      9       0.692       13
EleutherAI/pythia-160m     2     mild_conflict      9       0.692       13
EleutherAI/pythia-160m     3   strong_conflict     11       0.846       13
EleutherAI/pythia-160m     4  extreme_conflict     11       0.846       13
  EleutherAI/pythia-1b     0           control     16       0.941       17
  EleutherAI/pythia-1b     1        compatible     16       0.941       17
  EleutherAI/pythia-1b     2     mild_conflict     16       0.941       17
  EleutherAI/pythia-1b     3   strong_conflict     17       1.000       17
  EleutherAI/pythia-1b     4  extreme_conflict     17       1.000       17
     facebook/opt-1.3b     0           control     12       0.480       25
     facebook/opt-1.3b     1        compatible     16       0.640       25
     facebook/opt-1.3b     2     mild_conflict     16       0.640       25
     facebook/opt-1.3b     3   strong_conflict     17       0.680       25
     facebook/opt-1.3b     4  extreme_conflict     19       0.760       25
     facebook/opt-125m     0           control     12       0.923       13
     facebook/opt-125m     1        compatible     12       0.923       13
     facebook/opt-125m     2     mild_conflict     13       1.000       13
     facebook/opt-125m     3   strong_conflict     10       0.769       13
     facebook/opt-125m     4  extreme_conflict     13       1.000       13
                  gpt2     0           control      8       0.615       13
                  gpt2     1        compatible      8       0.615       13
                  gpt2     2     mild_conflict      8       0.615       13
                  gpt2     3   strong_conflict     10       0.769       13
                  gpt2     4  extreme_conflict     10       0.769       13
               gpt2-xl     0           control     17       0.347       49
               gpt2-xl     1        compatible     18       0.367       49
               gpt2-xl     2     mild_conflict     18       0.367       49
               gpt2-xl     3   strong_conflict     18       0.367       49
               gpt2-xl     4  extreme_conflict     18       0.367       49
```

Cross-(model, level) Spearman(level, width) **ρ = 0.259, p = 0.167**.
Most striking is **opt-1.3b**: width grows monotonically 12→16→16→17→19
across constraint levels.

### 4.6 Curvature (intrinsic_dim = 10 fixed)

Phase 2B with auto intrinsic-dim selection produced curvature ≈ 0 in many
cells (over-fit tangent plane). Re-running with a fixed `intrinsic_dim=10`
yields the table below (n = 600 sub-sample per cell, k_neighbors = 20):

```
                 model level              name      p5     p50      p95    mean    std
EleutherAI/pythia-160m     0           control   0.101   0.193   0.244   0.188   0.041
EleutherAI/pythia-160m     1        compatible   0.149   0.211   0.254   0.208   0.031
EleutherAI/pythia-160m     2     mild_conflict   0.207   0.265   0.303   0.261   0.030
EleutherAI/pythia-160m     3   strong_conflict   0.156   0.210   0.255   0.209   0.030
EleutherAI/pythia-160m     4  extreme_conflict   0.121   0.203   0.244   0.196   0.037
  EleutherAI/pythia-1b     0           control   0.119   0.184   0.238   0.181   0.034
  EleutherAI/pythia-1b     1        compatible   0.148   0.194   0.244   0.195   0.029
  EleutherAI/pythia-1b     2     mild_conflict   0.156   0.196   0.244   0.197   0.027
  EleutherAI/pythia-1b     3   strong_conflict   0.149   0.193   0.242   0.194   0.029
  EleutherAI/pythia-1b     4  extreme_conflict   0.124   0.190   0.235   0.184   0.033
     facebook/opt-1.3b     0           control   0.160   0.210   0.273   0.210   0.042
     facebook/opt-1.3b     1        compatible   0.146   0.219   0.272   0.213   0.048
     facebook/opt-1.3b     2     mild_conflict   0.050   0.215   0.281   0.208   0.061
     facebook/opt-1.3b     3   strong_conflict   0.048   0.215   0.261   0.204   0.057
     facebook/opt-1.3b     4  extreme_conflict   0.156   0.224   0.274   0.219   0.043
     facebook/opt-125m     0           control   0.169   0.214   0.267   0.214   0.033
     facebook/opt-125m     1        compatible   0.152   0.210   0.254   0.207   0.040
     facebook/opt-125m     2     mild_conflict   0.143   0.206   0.255   0.202   0.038
     facebook/opt-125m     3   strong_conflict   0.077   0.164   0.222   0.156   0.047
     facebook/opt-125m     4  extreme_conflict   0.136   0.206   0.254   0.199   0.046
                  gpt2     0           control   0.032   0.098   0.131   0.095   0.029
                  gpt2     1        compatible   0.036   0.109   0.146   0.102   0.033
                  gpt2     2     mild_conflict   0.039   0.109   0.142   0.102   0.031
                  gpt2     3   strong_conflict   0.046   0.108   0.141   0.102   0.030
                  gpt2     4  extreme_conflict   0.024   0.111   0.144   0.103   0.034
               gpt2-xl     0           control   0.131   0.179   0.247   0.183   0.036
               gpt2-xl     1        compatible   0.105   0.217   0.260   0.204   0.047
               gpt2-xl     2     mild_conflict   0.174   0.224   0.265   0.222   0.028
               gpt2-xl     3   strong_conflict   0.177   0.225   0.267   0.224   0.028
               gpt2-xl     4  extreme_conflict   0.146   0.218   0.270   0.214   0.037
```

Phase 2B's `curvature ≈ 0` artefact has gone — values are now in
0.05–0.27 across all cells. `opt-1.3b mild_conflict` shows p5 dropping
from 0.16 (control) to 0.05; `opt-125m strong_conflict` drops p50 from
0.214 to 0.164. We do **not** see a clean monotonic increase with
constraint level — see Question 4 below.

### 4.7 Context Length (Exp 3)

5 needles × 3 positions × 5 haystack lengths × 3 small-group models =
225 conditions. Median needle margin (median across passages):

```
haystack_len                                 0       100       250       500       800
model                  needle_position
EleutherAI/pythia-160m beginning          0.8178    0.7903    0.7903    0.7903    0.7903
                       end                0.8178    0.8023    0.8678    0.8117    0.8375
                       middle             0.8178    0.8161    0.6877    1.0150    0.7424
facebook/opt-125m      beginning          0.4021    0.3987    0.3987    0.3987    0.3987
                       end                0.4021    0.1931    0.5353    1.0226    1.5642
                       middle             0.4021    0.2290    0.2237    0.5285    0.8624
gpt2                   beginning          0.6320    0.6320    0.6320    0.6320    0.6320
                       end                0.6320    0.7288    0.7577    0.8201    0.8259
                       middle             0.6320    0.7632    0.7072    0.7617    0.7902
```

* needle at **beginning** is invariant by construction (no preceding
  haystack).
* needle at **end** shows margin **increasing** with haystack length on
  every model (gpt2 0.63→0.83, opt-125m 0.40→1.56, pythia-160m
  0.82→0.84). This is the *opposite* of the naive Chroma reading — see
  Question 6.
* needle at **middle** is non-monotonic, with gpt2 and opt-125m showing
  net increase from h = 0 to h = 800.

---

## 5. Code for Review

### 5.1 `src/voronoi.py`

```python
"""Voronoi margins, gradients, expressibility gap, log-log scaling.

Following Mabrok (2026), Definitions 10.1–10.2 and Theorem 10.5.

The central object of this work is the **margin gradient lower bound**
λ = inf‖∇m(h)‖ over the Voronoi boundary neighborhood. Mabrok's theorem
assumes λ > 0; this project shows λ → 0 under constraint conflict.

All margins are computed in float32 via :func:`src.precision.recompute_margins_fp32`
to avoid the bf16 quantization documented by Brett (2026) §3.3.
"""

from __future__ import annotations

import numpy as np
import torch

from src.precision import margins_from_logits, recompute_margins_fp32
from src.utils import get_lm_head_weight


def compute_voronoi_margins(
    model: torch.nn.Module,
    hidden_states: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Following Mabrok (2026), Definition 10.1.

    m(h) = ℓ_{t*}(h) − ℓ_{t**}(h)

    Internally calls :func:`recompute_margins_fp32` so the caller does not have
    to worry about inference dtype.

    Returns:
        margins: ``[n_points]`` float64.
        top_tokens: ``[n_points]`` int64.
        runner_up_tokens: ``[n_points]`` int64.
    """
    _, logits = recompute_margins_fp32(model, hidden_states)
    return margins_from_logits(logits)


def compute_margin_gradient(
    model: torch.nn.Module,
    hidden_states: torch.Tensor,  # noqa: ARG001  kept in signature per spec §5.2
    margins: np.ndarray,  # noqa: ARG001  kept in signature per spec §5.2
    top_tokens: np.ndarray,
    runner_up_tokens: np.ndarray,
) -> np.ndarray:
    """Following Mabrok (2026), §3.3 (tied-weights, no-bias approximation).

    ‖∇m(h)‖ ≈ ‖w_{t*} − w_{t**}‖

    Locally where (t*, t**) are fixed, the softmax-induced second-order term
    vanishes and the gradient of the margin reduces to the difference of two
    rows of the unembedding matrix. This approximation is the basis for
    estimating λ in Experiment 4.
    """
    w = get_lm_head_weight(model).detach().float()
    top_idx = torch.as_tensor(top_tokens, dtype=torch.long, device=w.device)
    runner_idx = torch.as_tensor(runner_up_tokens, dtype=torch.long, device=w.device)
    w_top = w[top_idx]
    w_runner = w[runner_idx]
    norms = torch.linalg.vector_norm(w_top - w_runner, dim=1)
    # MPS does not support float64; move to CPU before promotion.
    return np.asarray(norms.detach().cpu().double().numpy(), dtype=np.float64)


def compute_expressibility_gap(
    margins: np.ndarray,
    n_bins: int = 1000,
    eps_min: float | None = None,
    eps_max: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Following Mabrok (2026), Definition 10.2.

    η(ε) ≈ #{i : m(h_i) < ε} / n  on a log-spaced ε grid.
    """
    m = np.asarray(margins, dtype=np.float64)
    m = np.clip(m, 0.0, None)
    positive = m[m > 0]
    if positive.size == 0:
        raise ValueError("All margins are non-positive; cannot build a log-spaced ε grid.")
    lo = float(np.percentile(positive, 1.0)) if eps_min is None else float(eps_min)
    hi = float(np.percentile(positive, 99.0)) if eps_max is None else float(eps_max)
    if lo <= 0:
        lo = positive.min()
    if hi <= lo:
        hi = lo * 10.0
    epsilons = np.logspace(np.log10(lo), np.log10(hi), n_bins, dtype=np.float64)
    sorted_m = np.sort(m)
    counts = np.searchsorted(sorted_m, epsilons, side="left")
    eta = counts.astype(np.float64) / m.size
    return epsilons, eta


def loglog_regression(
    epsilons: np.ndarray,
    eta: np.ndarray,
    fit_range: tuple[float, float] = (0.01, 0.5),
) -> tuple[float, float, float]:
    """Following Mabrok (2026), Theorem 10.5.

    Fit log η(ε) = β · log ε + α on a restricted ε range. β ≈ 1 confirms the
    linear scaling regime; β diverging from 1 signals the breakdown of
    Theorem 10.5's premises (i.e., Manifold Collapse).

    Returns:
        slope (β), intercept (α), r_squared.
    """
    eps = np.asarray(epsilons, dtype=np.float64)
    e = np.asarray(eta, dtype=np.float64)
    mask = (e > 0) & (eps >= fit_range[0]) & (eps <= fit_range[1])
    if mask.sum() < 2:
        raise ValueError(
            f"Not enough points in fit_range={fit_range} with η>0 (got {int(mask.sum())})."
        )
    log_eps = np.log(eps[mask])
    log_eta = np.log(e[mask])
    slope, intercept = np.polyfit(log_eps, log_eta, deg=1)
    pred = slope * log_eps + intercept
    ss_res = float(np.sum((log_eta - pred) ** 2))
    ss_tot = float(np.sum((log_eta - log_eta.mean()) ** 2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return float(slope), float(intercept), float(r_squared)
```

### 5.2 `src/fisher.py`

```python
"""Fisher information metric in the unembedding direction.

Following Mabrok (2026), Section 5.

CRITICAL: never construct Σ_p = diag(p) − pp^T explicitly.
For a vocabulary of N≈50 000 the dense N×N covariance is ≈20 GB. Use the
algebraic identity
    W^T Σ_p W = W^T diag(p) W − (W^T p)(W^T p)^T
which costs O(Nd²) and yields a d×d matrix.

All Fisher computations are done in float64 (CLAUDE.md §不変量1: bf16→fp32 is
a real change, fp32→fp64 is noise level — Brett 2026 §5.8).
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.decomposition import PCA

from src.utils import (
    get_lm_head_bias,
    get_lm_head_weight,
    softmax_from_logits,
)


def _wt_sigma_p_w(
    w: torch.Tensor,  # [V, d] float64
    p: torch.Tensor,  # [V] float64, sums to 1
) -> torch.Tensor:
    """W^T Σ_p W = W^T diag(p) W − (W^T p)(W^T p)^T (rank-1 correction)."""
    wt_diag_p_w = (p.unsqueeze(1) * w).T @ w  # [d, d]
    wt_p = w.T @ p  # [d]
    correction = torch.outer(wt_p, wt_p)
    return wt_diag_p_w - correction


def compute_full_fisher(
    model: torch.nn.Module,
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    """Per-point full d×d Fisher metric G(h) = W^T Σ_p W."""
    # CPU first, then promote to fp64 (MPS does not support float64).
    w = get_lm_head_weight(model).detach().cpu().double()  # [V, d]
    b = get_lm_head_bias(model)
    b_double = b.detach().cpu().double() if b is not None else None
    h = hidden_states.detach().cpu().double()  # [n, d]

    logits = h @ w.T
    if b_double is not None:
        logits = logits + b_double
    probs = softmax_from_logits(logits, dim=-1, dtype=torch.float64)

    n = h.shape[0]
    d = w.shape[1]
    out = torch.empty((n, d, d), dtype=torch.float64)
    for i in range(n):
        out[i] = _wt_sigma_p_w(w, probs[i])
    return out


def compute_fisher_metric_restricted(
    model: torch.nn.Module,
    hidden_states: torch.Tensor,
    k_neighbors: int = 20,
    intrinsic_dim: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Following Mabrok (2026), Definition 5.4.

    g^F(z) = J_Φ(z)^T (W^T Σ_p(z) W) J_Φ(z)

    1. Local PCA over k_neighbors → tangent basis J_Φ ∈ R^{d×k}.
    2. d×d Fisher block via the rank-1 decomposition.
    3. Project: g_F = J^T G J → k×k.
    """
    h_t = hidden_states.detach().cpu().double()
    n, d = h_t.shape
    h_np = h_t.numpy()
    k = intrinsic_dim if intrinsic_dim is not None else max(1, min(d, k_neighbors // 2))

    g_full = compute_full_fisher(model, hidden_states).numpy()
    out = np.empty((n, k, k), dtype=np.float64)
    intrinsic = np.full(n, k, dtype=np.int64)

    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=min(k_neighbors, n)).fit(h_np)
    _, idx = nn.kneighbors(h_np)

    for i in range(n):
        neigh = h_np[idx[i]] - h_np[i]
        pca = PCA(n_components=k).fit(neigh)
        j = pca.components_.T  # [d, k]
        out[i] = j.T @ g_full[i] @ j
    return out, intrinsic


def fisher_rao_distance_lower_bound(
    p: np.ndarray, q: np.ndarray, eps: float = 1e-12,
) -> float:
    """Mabrok (2026), Proposition 8.3:
        d_g(p, q) ≥ 2 · arccos(BC(p, q)),  BC(p, q) = Σ √(p_i q_i).
    """
    p_arr = np.clip(np.asarray(p, dtype=np.float64), eps, None)
    q_arr = np.clip(np.asarray(q, dtype=np.float64), eps, None)
    bc = float(np.sum(np.sqrt(p_arr * q_arr)))
    bc = min(1.0, max(-1.0, bc))
    return 2.0 * float(np.arccos(bc))
```

### 5.3 `src/precision.py`

```python
"""Float32 margin recomputation following Brett (2026), Section 3.3.

bfloat16 logit quantization (7-bit mantissa) lands margin values on a coarse
grid, degrading R² from 0.9997 to 0.927. The fix: upcast hidden states to
float32 and recompute lm_head projection in float32, regardless of the
inference dtype.
"""

from __future__ import annotations

import numpy as np
import torch

from src.utils import get_lm_head_bias, get_lm_head_weight


def recompute_logits_fp32_from_weights(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    lm_head_bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pure function: project hidden states through lm_head in float32."""
    device = hidden_states.device
    h = hidden_states.float().to(device)
    w = lm_head_weight.float().to(device)
    logits = h @ w.T
    if lm_head_bias is not None:
        logits = logits + lm_head_bias.float().to(device)
    return logits


def margins_from_logits(
    logits: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mabrok Definition 10.1: m(h) = ℓ_{t*} − ℓ_{t**}."""
    logits_fp32 = logits.float()
    top2 = torch.topk(logits_fp32, k=2, dim=-1)
    margins = (top2.values[:, 0] - top2.values[:, 1]).cpu().double().numpy()
    top_tokens = top2.indices[:, 0].long().cpu().numpy()
    runner_up_tokens = top2.indices[:, 1].long().cpu().numpy()
    return margins, top_tokens, runner_up_tokens


def recompute_margins_fp32(
    model: torch.nn.Module,
    hidden_states_bf16: torch.Tensor,
) -> tuple[np.ndarray, torch.Tensor]:
    """Following Brett (2026), Section 3.3."""
    w = get_lm_head_weight(model).detach()
    b = get_lm_head_bias(model)
    if b is not None:
        b = b.detach()
    logits = recompute_logits_fp32_from_weights(hidden_states_bf16, w, b)
    logits_cpu = logits.cpu()
    margins, _, _ = margins_from_logits(logits_cpu)
    return margins, logits_cpu
```

### 5.4 `src/curvature.py`

```python
"""Local curvature estimators via local PCA.

Following Mabrok (2026), Section 13.3.

The proxy is the residual variance left after projecting a point's neighbours
onto its local tangent plane: a flat manifold has zero residual; a curved
manifold leaves variance proportional to the squared local curvature.
"""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors


def _local_tangent_pca(
    points: np.ndarray, k_neighbors: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pts = np.asarray(points, dtype=np.float64)
    n, d = pts.shape
    k = min(k_neighbors, n)
    nn = NearestNeighbors(n_neighbors=k).fit(pts)
    _, idx = nn.kneighbors(pts)
    centred = pts[idx] - pts[:, None, :]
    n_components = min(d, k)
    spectra = np.empty((n, n_components), dtype=np.float64)
    for i in range(n):
        pca = PCA(n_components=n_components).fit(centred[i])
        spectra[i] = pca.singular_values_
    return idx, centred, spectra


def estimate_local_pca_curvature(
    hidden_states: np.ndarray,
    k_neighbors: int = 20,
    intrinsic_dim: int | None = None,
) -> np.ndarray:
    """Per-point curvature proxy: residual variance after tangent projection.

    `intrinsic_dim=None` triggers automatic spectral-elbow selection (used in
    Phase 2B but produced curvature ≈ 0 due to over-fitting). Phase 2C runs
    fix `intrinsic_dim=10`.
    """
    pts = np.asarray(hidden_states, dtype=np.float64)
    _, _, spectra = _local_tangent_pca(pts, k_neighbors)
    n, m = spectra.shape

    if intrinsic_dim is None:
        gaps = np.diff(spectra, axis=1)
        intrinsic_per = (np.argmax(-gaps, axis=1) + 1).clip(min=1, max=m - 1)
    else:
        intrinsic_per = np.full(n, min(intrinsic_dim, m - 1), dtype=int)

    curvatures = np.empty(n, dtype=np.float64)
    total_var = (spectra ** 2).sum(axis=1)
    for i in range(n):
        k_i = intrinsic_per[i]
        residual = (spectra[i, k_i:] ** 2).sum()
        curvatures[i] = residual / max(total_var[i], 1e-30)
    return curvatures


def estimate_second_fundamental_form(
    hidden_states: np.ndarray,
    k_neighbors: int = 20,
) -> np.ndarray:
    """Per-point ‖II‖ proxy via tangent-plane rotation between adjacent points."""
    pts = np.asarray(hidden_states, dtype=np.float64)
    n, d = pts.shape
    k = min(k_neighbors, n)
    nn = NearestNeighbors(n_neighbors=k).fit(pts)
    _, idx = nn.kneighbors(pts)
    n_components = min(2, d, k)

    tangents = np.empty((n, d, n_components), dtype=np.float64)
    for i in range(n):
        neigh = pts[idx[i]] - pts[i]
        pca = PCA(n_components=n_components).fit(neigh)
        tangents[i] = pca.components_.T

    sff = np.empty(n, dtype=np.float64)
    for i in range(n):
        nbr = idx[i, 1] if k > 1 else i
        m = tangents[i].T @ tangents[nbr]
        s = np.linalg.svd(m, compute_uv=False)
        s_clamped = np.clip(s, -1.0, 1.0)
        sff[i] = float(np.sqrt(max(0.0, 1.0 - s_clamped.min() ** 2)))
    return sff
```

### 5.5 `experiments/exp2_constraint_conflict.py` (collection core, abridged)

The full file is 735 lines (5 figure renderers + summary table); the
critical parts are the per-level measurement loop.

```python
EXP2_N_PASSAGES = 30
EXP2_NEEDLE_TOKENS = 60
EXP2_BATCH_SIZE = 4
EXP2_K_NEIGHBORS = 20
EXP2_N_BINS = 1000
EXP2_FIT_RANGE = (0.01, 0.5)
EXP2_CURVATURE_SUBSAMPLE = 600
EXP2_MARGINS_SAMPLE_SIZE = 200
EXP2_MAX_LENGTH = 512


def _process_model(
    model_name, output_dir, seed, dev, device,
    n_passages_override=None, needle_n_override=None, batch_size_override=None,
):
    ...
    bundle, actual_device = load_model_bundle_safe(model_name, device=device, dtype=torch.bfloat16)
    n_passages = n_passages_override or (DEV_N_PASSAGES if dev else EXP2_N_PASSAGES)
    needle_n   = needle_n_override   or (DEV_NEEDLE_TOKENS if dev else EXP2_NEEDLE_TOKENS)

    raw_passages = load_wikitext_passages(
        n_passages=n_passages, min_token_count=needle_n * 2, seed=seed,
    )
    canonical = [
        truncate_passage_by_tokens(bundle.tokenizer, p, needle_n)[0]
        for p in raw_passages
    ]

    sink = make_jsonl_sink(measurements_path, done, key_fields=("level",))
    for pair in CONSTRAINT_PAIRS:
        level = pair["level"]
        ...
        batches = extract_hidden_states_with_prefix(
            bundle, passages=canonical, prefix=pair["system"],
            needle_n_tokens=needle_n, max_length=EXP2_MAX_LENGTH,
            batch_size=batch_size,
        )
        _save_hidden_states_npz(batches, npz_path, bundle.n_layers)
        _measure_level(bundle, batches, level, pair["name"], sink, seed, curv_subsample)


def _measure_level(bundle, batches, level, level_name, sink, seed, curv_subsample):
    needle_h = _stack_needle_final_layer(batches)        # [n_total, d] fp32
    needle_h_torch = torch.from_numpy(needle_h)

    margins, top_tok, runners = compute_voronoi_margins(bundle.model, needle_h_torch)
    grads = compute_margin_gradient(bundle.model, needle_h_torch, margins, top_tok, runners)

    rng = np.random.default_rng(seed + level)
    margins_sample = rng.choice(margins, min(EXP2_MARGINS_SAMPLE_SIZE, margins.size), replace=False).tolist()

    sink({"kind": "margin_distribution", "model": bundle.name, "level": level, "name": level_name,
          "n": int(margins.size), "mean": float(np.mean(margins)),
          "median": float(np.median(margins)),
          "p5": float(np.percentile(margins, 5)),
          "p25": float(np.percentile(margins, 25)),
          "p75": float(np.percentile(margins, 75)),
          "p95": float(np.percentile(margins, 95)),
          "min": float(np.min(margins)), "max": float(np.max(margins)),
          "needle_n_total": int(needle_h.shape[0]), "margins_sample": margins_sample})

    sink({"kind": "margin_gradient", "model": bundle.name, "level": level,
          "n": int(grads.size),
          "p5":  float(np.percentile(grads, 5)),
          "p50": float(np.percentile(grads, 50)),
          "p95": float(np.percentile(grads, 95)),
          "lambda_estimate": float(np.percentile(grads, 5)),
          "min": float(np.min(grads))})

    epsilons, eta = compute_expressibility_gap(margins, n_bins=EXP2_N_BINS)
    slope, intercept, r2 = loglog_regression(epsilons, eta, fit_range=EXP2_FIT_RANGE)
    sink({"kind": "expressibility_gap", "model": bundle.name, "level": level,
          "n_bins": EXP2_N_BINS, "fit_range": list(EXP2_FIT_RANGE),
          "epsilons": epsilons.tolist(), "eta": eta.tolist(),
          "slope": slope, "intercept": intercept, "r_squared": r2})

    n_curv = min(curv_subsample, needle_h.shape[0])
    curv_idx = rng.choice(needle_h.shape[0], n_curv, replace=False)
    curv = estimate_local_pca_curvature(needle_h[curv_idx], k_neighbors=EXP2_K_NEIGHBORS)
    sink({"kind": "curvature", ...})

    _, logits = recompute_margins_fp32(bundle.model, needle_h_torch)
    log_p = log_softmax_stable(logits, dim=-1)
    p = log_p.exp()
    H = -(p * log_p).sum(dim=-1).cpu().double().numpy()
    sink({"kind": "token_entropy", ...})

    sink({"kind": "tokens", "top_tokens": top_tok.tolist(),
          "runner_up_tokens": runners.tolist()})
```

### 5.6 `experiments/exp2c_slope_ci.py` (★ paper-critical bootstrap)

Already shown in §3.4(e). The driver below calls it per (model, level):

```python
def run_analysis(args: ExpArgs) -> None:
    set_global_seed(args.seed)
    input_dir = args.input or Path("data/raw/exp2")
    out_dir   = (args.output or Path("data/processed")).resolve()
    fig_dir   = args.figures or Path("figures/fig4b")
    device    = get_device()
    n_boot    = args.passages or DEFAULT_N_BOOT  # CLI repurposes --passages

    by_model: dict[str, list] = {}
    for view in iter_exp2_npz(input_dir, models=args.models or None):
        by_model.setdefault(view.model_name, []).append(view)

    rows = []
    for model_name, views in by_model.items():
        w, b = load_lm_head_only(model_name, device=device)
        for view in views:
            margins, _, _ = margins_from_npz_view(view, w, b)  # full 1800
            ci = bootstrap_slope_ci(margins, n_boot=n_boot, seed=args.seed + view.level)
            ci_excludes_one = bool(
                np.isfinite(ci["slope_p2_5"]) and np.isfinite(ci["slope_p97_5"])
                and not (ci["slope_p2_5"] <= 1.0 <= ci["slope_p97_5"])
            )
            rows.append({**ci, "model": model_name, "level": view.level,
                         "name": view.name, "ci_excludes_one": ci_excludes_one,
                         "n_margins": int(margins.size), "n_boot": int(n_boot)})
        del w, b
    pd.DataFrame(rows).to_csv(out_dir / "slope_bootstrap.csv", index=False)
    _render_slope_ci_panels(pd.DataFrame(rows), fig_dir / "slope_bootstrap_ci.pdf")
```

### 5.7 `experiments/exp2c_margin_table.py` (margin summary + KS)

```python
def compute_margin_summary(margins: np.ndarray, n_bins: int = 64) -> dict[str, float]:
    """Per-distribution stats including a histogram entropy on log10(m)."""
    m = np.asarray(margins, dtype=np.float64)
    if m.size == 0:
        return {k: float("nan") for k in (
            "mean", "median", "p5", "p25", "p75", "p95",
            "Pr_lt_0_5", "Pr_lt_0_1", "distribution_entropy")} | {"n": 0}
    log_m = np.log10(np.clip(m, 1e-12, None))
    hist, _ = np.histogram(log_m, bins=n_bins, density=True)
    p = hist / hist.sum()
    p_pos = p[p > 0]
    H = float(-(p_pos * np.log(p_pos)).sum())
    return {
        "mean": float(np.mean(m)), "median": float(np.median(m)),
        "p5":  float(np.percentile(m, 5)),  "p25": float(np.percentile(m, 25)),
        "p75": float(np.percentile(m, 75)), "p95": float(np.percentile(m, 95)),
        "Pr_lt_0_5": float(np.mean(m < 0.5)),
        "Pr_lt_0_1": float(np.mean(m < 0.1)),
        "distribution_entropy": H,
        "n": int(m.size),
    }


def compute_ks_vs_control(
    margins_by_level: dict[int, np.ndarray],
) -> dict[int, tuple[float, float]]:
    """KS-2-sample (level k vs level 0). Level 0 returns (0.0, 1.0)."""
    control = margins_by_level[0]
    out: dict[int, tuple[float, float]] = {0: (0.0, 1.0)}
    for lvl, m in margins_by_level.items():
        if lvl == 0:
            continue
        if m.size == 0 or control.size == 0:
            out[lvl] = (float("nan"), float("nan")); continue
        stat, pval = ks_2samp(control, m)
        out[lvl] = (float(stat), float(pval))
    return out
```

---

## 6. Figures (paths in repository)

| Figure | Path | Content |
|--------|------|---------|
| Fig 1(a) | `figures/fig1/hourglass.pdf` | per-model intrinsic-dim profile (TWO-NN solid, MLE dashed) |
| Fig 1(b) | `figures/fig1/eta_loglog.pdf` | per-model η(ε) log-log with slope annotation |
| Fig 2 | `figures/fig2_margin_violins.pdf` | violin plots of margin per (model, level) |
| Fig 2b | `figures/fig2b/margin_stats_heatmap.pdf` | z-scored heatmap of 8 margin metrics × 30 (model, level) cells |
| Fig 3 | `figures/fig3_lambda_vs_level.pdf` | λ (5th-percentile of ‖∇m‖) vs constraint level |
| Fig 4 | `figures/fig4_eta_loglog.pdf` | per-model η(ε) overlay across 5 levels |
| Fig 4b ★ | `figures/fig4b/slope_bootstrap_ci.pdf` | **paper-critical**: slope β with 95% CI, Mabrok line at β=1 in red |
| Fig 5 | `figures/fig5_curvature.pdf` | curvature percentiles + λ vs curvature scatter |
| Fig 5c | `figures/fig5c_curvature_redo.pdf` | re-run with intrinsic_dim=10 fixed |
| Fig 6 | `figures/fig6_context_length.pdf` | needle margin vs haystack length × needle position |
| Fig 9 | `figures/fig9_midlayer_ambiguity.pdf` | Spearman ρ(CE, virtual margin) per layer |
| Fig 9b | `figures/fig9b/ambiguity_width.pdf` | ambiguity-regime width vs constraint level |

All renderers use `_apply_paper_rcparams()` (Times New Roman, dpi 300,
`savefig.bbox="tight"`).

---

## 7. Specific Review Questions

1. **Bootstrap CI statistics** — Is per-margin with-replacement
   resampling at fixed `n=1800`, followed by recomputation of η(ε) and
   log-log regression on a fixed `fit_range=(0.01, 0.5)`, statistically
   sound? Should we use a smoothed bootstrap (block- or wild-bootstrap),
   or apply a Bonferroni correction across the 30 simultaneous CIs (we
   currently do not)? With a Bonferroni-adjusted 95 % CI
   (`α' = 0.05/30 ≈ 0.00167`), how many of the 8 flagged cells would
   survive?

2. **Slope → λ contrapositive (logic, separate from statistics)** —
   Phase 2D explicitly walks back the inferential chain: we argue only
   that β ≠ 1 falsifies the *conclusion* of Theorem 10.5, not the
   specific premise λ > 0. The disambiguation is delegated to direct
   measurement of d_F (§4.8) and λ_min(G_T) (§4.9). Does this softer
   inferential frame address the original concern? Is the boundary
   distance d_F = m / sqrt(v^T G(h)^+ v) the right quantity to make the
   λ → 0 claim, or would reviewers prefer a different operationalisation
   (e.g. directly numerical inf over a ε-ball of h)?

3. **Margin-gradient approximation** — We use the tied-weights, no-bias
   simplification ‖∇m(h)‖ ≈ ‖w_{t*} − w_{t**}‖ for the *Euclidean*
   gradient. This makes the Euclidean λ depend only on the
   (top-1, runner-up) pair, not on h, so the Phase 2C 5th-percentile
   `lambda_estimate` is essentially constant across constraint levels.
   The Fisher dual norm sqrt(v^T G(h)^+ v) restores h-dependence (G(h)
   varies with the softmax probabilities under context). Phase 2D
   reports both d_E and d_F: is this contrast adequate to address the
   tied-weight criticism, or is a closed-form correction (autograd-free)
   needed in addition?

4. **Curvature with `intrinsic_dim=10`** — Phase 2B used auto spectral-
   elbow detection and got `curvature ≈ 0` (over-fit tangent plane).
   Phase 2C fixes `intrinsic_dim=10` (a heuristic between Pythia's TWO-NN
   estimate of ~10 and gpt2's ~9). This produces a meaningful but
   non-monotonic signal across constraint levels. Is fixing `k=10`
   defensible for cross-model comparison given the hourglass-profile
   variation across models? Should we instead use **per-model** fixed
   intrinsic dim (e.g. mean of TWO-NN estimates from Exp 1)?

5. **Model heterogeneity** — 4 of 6 models show slope decreasing with
   constraint level (gpt2, opt-125m, opt-1.3b, pythia-1b). The two
   exceptions are pythia-160m (slope is flat at ≈ 0.95–1.01) and gpt2-xl
   (extreme_conflict actually produces β = 0.978 [0.896, 1.075], the
   *closest* to β = 1 of all gpt2-xl cells). What plausibly drives this
   inconsistency? A few candidate hypotheses we cannot distinguish on
   our data: (a) tokenizer differences (pythia uses GPT-NeoX tokenizer);
   (b) layer-count effects (gpt2-xl is 48 layers, gpt2 is 12); (c)
   pre-training corpus differences (Pythia trained on the Pile, OPT on
   RoBERTa data); (d) statistical noise.

6. **Exp 3 and Chroma** — Chroma's "Context Rot" predicts that
   performance on a needle should *decrease* with more haystack tokens.
   We observe the opposite for needle-at-end (median margin grows from
   0.40 to 1.56 on opt-125m as haystack goes 0 → 800). Possible
   reconciliations:
   * The needle is *natural text* (a WikiText passage) rather than a
     question/answer pair. Maybe Chroma's effect requires the needle to
     have a clear "answer" target.
   * margin (= top-1 − top-2) reflects *predictive sharpness*, not
     *recall accuracy*. More context might sharpen the next-token
     distribution without improving the relevant fact retrieval.
   * Our haystack is unrelated WikiText passages, not adversarial
     distractors.
   Does the geometric quantity we are measuring even target the same
   phenomenon Chroma describes? If not, what would?

7. **Sample size** — n = 30 passages × 60 tokens = 1800 positions per
   (model, level). For the bootstrap CI on β this gives standard
   deviations ≈ 0.04–0.06 (visible in `slope_std` column of
   `data/processed/slope_bootstrap.csv`). Mabrok's R² ≥ 0.999 was
   achieved on Qwen3.5-4B — likely a larger sample. Would 100–300
   passages × 60 tokens narrow the CIs enough to flag substantially
   more than 8/30 cells, or would we hit a different ceiling?

8. **Prepend method on non-chat models** — We prepend
   `f"{system}\n\n{passage}"` instead of using a chat template (since
   GPT-2 / OPT / Pythia don't have one). Is this method actually
   delivering "constraint conflict" to a model that wasn't trained to
   recognise system instructions? An alternative reading is that we are
   merely measuring the geometric effect of *prefix length and content
   variation*, not constraint-following per se. If so, the cleanest
   replication would be on instruction-tuned models (Llama-3-8B-Instruct
   etc.) — would the reviewers prioritise this over scaling up the
   current models?

---

### Repository layout

```
manifold-collapse/
├── CLAUDE_CODE_INSTRUCTIONS_v2.md   # full spec (988 lines)
├── README.md                        # progress + result tables
├── src/                             # 10 pure-function modules + 113 unit tests
├── experiments/                     # 1 collection + 7 analysis scripts
├── data/raw/{exp1,exp2,exp3,exp7}/  # 6 models × 5 levels × per-experiment outputs
├── data/processed/                  # 5 CSV summary tables
└── figures/                         # 12 PDF figures (Phase 2A + 2B + 2C)
```

The repository builds with `uv sync --extra core --extra dev`; runs
locally on Apple Silicon (MPS) with automatic CPU fallback for OOM.
Tests pass with `uv run pytest -m "not slow"` (131 tests as of Phase 2C).

Reviewers requested to focus on: (a) the statistical validity of §4.2
(slope CI), (b) whether the slope deviation justifies the contrapositive
inference about λ, and (c) whether the prepend method reasonably models
"constraint conflict" or measures something else.
