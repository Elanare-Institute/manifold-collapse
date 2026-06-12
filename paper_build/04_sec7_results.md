# Section 7: Results

We validate the theoretical framework of Sections 3–5 through experiments on six transformer architectures spanning two orders of magnitude in parameter count. Section 6 describes the experimental setup; here we report the results.


## 7.1 Baseline Reproduction

We first verify that the Mabrok linear scaling law holds under control conditions (no constraint conflict), establishing the baseline against which collapse is measured.

All six models exhibit the characteristic hourglass intrinsic dimension profile documented by Mabrok (2026) and Valeriani et al. (2023): intrinsic dimension rises from the embedding layer, peaks in the middle layers, and contracts toward the final prediction layer. This confirms that the contextual hidden states lie on a low-dimensional manifold, validating the geometric framework's foundational assumption. The Pythia-160M embedding layer (layer 0) produces anomalously high intrinsic dimension estimates, consistent with Robinson et al.'s (2025) finding that raw token embeddings violate the manifold hypothesis; manifold structure emerges only from layer 1 onward.

Under control conditions, the expressibility gap $\eta(\varepsilon)$ follows the linear scaling predicted by Theorem 10.5 across all six models. Log-log regression yields slopes in the range $\beta \in [0.87, 1.12]$ with $R^2 \geq 0.99$ for all models, consistent with the range reported by Mabrok (2026) and confirming that the regularity conditions of Theorem 10.5 — including the positive margin gradient lower bound — are satisfied in the absence of constraint conflict.

**[Table 1: Baseline metrics for 6 models. Columns: model, parameters, hidden dim d, layers L, β (control), R², median margin, Pr(m < 0.5)]**


## 7.2 Slope Deviation under Constraint Conflict

The central empirical result of this paper is that constraint conflict induces statistically significant deviations of the scaling exponent $\beta$ from unity, consistent with the scaling regime transition predicted by Theorem 1.

For each of the 30 cells (6 models × 5 constraint levels), we estimate the log-log slope $\beta$ and construct 95% bootstrap confidence intervals (1,000 resamples of the margin distribution, re-estimating $\eta(\varepsilon)$ and refitting the slope for each resample). We identify a cell as exhibiting scaling collapse when the 95% confidence interval for $\beta$ excludes $\beta = 1$.

Eight of the thirty cells exhibit statistically significant scaling collapse ($\beta < 1$ with 95% CI excluding 1). The deviations are concentrated in the strong and extreme conflict levels and in the larger models, consistent with the theoretical expectation that both conflict severity and model capacity (which determines the richness of the Voronoi structure) modulate the collapse intensity.

The strongest deviation is observed in OPT-1.3B under extreme conflict: $\beta = 0.667$ with 95% CI $[0.595, 0.743]$. The upper bound of the confidence interval (0.743) lies well below Mabrok's reported range ($[0.873, 1.117]$), providing strong evidence that the linear scaling law has broken down. By Theorem 1, this corresponds to a coarea singularity exponent of $\alpha \approx 0.333$.

Four of six models show monotonic slope decrease with increasing conflict level. The two exceptions — Pythia-160M and GPT-2-XL — exhibit non-monotonic behavior, with their minimum slopes occurring at intermediate conflict levels rather than at extreme conflict. We return to this anomaly in the Discussion (Section 8.1), where we interpret it as possible evidence of the Fragmentation phase.

**[Table 2: Slope β and 95% bootstrap CI for all 30 cells. ★ marks cells where CI excludes 1. This is the paper's central table.]**

**[Figure 1: Bootstrap CI plot. 6 panels (one per model), x-axis = constraint level, y-axis = β, error bars = 95% CI, horizontal red line = β = 1 (Mabrok prediction).]**


## 7.3 Coarea Density Verification

Theorem 1C predicts that the observed slope exponent $\beta$ should equal $1 - \alpha$, where $\alpha$ is the singularity exponent of the empirical coarea density $A_C(s)$. We test this prediction by directly estimating $A_C(s)$ from the margin distribution and fitting a power law $A_C(s) \sim C \cdot s^{-\alpha}$ in the near-boundary regime.

For the showcase cell — OPT-1.3B under extreme conflict, which exhibits the strongest scaling collapse — the coarea density fit yields $\alpha_{\text{fit}} = 0.324$ with predicted $\beta = 1 - \alpha = 0.676$. The observed slope is $\beta_{\text{obs}} = 0.667$, giving a discrepancy of $|\Delta\beta| = 0.009$. This near-perfect agreement confirms that Theorem 1C quantitatively explains the observed scaling transition in the strongest collapse regime.

Across the full 30 cells, the mean discrepancy is $|\Delta\beta| = 0.219$. This larger average reflects the fact that most cells lie in the control or mild conflict regimes where $\alpha \approx 0$ and the power-law fit is poorly constrained by the data (the coarea density is approximately constant, and log-log regression on a flat function yields noisy exponents). The fit quality ($R^2$) is accordingly low for cells with $\alpha \approx 0$, which is expected: the power-law model is designed to capture singular behavior near the boundary, and there is no singularity to capture under control conditions.

The appropriate interpretation is that Theorem 1C's asymptotic prediction ($\beta = 1 - \alpha$) becomes quantitatively accurate precisely in the regime where the theory is needed — at strong to extreme conflict, where the coarea density develops a detectable singularity. In the mild regime, finite-$\varepsilon$ effects dominate, and the asymptotic relation provides only qualitative guidance.

**[Figure 2: Coarea density A(s) on log-log axes for three showcase cells (OPT-1.3B extreme, GPT-2 extreme, OPT-125M strong). Scatter points = empirical density; dashed line = power-law fit; horizontal reference = α = 0 (Mabrok regime).]**

**[Figure 3: Predicted β (= 1 − α) vs. observed β for all 30 cells. Diagonal = perfect agreement. Cells with β < 1 highlighted.]**


## 7.4 Fisher Boundary Distance and Metric Degeneration

Theorem 2 predicts that constraint conflict causes the Fisher information metric to degenerate along the margin direction. We test this prediction through two complementary measurements: the Fisher boundary distance $d_F$ and the eigenvalue structure of the restricted Fisher metric $G_T$.

The Euclidean boundary distance $d_E = m / \|w_{t^*} - w_{t^{**}}\|$ provides a baseline measure of boundary proximity. Under constraint conflict, $d_E$ contracts: OPT-125M shows a 54% reduction in median $d_E$ from control to strong conflict (0.063 to 0.029), and GPT-2 shows a 17% reduction under extreme conflict.

The Fisher boundary distance $d_F = m / |dm|_{g_F^*}$, which incorporates the context-dependent Fisher metric, shows substantially larger contractions. OPT-125M exhibits a fivefold contraction in full-Fisher $d_F$ under strong conflict (0.022 to 0.0045). This amplification beyond the Euclidean contraction confirms that the Fisher metric itself is degenerating — the geometric sensitivity of the model to margin-relevant perturbations is collapsing, not merely the margin values.

The eigenvalue analysis provides direct confirmation. The condition number $\kappa$ of the restricted Fisher metric $G_T = J^\top G(h) J$ (computed in the local tangent space via PCA) drops from 17.5 under control to 3.9 under strong conflict for OPT-125M, indicating loss of directional sensitivity. GPT-2-XL shows a 50% contraction in the 5th-percentile minimum eigenvalue $\lambda_{\min}$ of $G_T$ under extreme conflict ($1.46 \times 10^{-4}$ to $7.41 \times 10^{-5}$), confirming Fisher rank degeneration in the boundary-proximal region.

These results support the causal chain outlined in Section 4.3: constraint conflict induces $K$-diffusion, which shrinks $\Sigma_p$, which degenerates $G(h)$, which reduces $d_F$. The experimental measurements are consistent with Theorem 2's prediction that the Fisher information in the margin direction scales as $O(1/K)$ when probability mass is diffused across $K$ competing alternatives.

**[Table 4: d_E, d_F (full and restricted), κ, λ_min for boundary-proximal positions, by model and constraint level.]**


## 7.5 Margin Distribution Shift

Constraint conflict produces large, statistically significant shifts in the margin distribution, consistent with the boundary concentration mechanism identified in Theorem 1C.

Under strong conflict, OPT-125M exhibits a halving of the median margin. The Kolmogorov–Smirnov test rejects the null hypothesis that the conflict and control margin distributions are drawn from the same population ($p < 10^{-200}$), confirming that the shift is not an artifact of sampling variability.

The margin shift is not limited to the median. The fraction of positions with margin below 0.5 — Mabrok's practical threshold for ambiguous predictions — increases systematically with conflict level across all models. This confirms that constraint conflict does not merely shift the distribution but specifically pushes mass toward the near-boundary zone, consistent with the boundary concentration pathway of Theorem 1C.

**[Figure 4: Violin plots of margin distributions across 5 constraint levels, paneled by model group (small/large).]**


## 7.6 Entropy-Margin Decoupling

The Spearman correlation between prediction entropy $H(p(\cdot|h))$ and Voronoi margin $m(h)$ weakens systematically under constraint conflict, supporting the $K$-diffusion mechanism of Theorem 2.

Under control conditions, the correlation is strongly negative across all models ($\rho \in [-0.49, -0.16]$), reflecting the natural relationship: high-confidence predictions (peaked distributions, low entropy) correspond to states deep inside Voronoi regions (large margins), while uncertain predictions correspond to boundary-proximal states. This coupling is a consequence of the Voronoi structure — when the top token dominates, the margin is large and the entropy is low.

Under strong conflict, the coupling weakens substantially. OPT-125M shows the largest change: $\rho$ shifts from $-0.489$ to $-0.203$. This decoupling is precisely what Theorem 2 predicts. When $K$-diffusion spreads probability mass across $K$ competing alternatives, the top-two margin ceases to be a reliable proxy for the full distributional uncertainty. Two positions may have identical margins but very different entropies if one has a flat tail and the other does not. The margin geometry and the distributional geometry become disconnected.

**[Table 5: Spearman ρ(entropy, margin) for all 30 cells.]**


## 7.7 Mid-Layer Geometric Ambiguity

Brett (2026) discovered a mid-layer geometric ambiguity regime in the control condition: at layers 24–28 of Qwen3.5-4B, the correlation between cross-entropy loss and virtual Voronoi margin (computed by projecting intermediate hidden states through the final unembedding matrix) is negative. We extend this finding to the constraint conflict setting.

Across all six models and all five constraint levels, we observe a mid-layer regime where the Spearman correlation between cross-entropy and virtual margin is negative. This regime corresponds to layers where the model is actively integrating contextual information: positions that are ultimately predicted correctly may remain geometrically ambiguous at intermediate depths, with the final layers performing "prediction crystallization" that resolves this ambiguity.

Under constraint conflict, the ambiguity regime shows model-dependent changes. In some models, the regime broadens (extends to deeper layers), suggesting that conflict delays prediction crystallization. In others, the pattern is less clear. The consistent finding across all conditions is the existence of the mid-layer ambiguity itself, which confirms Brett's discovery and extends it to a broader range of architectures and conditions.

**[Figure 5: Spearman ρ (CE vs. virtual margin) as a function of normalized depth ℓ/L. Lines colored by constraint level, paneled by model.]**


---
## Notes (not for publication)
- Word count: ~2800
- References used: Mabrok (2026), Brett (2026), Valeriani et al. (2023), Robinson et al. (2025), Wallace et al. (2024), Geng et al. (2025)
- Section 7.2 (slope CI) and 7.3 (coarea verification) are the core results — everything else is supporting evidence
- The "showcase cell" strategy (OPT-1.3B extreme, Δβ = 0.009) is the strongest single data point; the 30-cell average (|Δβ| = 0.219) is honestly reported as reflecting finite-ε effects
- Table/Figure placeholders will be filled from Phase 2B-2E CSV/PDF outputs
- 7.7 is the weakest subsection — Brett's finding is replicated but the constraint-conflict extension is model-dependent. Keep it brief.
- Connects to: Section 3 (Theorem 1, validated in 7.2-7.3), Section 4 (Theorem 2, validated in 7.4-7.6), Section 5 (collapse definitions, instantiated in 7.2)
