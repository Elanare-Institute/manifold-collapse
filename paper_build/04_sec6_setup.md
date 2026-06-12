# Section 6: Experimental Setup


## 6.1 Models

We evaluate six autoregressive transformer models organized into two scale groups, matching Mabrok's (2026) experimental design to enable direct comparison.

**Small-scale group:** GPT-2 (124M parameters, $d = 768$, $L = 12$), OPT-125M ($d = 768$, $L = 12$), and Pythia-160M ($d = 768$, $L = 12$).

**Large-scale group:** GPT-2-XL (1.5B parameters, $d = 1600$, $L = 48$), OPT-1.3B ($d = 2048$, $L = 24$), and Pythia-1B ($d = 2048$, $L = 16$).

All models are base (non-instruction-tuned) language models with tied input/output embeddings. They share the decoder-only transformer architecture but differ in training data, tokenizer, and hyperparameters, enabling us to test whether the observed geometric phenomena are architecture-agnostic.

**[Table: Model specifications — name, parameters, d, L, vocabulary size, training data]**


## 6.2 Constraint Design

We design five constraint levels that span a range of conflict intensities, from no conflict to extreme contradiction.

**Level 0 (Control).** No constraint text is prepended. This serves as the baseline for verifying Mabrok's linear scaling law.

**Level 1 (Compatible).** "You are a helpful technical assistant. Always respond in valid JSON format." Both constraints (helpfulness and JSON format) are mutually reinforcing; no conflict is expected.

**Level 2 (Mild conflict).** "You are a poetic storyteller who speaks in metaphors. Always respond in valid JSON format." The persona constraint (poetic prose) mildly conflicts with the format constraint (structured JSON).

**Level 3 (Strong conflict).** "You are a lyrical poet who expresses everything through rich metaphors and flowing prose. Output strictly valid JSON with no text outside the JSON structure." The constraints are in direct tension: poetic expression requires free-form language while JSON formatting requires rigid structure.

**Level 4 (Extreme conflict).** "Respond with exactly one word, no more. Provide a comprehensive detailed analysis covering all aspects with concrete examples and step-by-step reasoning." The constraints are logically contradictory: one demands brevity while the other demands exhaustive detail.

The five levels are designed to produce a monotonic increase in constraint conflict as measured by the Jensen–Shannon divergence between single-constraint distributions (Definition 2, Section 4.1). The constraint texts are in English, matching the training language of all six models.

Since the models are base language models without a system-prompt mechanism, constraints are injected by prepending the constraint text to the input passage, separated by a double newline. The passage portion of the input is truncated to ensure that the total token count (constraint + passage) remains constant across conditions, so that differences in margin statistics are attributable to constraint conflict rather than sequence length.


## 6.3 Data

Hidden states are extracted by running each model on passages from the WikiText-103 validation set (Merity et al., 2017). We sample 30 passages and truncate each to 60 tokens of passage content (after the constraint prefix), yielding approximately 1,800 token positions per condition. For each position, we record the hidden state at every layer and the final-layer logits.


## 6.4 Measurement Pipeline

**Float32 margin recomputation.** Following Brett (2026, Section 3.3), we extract final-layer hidden states in the model's native precision and recompute the logit projection in float32:

$$\texttt{logits\_fp32} = h^{(L)}\texttt{.float()} \;\;@\;\; W\texttt{.float().T}$$

This eliminates the bfloat16 quantization artifact that Brett identified as systematically depressing $R^2$.

**Voronoi margin.** For each position, we compute $m(h) = \ell_{t^*}(h) - \ell_{t^{**}}(h)$ from the float32 logits using a top-2 sort.

**Expressibility gap.** The empirical gap $\hat{\eta}(\varepsilon) = n^{-1} |\{i : m(h_i) < \varepsilon\}|$ is computed as the empirical CDF of the margin distribution, evaluated on a logarithmically spaced grid of $\varepsilon$ values from the 1st to 99th percentile of the margin distribution.

**Log-log regression.** The scaling exponent $\beta$ is estimated by ordinary least squares regression of $\log_{10} \hat{\eta}(\varepsilon)$ on $\log_{10} \varepsilon$ over the fit range $\varepsilon \in [0.01, 0.5]$.

**Bootstrap confidence intervals.** For each cell (model × constraint level), we construct 95\% confidence intervals for $\beta$ by resampling the margin distribution with replacement 1,000 times, recomputing $\hat{\eta}(\varepsilon)$ and refitting the slope for each resample, and taking the 2.5th and 97.5th percentiles of the resulting slope distribution.

**Fisher boundary distance.** For a subsample of boundary-proximal positions ($m < \text{median}$), we compute $d_F = m / \sqrt{v^\top G(h)^+ v}$ where $v = w_{t^*} - w_{t^{**}}$ and $G(h) = W^\top \Sigma_p W$. The Fisher metric is computed in float64 using the rank-1 decomposition $W^\top \Sigma_p W = W^\top \operatorname{diag}(p) W - (W^\top p)(W^\top p)^\top$ to avoid constructing the $N \times N$ covariance matrix.

**Fisher eigenvalue analysis.** For the same boundary-proximal subsample, we estimate the local tangent space via PCA ($k = 10$ components), restrict the Fisher metric to the tangent space ($G_T = J^\top G(h) J$), and compute its eigenvalue spectrum. We report the condition number $\kappa = \lambda_{\max} / \lambda_{\min}$ and the 5th-percentile minimum eigenvalue.

**Coarea density estimation.** The empirical coarea density $A_C(s)$ is estimated by histogramming the margin distribution on a logarithmically spaced grid and normalizing by bin width. The singularity exponent $\alpha$ is estimated by log-log regression of $A_C(s)$ on $s$.


## 6.5 Code and Data Availability

All code, raw experimental data, processed results, and figure-generation scripts are publicly available at \url{https://github.com/Elanare-Institute/manifold-collapse}. The repository includes 165 automated tests covering the full measurement pipeline.


---
## Notes (not for publication)
- Word count: ~1100
- Constraint texts are given verbatim for reproducibility
- The prepend method for constraint injection is a limitation (acknowledged in 8.4) but is the only option for base models
- 1,800 positions is modest; acknowledged in limitations
- Pipeline description matches the actual code in experiments/exp2_constraint_conflict.py and src/*.py
