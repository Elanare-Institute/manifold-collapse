# Section 4: Constraint Conflict Induces Fisher Degeneration

Section 3 established that any singularity in the empirical coarea density — whether from gradient degeneration, density concentration, or both — causes the Mabrok linear scaling to transition to a sub-linear power law. In this section, we identify a concrete mechanism by which constraint conflict produces such a singularity: the Fisher information metric degenerates along directions relevant to the Voronoi margin, reducing the model's ability to distinguish between competing tokens.


## 4.1 Formalizing Constraint Conflict

To connect the abstract coarea singularity to the operational phenomenon of constraint conflict, we require a formal definition of what it means for constraints to conflict in the information-geometric setting.

**Definition 1** (Context and Constraints).
A context $C$ is the aggregate of all input states presented to the model, including system instructions, user prompts, conversation history, and retrieval-augmented data. We decompose $C$ into an explicit constraint set $C_{\text{ex}}$ (direct instructions such as "output valid JSON") and an implicit constraint set $C_{\text{im}}$ (indirect bindings derived from persona, tone, or few-shot examples). Each constraint set, applied in isolation, induces a token distribution: $p_{\text{ex}} = p(\cdot \mid C_{\text{ex}})$ and $p_{\text{im}} = p(\cdot \mid C_{\text{im}})$.

**Definition 2** (Constraint Conflict).
The degree of constraint conflict is measured by the Jensen–Shannon divergence between the single-constraint distributions:

$$\Delta_{\text{JS}} := \text{JS}(p_{\text{ex}}, p_{\text{im}}) = \frac{1}{2} D_{\text{KL}}(p_{\text{ex}} \| \bar{p}) + \frac{1}{2} D_{\text{KL}}(p_{\text{im}} \| \bar{p}),$$

where $\bar{p} = (p_{\text{ex}} + p_{\text{im}})/2$. We say the constraints conflict strongly when $\Delta_{\text{JS}} \geq \tau$ for a threshold $\tau > 0$.

The Jensen–Shannon divergence is preferred over the Kullback–Leibler divergence because it is symmetric and bounded ($0 \leq \Delta_{\text{JS}} \leq \ln 2$), providing a well-behaved conflict measure regardless of which constraint is taken as the reference.

**Definition 3** ($K$-Diffusion).
We say that a conflict of degree $\Delta_{\text{JS}} \geq \tau$ induces $K$-diffusion if the combined context $C = C_{\text{ex}} \cup C_{\text{im}}$ produces a token distribution $p_C$ such that there exists a set $A \subset V$ of cardinality $|A| = K$ with:

(i) $p_C(A) \geq 1 - r$ for some small residual $r \ll 1$, and

(ii) for all $t \in A$, $p_C(t) \leq c/K$ for a constant $c \geq 1$.

Intuitively, $K$-diffusion means that the model, unable to satisfy both constraints simultaneously, spreads its probability mass across $K$ partially satisfying alternatives rather than committing to a single token. The parameter $K$ measures the effective number of competing alternatives; it is related to the exponential of the Shannon entropy: $K_{\text{eff}} = \exp H(p_C)$.


## 4.2 Fisher Degeneration Theorem

We now prove that $K$-diffusion causes the Fisher information metric to degenerate along the direction relevant to the Voronoi margin.

**Theorem 2** (Constraint Conflict Induces Fisher Degeneration).
*Let $p_C$ be the token distribution under combined context $C$, and suppose the conflict induces $K$-diffusion (Definition 3). Let $t^*$ and $t^{**}$ be the top two tokens by logit value, with both $t^*, t^{**} \in A$. Define the margin contrast vector in logit space as $a = e_{t^*} - e_{t^{**}} \in \mathbb{R}^N$, where $e_t$ is the $t$-th standard basis vector. Then:*

$$a^\top \Sigma_{p_C} a \leq \frac{2c}{K} + r,$$

*where $\Sigma_{p_C} = \operatorname{diag}(p_C) - p_C p_C^\top$ is the categorical covariance matrix.*

*Consequently, if $u \in T_h M$ is a hidden-space direction whose logit perturbation realizes the margin contrast ($W u = a$, or more generally has a nontrivial projection onto $a$), then the Fisher metric evaluated along $u$ satisfies:*

$$u^\top G(h) u = (Wu)^\top \Sigma_{p_C} (Wu) \leq \frac{2c}{K} + r.$$

*In particular, as $K \to \infty$ and $r \to 0$, the Fisher metric degenerates along the margin direction: $u^\top G(h) u \to 0$.*

**Proof.** For any vector $a \in \mathbb{R}^N$, the categorical covariance satisfies

$$a^\top \Sigma_p a = \operatorname{Var}_{T \sim p}(a_T),$$

where $a_T$ denotes the $T$-th component of $a$. For the margin contrast vector $a = e_{t^*} - e_{t^{**}}$, the random variable $a_T$ takes the values

$$a_T = \begin{cases} 1 & \text{if } T = t^*, \\ -1 & \text{if } T = t^{**}, \\ 0 & \text{otherwise.} \end{cases}$$

Therefore,

$$\mathbb{E}[a_T] = p_{t^*} - p_{t^{**}}, \qquad \mathbb{E}[a_T^2] = p_{t^*} + p_{t^{**}}.$$

The variance is

$$a^\top \Sigma_p a = \mathbb{E}[a_T^2] - (\mathbb{E}[a_T])^2 = (p_{t^*} + p_{t^{**}}) - (p_{t^*} - p_{t^{**}})^2.$$

Since the squared term is nonnegative,

$$a^\top \Sigma_p a \leq p_{t^*} + p_{t^{**}}.$$

By the $K$-diffusion assumption (Definition 3, condition (ii)), both $t^*$ and $t^{**}$ lie in $A$, so $p_{t^*} \leq c/K$ and $p_{t^{**}} \leq c/K$. Including the residual mass outside $A$,

$$p_{t^*} + p_{t^{**}} \leq \frac{2c}{K} + r.$$

For the hidden-space Fisher metric, if $Wu = a$, then

$$u^\top G(h) u = u^\top W^\top \Sigma_{p_C} W u = (Wu)^\top \Sigma_{p_C} (Wu) = a^\top \Sigma_{p_C} a \leq \frac{2c}{K} + r.$$

As $K \to \infty$ and $r \to 0$, the right-hand side vanishes. $\square$

**Tightness.** The bound is tight up to constants. If $p_C$ is exactly uniform over $K$ tokens including $t^*$ and $t^{**}$, then $p_{t^*} = p_{t^{**}} = 1/K$, and

$$a^\top \Sigma_p a = \frac{2}{K} - 0 = \frac{2}{K}.$$

The $O(1/K)$ rate is therefore optimal for the uniform case.


## 4.3 Connecting Fisher Degeneration to Coarea Singularity

Theorem 2 establishes that constraint conflict causes the Fisher metric to lose sensitivity in the margin direction. We now connect this to the coarea singularity of Section 3.

The Fisher dual norm of the margin covector $v = w_{t^*} - w_{t^{**}}$ is

$$|dm|_{g_F^*}^2 = v^\top G(h)^+ v,$$

where $G(h)^+$ is the pseudoinverse of the Fisher metric. When the Fisher metric degenerates along the margin direction — that is, $u^\top G(h) u \to 0$ for $u$ aligned with $v$ — the behavior of the dual norm depends on whether $v$ lies in the kernel of $G(h)$ or merely in a direction of small eigenvalue.

In the typical case where the degeneration is polynomial rather than complete (i.e., $u^\top G(h) u \sim 1/K$ but does not vanish exactly), the Fisher dual norm of the margin direction grows as $|dm|_{g_F^*} \sim \sqrt{K}$. This means that the Fisher metric assigns *increasing* sensitivity to the margin direction as the model becomes uncertain — a phenomenon that reflects the intrinsic amplification of small perturbations in a near-uniform distribution.

However, the critical quantity for the coarea formula is not the Fisher dual norm alone but the Euclidean gradient $|\nabla m|_g$ (or, in the empirical version, the ratio $\rho_C / |\nabla m|_g$). The Euclidean gradient $\nabla_h m = w_{t^*} - w_{t^{**}}$ is fixed within each Voronoi cell, but the empirical sampling density $\rho_C$ is not. Theorem 2 explains why $\rho_C$ concentrates near the boundary: when the Fisher metric degenerates in the margin direction, the model's distribution flattens, and more hidden states are pushed into regions where no single token dominates — precisely the near-boundary zone.

The causal chain is therefore:

$$\text{Constraint conflict} \xrightarrow{\text{Def. 3}} K\text{-diffusion} \xrightarrow{\text{Thm. 2}} \Sigma_p \text{ shrinks} \xrightarrow{} G(h) \text{ degenerates} \xrightarrow{} \rho_C \text{ concentrates near } \partial V \xrightarrow{\text{Thm. 1C}} \alpha_C > 0 \xrightarrow{} \beta_C < 1.$$

This chain does not claim that Fisher degeneration is the sole pathway to $\beta < 1$. As discussed in Section 3.5, the scaling exponent is determined by the empirical coarea density, which can become singular through multiple mechanisms. What the chain establishes is one specific, experimentally verifiable pathway from an observable cause (constraint conflict) through a measurable intermediate (Fisher metric eigenvalue contraction) to a quantifiable consequence (sub-linear scaling).

The entropy-margin decoupling observed in the experiments (Section 7.6) provides additional evidence for this pathway. In the control condition, the Spearman correlation between prediction entropy $H(p(\cdot|h))$ and Voronoi margin $m(h)$ is strongly negative ($\rho \approx -0.49$), reflecting the natural relationship between distributional uncertainty and boundary proximity. Under constraint conflict, this correlation weakens ($\rho \approx -0.20$), indicating that the margin no longer reliably tracks the overall distributional structure. This is exactly what Theorem 2 predicts: when $K$-diffusion flattens the distribution, the top-two margin becomes a poor proxy for the full distributional uncertainty, because the relevant competition is no longer binary but involves $K$ alternatives.


---
## Notes (not for publication)
- Word count: ~1900
- References used: Mabrok (2026) Fisher metric definition, Ishibashi (2025) context as projection
- Connects to: Section 2.1 (Fisher metric), Section 3 (coarea singularity mechanism), Section 7.4 (Fisher d_F data), Section 7.6 (entropy-margin decoupling)
- Theorem 2 proof follows Grok's derivation (categorical variance identity), verified by Gemini (spectral analysis of Σ_p) and ChatGPT (operator norm scaling)
- The causal chain in 4.3 is the paper's narrative backbone: it connects the abstract coarea theorem to the concrete experimental observations
- Limitation: K-diffusion (Definition 3) is an assumption about model behavior under conflict, not derived from first principles. It is empirically supported by the entropy increase and margin shift, but a derivation from transformer dynamics would strengthen the paper
