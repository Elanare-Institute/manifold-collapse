# Section 5: Collapse Condition

The preceding sections established two results: Theorem 1 characterizes the scaling transition in terms of coarea density singularity, and Theorem 2 identifies constraint conflict as a mechanism that produces such singularity via Fisher metric degeneration. In this section, we formalize Manifold Collapse as a precise geometric condition, provide a necessary and sufficient characterization in terms of the coarea density, and establish that any positive coarea singularity exponent necessarily exceeds the Mabrok linear prediction.


## 5.1 Definition of Manifold Collapse

We define two levels of collapse, corresponding to different degrees of severity.

**Definition 4** (Scaling Collapse).
A context $C$ induces *scaling collapse* if the empirical scaling exponent satisfies $\beta_C < 1$. Equivalently, by Theorem 1C, the empirical coarea density is singular: $\alpha_C = 1 - \beta_C > 0$.

Scaling collapse indicates that the near-boundary mass accumulates faster than the linear prediction. The expressibility gap grows as $\varepsilon^{\beta_C}$ rather than $\varepsilon$, meaning that a larger fraction of hidden states fall within any given margin threshold than Mabrok's regularity conditions would predict. The model's effective operating region is being compressed toward the Voronoi boundary.

**Definition 5** (Strong Boundary Collapse).
For a family of contexts $\{C_\tau\}$ indexed by conflict intensity $\tau$, with induced hidden-state distributions $\{\nu_\tau\}$, *strong boundary collapse* occurs if, for every fixed $\varepsilon > 0$,

$$\eta_\tau(\varepsilon) := \nu_\tau(\{h \in M : m(h) < \varepsilon\}) \to 1 \quad \text{as } \tau \to \tau_c.$$

Strong boundary collapse means that essentially all reachable hidden states lie within $\varepsilon$ of the Voronoi boundary, regardless of how small $\varepsilon$ is chosen. In this regime, the model can no longer produce confident predictions for any token — every output is generated from a state of near-maximal ambiguity.

The distinction matters in practice. Scaling collapse ($\beta < 1$) is observable and was detected in our experiments (4/6 models under extreme conflict). Strong boundary collapse ($\eta \to 1$) is a theoretical limiting case that may not be reachable in finite-dimensional models with finite context, but it serves as the formal endpoint of the collapse trajectory.


## 5.2 Necessary and Sufficient Coarea Criterion

**Theorem 3A** (Coarea Criterion for Strong Collapse).
*Let $A_\tau(s)$ be the empirical coarea density of $\nu_\tau$ as defined in Theorem 1C. Then strong boundary collapse occurs if and only if, for every fixed $\varepsilon > 0$,*

$$\int_0^\varepsilon A_\tau(s) \, ds \to 1 \quad \text{as } \tau \to \tau_c.$$

**Proof.** By the empirical coarea formula (as in the proof of Theorem 1C),

$$\eta_\tau(\varepsilon) = \nu_\tau(\{m < \varepsilon\}) = \int_0^\varepsilon A_\tau(s) \, ds.$$

Strong boundary collapse requires $\eta_\tau(\varepsilon) \to 1$ for every fixed $\varepsilon > 0$. This is equivalent to $\int_0^\varepsilon A_\tau(s) \, ds \to 1$, which is the stated condition. $\square$

Theorem 3A is a tautological restatement, but it serves an important clarifying role: it identifies the coarea density as the single diagnostic quantity that fully characterizes the collapse trajectory. Any intervention that prevents $A_\tau(s)$ from diverging — whether by maintaining margin gradient regularity, preventing density concentration, or both — prevents collapse.


## 5.3 Exceeding the Linear Prediction

The following result establishes that even mild coarea singularity ($\alpha > 0$, however small) necessarily leads to a divergent ratio between the conflict and control expressibility gaps near the boundary.

**Theorem 3B** (Sufficient Condition for Exceeding Mabrok Scaling).
*Suppose under a control context $C_0$,*

$$\eta_0(\varepsilon) = a_0 \varepsilon + O(\varepsilon^2),$$

*with $a_0 > 0$ (consistent with Mabrok Theorem 10.5). Suppose under conflict context $C$,*

$$A_C(s) = C_C s^{-\alpha} + O(s^{-\alpha + \delta}), \quad 0 < \alpha < 1.$$

*Then*

$$\frac{\eta_C(\varepsilon)}{\eta_0(\varepsilon)} \sim \frac{C_C}{(1-\alpha) a_0} \varepsilon^{-\alpha} \to \infty \quad \text{as } \varepsilon \to 0^+.$$

*That is, the conflict expressibility gap exceeds the control expressibility gap by an unbounded multiplicative factor near the boundary.*

**Proof.** By Theorem 1C,

$$\eta_C(\varepsilon) = \frac{C_C}{1-\alpha} \varepsilon^{1-\alpha} + O(\varepsilon^{1 - \alpha + \delta}).$$

By assumption,

$$\eta_0(\varepsilon) = a_0 \varepsilon + O(\varepsilon^2).$$

Therefore,

$$\frac{\eta_C(\varepsilon)}{\eta_0(\varepsilon)} = \frac{\frac{C_C}{1-\alpha} \varepsilon^{1-\alpha} + O(\varepsilon^{1-\alpha+\delta})}{a_0 \varepsilon + O(\varepsilon^2)} \sim \frac{C_C}{(1-\alpha) a_0} \varepsilon^{-\alpha}.$$

Since $\alpha > 0$, $\varepsilon^{-\alpha} \to \infty$ as $\varepsilon \to 0^+$. $\square$

The theorem has a sharp interpretation: any positive coarea singularity, no matter how mild, guarantees that the conflict condition produces a qualitatively worse expressibility gap than the control at sufficiently small margin thresholds. For the strongest observed deviation (OPT-1.3B, $\beta \approx 0.667$, $\alpha \approx 0.333$), the ratio diverges as $\varepsilon^{-1/3}$. At the empirically relevant scale of $\varepsilon = 0.1$, this is a factor of approximately $10^{1/3} \approx 2.15$; at $\varepsilon = 0.01$, it is approximately $10^{2/3} \approx 4.64$.


## 5.4 On the Question of a Universal Collapse Threshold

A natural question is whether there exists a universal threshold $\tau_c$ on the constraint conflict measure $\Delta_{\text{JS}}$ above which collapse is guaranteed. We argue that such a threshold cannot be established without model-specific assumptions.

The pathway from conflict to collapse involves multiple model-dependent steps: how conflict translates to $K$-diffusion (dependent on the model's instruction-following behavior), how $K$-diffusion translates to Fisher degeneration (dependent on the unembedding matrix $W$), and how Fisher degeneration translates to coarea singularity (dependent on the manifold geometry and sampling density). Each step introduces model-specific parameters that prevent a universal bound.

What can be established is an *observable* collapse threshold defined in terms of experimentally measurable quantities. The onset of scaling collapse is characterized by

$$\tau_c = \inf\{\tau : \beta_\tau < 1\},$$

or equivalently,

$$\tau_c = \inf\{\tau : \alpha_\tau > 0\}.$$

If a predictive threshold in terms of input-side quantities is desired, it must be formulated conditionally. One such conditional criterion combines the distributional diffusion with the margin shift:

$$\Delta_{\text{JS}}(\tau) \geq \tau_0 \quad \text{and} \quad Q_{m,\tau}(q) \leq \varepsilon_c \quad \Longrightarrow \quad \alpha_\tau > 0,$$

where $Q_{m,\tau}(q)$ is the $q$-th quantile of the margin distribution (for example, the median or 25th percentile) and $\varepsilon_c$ is a critical margin level. This criterion requires both that the constraints produce sufficient distributional conflict ($\Delta_{\text{JS}}$ large) and that the conflict actually shifts probability mass toward the boundary (low margin quantile). The second condition is necessary because models differ in their robustness to conflicting instructions — some models may exhibit high $\Delta_{\text{JS}}$ while maintaining margin regularity if their instruction hierarchy is effective (Wallace et al., 2024; Geng et al., 2025).

The absence of a universal threshold is not a weakness of the theory but a reflection of the reality that different models respond differently to the same conflict. The theory provides the diagnostic ($\beta$ monitoring) and the mechanism (Fisher degeneration pathway), while the threshold is necessarily model-specific.


---
## Notes (not for publication)
- Word count: ~1400
- References used: Mabrok (2026) Theorem 10.5, Wallace et al. (2024) instruction hierarchy, Geng et al. (2025) Control Illusion
- Connects to: Section 3 (Theorems 1A-1C), Section 4 (Theorem 2), Section 7.2 (slope CI data), Section 8.3 (practical β monitoring)
- Theorem 3A is deliberately tautological — its value is conceptual clarity, not mathematical depth
- Theorem 3B is the "punch" of the section: even mild α > 0 produces unbounded gap divergence
- The "no universal threshold" discussion (5.4) preempts a reviewer question ("what's the critical KL value?") with an honest answer
- Grok's formulation adopted for 3A/3B; the conditional threshold idea synthesizes all three AI reviews
