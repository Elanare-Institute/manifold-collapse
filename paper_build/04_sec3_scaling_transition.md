# Section 3: Scaling Regime Transition

The linear volume scaling law established by Mabrok (2026, Theorem 10.5) relies on the regularity of the Voronoi boundary and, crucially, on a strictly positive lower bound for the margin gradient. In this section, we prove that when this regularity fails — specifically, when the coarea density becomes singular near the boundary — the linear scaling law transitions to a sub-linear power law. We present three versions of the result: a general coarea density form (Theorem 1A), a gradient-degeneration specialization (Theorem 1B), and an empirical sampling measure version (Theorem 1C) that directly connects to experimental observables. We then establish that the resulting exponent is tight and discuss its relationship to Fisher boundary distance.


## 3.1 General Coarea Density Form

The essence of Mabrok's Theorem 10.5 is that the volume of near-boundary states can be decomposed via the Riemannian coarea formula. The linear scaling law emerges when the resulting integrand — the coarea density — remains bounded as the margin approaches zero. We begin by characterizing what happens when this boundedness fails.

**Theorem 1A** (Scaling Regime Transition under Singular Coarea Density).
*Let $(M, g)$ be a compact $k$-dimensional Riemannian manifold with volume measure $\mu_g$, $k \geq 2$. Let $m: M \to [0, \infty)$ be a continuous margin function, and define the Voronoi boundary $\partial V := \{h \in M : m(h) = 0\}$. Assume:*

*(A1) $\partial V$ is a compact embedded $(k-1)$-dimensional submanifold of $M$.*

*(A2) There exists $\varepsilon_0 > 0$ such that $m$ is $C^1$ on $U_{\varepsilon_0} := \{h \in M : 0 < m(h) < \varepsilon_0\}$, and for every $s \in (0, \varepsilon_0)$, $s$ is a regular value of $m$.*

*(A3) The coarea density*
$$A(s) := \int_{\{m = s\}} \frac{1}{|\nabla m(h)|_g} \, d\mathcal{H}_g^{k-1}(h)$$
*satisfies, as $s \to 0^+$,*
$$A(s) = C \cdot s^{-\alpha} + O(s^{-\alpha + \delta})$$
*for constants $C > 0$, $0 \leq \alpha < 1$, and $\delta > 0$.*

*Then the expressibility gap*
$$\eta(\varepsilon) := \frac{\mu_g(\{h \in M : 0 < m(h) < \varepsilon\})}{\operatorname{vol}_g(M)}$$
*satisfies*
$$\eta(\varepsilon) = \frac{C}{(1 - \alpha) \operatorname{vol}_g(M)} \varepsilon^{1-\alpha} + O(\varepsilon^{1 - \alpha + \delta})$$
*as $\varepsilon \to 0^+$. Equivalently, the scaling exponent is $\beta = 1 - \alpha$.*

**Proof.** By the Riemannian coarea formula (the generalization of Fubini's theorem to Riemannian manifolds), for sufficiently small $\varepsilon > 0$,

$$\mu_g(\{0 < m < \varepsilon\}) = \int_0^\varepsilon \int_{\{m = s\}} \frac{1}{|\nabla m(h)|_g} \, d\mathcal{H}_g^{k-1}(h) \, ds = \int_0^\varepsilon A(s) \, ds.$$

Substituting assumption (A3),

$$\int_0^\varepsilon A(s) \, ds = C \int_0^\varepsilon s^{-\alpha} \, ds + \int_0^\varepsilon O(s^{-\alpha + \delta}) \, ds.$$

Since $0 \leq \alpha < 1$, the first integral converges:

$$\int_0^\varepsilon s^{-\alpha} \, ds = \frac{\varepsilon^{1-\alpha}}{1-\alpha}.$$

For the remainder, since $-\alpha + \delta > -1$ (because $\alpha < 1$ and $\delta > 0$),

$$\int_0^\varepsilon O(s^{-\alpha + \delta}) \, ds = O(\varepsilon^{1 - \alpha + \delta}).$$

Combining and dividing by $\operatorname{vol}_g(M)$ yields

$$\eta(\varepsilon) = \frac{C}{(1-\alpha) \operatorname{vol}_g(M)} \varepsilon^{1-\alpha} + O(\varepsilon^{1 - \alpha + \delta}). \qquad \square$$

The theorem recovers Mabrok's linear scaling as a special case. When $\alpha = 0$, the coarea density $A(s)$ converges to a finite constant as $s \to 0^+$, the margin gradient remains bounded away from zero, and the expressibility gap grows linearly: $\eta(\varepsilon) \sim \varepsilon$. Any positive value of $\alpha$ produces a sub-linear scaling exponent $\beta = 1 - \alpha < 1$, indicating that near-boundary volume accumulates faster than the linear prediction. Geometrically, this means the boundary layer is no longer a regular tube; it has become singular in a way that causes the expressibility gap to exceed Mabrok's linear bound.


## 3.2 Gradient Degeneration Version

Theorem 1A is stated in terms of the coarea density, an integrated quantity. We now specialize it to the case where the singularity arises from a specific mechanism: the margin gradient degenerating polynomially as the boundary is approached.

**Theorem 1B** (Scaling Transition under Gradient Degeneration).
*Assume (A1)–(A2) of Theorem 1A. In addition, suppose there is a smooth collar parametrization $\Phi: \partial V \times (0, \varepsilon_0) \to U_{\varepsilon_0}$ such that $m(\Phi(y, s)) = s$. Assume:*

*(B1) The level-set Jacobian satisfies $J(y, s) = J_0(y) + O(s^\rho)$ for some $\rho > 0$, with $J_0(y) > 0$.*

*(B2) The margin gradient degenerates at rate $\alpha$:*
$$|\nabla m(\Phi(y, s))|_g = \lambda(y) \cdot s^\alpha + O(s^{\alpha + \rho})$$
*uniformly in $y \in \partial V$, with $\lambda(y) > 0$ and $0 \leq \alpha < 1$.*

*Then*
$$\eta(\varepsilon) = \frac{1}{(1-\alpha) \operatorname{vol}_g(M)} \left( \int_{\partial V} \frac{J_0(y)}{\lambda(y)} \, d\mathcal{H}_g^{k-1}(y) \right) \varepsilon^{1-\alpha} + O(\varepsilon^{1 - \alpha + \rho}).$$

**Proof.** Using the collar parametrization, the coarea density decomposes as

$$A(s) = \int_{\partial V} \frac{J(y, s)}{|\nabla m(\Phi(y, s))|_g} \, d\mathcal{H}_g^{k-1}(y).$$

By assumptions (B1) and (B2),

$$\frac{J(y, s)}{|\nabla m(\Phi(y, s))|_g} = \frac{J_0(y) + O(s^\rho)}{\lambda(y) \cdot s^\alpha (1 + O(s^\rho))} = \frac{J_0(y)}{\lambda(y)} s^{-\alpha} + O(s^{-\alpha + \rho}).$$

Integrating over $\partial V$,

$$A(s) = s^{-\alpha} \int_{\partial V} \frac{J_0(y)}{\lambda(y)} \, d\mathcal{H}_g^{k-1}(y) + O(s^{-\alpha + \rho}).$$

Applying Theorem 1A with $C = \int_{\partial V} J_0(y) / \lambda(y) \, d\mathcal{H}_g^{k-1}(y)$ yields the result. $\square$

The consequence is immediate: if the margin gradient degenerates as $|\nabla m|_g \sim m^\alpha$ near the boundary, then $\beta = 1 - \alpha$. For instance, the strongest deviation observed in our experiments — OPT-1.3B under extreme constraint conflict with $\beta \approx 0.667$ — corresponds to a coarea singularity exponent of $\alpha \approx 0.333$. The effective coarea density at the boundary behaves as $A(s) \sim s^{-1/3}$, a mild but significant departure from the regular regime.


## 3.3 Empirical Sampling Measure Version

Theorems 1A and 1B are stated in terms of the Riemannian volume measure $\mu_g$. However, the experimentally observed scaling exponent is estimated from sampled hidden states, which follow an empirical distribution determined by the input corpus and the context. We now formulate the version of the theorem that directly corresponds to experimental measurement.

Before stating the theorem, we motivate the key assumption. The singularity of the coarea density near the boundary is not an arbitrary mathematical hypothesis but a consequence of the functional role of context in language models. Context acts as a projection operator that reduces the possibility space (Ishibashi, 2025). A single coherent constraint removes probability mass from irrelevant regions of the semantic manifold, shrinking the solution manifold $M_{\text{solution}}$ while preserving its geometric regularity. When multiple constraints are mutually consistent, the reduction compounds and the solution manifold narrows further, but its boundary structure remains smooth.

When constraints conflict, however, each constraint attempts to remove probability mass from regions favored by the other. A format constraint ("output valid JSON") suppresses tokens associated with natural prose; a persona constraint ("write poetically") suppresses tokens associated with structured formatting. The hidden states that partially satisfy both constraints — without fully satisfying either — are precisely those located near the Voronoi boundary, where no single token dominates the prediction. The resulting distribution therefore concentrates near $\partial V$, producing a sampling density $\rho_C(h)$ that diverges as $m(h) \to 0$. This boundary concentration is the mechanism by which the empirical coarea density $A_C(s)$ becomes singular. Theorem 2 (Section 4) will establish an additional, complementary mechanism: the Fisher metric itself degenerates along margin-relevant directions, causing the gradient term $|\nabla m|_g$ to vanish. Both mechanisms contribute to the singularity; the following theorem captures their combined effect through the empirical coarea density.

**Theorem 1C** (Empirical Scaling Transition).
*Let $\nu_C$ be the empirical distribution over hidden states induced by context $C$. Assume $\nu_C$ is absolutely continuous with respect to $\mu_g$:*
$$d\nu_C(h) = \rho_C(h) \, d\mu_g(h),$$
*where $\rho_C$ is the sampling density. Define the empirical expressibility gap*
$$\eta_C(\varepsilon) := \nu_C(\{h \in M : 0 < m(h) < \varepsilon\}).$$

*Assume the empirical coarea density*
$$A_C(s) := \int_{\{m = s\}} \frac{\rho_C(h)}{|\nabla m(h)|_g} \, d\mathcal{H}_g^{k-1}(h)$$
*satisfies $A_C(s) = C_C \cdot s^{-\alpha_C} + O(s^{-\alpha_C + \delta})$ with $C_C > 0$ and $0 \leq \alpha_C < 1$.*

*Then*
$$\eta_C(\varepsilon) = \frac{C_C}{1 - \alpha_C} \varepsilon^{1-\alpha_C} + O(\varepsilon^{1 - \alpha_C + \delta}),$$
*and the empirical scaling exponent is $\beta_C = 1 - \alpha_C$.*

**Proof.** Apply the coarea formula to the measure $d\nu_C = \rho_C \, d\mu_g$:

$$\eta_C(\varepsilon) = \int_{\{0 < m < \varepsilon\}} \rho_C(h) \, d\mu_g(h) = \int_0^\varepsilon \int_{\{m = s\}} \frac{\rho_C(h)}{|\nabla m(h)|_g} \, d\mathcal{H}_g^{k-1}(h) \, ds = \int_0^\varepsilon A_C(s) \, ds.$$

The remainder of the proof is identical to Theorem 1A. $\square$

Theorem 1C is the backbone result for this paper, because it identifies two distinct mechanisms by which the empirical coarea density can become singular. The first is gradient degeneration: $|\nabla m|_g$ vanishes near the boundary, as in Theorem 1B. The second is density concentration: $\rho_C(h)$ diverges near the boundary, meaning that constraint conflict pushes the sampling distribution toward near-boundary states. In practice, both mechanisms may operate simultaneously. The experimental observation that constraint conflict both shifts the margin distribution toward zero (density concentration) and reduces the Fisher boundary distance (gradient degeneration in the Fisher metric) suggests that the observed $\alpha_C > 0$ reflects a combination of the two effects.

This distinction matters because it determines the correct interpretation of the experimental results. If $\beta < 1$ arose solely from density concentration (with the margin gradient remaining regular), then the underlying manifold geometry would be intact — only the sampling measure would have changed. If it arose solely from gradient degeneration, then the manifold geometry itself would be degraded. The experimental evidence (Fisher eigenvalue contraction, Fisher boundary distance collapse) supports the presence of genuine geometric degeneration, but the density-concentration pathway cannot be excluded and likely contributes as well.


## 3.4 Tightness

The exponent $\beta = 1 - \alpha$ in Theorems 1A–1C is optimal; it cannot be improved without additional assumptions.

**Proposition** (Tightness). *For every $\alpha \in [0, 1)$, there exists a Riemannian manifold $(M, g)$ and margin function $m$ satisfying the assumptions of Theorem 1A such that $\eta(\varepsilon) = \Theta(\varepsilon^{1-\alpha})$.*

**Proof.** Let $M = [0, 1] \times B$ where $B$ is a compact $(k-1)$-dimensional manifold, and define $m(x, y) = x^q$ for $q = 1/(1-\alpha)$. Then $\{m < \varepsilon\} = \{x < \varepsilon^{1/q}\}$, so $\mu(\{m < \varepsilon\}) \asymp \varepsilon^{1/q} = \varepsilon^{1-\alpha}$. Meanwhile, $|\nabla m| = q x^{q-1} = q m^{(q-1)/q} = q m^\alpha$, confirming that the gradient degenerates at rate $\alpha$ and the coarea density singularity is $A(s) \sim s^{-\alpha}$. The exponent $1 - \alpha$ is achieved exactly. $\square$


## 3.5 Critical Remark on Fisher Boundary Distance

The Fisher boundary distance, defined in Section 2 as

$$d_F(h) = \frac{m(h)}{\sqrt{v^\top G(h)^+ v}} = \frac{m(h)}{|dm|_{g_F^*}},$$

where $v = w_{t^*} - w_{t^{**}}$, is the natural measure of boundary proximity in the Fisher geometry. The experimental observation that $d_F$ contracts under constraint conflict (Section 7.4) is consistent with the scaling transition, but the relationship between $d_F$ contraction and the exponent $\beta$ requires care.

If the Fisher dual norm $|dm|_{g_F^*}$ vanishes near the boundary — that is, $|dm|_{g_F^*} \sim m^\alpha$ with $\alpha > 0$ — then the coarea formula with respect to the Fisher volume measure yields $\beta < 1$, consistent with the observed scaling transition.

However, the converse situation must be noted. If instead the Fisher dual norm *diverges* near the boundary — $|dm|_{g_F^*} \sim m^{-\alpha}$ with $\alpha > 0$ — then the coarea integrand $1/|dm|_{g_F^*} \sim m^\alpha$ is actually *suppressed*, and the Fisher-volume expressibility gap would scale as $\eta(\varepsilon) \sim \varepsilon^{1+\alpha}$, giving $\beta > 1$, not $\beta < 1$.

The resolution is that the experimentally measured $\eta(\varepsilon)$ is not computed with respect to the Fisher volume measure but with respect to the empirical sampling measure $\nu_C$. The observed $\beta < 1$ therefore reflects the behavior of the empirical coarea density $A_C(s)$, which incorporates both the (possibly degenerate) gradient and the (possibly concentrated) sampling density. Fisher boundary distance contraction is evidence of geometric degeneration near the boundary, but it is the combined singularity in $A_C(s)$ — captured by Theorem 1C — that determines the scaling exponent.

The strongest valid statement is therefore:

> The observed $\beta < 1$ proves a singularity in the empirical coarea density $A_C(s)$. Fisher distance collapse is compatible with this singularity, but is not by itself sufficient to determine $\beta$ unless the relationship between Fisher geometry and the empirical sampling measure is specified.


---
## Notes (not for publication)
- Word count: ~2400
- References used: Mabrok (2026) Theorem 10.5, coarea formula (standard Riemannian geometry)
- Connects to: Section 2 (definitions), Section 4 (mechanism for α > 0), Section 7.2-7.3 (experimental verification)
- Three independent AI derivations (Grok, Gemini, ChatGPT) converged on the same proof structure; primary source: Grok's 1A/1B/1C decomposition with Gemini's Fisher metric formulation and ChatGPT's tightness argument
- Grok's critical remark on d_F incorporated in Section 3.5 — this is important for reviewer defense
