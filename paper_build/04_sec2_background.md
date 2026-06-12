# Section 2: Background and Notation

We summarize the mathematical framework on which this paper builds. The core apparatus — the latent semantic manifold, Fisher information metric, Voronoi tessellation, and expressibility gap — was developed by Mabrok (2026) and empirically extended by Brett (2026). We restate the essential definitions and the linear scaling theorem to make the present paper self-contained.


## 2.1 The Latent Semantic Manifold

A transformer-based language model maps an input token sequence through $L$ layers of attention and feedforward transformations, producing contextual hidden states $h^{(\ell)} \in \mathbb{R}^d$ at each layer $\ell$. Following Mabrok (2026, Hypothesis 4.1), we model the set of final-layer hidden states as lying on a smooth, compact, connected Riemannian submanifold $(M, g)$ of intrinsic dimension $k \ll d$ embedded in $\mathbb{R}^d$. This manifold hypothesis is supported by intrinsic dimension estimates showing that hidden states occupy only 1–3\% of the ambient dimension across multiple architectures (Mabrok, 2026; Valeriani et al., 2023; Ansuini et al., 2019), and by the finding that raw token embeddings (layer 0) violate the manifold hypothesis while contextual representations (layers 1 and beyond) satisfy it (Robinson et al., 2025).

The model's unembedding matrix $W \in \mathbb{R}^{N \times d}$, where $N = |V|$ is the vocabulary size, maps hidden states to logit vectors. The logit for token $t$ at hidden state $h$ is

$$\ell_t(h) = \langle w_t, h \rangle + b_t,$$

where $w_t$ is the $t$-th row of $W$ and $b_t$ is a bias term. The token probability distribution is $p(t \mid h) = \operatorname{softmax}(\ell(h))_t$.

**Fisher information metric.** The language model defines a smooth map from the manifold to the probability simplex: $h \mapsto p(\cdot \mid h) \in \Delta^{N-1}$. The pullback of the Fisher–Rao metric through this map equips $M$ with a natural Riemannian structure. In ambient coordinates, the Fisher information matrix at $h$ is

$$G(h) = W^\top \Sigma_p W, \qquad \Sigma_p = \operatorname{diag}(p) - p p^\top,$$

where $p = p(\cdot \mid h)$ is the token probability vector (Mabrok, 2026, Proposition 5.2). The matrix $\Sigma_p$ is the covariance of the categorical distribution over the vocabulary, and $G(h)$ measures the sensitivity of the token distribution to perturbations of the hidden state. Two hidden states that produce nearly identical distributions are metrically close under the Fisher metric, regardless of their Euclidean separation.


## 2.2 Voronoi Tessellation and the Expressibility Gap

**Voronoi margin.** For a hidden state $h \in M$, let $t^*(h) = \arg\max_t \ell_t(h)$ be the top-predicted token and $t^{**}(h) = \arg\max_{t \neq t^*} \ell_t(h)$ be the runner-up. The Voronoi margin is

$$m(h) = \ell_{t^*}(h) - \ell_{t^{**}}(h) \geq 0.$$

The margin measures how confidently the model assigns a token to a given hidden state. States with large margins lie deep inside Voronoi regions; states with small margins lie near the boundary between competing tokens.

**Voronoi boundary.** The boundary $\partial V = \{h \in M : m(h) = 0\}$ is the locus of maximal ambiguity, where the model is undecided between two or more tokens.

**Expressibility gap.** The normalized expressibility gap at threshold $\varepsilon$ is

$$\eta(\varepsilon) = \frac{\mu_g(\{h \in M : m(h) < \varepsilon\})}{\operatorname{vol}_g(M)},$$

where $\mu_g$ is the Riemannian volume measure induced by $g$. The function $\eta: [0, \infty) \to [0, 1]$ is monotonically non-decreasing, with $\eta(0) = 0$ generically. Its growth rate characterizes how well the vocabulary covers the semantic manifold: slowly growing $\eta$ indicates good coverage, while rapidly growing $\eta$ indicates that much of the semantic space is poorly captured by the discrete vocabulary.

**Boundary distances.** Within a single Voronoi cell (where $t^*$ and $t^{**}$ are constant), the margin gradient is $\nabla_h m = w_{t^*} - w_{t^{**}}$, which is exact for the logit margin. The Euclidean boundary distance is

$$d_E(h) = \frac{m(h)}{\|w_{t^*} - w_{t^{**}}\|}.$$

The Fisher boundary distance, which accounts for the information-geometric sensitivity, is

$$d_F(h) = \frac{m(h)}{|dm|_{g_F^*}} = \frac{m(h)}{\sqrt{v^\top G(h)^+ v}},$$

where $v = w_{t^*} - w_{t^{**}}$ and $G(h)^+$ is the pseudoinverse of the Fisher metric. Unlike $d_E$, the Fisher distance $d_F$ depends on $h$ continuously through the softmax covariance $\Sigma_p(h)$, making it sensitive to context-dependent changes in the token distribution.


## 2.3 Mabrok's Linear Scaling Theorem

We restate the theorem that our work generalizes.

**Theorem (Mabrok, 2026; Theorem 10.5).** *Let $(M, g)$ be a compact $k$-dimensional Riemannian manifold with $k \geq 2$. Suppose the Voronoi boundary $\partial V$ is a finite union of smooth $(k-1)$-dimensional submanifolds with second fundamental form bounded by $\kappa_\partial$. Suppose the margin gradient satisfies $\|\nabla m(h)\|_g \geq \lambda > 0$ in a neighborhood of $\partial V$. Then, for $0 < \varepsilon < \varepsilon_0 = 1/(2\kappa_\partial)$,*

$$\eta(\varepsilon) = \frac{\mathcal{H}^{k-1}(\partial V)}{\lambda \cdot \operatorname{vol}(M)} \cdot \varepsilon + O(\varepsilon^2),$$

*where $\mathcal{H}^{k-1}(\partial V)$ is the $(k-1)$-dimensional Hausdorff measure of the boundary.*

The proof proceeds via the coarea formula, decomposing the near-boundary volume into an integral over level sets of the margin function. The key regularity conditions are: (R1) compactness, (R2) smooth boundary, (R3) bounded second fundamental form $\|II\| \leq \kappa_\partial$, and (R4) positive margin gradient lower bound $\|\nabla m\| \geq \lambda > 0$. The present paper investigates what happens when these conditions — particularly (R4) — fail under constraint conflict.


## 2.4 Empirical Extensions

Brett (2026) extended Mabrok's framework in three directions relevant to our work. First, Brett identified a bfloat16 margin quantization artifact that systematically depresses $R^2$ in the log-log scaling regression, and provided a float32 recomputation technique that recovers $R^2 = 0.9997$ on Qwen3.5-4B-Base — the strongest confirmation of Theorem 10.5 to date. We adopt this technique in all our experiments.

Second, Brett discovered a mid-layer geometric ambiguity regime: at intermediate transformer layers, the correlation between cross-entropy loss and virtual Voronoi margin (computed by projecting intermediate hidden states through the final unembedding matrix) becomes negative. This indicates that positions ultimately predicted correctly may remain geometrically ambiguous at intermediate depths. We extend this finding to the constraint conflict setting in Section 7.7.

Third, Brett demonstrated that the Voronoi tessellation of a converged model is plastically reshapable through post-hoc margin refinement, with Fisher information distance maximization providing a low-damage mechanism for compressing the expressibility gap. This establishes that the Voronoi geometry is malleable — a prerequisite for our claim that constraint conflict can destructively reshape it.


## 2.5 Context as Projection Operator

We define context informally as the aggregate of all input states presented to the model, including system instructions, user prompts, conversation history, and retrieval-augmented data. Following Ishibashi (2025), context acts as a projection operator on the possibility space: it constrains the set of reachable hidden states by biasing the model's attention and feedforward computations toward a subset of the manifold.

We decompose context into explicit constraints $C_{\text{ex}}$ (direct format or content instructions) and implicit constraints $C_{\text{im}}$ (persona, tone, or stylistic bindings inferred from the context). When $C_{\text{ex}}$ and $C_{\text{im}}$ are mutually compatible, the combined context narrows the solution manifold without disrupting its geometric regularity. When they conflict — for example, a format instruction requiring structured output combined with a persona instruction encouraging free-form prose — the resulting tension pushes hidden states toward the Voronoi boundary, where the competing constraints are partially but incompletely satisfied. The formal treatment of constraint conflict and its geometric consequences is developed in Section 4.


---
## Notes (not for publication)
- Word count: ~1500
- All definitions faithfully restate Mabrok (2026); notation is consistent with Sections 3-5
- 2.4 gives Brett credit for three specific contributions we build on
- 2.5 sets up Section 4 without duplicating it
- Fisher metric derivation (Proposition 5.2) is cited but not re-proved
