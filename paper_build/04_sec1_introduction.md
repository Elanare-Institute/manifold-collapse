# Section 1: Introduction

Large language models fail in ways that resist systematic explanation. A model that flawlessly summarizes a document may hallucinate when asked to summarize the same document while simultaneously maintaining a formal tone and outputting valid JSON. A system that handles short contexts reliably degrades as context length increases, even when the additional context is relevant and well-structured (Hong et al., 2025; Paulsen, 2025). Instruction-tuned models that can follow individual instructions with high accuracy fail catastrophically when instructions conflict (Geng et al., 2025). These failure patterns — context rot, instruction hierarchy breakdown, hallucination under constraint conflict — have been extensively documented empirically, but they lack a unifying theoretical explanation.

Mabrok (2026) introduced a mathematical framework that brings these phenomena within reach of formal analysis. By modeling the contextual hidden states of a transformer as points on a Riemannian submanifold equipped with the Fisher information metric, Mabrok defined the expressibility gap — the fraction of the semantic manifold where the finite vocabulary fails to provide confident token assignments — and proved a linear volume scaling law (Theorem 10.5): under regularity conditions including a positive margin gradient lower bound, the expressibility gap grows linearly with the margin threshold. Brett (2026) confirmed this prediction empirically at $R^2 = 0.9997$ on a 4B-parameter model, and demonstrated that the Voronoi tessellation of the manifold is plastically reshapable through post-hoc optimization.

These results characterize the manifold when it is geometrically well-behaved. The question this paper addresses is: *when do the regularity conditions fail, and what happens when they do?*

We answer this question through three theoretical contributions and a comprehensive experimental validation. First, we prove a **scaling regime transition theorem** (Theorem 1): when the empirical coarea density near the Voronoi boundary becomes singular — that is, when the density of near-boundary states per unit margin diverges as a power law $A(s) \sim s^{-\alpha}$ — the Mabrok linear scaling $\eta(\varepsilon) \sim \varepsilon$ transitions to a sub-linear power law $\eta(\varepsilon) \sim \varepsilon^{1-\alpha}$, with scaling exponent $\beta = 1 - \alpha$. The Mabrok result is recovered as the special case $\alpha = 0$. The theorem is tight: the exponent cannot be improved without additional assumptions.

Second, we prove that **constraint conflict induces Fisher metric degeneration** (Theorem 2): when conflicting constraints diffuse probability mass across $K$ competing token alternatives, the Fisher information in the margin direction is bounded by $O(1/K)$. This provides a concrete, information-geometric mechanism by which context-level conflict translates to manifold-level geometric degradation.

Third, we formalize **Manifold Collapse** (Theorem 3) as the condition under which the expressibility gap exceeds the Mabrok linear prediction by an unbounded factor, and prove that any positive coarea singularity ($\alpha > 0$, however small) is sufficient for this divergence.

We validate these results experimentally on six transformer architectures spanning two orders of magnitude in parameter count (124M to 1.5B), using five levels of progressively intensifying constraint conflict. Under extreme conflict, four of six models exhibit statistically significant scaling collapse, with $\beta$ as low as 0.667 (95\% CI $[0.595, 0.743]$) — well below the range reported by Mabrok. Fisher boundary distance contracts fivefold, Fisher metric eigenvalues contract by 50\%, and the coupling between prediction entropy and Voronoi margin weakens from $\rho = -0.49$ to $\rho = -0.20$. For the strongest collapse cell, the coarea density fit yields $\alpha = 0.324$, predicting $\beta = 0.676$ against the observed 0.667 — a discrepancy of 0.009.

Beyond the specific theorems, we propose a **three-phase classification** (Proposition 4) of how manifolds respond to constraint conflict: Navigation (the manifold remains connected and constraints enrich the output), Collapse (the solution manifold degenerates and the expressibility gap diverges), and Fragmentation (the manifold splits into disconnected components, producing hallucination-like incoherence). This classification is conjectural and awaits topological validation, but it offers a geometric language for phenomena that have previously been described only in behavioral terms.

The concept of Manifold Collapse was first introduced informally by Ishibashi (2025), who proposed viewing LLMs as operators within a Natural Language Virtual Machine and defined hallucination as undefined behavior resulting from conflicting constraints collapsing the solution manifold. The present paper provides the information-geometric formalization of that concept, grounding it in Mabrok's latent semantic manifold framework and validating it experimentally.

All code, data, and figure-generation scripts are available at \url{https://github.com/Elanare-Institute/manifold-collapse}.


---
## Notes (not for publication)
- Word count: ~900
- Structure: Hook (failure patterns) → Framework (Mabrok/Brett) → Gap (when do regularity conditions fail?) → Contributions (3 theorems + experiments + 3-phase) → Key numbers → Proposition 4 → Origin (Ishibashi 2025) → Repo
- All key numbers appear: β=0.667, CI, 5× d_F, 50% eigenvalue, ρ shift, Δβ=0.009
- Ishibashi (2025) cited as concept origin, Mabrok (2026) as formal framework, Brett (2026) as empirical predecessor
- The hook avoids jargon — a reviewer unfamiliar with information geometry should understand the first paragraph
