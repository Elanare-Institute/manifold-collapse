# When the Manifold Collapses: A Geometric Theory of Constraint Conflict in Large Language Models

## Core Argument
Mabrok (2026) proved that the expressibility gap η(ε) of LLM hidden-state manifolds obeys a linear scaling law (Theorem 10.5) under regularity conditions including a positive margin gradient lower bound λ > 0. We prove that contextual constraint conflict breaks this regularity condition, causing a scaling regime transition from η(ε) ~ ε to η(ε) ~ ε^{1-α} where α = 1-β is the coarea singularity exponent. This provides the first geometric explanation for empirically observed "Context Rot" phenomena.

## Key Claims
1. Coarea density singularity theorem: A(s) ~ s^{-α} ⟹ η(ε) ~ ε^{1-α}, generalizing Mabrok's linear scaling (Theorem 1)
2. Constraint conflict induces Fisher metric degeneration along margin-relevant directions (Theorem 2)
3. Manifold Collapse is characterized by a necessary-and-sufficient coarea criterion (Theorem 3)
4. Three-phase classification: Navigation / Collapse / Fragmentation (Proposition 4, conjecture)

## Potential Contributions
- First geometric explanation for Context Rot (Chroma 2025)
- Direct generalization of Mabrok (2026) Theorem 10.5 to the degenerate case
- Information-geometric bridge between constraint conflict and manifold degeneration
- Observable collapse diagnostic (β monitoring) for production LLM systems
- Three-phase framework unifying Context Rot, hallucination basins, and creative emergence

## Questions Resolved
- β ≠ 1 observed in 4/6 models under extreme constraint conflict (8/30 cells statistically significant)
- Fisher boundary distance d_F contracts 5× under strong conflict (OPT-125M)
- Fisher metric eigenvalue λ_min contracts 50% (GPT-2-XL)
- Coarea density A(s) ~ s^{-α} verified with α = 1-β consistency
- Entropy-margin coupling collapses (ρ: -0.489 → -0.203)

## Origin
The Manifold Collapse concept was first introduced informally in Ishibashi (2025, Zenodo DOI: 10.5281/zenodo.17909907) "Beyond the Parrot: Engineering the Solution Space of Natural Language VMs." This paper formalizes that concept using information geometry.
