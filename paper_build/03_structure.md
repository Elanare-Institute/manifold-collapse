# Paper Structure

## Target Journal
Neural Computation (MIT Press) — ~25-30 pages, theorems with proofs, experimental validation

## Author
Franny Philos Sophia
Elanare Institute
franny.philos.sophia@elanare.jp
ORCID: 0009-0004-7089-5265

## Section Outline

### 1. Introduction (~1500 words)
- Hook: LLM reliability failures (hallucination, context rot, constraint conflict) lack unified geometric explanation
- Mabrok (2026): latent semantic manifold framework, Theorem 10.5 linear scaling
- Brett (2026): empirical confirmation R²=0.9997, Voronoi plasticity
- Gap: When do these regularity conditions break? What happens when they do?
- This paper: prove scaling regime transition under constraint conflict
- Contribution summary (4 theorems + experimental validation)
- Relationship to Ishibashi (2025) "Beyond the Parrot"
- References: Chroma 2025, Paulsen 2025, Geng et al. 2025, Cherukuri & Varshney 2026, Fay et al. ICLR 2026

### 2. Background and Notation (~1500 words)
- 2.1 Latent semantic manifold (Mabrok definitions: Fisher metric, Voronoi margin, expressibility gap)
- 2.2 Mabrok Theorem 10.5 (formal restatement with all 4 regularity conditions)
- 2.3 Brett (2026) extensions (float32 recomputation, mid-layer ambiguity, Fisher MRP)
- 2.4 Context as projection operator (informal setup for Section 4)
- Cross-references: uses definitions restated from Mabrok (2026); sets up notation for Sections 3-5

### 3. Scaling Regime Transition (~2500 words)
- 3.1 Theorem 1A: General coarea density form (A(s) ~ s^{-α} ⟹ η(ε) ~ ε^{1-α})
  - Full proof via coarea formula
  - Mabrok recovered as α=0 special case
- 3.2 Theorem 1B: Gradient degeneration version (collar parametrization)
  - Proof connecting ‖∇m‖ ~ m^α to the general form
- 3.3 Theorem 1C: Empirical sampling measure version (BACKBONE THEOREM)
  - Incorporates sampling density ρ_C(h)
  - Distinguishes gradient vanishing from density concentration
  - This is what the experiments actually measure
- 3.4 Tightness (model case showing exponent is optimal)
- 3.5 Critical remark on Fisher distance (d_F contraction alone ≠ β<1; need gradient vanishing OR density concentration)
- Cross-references: builds on 2.2; provides mathematical foundation for experimental Section 7.2-7.3

### 4. Constraint Conflict Induces Fisher Degeneration (~2000 words)
- 4.1 Formal definition of constraint conflict (Jensen-Shannon divergence, K-diffusion)
- 4.2 Theorem 2: Conflict → probability diffusion → a_{ij}⊤Σ_p a_{ij} ≤ 2c/K + r → Fisher degeneration
  - Full proof via categorical variance identity
  - Tightness (uniform distribution achieves the bound)
- 4.3 Connection: Theorem 2 supplies mechanism for α > 0 in Theorem 1
- Cross-references: uses Fisher metric from 2.1; explains mechanism behind experimental Section 7.4

### 5. Collapse Condition (~1500 words)
- 5.1 Definition of Manifold Collapse (strong boundary collapse: η_τ(ε)→1; scaling collapse: β<1)
- 5.2 Theorem 3A: Necessary and sufficient coarea criterion
- 5.3 Theorem 3B: Sufficient condition for exceeding linear Mabrok scaling
- 5.4 Threshold discussion (universal KL threshold not provable; observable β-threshold instead)
- Cross-references: synthesizes Theorems 1 and 2; experimentally supported in Section 7.2

### 6. Experimental Setup (~1500 words)
- 6.1 Models (table: 6 models, 2 scale groups, architecture specs)
- 6.2 Constraint design (5 levels, full text, design rationale)
- 6.3 Measurement pipeline (float32 recomputation, margin, expressibility gap, bootstrap CI, Fisher d_F, eigenvalue analysis, coarea density estimation)
- 6.4 Statistical methodology (bootstrap 1000×, KS test, Spearman correlation)
- 6.5 Code and data availability (GitHub: Elanare-Institute/manifold-collapse)

### 7. Results (~3500 words)
- 7.1 Baseline (Table 1: 6 models R²≥0.99, hourglass, slope≈1)
- 7.2 Slope deviation (★ Table 2: 30 cells slope+CI; Figure 1: CI plot; 8/30 significant)
- 7.3 Coarea density verification (Figure 2: A(s) log-log; Table 3: α vs predicted β vs observed β; Figure 3: scatter)
- 7.4 Fisher degeneration (Table 4: d_E, d_F, κ, λ_min)
- 7.5 Margin distribution shift (Figure 4: violin; KS results)
- 7.6 Entropy-margin decoupling (Table 5: Spearman ρ)
- 7.7 Mid-layer ambiguity (Figure 5: Spearman ρ vs depth)

### 8. Discussion (~2000 words)
- 8.1 Three-phase classification (Proposition 4: Navigation/Collapse/Fragmentation; Figure 6: phase diagram)
- 8.2 Relationship to prior work (Context Rot, Hallucination Basins, Control Illusion, Over-Specification Paradox)
- 8.3 Practical implications (context refactoring, adversarial testing, β monitoring)
- 8.4 Limitations (non-chat models, sample size, tied-weight approx, 2/6 anomalous models)

### 9. Conclusion (~500 words)
- Core result: β = 1-α
- Future work: persistent homology, Navigation theory, large-scale (10B+)

### References (~40-50 entries)

### Appendix
- A: Full 30-cell tables
- B: Constraint texts
- C: Implementation details
- D: Additional figures

## Cross-references
- Section 3 uses definitions from: Section 2
- Section 4 uses Fisher metric from: Section 2.1
- Section 5 synthesizes: Sections 3 and 4
- Section 7 validates: Sections 3 (7.2-7.3), 4 (7.4), 5 (7.2)
- Section 8 extends: all prior sections into conjecture/implications

## Estimated Total: ~17,000 words main text + appendices
