# Section 8: Discussion


## 8.1 Three-Phase Classification of Manifold Response

The experimental results reveal that not all models respond to constraint conflict in the same way. Four of six models exhibit monotonic slope decrease with increasing conflict intensity, consistent with the Collapse phase. Two models — Pythia-160M and GPT-2-XL — show non-monotonic behavior, with their minimum slopes occurring at intermediate conflict levels rather than at extreme conflict. We propose that this heterogeneity reflects a broader classification of manifold responses to constraint conflict.

**Proposition 4** (Three-Phase Classification).
*Let $M_{\text{solution}}(C)$ denote the set of hidden states reachable under context $C$ with margin $m(h) \geq \varepsilon$ for some utility threshold $\varepsilon > 0$, and let $H_0(M_{\text{solution}})$ denote its zeroth Betti number (the number of connected components). The manifold's response to constraint conflict falls into three phases:*

*Phase I — Navigation.* $H_0(M_{\text{solution}}) = 1$, $\operatorname{vol}(M_{\text{solution}}) > 0$, and $\beta \approx 1$. The solution manifold remains connected and geometrically regular. Conflicting constraints introduce local tension but geodesic detours exist that circumvent the conflict zones without passing through the Voronoi boundary. The model can route around incompatible demands, and the interaction of constraints may enrich rather than degrade the output space. Observable signature: stable $\beta$, stable $d_F$, strong entropy-margin coupling.

*Phase II — Collapse.* $\operatorname{vol}(M_{\text{solution}}) \to 0$ and $\beta < 1$. The solution manifold degenerates as near-boundary mass accumulates faster than the Mabrok linear prediction. The coarea density becomes singular ($\alpha > 0$), and the model is increasingly forced to generate tokens from states of geometric ambiguity. This is the phase most directly supported by our experimental evidence. Observable signature: $\beta < 1$ (statistically significant), $d_F$ contraction, Fisher eigenvalue degeneration, entropy-margin decoupling.

*Phase III — Fragmentation.* $H_0(M_{\text{solution}}) > 1$. The solution manifold splits into disconnected components. The model may jump between incompatible local completions, producing outputs that are internally inconsistent — each fragment may be locally coherent but globally contradictory. This gives a geometric interpretation of hallucination-like behavior: the model is not merely uncertain within a single connected solution space but moving among disconnected semantic basins. Observable signature: non-monotonic $\beta$, high output variance across prompts, unstable runner-up token pairs.

Proposition 4 is stated as a conjecture, not a theorem, because we have not directly measured the topological invariants ($H_0$) that distinguish the phases. The experimental evidence is suggestive: the non-monotonic behavior of Pythia-160M and GPT-2-XL — where extreme conflict produces a *higher* slope than strong conflict — is consistent with a transition from Collapse to Fragmentation. In the Fragmentation phase, the manifold splits into disconnected components, each of which may individually satisfy the Mabrok regularity conditions even as the global structure is destroyed. The slope, which measures global near-boundary mass, could therefore recover or even improve locally while the qualitative failure mode shifts from ambiguity to incoherence.

Persistent homology (Fay et al., 2026) provides the natural tool for testing this conjecture. By tracking the zeroth Betti number $H_0$ of the hidden-state point cloud as a function of conflict intensity, one could directly observe the transition from a single connected component (Navigation/Collapse) to multiple disconnected components (Fragmentation). We leave this measurement to future work.


## 8.2 Relationship to Prior Work

**Context Rot.** The monotonic degradation of LLM performance with increasing context length, documented empirically by Hong, Troynikov, and Huber (Chroma, 2025) across 18 frontier models and quantified by Paulsen (2025) through the Maximum Effective Context Window concept, has lacked a geometric explanation. Our framework provides one: increasing context length increases the number and potential severity of constraint interactions (explicit instructions, retrieved documents, conversation history, implicit persona cues), raising the effective conflict intensity $\tau$. When $\tau$ exceeds the model-specific onset of scaling collapse, the coarea density becomes singular and the expressibility gap exceeds the linear Mabrok prediction. Context Rot is, in this interpretation, a manifestation of incipient Manifold Collapse driven by the accumulation of weakly conflicting contextual signals.

**Hallucination Basins.** Cherukuri and Varshney (2026) independently proposed a geometric framework for hallucination, modeling it as the collapse of latent trajectories into attractor basins. Their theory identifies task-answer-set cardinality as the cause of geometric collapse, while ours identifies contextual constraint conflict. The two theories address complementary aspects of the same phenomenon: ours characterizes the *trigger* (what causes the manifold to degenerate), while theirs characterizes the *post-collapse dynamics* (where the degenerate trajectories end up). A unified theory would connect the onset of coarea singularity (our Theorem 1) to the formation of attractor basins (their framework), with the Fragmentation phase (Proposition 4, Phase III) as the bridge.

**Instruction Hierarchy Failures.** Geng et al. (2025) demonstrated that six state-of-the-art language models cannot reliably enforce simple format constraints when they conflict with pretraining-derived social cues, a phenomenon they call "Control Illusion." Our results provide a geometric substrate for this observation: the format constraint and the social cue define incompatible Voronoi regions, and the model's hidden states are pushed toward the boundary between them. The resulting $K$-diffusion (Theorem 2) degenerates the Fisher metric precisely in the direction needed to distinguish between the competing instruction sources.

**Over-Specification Paradox.** Mikinka (2025) identified an empirical threshold ($S^* = 0.509$) above which additional specification in prompts *quadratically* degrades model performance. This finding is consistent with Theorem 3B: even mild coarea singularity ($\alpha > 0$, however small) produces a divergent ratio $\eta_C / \eta_0 \sim \varepsilon^{-\alpha}$ near the boundary. The quadratic degradation rate Mikinka observes may reflect the specific functional form of the conflict-to-$\alpha$ mapping for the models tested, rather than a universal exponent.

**Mabrok (2026) and Brett (2026).** Our results are direct extensions of the latent semantic manifold framework. Mabrok established the linear scaling law under regularity conditions; we characterize what happens when those conditions fail. Brett confirmed the framework's empirical validity ($R^2 = 0.9997$) and demonstrated that the Voronoi tessellation is plastically reshapable through post-hoc margin refinement; we show that constraint conflict can destructively reshape it. Brett's finding that margin maximization becomes destructive at high intensity (flip ratio degrades from 2.9× to 0.4× at $\lambda_{\text{MRP}} = 1.0$) is itself a mild instance of Manifold Collapse: forcing margin expansion along directions that violate the manifold's natural Fisher geometry produces escalating damage, consistent with the causal chain of Section 4.3.


## 8.3 Practical Implications

**Context Refactoring.** The causal chain from constraint conflict to coarea singularity (Section 4.3) suggests a design principle for context construction: constraints should be *orthogonalized* to minimize their mutual interference. In the Mabrok-Voronoi framework, this means ensuring that the token sets favored by different constraints occupy non-overlapping Voronoi regions. Practically, this corresponds to separating format instructions from content reasoning, isolating persona cues from task specifications, and avoiding contradictory implicit constraints in few-shot examples. The formal criterion is that the Jensen-Shannon conflict $\Delta_{\text{JS}}$ between single-constraint distributions should remain below the model-specific collapse threshold.

**Adversarial Constraint Testing.** The scaling exponent $\beta$ provides a quantitative diagnostic for detecting incipient Manifold Collapse. Before deploying a context configuration in production, one can estimate $\beta$ from a sample of hidden states and flag configurations where the 95% confidence interval for $\beta$ excludes unity. This is more informative than simply monitoring output quality, because $\beta$ detects geometric degradation before it manifests as visible output failures — the coarea singularity may already be present ($\alpha > 0$) even when the model's outputs appear superficially acceptable.

**$\beta$ Monitoring.** For production systems that process varying contexts, real-time monitoring of the margin distribution — and particularly its near-boundary scaling behavior — can serve as an early warning system for Manifold Collapse. A sustained decrease in the empirical $\beta$ below a model-specific threshold signals that the context's constraint structure is approaching the collapse regime, and the context should be simplified or refactored.


## 8.4 Limitations

Several limitations of the present study should be acknowledged.

*Non-chat models.* The six models used in our experiments (GPT-2, OPT, Pythia families) are base language models without instruction tuning. Constraint conflict was injected by prepending constraint text to the input, not through a formal system-prompt mechanism. Instruction-tuned models may respond differently to constraint conflict — their training explicitly addresses instruction following and may confer partial robustness to conflicting constraints. The degree to which our results generalize to instruction-tuned and RLHF-aligned models is an open question.

*Sample size.* Our experiments used approximately 1,800 token positions per condition (30 passages × 60 tokens). While sufficient for bootstrap confidence interval estimation and for detecting the strong deviations observed (8/30 cells significant at 95%), larger samples would improve the power to detect milder deviations and would enable more reliable coarea density estimation in the near-boundary regime.

*Gradient approximation.* The tied-weight approximation $\nabla_h m = w_{t^*} - w_{t^{**}}$ is exact within each Voronoi cell for the logit margin, but it does not capture the position-dependent Fisher sensitivity that Theorem 2 identifies as the degeneration mechanism. Our Phase 2D measurements (Fisher boundary distance, eigenvalue analysis) address this limitation by directly computing the Fisher dual norm, but a full autograd-based gradient computation would provide additional confirmation.

*Anomalous models.* Two of six models (Pythia-160M, GPT-2-XL) show non-monotonic or reversed slope behavior under extreme conflict. While we interpret this as possible evidence of Fragmentation (Section 8.1), alternative explanations — including model-specific artifacts, tokenizer effects, or insufficient conflict intensity — cannot be excluded without further investigation.

*Coarea density estimation.* The direct estimation of $A_C(s)$ from histograms of 1,800 margin values produces noisy fits ($R^2$ typically 0.0–0.2), limiting the quantitative verification of Theorem 1C to the strongest collapse cells. Kernel density estimation or larger sample sizes would improve this diagnostic, but the slope-based test ($\beta$ via bootstrap CI) remains the primary and more robust evidence.

*Asymptotic vs. finite-$\varepsilon$ regime.* Theorems 1A–1C are asymptotic results ($\varepsilon \to 0^+$). The experimentally measured $\beta$ is a finite-scale exponent estimated over a specific range of $\varepsilon$ values. The near-perfect agreement for the strongest collapse cell ($|\Delta\beta| = 0.009$) suggests that the asymptotic regime is reached under extreme conflict, but the larger average discrepancy ($|\Delta\beta| = 0.219$) indicates that finite-$\varepsilon$ corrections are substantial for milder conditions.


---
## Notes (not for publication)
- Word count: ~2400
- References used: Chroma 2025, Paulsen 2025, Cherukuri & Varshney 2026, Geng et al. 2025, Mikinka 2025, Mabrok 2026, Brett 2026, Fay et al. 2026, Robinson et al. 2025, Valeriani et al. 2023, Wallace et al. 2024
- 8.1 Three-phase is the most speculative part — stated as Proposition (conjecture), not Theorem. Persistent homology for H₀ tracking is explicitly left to future work
- 8.2 connects to 5 specific prior works — each with a one-paragraph explanation of the relationship
- 8.3 is deliberately practical — context refactoring, adversarial testing, β monitoring are actionable
- 8.4 lists 6 specific limitations — this is generous (many papers list 3-4). The honesty strengthens the paper
- The "dog person" insight (矛盾があっても迂回路が残っていればNavigationが起きる) is present in Phase I of Proposition 4 without any specific example — pure geometry
