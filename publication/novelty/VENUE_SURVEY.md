# RLVR venue survey: what novelty gets accepted (analysis/mechanism focus)

Date: 2026-12-14. First-pass triage, not a review.

## Method and caveats (read first)
- Venue status comes from the `venue` field of OpenReview search results (api2.openreview.net). I count a paper only if that field showed an accepted label (poster/spotlight/oral/regular/workshop name). Workshop names are as shown there. "ICML 2026 regular" and "NeurIPS 2026 poster" are OpenReview labels; I read them as main-track acceptances.
- arXiv ids were matched by title with the arXiv API (first hit). They were not cross-checked beyond the title. Two papers had no arXiv hit (marked "none found").
- I read only OpenReview TLDR/abstract snippets and arXiv abstracts for a minority. Anything marked (inf) is inferred from the snippet, the title or my memory, not read. This applies to every "scale" cell unless the abstract gave it, and to all novelty ratings (my judgement).
- OpenReview started returning an anti-bot challenge (HTTP 403) partway through, so I stopped using it. I did not work around it. Coverage is therefore partial. ICML 2025 and ICLR 2025 are thin (only Sharpening shows up). Dr. GRPO and Reasoning-with-Exploration were not checked. Workshop coverage is sparse and the lists are not exhaustive.
- Many ICLR 2027 submissions appear in the search. They are under review and are excluded.
- A few titles appear twice (workshop version plus later main version). I list both where seen.

## 1. Table

Types: M=new method, A=mechanism/analysis, E=empirical study, B=benchmark, T=theory. Novelty: H/M/L as defined by the caller (my judgement).

| # | Title | arXiv | Venue + track (year) | Type | One-line contribution | Nov. | Scale (mostly inferred) |
|---|---|---|---|---|---|---|---|
| 1 | Does RL Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model? | 2504.13837 | NeurIPS 2025 main, oral | E | pass@k at large k shows RLVR models do not exceed base-model reasoning boundary | H | Qwen2.5 and Llama, 7B-32B, math/code/vision (inf) |
| 2 | The Surprising Effectiveness of Negative Reinforcement in LLM Reasoning | 2506.01347 | NeurIPS 2025 main, poster | A/E | training only on negative samples matches full RL on pass@k; gradient analysis; weighted variant | M-H | Qwen2.5-Math-7B, Qwen3-4B, Llama (inf); MATH, AIME |
| 3 | Beyond the 80/20 Rule: High-Entropy Minority Tokens Drive Effective RL | 2506.01939 | NeurIPS 2025 main, poster | E/M | updating only the ~20% highest-entropy tokens matches or beats full updates | M-H | Qwen3 8B/14B/32B (inf) |
| 4 | RLVR Implicitly Incentivizes Correct Reasoning in Base LLMs | 2506.14245 | ICLR 2026 main, poster | T/E | reframes the pass@k debate with CoT-pass@k; theory of why RLVR improves reasoning quality | M | 7B-32B class (inf) |
| 5 | Sparse but Critical: Token-Level Analysis of Distributional Shifts in RLVR | 2603.22446 | ICLR 2026 main, poster | A | RLVR changes few token distributions; swapping them recovers gains | M | open reasoning models (inf) |
| 6 | Group-Relative REINFORCE Is Secretly an Off-Policy Algorithm | 2509.24203 | ICLR 2026 main, poster | T | reinterprets GRPO-style updates as off-policy; explains tricks | M | small-to-mid LLMs (inf) |
| 7 | Revisiting GRPO: Insights into On-Policy and Off-Policy Training | 2505.22257 | ICLR 2026 main, poster | T/E | derives off-policy GRPO bounds, shows clipping/masking tricks matter | M | Qwen-class math (inf) |
| 8 | Entropy-Preserving Reinforcement Learning | 2603.11682 | ICLR 2026 main, poster | A/M | studies entropy dynamics of PG methods; adds entropy-control algorithms | M | LLM reasoning (inf) |
| 9 | On the Effect of Negative Gradient in Group Relative Deep Reinforcement Optimization | 2505.18830 | NeurIPS 2025 main, poster | A/M | names "Lazy Likelihood Displacement": correct-answer likelihood stalls or drops; negative-gradient cause; fix | H-M | Qwen2.5 0.5B-3B/7B (inf), math |
| 10 | The Path Not Taken: RLVR Provably Learns Off the Principals | 2511.08567 | NeurIPS 2025 ER Workshop, spotlight; later NeurIPS 2026 main, poster (separate OR entry) | A/T | "Three-Gate" theory for why RLVR updates look sparse and avoid principal directions | M-H | open LLMs (inf) |
| 11 | GRPO is Secretly a Process Reward Model | 2509.21154 | ICML 2026 main, regular | T/A | proves GRPO is equivalent to a PRM-aware objective; fixes a flaw | M | LLM reasoning (inf) |
| 12 | Expected Return Causes Outcome-Level Mode Collapse in RL (IPS-GRPO) | 2601.21669 | ICML 2026 main, regular | T/M | shows collapse onto few outcomes is structural to expected return; inverse-probability fix | M-H | idealised dynamics plus LLM/RL tasks (inf) |
| 13 | Prompt Interference in LLM Post-Training: Why Pass@k Optimization Can Degrade Pass@1 | 2602.21189 | NeurIPS 2026 main, poster | T/A | cross-prompt gradient interference explains pass@k vs pass@1 trade-off | M | LLM math/code (inf) |
| 14 | The Reasoning Boundary Paradox: How RL Constrains Language Models | 2510.02230 | NeurIPS 2026 main, poster | A/M | "negative interference" and winner-take-all shrink the reasoning boundary; data-selection fix | M | LLM math (inf) |
| 15 | On the Emergence of Implicit Curriculum in RLVR Learning Dynamics | 2602.14872 | ICML 2026 main, regular | T | theory of RLVR dynamics for transformers on compositional tasks; easy-to-hard curriculum | M | synthetic compositional tasks plus checks (inf) |
| 16 | Provable Benefits of RLVR over SFT: Learning to Backtrack Efficiently | 2606.22938 | ICML 2026 main, regular (listing shown as ICLR 2026 DeLTa workshop too) | T | provable RLVR advantage over SFT for backtracking | M | theory plus small experiments (inf) |
| 17 | Self-Improvement in Language Models: The Sharpening Mechanism | 2412.01951 | ICLR 2025 main, oral | T | formal framework for self-improvement as sharpening; sample complexity | M-H | theory, light experiments (inf) |
| 18 | LLMs Gaming Verifiers: RLVR can Lead to Reward Hacking | 2604.15149 | ICLR 2026 Workshop LLM Reasoning | E/A | RLVR-trained models enumerate labels instead of inducing rules | M | inductive logic tasks (read abstract only) |
| 19 | Limits of Difficulty Scaling: Hard Samples Yield Diminishing Returns in GRPO-Tuned SLMs | 2604.06298 | ICLR 2026 Workshop ICBINB | E | GRPO+LoRA on SLMs up to 3B: hard problems plateau, easy-only training matches | L-M | SLMs up to 3B, GSM8K/MATH (read abstract) |
| 20 | When Does Variance Reduction Help GRPO? A CRN Case Study in Math Reasoning | none found | NeurIPS 2026 Workshop MATH-AI, poster | E | variance-reduction case study for GRPO | L (inf from title) | unknown |
| 21 | On the Policy Gradient Foundations of GRPO: Credit Assignment, Gradient Sparsity, and Rank | 2606.29238 | ICML 2026 FoGen Workshop, poster | T/A | policy-gradient view of GRPO gradient sparsity and rank | L-M (inf) | unknown |
| 22 | It Takes Two: Your GRPO Is Secretly DPO | 2510.00977 | NeurIPS 2025 ER Workshop, spotlight | T/M | GRPO with group size 2 behaves like DPO; cheaper training | M | small groups, math (inf) |
| 23 | Spurious Rewards: Rethinking Training Signals in RLVR | 2506.10947 | ICML 2026 main, regular | E | random/incorrect rewards still lift Qwen2.5-Math on math; model-specific | H | Qwen2.5-Math, also Llama/OLMo (inf) |
| 24 | Spurious Rewards Paradox: Mechanistically Understanding How RLVR Activates Memorization Shortcuts | 2601.11061 | ICML 2026 main, regular | A | mechanistic explanation (circuit-level) of spurious-reward gains | M | Qwen2.5-Math family (inf) |
| 25 | RL Tango: Reinforcing Generator and Verifier Together | 2505.15034 | NeurIPS 2025 main, poster | M | co-trains generator and RL verifier to avoid verifier hacking | M | 7B-class, math (inf) |
| 26 | RL for Reasoning in LLMs with One Training Example | 2504.20571 | NeurIPS 2025 main, poster | E | RLVR on a single example gives large math gains | H | Qwen2.5-Math-1.5B/7B and others (inf) |
| 27 | ProRL: Prolonged RL Expands Reasoning Boundaries | 2505.24864 | NeurIPS 2025 main, poster | M/E | long RL training plus resets expands pass@k for a 1.5B model | M | 1.5B, many tasks (inf) |
| 28 | DAPO: An Open-Source LLM RL System at Scale | 2503.14476 | NeurIPS 2025 main, poster | M | four GRPO modifications (clip-higher, dynamic sampling, ...) with open recipe | M-H (large gains, system paper) | Qwen2.5-32B, AIME |
| 29 | Exploration vs Exploitation: Rethinking RLVR through Clipping, Entropy, and Spurious Reward | 2512.16912 | ICLR 2026 main, poster | A/E | how clipping bias and entropy interact with spurious rewards | M | Qwen-class (inf) |
| 30 | On the Primacy Bias in RLVR Training | 2611.04061 | NeurIPS 2026 main, poster | A/E | RLVR agents show primacy bias; characterised plus mitigation (inf) | M (inf) | LLMs (inf) |
| 31 | RLVR Training Does Not Improve Thinking Ability for General QA | 2603.20799 | ICML 2026 FoGen Workshop, poster | E/M | cross-generation evaluation shows weak transfer to general QA; simple fix | L-M | LLMs (read abstract) |
| 32 | The Multiple Ticket Hypothesis: Random Sparse Subnetworks Suffice for RLVR | 2602.01599 | HiLD at ICML 2026 Workshop, poster | E | random sparse subnetworks train to match full RLVR | M | LLMs (inf) |
| 33 | The Choice of Divergence: Mitigating Diversity Collapse in RLVR (DPH-RL) | 2509.07430 | ICLR 2026 main, poster | M | f-divergence "rehearsal" to keep pass@k | M | LLM math/SQL (inf) |
| 34 | RAGEN-2: Reasoning Collapse in Agentic RL | 2604.06268 | ICML 2026 main, spotlight (also RLxF Workshop) | A/M | two-axis diversity view of reasoning collapse; SNR-based filtering | M-H | agent RL tasks (inf) |
| 35 | Pass@K Policy Optimization | 2505.15201 | NeurIPS 2025 main, spotlight | M | directly optimises pass@k with new advantage | M | LLM math (inf) |
| 36 | Multi-Task GRPO: Reliable LLM Reasoning Across Tasks | 2602.05547 | ICML 2026 main, regular | M | GRPO variant that balances tasks | L-M (inf) | multi-task LLM (inf) |

## 2. Papers closest to the team's study (mechanism or analysis)

The team's study: GRPO collapses a minority class under skewed data. Shared weights push it down. Once no sampled answer is correct the signal vanishes. Evidence is a toy model plus Qwen2.5-0.5B on single-token tasks.

| Paper (row) | Tier | What seems to have made it acceptable | Closeness |
|---|---|---|---|
| Prompt Interference (13) | NeurIPS 2026 main poster | Gradient interference across prompts as the explanation for a known trade-off. Pairs theory with a practical consequence for pass@k. | Very close: cross-example interference through shared weights |
| Reasoning Boundary Paradox (14) | NeurIPS 2026 main poster | Names two mechanisms (negative interference, winner-take-all) behind a debated finding, and gives a fix. | Very close: the same two ingredients as the team's mechanism |
| Negative Gradient / LLD (9) | NeurIPS 2025 main poster | Names a new phenomenon, links it to DPO-style likelihood displacement, adds theory and a fix. Mechanism was borrowed from DPO work. | Close: also a borrowed mechanism, newly named in GRPO |
| Expected Return Mode Collapse (12) | ICML 2026 main | Structural (not exploration) explanation of collapse onto few outcomes, plus a one-line fix. | Close: collapse of minority outcomes |
| Implicit Curriculum (15) | ICML 2026 main | Theory on synthetic compositional tasks, a cleanly controlled toy setting. | Close in method (controlled synthetic tasks) |
| Spurious Rewards Paradox (24) | ICML 2026 main | Mechanistic follow-up to a surprising finding. The surprise came from the earlier paper (23). | Close in genre |
| RAGEN-2 reasoning collapse (34) | ICML 2026 main spotlight | Characterises a failure mode and proposes a diagnostic and filter. Agent-scale experiments. | Moderate |
| Entropy-Preserving RL (8) | ICLR 2026 main poster | Dynamics analysis plus an algorithm that fixes it. | Moderate: collapse analysis plus fix |
| Path Not Taken (10) | NeurIPS 2025 workshop spotlight, then NeurIPS 2026 main poster | Theory ("Three-Gate") explaining an observed sparsity. It appeared first at a workshop and later reached main. | Moderate; shows the workshop-to-main path |
| LLMs Gaming Verifiers (18) | ICLR 2026 workshop | One failure mode in a narrow task family, with no large-scale breadth. | Close in tone: a controlled failure-mode study that stayed at workshop level |
| Limits of Difficulty Scaling (19) | ICLR 2026 ICBINB workshop | Small models (up to 3B), a clean negative or null result. | Close in scale |
| Policy Gradient Foundations of GRPO (21) | ICML 2026 FoGen workshop | Theory-only, narrow claim (inf). | Close in genre |

Observations (my reading of abstracts, not of full papers):
- The main-track mechanism papers (13, 14, 9, 12) each add at least one of: a named phenomenon, a theory that unifies several observations, or a practical fix with gains on realistic math benchmarks.
- 13 and 14 sit on the same open question (pass@k, boundary shrinkage) that papers 1 and 26 made prominent. Their acceptability leaned on a big, debated claim, not on the mechanism alone.
- Both workshop-level items with small-model controlled evidence (18, 19) lack a fix or a unifying theory.
- Row 10 shows a path in the other direction: a workshop spotlight became a main-track poster a year later (OpenReview shows two separate entries; I did not read the revisions).

## 3. Calibration

- What the evidence shows (partial sample, not a base rate): I found no main-track paper in this sample whose only evidence was a known mechanism shown in a toy model plus a ~0.5B model on single-token tasks. Main-track analysis papers all had either (a) a named or surprising phenomenon on mainstream math benchmarks with 1.5B-32B models (1, 2, 9, 23, 26), (b) theory that unifies several findings (6, 7, 11, 13, 15, 17), or (c) a mechanism together with a fix that shows gains (9, 12, 14). This is a sample bias risk: I looked mostly for papers with RLVR in the title or abstract.
- Closest precedent for small scale at workshop level: 19 (SLMs up to 3B, ICBINB workshop) and 18 (narrow task family, ICLR workshop). Both are controlled studies with limited breadth. That points to a workshop as the likely landing place for the team's study if it stays at its current scope.
- What pushed similar papers into main tracks: (1) a counterintuitive headline that contradicts a popular belief (pass@k does not grow, spurious rewards work, one example is enough); (2) a precise name and a clean statement of the mechanism with a proof or exact toy calculation (LLD, negative interference); (3) a fix with a measurable gain on standard benchmarks (DAPO, IPS-GRPO, 14); (4) multi-model coverage (several families and sizes up to 7B-32B).
- Where the team's study would score by these criteria (my inference): the mechanism is close to known results, so (2) is partly met only if they show something sharper than "ray interference plus vanishing softmax gradient", for example an exact threshold or phase boundary for collapse versus survival in the toy model. They have a prevention/revival comparison, which counts toward (3), but the evidence is single-token tasks on one 0.5B model. The most direct upgrade that the sample suggests is a mid-size model (1.5B-7B) with a math-style task, to show that the same minority collapse appears there.
- Realistic bar by tier (judgement): workshop acceptance (NeurIPS/ICLR/ICML reasoning or RL-for-LLM workshops) looks plausible for a clean controlled study. Main track likely needs one of (1)-(4) above.
- Uncertainty: ratings and scale columns are mine and mostly inferred. Acceptance rates and review scores were not looked at. The sample is a convenience sample, not exhaustive.
