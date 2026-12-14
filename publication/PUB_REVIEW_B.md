# Publication review B: novelty, positioning in the literature, scope (2026-12-14)

Reviewer stance: an adversarial NeurIPS/ICLR reviewer. Read: `docs/EXPERIMENTS.md` (Phases),
`analysis/FINAL_RESULTS.md`, `analysis/review/LIT_MINORITY_RISK.md`, `analysis/llm/RD_SUMMARY.md` and
`N3_SUMMARY.md` (parts), the literature folder (README, notes, deep reviews of Schaul 1904.11455, Li–Pandey–Chen
2611.13218, Barakat 2602.21189), and six web searches. Citations marked **[unverified]** were seen only in a search
snippet or come from memory; check them before citing.

## (1) Verdict in five lines

1. The central mechanism (shared parameters let a majority's update push a minority down; an on-policy rule whose
   gradient vanishes at p = 0 then keeps it there; supervised and tabular controls do not plateau) is Schaul et al.'s
   2019 "ray interference" restated for GRPO with class imbalance, and its push term is Li–Pandey–Chen's Lemma 1.
2. "Only a gradient that does not need a correct sample revives" follows directly from the zero-advantage property
   plus softmax saturation. The project's own RD summary calls it "a direct test of the lemma". It is a sanity check,
   not a finding.
3. What is new is the systematic, pre-registered measurement. It includes a class-share sweep, GRPO against
   supervised training on the same skewed labels, head-to-head prevention and revival, six optimisers, and the first
   numbers on a collapse that RL Tango only mentions. It also includes a few small analytic pieces: the odds law with
   a kernel constant, the γ against α/β boundary, and pass@k failing when γ > k.
4. Scope is the main weakness. Collapse appears only where the authors build it: single-token labels, a 0.5B model,
   80–99% skew. The one natural reasoning task (GSM8K) showed no collapse, and on multiple choice about half of
   GRPO's held-out loss is the letter prior.
5. As "RLVR harms minorities in practice" it would be rejected. As a controlled mechanism study of shared-label RL
   tasks, with RL-trained verifiers as the motivating case, it is a solid workshop paper or a borderline TMLR paper.
   Novelty/significance: **4/10**.

## (2) Claim-by-claim novelty

| # | Claim (project's wording, condensed) | Verdict | Closest prior work |
|---|---|---|---|
| 1 | GRPO's expected update is W_G(p)·∇p; G changes the objective; KL fixed points | **Known** (the project says so) | Davis & Recht 2510.13651; Vojnovic & Yun 2502.18548; Mroueh 2503.06639 |
| 2 | Under class imbalance and shared parameters, the majority actively pushes the minority's correct answer down (push 4–17× the minority's own gain); first-step odds law R = c·m/(1−m), with c from feature-kernel blocks (Lean) | **Known mechanism; the law is incremental** | Schaul et al. 1904.11455 (winner-take-all regression of the dominated component through shared parameters); Li, Pandey & Chen 2611.13218, Lemma 1 / Prop. 2 (the cross-prompt covariance-kernel drift and the m > 1/K suppression sign, read in the deep review); Barakat et al. 2602.21189 (the interference kernel ⟨∇p_x, ∇p_x′⟩); Fan et al. 2601.15609, "semantic coupling" spreads over-sharpening across related queries **[full text unread]** |
| 3 | Without sharing (tabular) no prompt decreases; with non-negative interactions no prompt falls | **Known / near-trivial** (the condition is the instructor's) | Mei et al. 2502.07141 (tabular gradient bandit converges); Schaul (tabular has no plateau); a non-negative kernel gives a non-negative push by inspection |
| 4 | Once the minority falls, all-wrong groups give zero GRPO gradient, so it stays down; supervised training dips but recovers, RL does not | **Known** in both parts; combining them is ray interference | Zero advantage: DAPO 2503.14476 (dynamic sampling), Nie et al. 2605.07689, He et al. 2605.21125 (ACR), Le et al. 2509.21880. Supervised recovers while RL plateaus: Schaul, f(0) = 0 against f(u) = 1 − u |
| 5 | Collapse versus plateau: a collapsed branch exists iff γ > α/β; pass@k fails for γ > k; late rate set by the majority's max-margin direction | **Incremental, genuinely the project's own** (small analytic results in a two-prompt / linear model) | Schaul predicts a plateau with no permanence boundary; Barakat covers pass@k against pass@1 locally only. Late-rate result: max-margin implicit-bias literature (Soudry et al. 2018) **[standard, not checked here]** |
| 6 | Collapse is confirmed on fresh tasks with error control (A1–A5), in a toy and in a small transformer (A4) | **Incremental** (rigour, not novelty) | Li–Pandey–Chen environment, which the project replicates (494/494 numbers) |
| 7 | GSM8K procedures under skew: no collapse; the majority helps the minority | **Known direction**; a useful negative result | RL forgets less than SFT: RL's Razor 2509.04259, Zhu 2608.03573, and others listed in LIT_MINORITY_RISK; easy data unlocks hard data: Ran-Milo et al. 2601.15158 |
| 8 | With confusable invented codes and a single-token label, Qwen2.5-0.5B collapses at m ≥ 0.8; the threshold is a band; some falls recover | **New as a demonstration, but constructed** | No prior LLM sweep of the class share on one shared label, to my knowledge. F-GRPO 2602.06717 and Fan et al. show rare-mode loss within a prompt, not class takeover across prompts |
| 9 | Multiple choice with a skewed letter: GRPO leaves minority questions stuck and learns a stronger letter prior than SFT | **Incremental, and weakened by the project's own review v7** | Maniyar et al. 2608.15445 (100% skew to "A"; checked by the project's lit pass, not by me) **[unverified by this reviewer]**; PA-GRPO 2603.21016. At equal A-rate, GRPO and SFT lose the same held-out accuracy |
| 10 | An RL-trained yes/no grader loses the minority verdict at 95–99% skew; SFT on the same labels does not; at 90% the outcome depends on the optimiser | **Incremental**: first quantification of a documented phenomenon | RL Tango 2505.15034 §3.2 (the verifier "quickly collapses" to "incorrect"; fixed by 1/√count class reweighting; no numbers); 2605.29076, where class-agnostic oversampling makes RL over-predict the majority **[search snippet only, unverified]** |
| 11 | Prevention: forward KL (only while the reference still solves the minority), pass@k, warm start, reference resets, class weights, SFT dose, guided groups | **Known levers; the controlled comparison is incremental** | Forward KL: DPH-RL 2509.07430, GX-Chen 2510.20817. pass@k: Chen et al. 2508.10751, Walder 2505.15201, Barakat. Resets: Huang et al. 2611.14467, ProRL 2505.24864. Class weights: RL Tango. Guided groups: Guide 2506.13923, GCPO 2510.07790, SAGE 2602.03143, Scaf-GRPO, LUFFY 2504.14945 **[last three unverified]**. SFT+RL mixing (SRFT and others) **[unverified]** |
| 12 | Revival works only with a gradient that does not need a correct sample (KL to the pre-RL model, SFT dose, guided groups: 23/24); balanced batches, G = 64, class weights and pass@4 give no update | **Direct corollary**, not novel | Zero advantage plus P(any correct in a group) ≤ G·p ≈ 1e-6. Each failed arm reweights an exactly zero gradient. Same conclusion as the off-policy guidance papers above |
| 13 | Rules that keep a gradient on all-wrong groups (NSR, virtual sample, pm_alpha) still do not revive (18/18) | **Mildly new, and the most interesting nuance**, but explainable | NSR's logit gradient scales as π_v(1 − π_v) (Zhu et al. 2506.01347, eqs. 7–8). With the wrong label at about 1 − 1e-7 it vanishes too. The precise statement is "revival needs information about the correct answer from outside the policy's own samples" |
| 14 | Harm: the start policy beats the trained one at k ≥ 8–16; coverage blows up | **Known phenomenon**; the size here is an artefact of the setup | Yue et al. 2504.13837; Wu et al. 2507.14843; Yuan et al. 2606.15455. The start policy is uniform by construction, so the crossover k is set by the design |
| 15 | Not an Adam artefact: SGD, momentum, Adam, Lion and Muon all absorb the codes minority; on the 90% grader, moderate steps protect, while large or fixed-size (sign / orthogonalised) steps collapse it | **New but narrow** | No direct prior. It does make the 90% grader result fragile, since it depends on the optimiser and step size |
| 16 | Prior knowledge protects as a dose; a warm-start or held-out-knowledge bar near 0.72 classifies outcomes; a first-order interaction at the start of RL does not predict collapse | **Incremental** | Ran-Milo et al. (the right data matters); the coverage view in Huang et al. and Chen et al. 2510.15020 |

**Is the central mechanism a contribution?** No. It is a known fact, carefully re-measured. Schaul et al. already
give (i) regression of the dominated component through shared parameters, (ii) a plateau near zero caused by the
on-policy factor f(0) = 0, (iii) its absence in tabular RL and in supervised learning, and (iv) escape only after the
dominant component's gradient vanishes. The project's own deep review says this "already covers the mechanism of
minority collapse". Li–Pandey–Chen give the push term in closed form for shared answer strings. GRPO's zero
advantage on all-wrong groups is, independently, one of the most-discussed facts of 2025–26 RLVR (DAPO, ACR,
RL-ZVP, gradient starvation). What the project adds:

- answer-class imbalance as the driver (Schaul varies only the initial performance);
- the γ > α/β boundary between a plateau and a permanent collapse;
- the LLM measurements.

The paper must lead with Schaul and Li–Pandey–Chen in the introduction, not in a "what not to claim" list. A reviewer
who knows ray interference will otherwise score it 2–3.

**Is the revival result novel?** No. Once a minority sits at about 1e-7 with G = 8, the expected number of correct
samples over the whole revival horizon is about 0.03 (RD summary, corrected after review v7). An arm that rescales or
reweights on-policy advantages has nothing to rescale, so its failure is guaranteed. The test only checks that the
code matches the algebra. The NSR / virtual-sample result (claim 13) is the one piece that is not immediate:
"a non-zero gradient on all-wrong groups" is not enough. Write it as "revival needs a signal that names the correct
answer (a reference, a teacher or a pre-RL anchor)". That is the off-policy-guidance literature's premise, so cite it
as a confirmation, not as a discovery.

## (3) Scope limits, ranked by damage

1. **The phenomenon appears only where it is built.** The single natural reasoning test (GSM8K, two models, 3 seeds,
   C1/C2/C10) shows no collapse, and the minority improves. Every collapse needs confusable inputs plus a single
   shared output plus a skew chosen by the authors. A reviewer will read this as "an engineered pathology". The
   project's own literature check agrees that the strong form is not shown anywhere in realistic RLVR.
2. **Single-token answers, no chain of thought.** In real RLVR the answer token is conditioned on a long, varied
   reasoning trace. The prompts' gradients then share far fewer directions than in the label case, the exploration
   space is huge, and all-wrong groups do not mean the answer token is at 1e-7. None of the collapses tested a CoT
   policy. The multiple-choice and grader tasks plausibly use short outputs. Without a CoT run, transfer to "long
   chain of thought" is unsupported.
3. **Scale: 0.5B (plus 1B on GSM8K only).** Larger models separate prompts better at the start. The project's own
   dose result says prior knowledge protects (claim 16), which predicts that larger models collapse less. That
   points against practical relevance, not towards it.
4. **The headline LLM evidence is weak or narrowed.**
   - On multiple choice, the held-out loss is largely probability moved to the majority letter. At equal A-rate,
     GRPO and SFT lose the same.
   - On the grader at 90% the outcome flips with the optimiser and step size. Collapse is robust only at 95–99%
     skew, where it is close to tautological: the minority is almost never sampled correctly.
   - Every LLM claim is exploratory, with 3 seeds per cell.
5. **The imposed skew levels (80–99%) are not natural mixtures.** For domain mixtures, DISCO reports a cost of 1–2
   points at a 75/8 split. The verifier case is the one where skew arises naturally (the label ratio follows the
   generator's pass rate), and it has the least depth: one task, a reference-answer grader that reduces to
   number matching, and a near-chance base model without the reference.
6. **"Collapse" is a plateau.**
   - In the toy it recovers on long horizons unless γ_min ≥ 1.
   - In the codes setting, 11 of 82 falls recovered.
   - The late collapses are abrupt and seed-dependent.
   This is honest but makes the headline less crisp.
7. **No test of the standard recipe as shipped.** DAPO-style training (no KL, dynamic sampling that drops
   all-zero-variance groups, clip-higher) is the configuration the theory flags as most at risk. It is cited but
   not run as a named baseline. Running it would turn a weakness into a practitioner hook.

**What a practitioner can take away (the defensible part):**

- **Where the risk is.** It applies when you RL-train something whose output is a small shared label set with
  skewed labels: a verifier or judge, a router, a tool chooser, a multiple-choice or classification head.
  Under GRPO with no forward KL, the minority label can be lost quietly while reward rises.
- **What to log.** Track per-class recall, or worst-class pass@1. Average reward does not show the loss.
- **What fixes it.** Keep a forward-KL anchor to the pre-RL model early on, mix in a small supervised loss, or
  inject reference answers into all-wrong groups.
- **What does not fix it once collapsed.** Balanced batches, class weights, larger G and switching to pass@k
  cannot revive it. Only those three signals can.
- **"Protected at step N" is not proof of protection.** Late, abrupt collapses happen.
- **For ordinary maths RLVR with free-form answers,** this work gives no reason for concern (GSM8K null).

## (4) Most defensible framing and title

Frame it as **a controlled mechanism study of RL on shared-label outputs**, not as a claim about RLVR at large:

- **Mechanism.** Ray interference (Schaul) plus GRPO's zero advantage gives class takeover under imbalance. State
  this as known in kind.
- **What the paper adds.**
  - a predictive condition: shared output, low initial separation, sparse binary reward and no anchor;
  - a boundary between plateau and permanent collapse (γ against α/β, and γ > k for pass@k);
  - a pre-registered, error-controlled test bench running from an exact toy to a transformer to a 0.5B LLM.
- **The GSM8K null as a prediction.** The paper should present the GSM8K null as a prediction of the condition (the
  model already separates the procedures and shares skills), not hide it.
- **Motivating application: RL-trained verifiers and judges.** That is where the skew is natural and where collapse
  is documented (RL Tango) but unquantified. Put the grader and the GRPO-against-SFT comparison on the same labels
  up front.
- **Prevention and revival as a practical comparison.** Frame them as a guide to which known lever helps when, with
  the revival result stated as an expected corollary that was confirmed.

Candidate titles:

- *When the Majority Label Wins: Interference and Zero-Advantage Lock-In in GRPO on Shared-Label Tasks*
- *Ray Interference Meets Group-Relative RL: A Controlled Study of Minority-Class Collapse, from Exact Toys to an
  RL-Trained Verifier*

Avoid "RLVR harms minorities", "permanent", "LLMs collapse on real tasks" and "the only fix". Appropriate venues: a
NeurIPS/ICLR workshop (it fits the same workshop as Li–Pandey–Chen) or TMLR. For a main track, it would need at least
one of:

- a CoT run;
- a ≥ 7B model;
- a verifier trained on real generator outputs at their natural pass rate, compared with SFT and with RL Tango's
  1/√count reweighting.

## (5) Score: novelty and significance 4 / 10

- **Against.** The core mechanism and the revival result are known or direct corollaries (Schaul 2019;
  Li–Pandey–Chen 2026; the zero-advantage literature). Every prevention lever comes from prior work. The single
  natural-task test is null, and the strongest LLM results come from constructed or extreme-skew settings that
  review v7 already narrowed.
- **For.** The project shows unusual rigour: pre-registration, Holm-corrected confirmatory tests on fresh tasks,
  Lean proofs, a full replication of a prior paper, and honest refutation lists.
  - It makes the first quantified GRPO-against-SFT comparison on the same skewed labels.
  - It gives the first numbers on the RL-verifier collapse that RL Tango only describes.
  - The plateau/permanence boundary and the NSR-does-not-revive nuance are its own.
  - The checklist of conditions is useful.
- **Net.** Above a pure re-statement (2–3), below a new phenomenon (6+). A well-positioned rewrite that credits ray
  interference up front and leads with the verifier case could reach 5. Adding a CoT or ≥ 7B verifier experiment
  could reach 6.

## Sources consulted on the web (standard mode)

- [RL Tango, 2505.15034](https://arxiv.org/pdf/2505.15034)
- [Fan et al., When Sharpening Becomes Collapse, 2601.15609](https://arxiv.org/abs/2601.15609)
- [F-GRPO, 2602.06717](https://arxiv.org/html/2602.06717v1)
- [DISCO, 2505.15074](https://arxiv.org/abs/2505.15074)
- [Advantage Collapse / AVSPO, 2605.21125](https://www.alphaxiv.org/abs/2605.21125v2)
- [Guide: Adaptive Guidance, 2506.13923](https://arxiv.org/html/2506.13923v1)
- [GCPO, 2510.07790](https://arxiv.org/html/2510.07790v1)
- [SAGE self-hinting, 2602.03143](https://arxiv.org/html/2602.03143)
- [Pass@k Training, 2508.10751](https://arxiv.org/abs/2508.10751)
- [Invisible Leash, 2507.14843](https://arxiv.org/html/2507.14843v4)
- [2605.29076, class-agnostic oversampling causing majority over-prediction](https://arxiv.org/pdf/2605.29076) (snippet only)
- [2601.04411, noisy-reward RL dynamics](https://arxiv.org/pdf/2601.04411v1)
- [2605.02909, systematic verification error in RLVR](https://arxiv.org/pdf/2605.02909)
