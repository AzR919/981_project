# Mechanism and theory: the project against the closest prior work (2026-12-14)

Scope: ten papers (plus one found on the way, POPE), compared with the claims ledger
(`rlvr-vermillion/analysis/FINAL_RESULTS.md`, cited as "§n, row"), `LIMITATIONS.md` and `VERDICT.md`.

How each paper was read:
- **Schaul and Li, Pandey & Chen:** the team's deep reviews (`papers/reviews/deep/1904.11455.md`, `2611.13218.md`).
  These reviews include their own numerical checks. I did not re-read the papers.
- **Barakat, F-GRPO, Nie:** the local PDFs (introduction, main results, key experiment).
- **He (AVSPO):** the team's triage note only.
- **Fan, Razin, Song, POPE:** the arXiv HTML (abstract, introduction, main results).
- **Mei et al.:** abstracts only (ICML 2020, NeurIPS 2020, NeurIPS 2021). They are **unverified beyond the abstract**.

No proofs or appendices were read. Fan et al.'s appendix is the exception: Appendix F was read for one number.

---

## 1. Schaul, Borsa, Modayil, Pascanu 2019, "Ray Interference" (arXiv 1904.11455)

**What it shows.**
- **Model:** an exact analysis of a 2-context, 2-arm bandit whose only shared parameter is an action bias.
- **Result:** on-policy policy gradient learns one component at a time. Inside "winner-take-all" regions the
  dominated context's success *regresses*. Learning then crosses a plateau near a saddle where that context is near 0.
- **Conditions:** negative interference through shared parameters, plus on-policy coupling f(0) = 0 (the gradient
  is ∝ J(1−J)).
- **Controls:** supervised learning, tabular parameters and off-policy data remove the plateau.
- **Setting and scale:** a REINFORCE expected flow, equal context weights, and simulations of up to 8 contexts. There
  are no class shares, no GRPO and no LLMs.
- **Status:** arXiv preprint (reportedly the long version of an RLDM 2019 abstract).

**ALIGNS.**
- §2 "majority actively pushes the minority down": Schaul's WTA regions and the cosine ρ = −1/2 give the same result.
- §2 "without sharing no prompt ever decreases" (Lean): Schaul's tabular ablation.
- §6 N3 "early push shared with supervised training; lack of recovery is RL-specific": Schaul's SL contrast has no
  saddle and no plateau.
- §3 "permanent or plateau": the project's toy finding that most collapses are plateaus (recovery at 1e2–1e12) is
  Schaul's prediction. The team's own extension of his model to unequal counts gives escape times growing
  exponentially in the number of majority contexts.

**CONFLICTS.**
- **Escape.** Schaul's corners are saddles, so he predicts that the dominated context always escapes. The project's
  two-prompt example (§3, permanence boundary) has a branch that stays down whenever the overlap γ > α/β.
- **Who is right.** Schaul's model has private rows and a shared bias. Its margin-rate ratio n/(1+n) is below 1, so
  it sits in the project's recovering regime. This is a difference in regime, not a contradiction. In the regime it
  covers, the project's exact flow to 1e14 is the stronger evidence. Schaul's quantitative figures are not
  reproducible: there is no code and the number of runs is not stated.

**SCOOP RISK: full for the mechanism.** That covers:
- shared parameters plus on-policy RL;
- the dominated component regressing;
- the SL and tabular contrasts.

It does not cover class imbalance as the driver, GRPO, permanence, or any LLM result.

**RE-CREATE.**
1. **Off-policy mixing remedy** (Schaul, Sec. 3.3 and Fig. 6). Mix a fraction ε of uniform-random labels into each
   GRPO group, which makes f(0) > 0. Run it in the codes task at m = 0.95, both from the start and after a collapse.
   - The project's revival claim (§6 R/D) predicts revival, because this is a non-vanishing push on log π(correct).
   - It is a clean, published lever that tests the project's central lock-in claim.
   - Cost: 2 ε values × 2 phases × 3 seeds = 12 runs, about 3 GPU-h (under 30 minutes on eight 4090s).
     Needs about 20 lines in `calculate_advantages` or in the sampler.
2. **Per-class separate networks** (Schaul Sec. 3.3, Li Cor. 1). Already shown in the toy (Lean, tabular), so it is
   low priority in the LLM.

**WHAT WE GAIN.** Cite it as *the* foundation of the push mechanism and adopt its words ("ray interference",
"winner-take-all", "plateau"). Frame the project's permanence boundary as saying when a ray-interference plateau
becomes an attractor.

---

## 2. Razin et al., ICLR 2024, "Vanishing Gradients in Reinforcement Finetuning of Language Models" (2310.20703)

**What it shows.**
- **Theorem 1:** for each input, the expected policy gradient is bounded by about L_out · γ(x) · STD_y[r]^{2/3}. So
  an input whose reward has small standard deviation under the model gets almost no gradient, however poor its
  expected reward.
- **Experiments:** on GRUE with GPT-2 and T5-base, the starting std correlates with the reward change under RFT but
  not under SFT (NarrativeQA 0.48 against 0.05).
- **Controlled tasks:** MNIST, CIFAR-10 and STS-B with exact gradients and ±1 rewards. RFT stalls on low-std inputs
  while SFT does not.
- **Linear-model theory:** RFT takes polynomially long in 1/std, while SFT takes O(log 1/std). The exact exponent was
  garbled in the HTML and is unverified.
- **Remedies:** a short initial SFT phase works, even on about 1% of inputs. A higher learning rate, temperature and
  an entropy bonus do not.
- **Status:** ICLR 2024.

**ALIGNS.**
- §6 N3: "GRPO has zero gradient on 980–991 of ~990 steps after the fall". Binary reward at p ≈ 1e-7 has std ≈ 0.
- §6 R/D: "rules whose gradient shrinks with the probability stay absorbed 18/18".
- §6 N2/N3 and O/K: a supervised warm start or knowledge dose protects. This is Razin's SFT-first remedy.
- §6 G: a supervised dose un-sticks stuck questions.
- Razin's "RFT vs SFT per input" is the same contrast as the project's GRPO against supervised training on the same
  labels.

**CONFLICTS.**
- **No disagreement on the lock-in.** The project adds a step Razin does not have: in Razin, inputs are stuck because
  they *start* with low std. In the project (§6 N4), interference *drives* inputs that started high into the low-std
  region: "15% of questions that started at 0.9 or above end stuck at m = 0.9 (1% balanced)".
- **Interference.** Razin does not analyse interference. He notes only that Adam does not rescue low-std inputs.
- **Warm-start dose.** Razin says a small SFT dose suffices. The project finds the dose needed rises with skew
  (§6 O/K: 20 → 40 steps over 70–95%). That skew dependence is new, but it is confounded with a warm-start pool that
  shrinks with m (LIMITATIONS §2).

**SCOOP RISK: partial.** Already published:
- the vanishing gradient at low reward std;
- "SFT, not RL knobs, fixes it";
- the RFT-vs-SFT per-input contrast.

Not published: interference creating the low-std state, and the revival results.

**RE-CREATE.**
1. **Razin's Table 1 diagnostic on the project's data.** Compute the per-question correlation between starting reward
   std (or p(1−p)) and the change in success, for GRPO and for supervised training. Use N4 multiple choice and the N6
   grader.
   - Prediction: under skew, GRPO's losses come mostly from *high*-std (mid-p) questions pushed down. That would be
     the opposite of Razin's pattern and would separate "interference into lock-in" from "starts locked".
   - Cost: zero GPU if the per-question logs at step 0 and at the end exist (N4 logs held-out per-question success);
     otherwise 6 runs, about 1.5 GPU-h.
2. **Razin's 1%-SFT warm start with a fixed pool, swept over m.** This fixes the confound above.
   - Cost: 4 m values × 3 doses × 3 seeds = 36 runs, about 9 GPU-h. It is already on the TMLR list.

**WHAT WE GAIN.** Cite it for the lock-in half ("GRPO's zero advantage on all-wrong groups is the sharpest case of
Razin et al.'s vanishing gradient"). Position the project as showing how *other prompts* push a prompt into that
region.

---

## 3. Mei et al.: softmax policy-gradient convergence (ICML 2020, 2005.06392), "Escaping the Gravitational Pull of Softmax" (NeurIPS 2020), "Understanding the Effect of Stochasticity in Policy Optimization" (NeurIPS 2021, 2110.15572)

Read: abstracts only. Everything beyond the abstracts is **unverified**.

**What they show.**
- **ICML 2020:** exact-gradient softmax PG converges at O(1/t), with constants that depend on initialization through
  how small the optimal action's probability can get. There is a matching Ω(1/t) lower bound. Entropy regularization
  gives a linear rate. The setting is tabular, single-state or MDP.
- **NeurIPS 2020:** optimizing an expectation under a softmax is necessarily sensitive to initialization (the
  "softmax gravity well"). The escort transform is proposed instead.
- **NeurIPS 2021:** with on-policy stochastic gradients there is a trade-off. An uninformed method either reaches the
  global optimum almost surely at a rate no better than O(1/t), or is faster ("committal") and fails with positive
  probability. The fix is an ensemble.

**ALIGNS.**
- §3, permanence: the late decay of the minority as t^(−γ/α) is a gravity well; Mei's analysis supplies the
  O(1/t)-type slow escape.
- §6 O/K and N6 (six optimisers): large steps, momentum, and fixed-size updates (Lion, Muon) collapse the 90% grader,
  while moderate SGD and Adam protect. This matches the committal-rate trade-off qualitatively: more aggressive,
  normalized updates fail with positive probability under on-policy sampling.
- §4: forward KL protects, which is close in spirit to Mei's entropy regularization giving well-conditioned
  convergence.

**CONFLICTS.** None. Mei's results are single-task, with no shared parameters across prompts. The project's well is
created by interference, not by initialization.

**SCOOP RISK: none** for the project's claims. These papers are theory foundations.

**RE-CREATE.**
1. **Committal-rate test.** Run small-step Lion and Muon on the 90% grader at three learning rates and three seeds
   each.
   - This is the confound listed in LIMITATIONS §2 ("step size and update geometry are entangled").
   - Mei's framing predicts that the normalized updates stay more committal at matched step size.
   - Cost: 18 runs, about 4.5 GPU-h.
2. **Toy only:** on the two-prompt example, compare the exact flow of normalized PG (∇/‖∇‖) against plain PG.
   Measure whether the stays-down region in (γ, m) grows. Cost: CPU minutes.

**WHAT WE GAIN.** A theoretical anchor for the optimiser study. Cite the 2021 paper's committal-rate result instead
of the current "update geometry" wording, and cite the 2020 papers for the slow escape from near-deterministic
softmax policies.

---

## 4. Li, Pandey & Chen 2026, "Wrong the Same Way: Cross-Prompt Sharing Both Suppresses and Amplifies Reward Hacking in RLVR" (2611.13218)

**What it shows.**
- **Setting:** an exactly enumerated single-digit multiplication task (64 prompts, 100 two-token responses, a
  2-layer transformer of 0.1M parameters). The verifier also accepts designated wrong "leak" strings.
- **Result:** with shared parameters, a leak accepted on few prompts is pushed down by every rejecting prompt through
  its baseline, and a widely accepted leak is amplified.
- **Theory:** the per-prompt kernel decomposition of the log-probability drift (Lemma 1, credited to earlier work)
  and the leading-order threshold u_eff vs V̄ (Prop. 2).
- **Controls:** per-prompt copies remove the effect.
- **Step size:** the sign of the effect flips with learning rate (Adam: suppression at small rates, amplification at
  large ones).
- **Evidence quality:** 10 seeds and code released.
- **Status:** NeurIPS 2026 workshop.

**ALIGNS.**
- §5 "Their paper replicates" (494/494 figure numbers; rerun 130 identical, 193 within 2%).
- §5 "collapse and first-step law carry over", A4 confirmatory 20/20.
- §3, first-step law R = c·m/(1−m): at a uniform start Li's Prop. 2 gives the sign threshold m > 1/K. The project's
  law gives the magnitude, with c from feature-kernel blocks.
- §5 J (small-step SGD) and §5 forward KL: these match Li's Sec. 6.4 KL arm in direction.

**CONFLICTS.**
- **Step size, mild tension.** In Li, large Adam steps turn suppression of a rarely accepted answer into
  amplification. In the project, larger steps make the minority's correct answer *more* likely to collapse (§6 N6:
  SGD 1e-4, Lion and Muon collapse the 90% grader; moderate steps protect). These are different objects (a leak under
  an imperfect verifier against a correct minority label), so this is not a contradiction. It is worth one sentence.
- **Outcome.** Li's correct answers are near-incoherent and are not suppressed by sharing. Their "accuracy 0.000"
  under SGD comes from an amplified leak. The project's collapse of *correct* answers is therefore not in Li.

**SCOOP RISK: partial.** Already published:
- cross-prompt push-down of a rarely rewarded answer;
- the kernel decomposition;
- the per-prompt-copies control;
- the m > 1/K sign at a uniform start.

Not published: the collapse of a correct class to ~0, persistence, the SL contrast, LLMs.

**RE-CREATE.**
1. **Li's learning-rate sign sweep** (Sec. 6.1, Table 2) in the codes task, at m = 0.6–0.7 inside the threshold band
   (§6 N3: "the threshold ... is a band"). Use Adam at 1e-7 to 1e-4.
   - It tells whether the band's seed dependence is partly a step-size sign effect, as in Li.
   - Cost: 5 learning rates × 2 m values × 3 seeds = 30 runs, about 7 GPU-h.
2. **Their E11 own-vs-cross drift probe at checkpoints.** The project's `push` mode already does the majority and
   minority split; extend it to a time series. Cost: a few GPU-min per checkpoint.

**WHAT WE GAIN.** Cite it as the source of the push formula and the environment, and say the project replicated it.
Adopt "cross-prompt drift" and "per-prompt copies". Position the project as the correct-answer, imbalance-driven case
under a correct verifier.

---

## 5. Fan et al. 2026, "When Sharpening Becomes Collapse: Sampling Bias and Semantic Coupling in RL with Verifiable Rewards" (2601.15609)

Read carefully: §1–§5 and Appendix F of the HTML v2. The last ~20% of the appendices was not read.

**What it shows.**
- **Over-sharpening (Def. 3.1):** RLVR "over-sharpens" when any correct mode's probability falls below the reference.
- **Finite batches (Thms 3.2–3.3):** the KL-regularized stationary target of a finite-batch update weights *sampled*
  modes by exp(N_i A/(βG)). Correct modes that were not sampled lose mass. This is a per-prompt sampling bias.
- **Semantic coupling (§3.3–3.4, Thm 3.4, Cor. 3.2):**
  - It is an NTK-style, small-step argument.
  - Assumption 3.1: logit gradients of semantically related pairs are **non-negatively** aligned.
  - Assumption 3.3: self-alignment exceeds cross-alignment.
  - Under these, an unseen correct mode at a related prompt q′ rises by *at most* a bound, while the batch-seen mode
    rises by at least a bound. The harm is relative, through softmax normalization: in the authors' words the unseen
    mode "becomes suppressed" after normalization. The theorem does not show an absolute fall of its logit.
- **Toy (Fig. 2):** a softmax classifier on fixed 4-dimensional embeddings, trained only on "Persian" inputs with
  reward for Cat or Persian. Accuracy on held-out "Siamese" inputs is "strongly squeezed", and "larger G exacerbates"
  this. No numbers are given.
- **LLMs:** Qwen3 4B, 8B and 14B, DeepScaleR, GRPO at G = 8, 2,000 steps, peak checkpoint reported. The fix is IAC
  (scale positive advantages by (G − |S⁺|)^α), with optional rollout diversification via a memory network.
- **Gains:** +0.0–1.0 AVG@8 and +1.4–1.8 PASS@8 over the best baseline. No seeds or variances are reported. The LLM
  section never measures cross-prompt effects directly; the only cross-prompt evidence is the 4-dimensional toy.
- **Status:** arXiv preprint (v2, January 2026). No venue.

**ALIGNS.**
- §2 "the majority actively pushes the minority down", in spirit: Fan's toy trains one subclass and the related
  subclass's success falls. This is the project's mechanism on a held-out related prompt.
- §4 "pass@4 protects" and class weights (§6 G): IAC up-weights positive advantages on hard queries, which is a
  difficulty-aware weight of the same family.
- Appendix F reports that cross-prompt logit gradients on GSM8K (Qwen3-0.6B) are strongly positively aligned. This is
  consistent with the project's C2/C10 finding that on GSM8K the majority *helps* the minority (§6 P5, C10).

**CONFLICTS.**
- **Terminology clash.** Fan's "non-negative semantic coupling" (Assumption 3.1, on logit gradients) is *negative
  interference* in Barakat's and the project's sense whenever the coupled prompts have different correct answers.
  The project's condition (§2, the non-negative-interaction row) is on margin differences d(x, y), so positive logit
  alignment is compatible with ⟨∇p_x, ∇p_x′⟩ < 0. The write-up must translate between the two languages or readers
  will think the papers disagree.
- **Assumption 3.3 excludes the permanent regime.** In the two-prompt example, staying down needs γ = a·b/|a|² > 1,
  that is cross-alignment larger than the majority's self-alignment. Fan's Assumption 3.3 (ρ_max < λ_min) rules this
  out. Their theory therefore cannot produce the project's permanent branch. This is my mapping between two different
  kernels and is approximate.
- **Group size.** Fan says larger G worsens over-sharpening (toy, qualitative). The project finds group size is not a
  lever: it cannot change the first step (§4), and in the LLM G = 16 settles above G = 4 (§6 C7/C8). The project's
  evidence is stronger (exact first-step law, registered runs). Fan's figure has no numbers or seeds.
- **Fixes.** Fan's per-prompt sampling-bias fixes (IAC and diversified rollouts) cannot revive a collapsed minority
  in the project's setting. With p ≈ 1e-7 there are no positive samples to up-weight (§6 R/D: pass@4, G = 64 and
  class weights get no update within 1,200 steps).

**SCOOP RISK: partial, and smaller than feared.** Fan publishes the idea that RLVR collapse on some prompts
propagates to related prompts through shared representations, with a toy. Fan does not have:
- class imbalance or a skew sweep;
- an SFT arm;
- a correct-answer collapse to ~0 in an LLM, or any LLM cross-prompt measurement;
- permanence, revival, or optimisers.

Its LLM claims are benchmark deltas of about 1 point without seeds. It is the closest LLM-era paper to name the
mechanism, but it is not a scoop of any ledger row.

**RE-CREATE.**
1. **Fan's G claim** in the codes task: G ∈ {4, 8, 16, 32} at m = 0.8 and 0.95, 3 seeds each.
   - This directly tests "larger G exacerbates" against "group size is not a lever" in the LLM. The project has this
     only in the toy (§4).
   - Cost: 24 runs, about 6 GPU-h, since larger G costs more sampling.
2. **IAC as a lever** ((G − |S⁺|)^α on positive advantages, α = 1; one line in `calculate_advantages`), at m = 0.95,
   from the start and after collapse.
   - The project's theory predicts protection from the start, like class weights, and no revival.
   - Cost: 2 phases × 3 seeds = 6 runs, about 1.5 GPU-h.

**WHAT WE GAIN.**
- Cite it as the LLM-era statement that RLVR sharpening propagates across prompts.
- Position against it: the project measures this propagation directly, with an imbalance sweep and an SFT control,
  and finds the regime where it becomes permanent, which Fan's Assumption 3.3 excludes.
- Add a sentence that reconciles "positive coupling" with "negative interference".

---

## 6. Barakat et al., NeurIPS 2026, "Prompt Interference in LLM Post-Training: Why Pass@k Optimization Can Degrade Pass@1" (2602.21189)

**What it shows.**
- **Definitions:** prompt interference is defined through the kernel κ(x, x′) = ⟨∇p(x), ∇p(x′)⟩ and the agreement
  score a(x) = E_x′ κ (Def. 3.1, Eqs. 5 and 7). They credit Schaul's ray interference.
- **Prop. 4.1:** ⟨∇J_k, ∇J_1⟩ = E[w_k]‖∇J_1‖² + cov(w_k, a). Pass@k up-weights low-success prompts; if those
  interfere negatively, a pass@k step lowers pass@1 (Prop. 4.6).
- **Toy and diagnostics:** a 2-parameter logistic bandit, where hard prompts gain and easy prompts lose. Diagnostics
  on DeepSeek-R1-Distill 7B/8B.
- **End-to-end run:** one pass@8 run on Qwen2.5-Math-1.5B with LoRA and 5 seeds (Table 1): pass@1 −2.4 points,
  pass@8 +1.65 points, and the cosine turns negative.
- **Limits they state:** the result is local and one-step. They say pass@1 "may eventually stabilize or recover".
- **Status:** NeurIPS 2026 poster.

**ALIGNS.**
- §4 T33 (exploratory): "switching to pass@k after a collapse lowers pass@1 while pass@k rises (the trade Barakat et
  al. predict)", 20/20 tasks.
- §4 T33 refuted prediction 1 ("from a uniform start pass@k slows the majority but never reverses it"): the majority
  falls 0.03–0.04 in 20/20 tasks. This is exactly Barakat's prediction: up-weighted hard prompts that interfere
  negatively pull the easy prompts down. Barakat's theory would have predicted the refutation.
- §2 non-negative interaction (κ ≥ 0 means no fall): Barakat's Prop. E.1 is the population analogue (κ ≥ 0 means no
  conflict). The project already credits κ to them.

**CONFLICTS.** None in substance. The project extends Barakat into the regime Barakat flags as open:
- multi-step dynamics;
- prompts driven to 0;
- the condition under which pass@k itself fails (γ > k, §4 "every lever has a constructed failure").

**SCOOP RISK: partial**, and already disclaimed in §7. Barakat owns κ, the term "prompt interference", and the
pass@k-vs-pass@1 conflict. It has nothing on imbalance-driven collapse or permanence.

**RE-CREATE.**
- **Barakat's Table 1 in the codes task.** Log cos(∇pass@1, ∇pass@k) and per-prompt agreement scores during pass@4
  and pass@8 training, at m = 0.95, with and without a prior collapse. Reuse the `push` mode.
  - It adds the LLM confirmation of the T33 trade that the project now has only in the toy.
  - Cost: 2 k values × 2 starts × 3 seeds = 12 runs, about 3 GPU-h, plus the gradient probes.

**WHAT WE GAIN.** Adopt its vocabulary (κ, agreement score, "prompt interference") throughout. Cite it for the
pass@k-vs-pass@1 conflict. Present the γ > k failure of pass@k as a multi-step complement to their one-step result.

---

## 7. Plyusov et al., "F-GRPO: Don't Let Your Policy Learn the Obvious and Forget the Rare" (2602.06717)

**What it shows.**
- **Tail-miss probability (Lemma 3.1):** the chance that a GRPO update is active while it misses a rare correct
  subset within a prompt is (1−τ)^N − (μ−τ)^N − (1−μ)^N. It is non-monotone in N.
- **Prop. 3.2:** in a categorical (single-prompt) policy, unsampled correct mass can shrink while total correct mass
  grows.
- **Fix:** a Focal weight g(x) = (1 − μ̂(x))^γ on the group's advantages, which down-weights high-success groups.
- **Results:** Qwen2.5-7B at N = 8 raises math pass@256 by 3–6 points and preserves pass@1. Also tested: Qwen3-4B,
  Llama-3.2-3B, GRPO, DAPO, CISPO, and a single-solution Maze.
- **Status:** arXiv v3 (September 2026). EMNLP 2026 per Semantic Scholar, not confirmed.
- **Scope:** the authors state that the effects they analyse are **prompt-local**.

**ALIGNS.** The Focal weight is a prompt weight W(p) that fades as the majority saturates, the same family as pass@k
(W ∝ (1−p)^(k−1)). In the project's two-prompt theory (§3 permanence row), this raises α, the rate at which the
majority's push fades. That raises the permanence threshold γ > α/β, exactly as for pass@k (§4 "pass@k removes the
long-time collapse").

**CONFLICTS.** None. F-GRPO is about within-prompt rare solutions and never discusses cross-prompt sharing. The
project's single-token tasks have one correct answer per prompt, so F-GRPO's tail-miss mechanism does not exist
there.

**SCOOP RISK: none.**

**RE-CREATE.** F-GRPO's Focal weight as a lever. This is the most theory-relevant re-creation in the set.
1. **Toy:** in the exact flow on the two-prompt example, the theory predicts the stays-down boundary moves to
   γ > (1 + γ_F)/β. Cost: CPU minutes.
2. **LLM codes at m = 0.95:** γ_F ∈ {0.5, 1} at 3 seeds, from the start and after collapse. Predictions:
   - protection from the start at a majority-speed cost, like pass@k (§6 N2);
   - no revival after collapse, because the weight cannot create correct samples.
   - Cost: 12 runs, about 3 GPU-h.

It gives a registered, falsifiable prediction from the project's theory about a published method. It also supplies
one of the "modern baselines" that VERDICT's TMLR list asks for.

**WHAT WE GAIN.** Cite it for prompt-local sharpening and as a difficulty-weighted lever. Show that the project's
γ > α/β boundary predicts when it protects against cross-prompt collapse.

---

## 8. Nie et al. 2026, "Gradient Starvation in Binary-Reward GRPO" (2605.07689)

**What it shows.**
- **Degeneracy:** all-correct or all-wrong groups give zero advantage. The real degeneracy rate exceeds the i.i.d.
  prediction p^G + (1−p)^G (Jensen). It is measured at 0.69 at G = 4 for Qwen3.5-9B on GSM8K.
- **Sign advantage A = 2r − 1 (Theorem 3):** on all-fail groups the expected gradient is ∝ ∇(1−p)^G, so it does
  "pass@G failure descent".
- **Results:** GSM8K 73.8% for Sign against 28.4% for DrGRPO at G = 4 (7 seeds). At G = 8 the gap shrinks to
  85.8% against 81.7%.
- **Status:** arXiv preprint (May 2026).

**ALIGNS.** §6 N3: "GRPO has zero gradient on 980–991 of ~990 steps after the fall". This is starvation at its
extreme.

**CONFLICTS.**
- **The disagreement.** Nie calls the Sign advantage "full-strength gradient signal in every group including
  degenerate ones". At the parameter level, the all-fail gradient is ∝ (1−p)^(G−1)∇p, and for a softmax ∇p ∝ p. So it
  vanishes as p → 0, as Razin's bound requires.
- **The project's data.** §6 R/D: NSR-type rules (`nsr`, `virtual`, `pm_alpha`) stay absorbed 18/18 (Wilson
  0.82–1.00). Sign is of the same family.
- **Which side is stronger.**
  - In the collapsed single-token regime, the project's evidence is stronger: exact zero-gradient states and a
    registered revival grid.
  - In Nie's free-form GSM8K regime, wrong outputs are diverse and none is saturated, so pushing down sampled wrong
    answers moves mass usefully.
  - The two results are compatible once the regime is named: Sign helps starved prompts at moderate p, and cannot
    revive a prompt whose wrong answer is saturated.

**SCOOP RISK: none.**

**RE-CREATE.** The Sign advantage in the codes task (`--adv sign` is already implemented in
`synthetic_rl/trainer.py`), at m = 0.95, from the start and after collapse, with 3 seeds.
- Predictions:
  - from the start it may delay the fall, because it adds a push on the majority label at minority prompts;
  - after collapse it does not revive, like NSR.
- Cost: 6 runs, about 1.5 GPU-h.
- Pair it with Schaul's ε-mixing (item 1 above). The two make a clean contrast for the "non-vanishing push on
  log π(correct)" claim: one published fix pushes on the wrong answer and should fail, the other pushes on the correct
  answer and should succeed.

**WHAT WE GAIN.** Position against it. Starvation fixes that act on wrong answers do not undo interference-driven
collapse. Name it in the reworded claim 6.

---

## 9. He et al., ICML 2026, "Advantage Collapse in GRPO: Diagnosis and Mitigation" / AVSPO (2605.21125)

Read: the team's triage note only.

**What it shows.**
- **ACR:** the Advantage Collapse Rate is the share of zero-variance groups. Early ACR predicts final MATH-500
  accuracy (R² = 0.62 over 245 runs, Qwen2.5 0.5B–14B).
- **AVSPO:** adds virtual rewards to collapsed groups. ACR falls by 58–63% and accuracy rises 4–6 points.
- **Theorem B.4:** on all-incorrect groups the expected update is |Â₀|∇p/(1−p).
- **Inconsistencies:** the triage found two internal inconsistencies in the ACR numbers (Fig. 3(c) against
  Appendix F).
- **Status:** ICML 2026.

**ALIGNS.**
- §6 N3: zero-gradient steps after the fall.
- The ACR metric is exactly the project's "fraction of zero-gradient steps".

**CONFLICTS.** AVSPO's virtual-sample update on an all-wrong group is ∝ ∇p, which vanishes as p → 0. The project's
`virtual` rule stays absorbed (§6 R/D, part of 18/18). As with Nie, the project's evidence is the stronger in the
collapsed regime.

**SCOOP RISK: none.**

**RE-CREATE.** None needed: the project's `virtual` rule already covers it. One addition: log per-class ACR in the
existing codes and grader runs (no GPU) and report it in ACR's terms.

**WHAT WE GAIN.** Adopt "advantage collapse rate" as the name of the zero-gradient measure, reported per class. Cite
it, with Nie, as fixes that do not revive.

---

## 10. Song, Kempe, Munos 2025, "Outcome-based Exploration for LLM Reasoning" (2509.06941)

**What it shows.**
- **RL as a sampling process:** on-policy GRPO with KL (Llama-3.1-8B-Instruct, Qwen2.5-7B-Base; MATH and DAPO
  subsets) eventually solves *fewer training questions* than base-model sampling at the same budget. It also gives
  fewer distinct answers on *unsolved* questions.
- **Transfer of diversity degradation:** the authors argue that narrowing on solved questions transfers to unsolved
  ones, because independent questions would leave unsolved ones untouched (Sec. 2.2, Fig. 2). They do not name
  shared parameters.
- **Fixes:** a UCB bonus on rarely seen final answers (historical exploration) and a within-batch repetition penalty
  (batch exploration), which improve pass@k.
- **Theory:** regret bounds for an outcome-based bandit, not a collapse theorem.
- **Status:** arXiv v1. Listed at NeurIPS 2025; whether main track or workshop is not confirmed.

**ALIGNS.**
- §2 "majority pushes minority down" and §6 "harm in the LLM setting follows the minority" (coverage and pass@64
  falls): Song's cross-question transfer is the same direction of effect, on diversity.
- LIT_MINORITY_RISK already uses Song et al. this way.

**CONFLICTS.** None. Song measures diversity and coverage, not success falling to 0, and has no imbalance or SFT arm.

**SCOOP RISK: partial, and low.** Song publishes the observation that RL narrowing transfers across questions. It
does not show the mechanism or a correct-answer collapse.

**RE-CREATE.** A UCB-Con bonus on rarely sampled labels per prompt (Song Sec. 3.2) as a lever in the codes task.
- At a minority prompt, the minority's correct label becomes rare and earns a bonus. This is an exploration lever that
  pushes on a specific answer.
- Prediction: protection from the start; no revival once the label is never sampled (the count bonus cannot act on
  unsampled answers).
- Cost: 6 runs, about 1.5 GPU-h, plus about 30 lines for per-prompt answer counts.
- Lower priority than items 5, 7 and 8.

**WHAT WE GAIN.** Cite it as LLM-scale evidence that RL narrowing transfers across prompts, which motivates the
project's controlled measurement.

---

## Extra: Qu et al. 2026, "POPE: Learning to Reason on Hard Problems via Privileged On-Policy Exploration" (2601.18779)

Found through Barakat's related work. Read: the HTML main text. **Not in the team's notes; it should be.**

**What it shows.**
- **Ray interference in LLM RL:** Qwen3-4B-Instruct, GRPO, hard problems with pass@128 = 0. The authors state that
  "mixing easy and hard problems ... is counterproductive due to ray interference" (Sec. 3.2, Fig. 5, a two-problem
  didactic study). The hard problem stalls; the text does not show it falling below its start.
- **Exploration knobs fail:** entropy bonus, clip-higher and pass@k objectives do not fix solvability, and larger k
  lowers pass@1.
- **POPE:** prefixes of oracle solutions in guided rollouts, mixed 1:1 with unguided problems. Hard pass@16 goes from
  32.9 to 42.5. Full-oracle SFT is worse than RL.

**ALIGNS.**
- §6 G and R/D: "guided groups" revive and un-stick. This is POPE's lever, in a single-token form.
- §6: pass@4 does not revive a collapsed minority.

**SCOOP RISK: partial** for "guided / inserted correct answers revive". The project's single-token "inserted correct
answer" is close to POPE's guided prefix. Cite POPE as prior art for that lever.

---

## (a) The most valuable re-creations, ranked

All of these are for after the course report. VERDICT says no new runs are needed by Thursday, and GPU work must end
Tuesday.

1. **Schaul's off-policy mixing against Nie's Sign advantage, in the codes revival and prevention grid.**
   - About 18 runs, about 4.5 GPU-h (under an hour on eight 4090s).
   - It tests the project's most citable mechanism claim ("revival needs a non-vanishing push on log π(correct)").
     Two published fixes give opposite predictions.
2. **F-GRPO's Focal weight (and Fan's IAC) as levers.**
   - Toy exact flow on CPU, plus about 18 LLM runs (about 4.5 GPU-h).
   - It gives a pre-registerable prediction of the γ > α/β theory on published methods, and covers the
     modern-baseline gap.
3. **Razin's per-input std diagnostic on N4 and N6 logs.**
   - About 0–1.5 GPU-h.
   - It separates "starts locked" (Razin) from "pushed into the lock" (interference). That separation is the cleanest
     statement of what is new.
4. **Mei-style committal test: small-step Lion and Muon on the 90% grader.**
   - About 4.5 GPU-h.
   - It closes a listed confound and gives the optimiser study a theory to cite.
5. **Fan's group-size claim in the codes task (G = 4–32).**
   - About 6 GPU-h.
   - It settles a direct disagreement in the LLM. Barakat's cosine logging during pass@k (about 3 GPU-h) could be run
     alongside it.

Total for 1–5: about 20 GPU-h, roughly 3 hours of wall time on eight GPUs under the 8-job cap.

## (b) Which project claims survive as new

**New (not in any of the eleven papers):**
1. **RL against SFT on the same skewed labels in an LLM.** Both dip early; only RL fails to recover (§6 N3, N6, N4).
   Schaul's SL contrast is a bandit with equal weights. Razin's RFT-vs-SFT has no interference or imbalance.
2. **The skew sweep and the grader cliff between 90% and 95%** (§6 N6), and the imbalance-driven collapse of a
   *correct* class to ~1e-7 in an LLM (§6 N1). The nearest are Li (leaks, not correct answers), Fan (a qualitative
   toy only) and RL Tango (no numbers; not in this set).
3. **Interference pushes initially solved prompts into Razin's zero-gradient region** (§6 N4: 15% of questions that
   started ≥ 0.9 end stuck at m = 0.9, against 1% balanced). This combination of Schaul and Razin is not measured
   anywhere.
4. **The permanence boundary γ > α/β, and pass@k failing when γ > k** (§3, §4; derived, not registered).
   - Schaul and Li predict or observe recovery.
   - Barakat is one-step.
   - Fan's Assumption 3.3 excludes this regime.
   - Caveat: the instructor's unpublished paper may overlap (§7).
5. **The revival result in its negative form.** All-wrong-group fixes (NSR, virtual samples / AVSPO, Sign-type
   advantages) cannot revive a collapsed minority. KL to the pre-RL model, an SFT dose, or an inserted correct answer
   can, and KL to the collapsed model cannot (§6 R/D, G).
   - The positive half is partly anticipated: Razin's SFT-first remedy and POPE's guided prefixes.
6. **The six-optimiser study** (§6 O/K, N6, Muon). Mei 2021 gives a frame but no result about it.

**Not new (credit, do not claim):**
- The push through shared weights (Schaul; Li; Barakat's κ).
- The vanishing-gradient lock-in (Razin; Mei).
- Cross-prompt propagation of RL narrowing (Song; Fan).
- The pass@k-vs-pass@1 trade (Barakat).
- Guided-prefix revival as a lever (POPE).
- Starvation diagnostics (Nie; He).

**Partially new:**
- The first-step odds law. Li gives the sign threshold m > 1/K; the magnitude c·m/(1−m) is the project's.

## (c) Related-work paragraph

> **Interference and lock-in.** That on-policy policy gradient with shared parameters learns tasks one at a time,
> letting dominated tasks regress and then plateau, is ray interference (Schaul et al., 2019). Its two-context bandit
> also contains our supervised and tabular controls. In LLM post-training, Barakat et al. (2026) formalise prompt
> interference through the kernel ⟨∇p(x), ∇p(x′)⟩, whose notation we adopt, and show that pass@k training can lower
> pass@1. Li, Pandey and Chen (2026) show with exact enumeration that a shared network pushes down answers accepted
> on few prompts, and we replicate their environment. Fan et al. (2026) argue that over-sharpening on one prompt
> spreads to semantically related prompts, with a toy illustration. Song et al. (2025) and Qu et al. (2026) report
> that RL narrowing on solved or easy problems carries over to unsolved or hard ones. A prompt that has lost its
> correct answer then stays down because its gradient vanishes when the reward variance does (Razin et al., 2024; for
> softmax policies, Mei et al., 2020, 2021). GRPO's zero advantage on all-wrong groups is the sharpest form of this
> (Nie et al., 2026; He et al., 2026). Fixes act within a prompt (F-GRPO, Plyusov et al., 2026), on wrong answers in
> degenerate groups (Sign advantages, virtual samples) or through guidance (POPE). **What we add** is a controlled
> account of when the two halves combine into a lasting loss. We hold the labels fixed and compare RL with supervised
> training, sweep the class imbalance, and test both on single-token tasks in a 0.5B LLM. We find that a skewed
> majority drives a correct minority from learnable to about 1e-7 under RL but not under supervised training. In a
> two-prompt model we give the condition (overlap γ > α/β) under which the ray-interference plateau becomes
> permanent, and we show that pass@k fails once γ > k. Revival needs a push on the correct answer that does not vanish
> as its probability does. All-wrong-group fixes therefore fail, while KL to the pre-RL model, a supervised dose or
> an inserted correct answer succeed.

(Fan et al.'s "positive semantic coupling" concerns logit gradients. Between prompts with different correct answers
it corresponds to *negative* interference in Barakat's sense. Say so in a footnote.)

## Not verified

- Mei et al.: abstracts only. The committal-rate reading of the 2021 paper beyond its abstract is from memory.
- Razin: the exponent in the linear-model time bound (garbled in the HTML).
- Fan: the last ~20% of the appendices. Figure 2 has no numbers.
- POPE: the appendices. Whether "hard + easy" pushes the hard problem *below* its start: the text says it stalls.
- He (AVSPO): the PDF was not re-read; this rests on the triage note.
- Song: group size and steps (Appendix E). Whether the NeurIPS 2025 listing is the main track.
