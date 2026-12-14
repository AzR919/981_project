# Prior work on the application and fixes side, compared paper by paper (2026-12-14)

Scope: ten items named by the publication reviews, compared with the claims ledger
(`rlvr-vermillion/analysis/FINAL_RESULTS.md`; "§6 N6" means the N6 row of section 6), `LIMITATIONS.md` and
`VERDICT.md`.

How each paper was read:
- **Read directly:** abstract, introduction and the method or experiment section, from the PDF or the arXiv HTML,
  for RL Tango, 2605.29076, Huang et al., DAPO and Invisible Leash.
- **Read through a fetch tool's summary of the arXiv HTML:** DISCO, Maniyar, Guide, GCPO, Pass@k Training and
  2605.02909. Numbers from these are marked *(summary)* where they matter. Check them before quoting.
- **Not read beyond the abstract:** 2601.04411. The team's note was used for it.
- No proofs or appendices were read, except Huang et al. Appendix C.1, which sets up their Figure 2.

Harness facts used throughout (from `llm/codes.py`):
- **One on-policy gradient step per batch.** There is no importance ratio and no PPO clipping, so DAPO's clip-higher
  does nothing here until several updates per rollout batch are added.
- **Class weights are count^-α over the whole training set,** rescaled so the mean weight is 1, and multiply the
  GRPO advantage. α = 0.5 gives the same weight ratio as RL Tango's 1/√count.
- **`--guided` swaps one sample of an all-wrong group for the correct label** and uses the plain GRPO advantage,
  with no importance correction.
- **`--switch` cannot switch an option back to its default value.** `apply_switch` diffs against the parser
  defaults, so `--switch "--adv grpo"` is silently a no-op. This matters for re-creation 4 below.

---

## 1. RL Tango (Zha et al., 2505.15034, NeurIPS 2025)

**What it shows.**
- The setup trains a generator (Qwen2.5-Math-7B after SFT) and a verifier (Qwen2.5-7B, no SFT) together, both with
  RL.
- The verifier is **generative and process-level**: it writes step-by-step judgments in text and then a final
  verdict y_final ∈ {0, 1}. Its reward is 1 when the verdict matches the gold correctness of the generator's
  solution, plus a format score (γ = 0.8).
- Section 3.2 describes the collapse. Early generator solutions are mostly wrong, and with the plain GRPO advantage
  the verifier "quickly collapses to always predicting y_final = 0", which the authors call "a trivial but locally
  stable solution".
- **The fix.** The group-normalised verifier advantage is multiplied by s₊ or s₋, chosen by the gold class of the
  generator's solution. s₊ and s₋ are inversely proportional to the square root of each class's count, tracked per
  batch with an EMA (decay 0.8, Appendix B.1).
- **Other settings:**
  - KL coefficient 0.001;
  - 5 rollouts;
  - AdamW at 1e-6, batch 256;
  - a 40-step verifier warm-up "to learn the output formatting and reach a reasonable accuracy";
  - the verifier updates once per three generator steps.
- **No numbers on the collapse and no ablation of the reweighting.** The paper gives neither, and it does not report
  the class ratio the verifier saw. Its headline results are about the generator (for example MATH500 74.6 → 81.4 with
  GRPO, Table 1) and the verifier's ProcessBench F1.

**ALIGNS.**
- §6 N6, the RL-trained grader: GRPO drives "Yes" to about 1e-7 at 95% and 99% wrong solutions, leaving an
  "always No" grader. This is the same failure, now with numbers and a supervised contrast.
- The paper's phrase "locally stable" matches the project's lock-in (§6 N3: no gradient after the fall; §6 R/D: the
  collapsed grader is an exact zero-gradient state).

**CONFLICTS.**
- **Whether 1/√count reweighting fixes the collapse.** Tango says it does. The project finds it is not a reliable
  fix (§6 N6, `N6_SUMMARY.md`):
  - α = 0.5 rescued 2 of 3 runs at 95% and 0 of 3 at 99% (with the reference answer), and 0 of 3 at 90% without it;
  - α = 1 rescued 2 of 3 at 99%;
  - three reweighted runs recovered and then collapsed late.
- **The project's result is narrower than "count-based reweighting fails".**
  - Class weights at α = 1 prevented collapse 3 of 3 on the codes over 10,000 steps (§6 R/D).
  - They gave the best held-out minority on multiple choice, 0.53-0.57 (§6 G).
  - What fails is **revival**. Once collapsed, a weight multiplies an advantage that is exactly zero (§6 R/D: 0 of 3
    on the codes, 3 of 3 graders stay absorbed). That part is close to a mathematical fact, and Tango does not
    contradict it, because it reweights from the start.
- **Which evidence is stronger.**
  - The project's is quantitative and controlled, but it is a 0.5B model with a single-token verdict, a fixed
    imposed skew of 90-99% and 3 seeds.
  - Tango's is qualitative: no ablation and no ratio given. But it is the real use case: a 7B model, chain-of-thought,
    and an imbalance that fades as the generator improves.
- **The two are not strictly in conflict.** Tango's setting differs in three ways that could each explain why
  1/√count is enough there:
  1. the skew is transient;
  2. there is a warm-up to "reasonable accuracy" (the project's own knowledge-dose result, §6 O/K, says that
     protects);
  3. the verifier reasons before its verdict.
- The fair statement: under a sustained skew of 95% or more, at 0.5B with a single-token verdict, 1/√count is too
  weak and inverse frequency is unstable. Tango's setting is untested.
- **The comparison is not yet exact.** The harness differs from Tango in four ways:
  - static dataset counts against per-batch EMA counts;
  - G = 8 against 5;
  - no KL against reverse KL at 0.001;
  - a fixed skew against a decaying one.

**SCOOP RISK: partial.** The phenomenon (an RL-trained yes/no verifier collapsing to the majority verdict under class
imbalance) is published. Not published: the numbers, the 90→95% cliff, the supervised baseline, the dependence on the
optimiser, and the revival result.

**RE-CREATE.**
1. **An exact Tango arm on the N6 grader** (with the reference answer, m ∈ {0.9, 0.95, 0.99}, 3 seeds, 500 steps):
   - weights s₊ and s₋ ∝ 1/√count from **per-batch counts with an EMA of 0.8**, applied after group normalisation;
   - G = 5;
   - `--kl-beta 0.001 --kl-dir reverse`;
   - AdamW at 1e-6.

   About 15 lines (the EMA of batch counts; the rest are existing flags). 9 runs, about 2-3 GPU-h, about 20 min on
   8 GPUs.
   - *What it tells us:* whether the failure of α = 0.5 survives the paper's exact recipe. Prediction: same as
     α = 0.5, because at a fixed m the batch-count EMA is close to the dataset ratio and a KL of 1e-3 is far below
     the strength that protects (§4: reverse KL ≤ 0.1 absorbs).
2. **A transient-skew schedule that mimics a co-evolving generator.** The share of wrong solutions in the batch
   decays from 0.95 to 0.6 over the first 300 steps. Arms: GRPO, the exact Tango arm, supervised; 3 seeds.

   About 25 lines (a time-varying class share in the batch sampler). 9 runs, about 2-3 GPU-h.
   - *What it tells us:* whether a skew that fades still locks in, since the outcome is decided in the first dozen
     steps (§6 N6 correction; §6 N5). If GRPO collapses and Tango survives, Tango's reweighting is enough exactly
     when the skew is temporary. That would reconcile the two papers and give a sharp practical claim.

**WHAT WE GAIN.** Present RL Tango as the motivating case and the source of the fix. Present the project as the first
quantification. Say "1/√count was not enough at a sustained skew of 95% or more in our setting", not
"Tango's fix fails".

---

## 2. "Imbalanced classification under GRPO" (2605.29076): actually eXTC (Zhou, Chen, Liang, Akoglu)

**The identifier resolves, but the description is wrong.**
- The title is *Structured Prompt Optimization Advances Globally and Locally Interpretable Learning from Complex
  Text* (eXTC; arXiv v3, 23 Nov 2026, no venue listed). It is an interpretable text-classification pipeline:
  1. learn a rulebook by prompt optimisation;
  2. distil the reasoning into a student (Qwen3-4B);
  3. RL with BD-GRPO.
- The claim the reviewers cited is one paragraph and one figure of Stage III (§3.4, Fig. 4):
  - GRPO on classification with "a small and often imbalanced label space" suffers "rollout homogeneity": most
    groups are all-same, so their advantage is zero.
  - At the start of RL on ICLR Review, 8.6% of groups are all wrong, 69.5% all right and 21.9% mixed (Table 2).
  - The fix, BD-GRPO, oversamples per class and then drops all-same groups DAPO-style, which gives class-balanced
    batches of informative groups.
  - The ablation: "replacing it with class-agnostic oversampling (D-GRPO) causes RL to over-predict the majority class
    and collapse on MIMIC". The MIMIC minority is 22%, the student writes reasoning before its label, and the
    evidence is a balanced-accuracy curve.
- The size of the collapse was not extracted from the figure. It is **unverified**.

**ALIGNS.**
- §6 G and §6 N4: GRPO on a skewed label space drifts toward the majority label.
- §6 R/D: balancing rescues a minority that is low but not yet absorbed.
- The zero-advantage reading of lock-in.
- Most usefully, it is a case with **chain-of-thought before the label** where GRPO over-predicts the majority at
  about 78/22. That speaks to the project's main scope weakness (LIMITATIONS §1.1: only single-token tasks collapse).

**CONFLICTS.** None in direction. One point to note: it reports that dynamic sampling *without* class balancing
collapses. That bears on the DAPO question in item 8.

**SCOOP RISK: partial.** Majority over-prediction under GRPO in an imbalanced classifier, blamed on zero-advantage
groups and fixed by class balancing, is published as a side result. Not published: an imbalance sweep, a supervised
contrast, revival, and a minority near zero.

**RE-CREATE.** A BD-GRPO arm (class-balanced oversampling followed by dynamic sampling) next to D-GRPO (dynamic
sampling only).
- It reuses the dynamic-sampling code from item 8 plus the existing `--balance`.
- Run on the grader at m = 0.95 and on multiple choice at m = 0.9, 3 seeds: 6 runs, about 1.5 GPU-h.
- *What it tells us:* whether "balance, then filter" protects where balancing alone (`--balance`) did not revive.

**WHAT WE GAIN.** Cite it as independent evidence that the effect appears in a reasoning classifier (a 4B model with
chain-of-thought) at a natural 22% minority. Correct the reviewers' description in any citation.

---

## 3. DISCO (Zhou et al., 2505.15074, EMNLP 2025 Findings)

**What it shows.**
- GRPO on a 4,000-example mix of five domains (IMDB, GSM8K, MATH, NQ, ARC), with 75% from one domain. Models from
  Qwen2.5-0.5B to 7B and four other families.
- Imbalance costs little: Qwen2.5-0.5B averages 46.74 balanced against 45.80-46.43 under the heavy mixes *(summary)*.
- **The fix scales rewards before mean-centring** (no std normalisation):
  - a domain weight log(1 + 1/p_d);
  - a difficulty weight 1/(SC + ε′), where SC is the group's success rate.
- Gains of up to about 4 points on Qwen3-0.6B.
- The ablations are mixed: on Qwen2.5-1.5B, domain-only scaling is about equal to full DISCO. There is no
  comparison with the base model per domain and no collapse.

**ALIGNS.** §6 P5/C2 and §6 C10: when the classes have different correct outputs that the model already tells apart,
imbalance alone does little.

**CONFLICTS.** None.
- Its difficulty weight cannot revive: it multiplies a reward of 0 in an all-wrong group.
- Its domain weight is weaker than 1/√count at high skew. The minority-to-majority weight ratio is
  log(1 + 1/p_min) / log(1 + 1/p_maj):
  - 4.2 at m = 0.95 (√19 = 4.4);
  - 6.6 at m = 0.99 (√99 = 9.9).

  So it is predicted to fail wherever α = 0.5 failed in §6 N6.

**SCOOP RISK: none.**

**RE-CREATE.** Not worth a GPU arm. The weight ratio above places it at or below α = 0.5. Optionally run the
difficulty weight alone, as a third rule (with NSR-type rules) that reweights by success and still needs a correct
sample: 3 runs, under 1 GPU-h.

**WHAT WE GAIN.** One line in related work: "domain reweighting in GRPO targets mild losses from mixing; at our skews
its weight ratio is below 1/√count."

---

## 4. Maniyar, Sandhu, Mishra (2608.15445, AI Measurement Science Workshop at COLM 2026)

**Verified: the description is correct.**
- GRPO with LoRA on 1,266 four-option questions derived from GSM8K, with the answer **always A** (100% skew, no
  sweep). Nine models: Qwen2.5 0.5-14B, Llama-3.2 1B/3B, Llama-3.1-8B, Gemma3 1B/4B.
- Results *(summary)*:
  - Llama-3.1-8B: accuracy 0.82 → 0.31, rate of choosing A 0.26 → 0.94;
  - the bias carries to MMLU (Qwen2.5-1.5B, A-rate 27% → 77%);
  - "reasoning-answer decoupling": the reasoning reaches the right number and the model still answers A;
  - 200 further GRPO steps on unbiased data undo it only partly, especially out of domain.
- No supervised baseline, no mechanism, no minority classes (none exist at 100% skew).

**ALIGNS.** §6 N4: GRPO learns a stronger letter prior than SFT and leaves minority questions stuck. Their partial
recovery on unbiased data is consistent with §6 R/D (balanced batches cannot revive an absorbed minority).

**CONFLICTS.** None in direction.
- The project's own review v7 narrows N4: at an equal A-rate, GRPO and SFT lose the same amount held out. So the
  project should not claim a stronger effect than Maniyar's.
- Maniyar's evidence is broader (9 models up to 14B, with reasoning). The project's is better controlled (skew
  sweep, SFT contrast).

**SCOOP RISK: partial** for the claim that GRPO on a skewed letter learns a positional shortcut. The skew sweep, the
SFT contrast and the stuck-question mechanism are not in the paper.

**RE-CREATE.** Their recovery protocol on the multiple-choice harness: GRPO at m = 0.9 for 300 steps, then
`--switch "--balance"` to 1,500 steps, 3 seeds.
- 3 runs, about 1.5 GPU-h; no engineering.
- m = 1 cannot be used: the harness then has no minority items to balance with.
- *What it tells us:* whether rebalancing un-sticks multiple-choice questions, as a fourth row beside the guided,
  dose and KL switches in §6 G. Predicted: partly, like codes seed 1 in R/D.

**WHAT WE GAIN.** Cite it as the large-model, reasoning-model demonstration of the letter shortcut. The project adds
the skew sweep, the SFT contrast and the mechanism. The decoupling result cannot be reproduced in a single-token
harness; say so.

---

## 5. Guide (Nath et al., 2506.13923, preprint) and GCPO (Wu et al., 2510.07790, preprint)

**Guide** *(summary)*.
- Only for prompts where **all** rollouts fail, Guide adds a natural-language **hint** written by GPT-4o (not the
  answer) to the context.
- It trains the no-hint policy through importance weights π_θ(y | x) / π_old(y | x, hint), with clipping removed
  for guided samples.
- Results:
  - Guide-GRPO on Qwen2.5-Math-7B: macro pass@1 51.0 against 49.3 for GRPO;
  - +3.4 points at 32B, +0.3 at 7B with an 8K context;
  - always injecting hints falls below GRPO (41.0).

**GCPO** *(summary)*.
- Only for all-wrong groups, GCPO swaps one failed rollout for an offline **"golden" trajectory** from
  DeepSeek-R1. That trajectory gets advantage √(G−1) and the failures get −1/√(G−1).
- The golden trajectory's ratio is used only for clipping, **not** as an importance correction.
- Results (10-benchmark average): R1-Distill-Qwen-1.5B 47.6 against DAPO 44.7; at 8B, 67.0 against 66.3-66.5.
- Injecting it into every group hurts. Adding KL to a fixed reference hurts (27.16 → 26.50 on their ablation set).

**ALIGNS.**
- §6 R/D and §6 G: guided groups revive 23 of 24 collapsed runs and leave 0 multiple-choice questions stuck.
- **The project's `--guided` is numerically the GCPO update** in a single-token setting. With one correct sample in
  a group of G under GRPO, the advantages are exactly √(G−1) for the correct sample and −1/√(G−1) for the others.
  Both papers also find that guidance must be conditional (all-wrong groups only), which matches the project's
  design.

**CONFLICTS.** None in results.
- There is a sharp *prediction* about Guide. In a single-token task, Guide's importance weight for the correct label
  is π_θ(correct | x) / π_old(correct | x, hint) ≈ 1e-7 / O(1) once collapsed. The guided term then becomes
  π·∇log π = ∇π, which **vanishes like NSR**. So Guide-style IS-corrected guidance should *not* revive a collapsed
  single-token minority, while GCPO-style guidance (which the project uses) does.
- In long reasoning chains the weights are per token and conditioned on the prefix, so they need not vanish. This is
  untested.
- This would sharpen the project's revival claim from "guidance revives" to "only an uncorrected push on
  log π(correct) revives".

**SCOOP RISK: partial.** "Inject guidance into all-wrong groups to restore a learning signal" is published twice as a
method. What is not published: that guidance (with a supervised dose and forward KL to the pre-RL model) is the
only thing that revives a minority pushed to about 1e-7 by a majority, while balancing, class weights, larger G,
pass@k and KL to the collapsed model cannot (§6 R/D).

**RE-CREATE.**
1. **An IS-corrected guided arm.** Weight the inserted correct sample by the detached ratio
   exp(lp_correct − log q), with q = 1 (an ideal hint) or q = the pre-RL model's probability (from `start_lp`).
   About 10 lines in `loss_for`.
   - Revival test: switch at step 300, 1,500 steps, codes at m = 0.95 and the grader at m = 0.99, 3 seeds. 6 runs
     (reuse the existing `--guided` runs as the GCPO arm), about 3-4 GPU-h, under 1 hour on 8 GPUs.
   - *What it tells us:* a direct test of the "non-vanishing push" mechanism (VERDICT, first new problem). The
     prediction is 0 of 6 revive.
2. A pure hint (raising the probability of the correct label without supplying it) has no analogue in this harness.
   Skip it.

**WHAT WE GAIN.** Credit GCPO and Guide for the lever. State that the project's guided groups are GCPO's update.
Contribute the mechanism: the importance correction, not the guidance, decides revival when the answer is short.

---

## 6. Pass@k Training (Chen et al., 2508.10751, technical report)

**What it shows** *(summary)*.
- Rewards pass@k (full sampling, bootstrap, then an analytical advantage) on Qwen2.5-7B and 32B-Instruct and an
  internal vision-language mixture-of-experts model.
- Tasks: Enigmata puzzles, Maze, ARC-AGI-1, KORBench, AIME25; k = 8 mainly, with {4, 8, 16} ablated.
- **pass@k rises** (7B Enigmata 10.1 → 29.8).
- **pass@1 does not drop and often rises** (7B Enigmata 4.8 → 17.9 against 12.9 for pass@1 training; 32B 44.5
  against 45.2).
- Training pass@k and then pass@1 is best (7B Enigmata pass@1 30.8).
- Their reading: pass@1 training falls into a local optimum and its entropy collapses; pass@k keeps exploring.
- Single runs.

**ALIGNS.**
- §4, pass@4 protects at matched progress (A3, confirmatory).
- §4, pass@k removes the long-time collapse on the project's tasks (T32: 100 of 100 recover).
- §6 N2: pass@4 keeps the codes minority at 0.92-0.98.
- Both see pass@k as a remedy for premature concentration.

**CONFLICTS.**
- **The cost to pass@1.** Chen: pass@k "does not compromise" pass@1. The project:
  - the majority never reaches 0.99 within 100,000 steps under unscaled pass@k;
  - at GRPO's 0.99 point, mean pass@1 is lower in every pair (T33);
  - after a collapse, pass@8 lowers pass@1 while pass@8 rises (T33 predictions 4-7; the trade Barakat et al.
    predict);
  - a collapsed state with γ > k stays down (§3, §4).
- **Which evidence is stronger.** In its own regime, the project's: exact flows and 20 tasks per cell against single
  LLM runs.
- **But the regimes differ.**
  - Chen's tasks are hard (starting pass@1 of 4-45%), where pass@1 training stalls, so exploration gains outweigh
    the slower sharpening.
  - The project's tasks have a deterministic optimum reached quickly, so the slower sharpening is the dominant cost.
  - Chen also measures at a fixed budget, the project at matched majority progress.
- Both can be true. The write-up should say where the boundary lies, not that Chen is wrong.
- **No conflict on all-wrong groups.** With every rollout wrong, the pass@k advantage is zero too, so pass@4 cannot
  revive (§6 R/D). Chen does not claim otherwise.

**SCOOP RISK: partial** for "pass@k-style objectives protect against premature collapse". None for "pass@k fails
when γ > k", the pass@1 cost at matched progress, or protection of a class minority.

**RE-CREATE.** Chen's best recipe on the codes at m = 0.95, multiple choice at m = 0.9 and the grader at m = 0.95:
pass@4 (`--adv rloo_k --passk 4`) for 300 steps, then plain GRPO, 3 seeds.
- Needs the one-line `apply_switch` fix noted at the top (compare against the current `a`, not the defaults).
- 9 runs, about 3 GPU-h.
- *What it tells us:* whether pass@k is a lasting fix or only a delay. N5's bar (minority success about 0.86 at
  m = 0.95 decides survival) predicts the minority survives the switch if pass@4 held it near 0.92-0.98. That is a
  fresh test of a post hoc bar.

**WHAT WE GAIN.** Cite it as the LLM-scale case for pass@k. Frame the project's T31 and T33 results as the regime
where pass@k costs pass@1: easy, near-deterministic targets.

---

## 7. Huang et al., reference resets (2611.14467, preprint, 141 pages)

**What it shows.**
- **Coverage collapse in theory** (Theorem 2.1). REINFORCE on a *single-prompt tabular* bandit with *graded*
  rewards (the best response 1, a near-best response 0.8, in the Figure 2 instance) drives the best response's
  probability exponentially low even as reward rises. Convergence then takes exponentially long.
- This happens with exact gradients, without parameter sharing, and even with **reverse** KL to the base model
  (KL(π ‖ π_base)): the KL "exerts a significant restoring force only after coverage has degraded".
- **Reference resets.** APMD resets the reference to the latest policy after K inner steps (K = 100 in Figure 2,
  with strong regularisation). It is proved to preserve coverage and to converge globally for softmax-linear
  policies, under a realisable linear reward (Assumption 2.1).
- Theory only, plus a toy figure.

**ALIGNS.**
- §4 T31: KL to the latest policy shields the minority if each reset has ≥ 1,000 steps. ≤ 100 steps collapses like
  GRPO, and resetting every step is exactly GRPO, because the KL gradient is zero at the reference.
- This matches APMD's requirement that each subproblem be solved accurately.
- §4: a reverse KL to the base fails at the usual strengths, which matches Huang's claim that KL to the base does
  not prevent collapse.
- §6 N2: resets every 250 steps (m = 0.95) or 50 (m = 0.8) end with both classes at 1.00.
- The ledger (§7) already credits resets to Huang and calls the mechanism different.

**CONFLICTS.**
- **The T31 verdict against Huang's global convergence.** The registered T31 says resets *fail* the 0.9 bar within
  100,000 steps; Huang proves convergence for softmax-linear policies. Not a contradiction:
  - the guarantee is polynomial in coverage and other constants, not "within 100k steps";
  - every protecting T31 arm was still rising at the end;
  - Assumption 2.1 (a linear, realisable reward) has not been checked for the toy.

  The project's evidence is a finite-horizon fact. Huang's is an asymptotic theorem.
- **Forward KL to the base prevents absorption (§4 A2, confirmatory).** This is outside Huang's analysis, which uses
  the reverse direction. It is not a conflict, but the write-up should not say "KL to the base fails" without
  naming the direction.

**SCOOP RISK: partial** for the lever (already conceded in the ledger). None for its behaviour under minority collapse
through shared parameters with binary reward.

**RE-CREATE.** Low priority.
- The informative test is Huang's own case, coverage collapse from *graded* reward. LIMITATIONS §5.2 says the
  project does not cover it. It would need a per-label reward table in `loss_for` (about 15 lines, K = 3, one label
  worth 0.8).
- 2 arms × 3 seeds, about 2 GPU-h.
- It would show whether the harness reproduces single-prompt coverage collapse and whether resets beat a fixed KL at
  equal strength. That is useful only if the paper discusses Huang beyond citing it.

**WHAT WE GAIN.** "Resets, analysed by Huang et al. for single-prompt coverage collapse, also shield a minority from
cross-prompt collapse, provided each reset runs long enough. This is consistent with APMD's need to solve each
subproblem accurately."

---

## 8. DAPO (Yu et al., 2503.14476, NeurIPS 2025)

**What it shows.**
- **Setup:** Qwen2.5-32B; no KL term; 512 prompts × 16 responses per rollout and 16 gradient updates per rollout
  step; AIME24 rises from 30 to 50.
- **Clip-higher** (ε_low 0.2, ε_high 0.28) is aimed at entropy collapse: with ε = 0.2, a token at probability 0.01
  can rise only to 0.012 per rollout.
- **Dynamic sampling** oversamples and drops prompts with accuracy 0 or 1, "keep sampling until the batch is fully
  filled". The stated motivation is gradient efficiency.

**ALIGNS.**
- The recipe has no KL, which is the configuration where the project's collapse happens (§4, §6 N2).
- Dropping all-wrong groups treats them as carrying no information, which is the project's lock-in premise.

**CONFLICTS.** None in the data. But it is not obvious that DAPO leaves the project's mechanism unchanged.
- **In expectation, dynamic sampling has GRPO's direction.** A prompt enters the batch with probability ∝ φ(p) =
  1 − p^G − (1−p)^G, and its conditional update is W_G(p)∇p / φ(p). The direction is therefore GRPO's, with the step
  scaled by 1/E_x[φ(p_x)].
- It adds no restoring force at p ≈ 0, so it **cannot revive** (P(any correct) ≤ G·p).
- **Before absorption it acts as an adaptive step size,** and that could go either way:
  - Under SGD it is a learning rate that grows as groups saturate. The project finds large steps collapse the 90%
    grader (§6 O/K), so this predicts harm.
  - Under Adam it keeps full-size steps on the few remaining mixed groups after the majority saturates. That could
    let a low-but-not-absorbed minority recover (§6 R/D: rebalancing rescued a minority at 2e-5).
- eXTC's ablation (item 2) is the only evidence: dynamic sampling without class balance collapsed to the majority.
- **Clip-higher only loosens the upper bound on a sampled token's ratio.** An absorbed correct label is never
  sampled, so it cannot revive. In this harness (one on-policy step, ratio 1) it does nothing at all.
- **Which evidence is stronger: neither.** DAPO never looks at minorities, and the project has never run DAPO. This is
  the one real gap a reviewer will name (B item 7, C item 7).

**SCOOP RISK: none.**

**RE-CREATE (yes, cheap).** A DAPO-as-shipped arm:
- **Engineering, about 40-60 lines and half a day:**
  1. Dynamic sampling: draw κ·B prompts (κ = 3), sample G labels each from the full K-label distribution (free once
     the forward pass is done), keep groups with 0 < mean < 1 up to B, cap the attempts, and log the number kept.
  2. Clip-higher: split each rollout batch into μ = 4 minibatches, store the old log-probs, and use the PPO ratio
     with clip [0.8, 1.28].
  3. KL 0, Adam at the project's learning rates. Token-level normalisation and overlong shaping are no-ops for
     single-token answers.
- **Cells:** codes m = 0.95; grader with the reference at m = 0.9 and 0.95; multiple choice at m = 0.9. Arms: DAPO,
  dynamic sampling only, and BD-GRPO (dynamic sampling plus `--balance`; item 2). 3 seeds.
- **Cost:** about 30 runs at 15-25 GPU-min, about 8-10 GPU-h, under 1.5 hours on 8 GPUs. The DAPO arm alone on the
  three headline cells is 9 runs, about 3 GPU-h.
- *What it tells us:* whether the standard recipe as shipped collapses the minority (predicted: yes, at least as
  often as GRPO), and whether dynamic sampling changes the 90% grader outcome.

**WHAT WE GAIN.** "The widely used DAPO recipe (no KL, dynamic sampling, clip-higher) does / does not protect." It
answers the most predictable reviewer question.

---

## 9. The Invisible Leash (Wu et al., 2507.14843, preprint; read directly)

**What it shows.**
- Counts per question whether at least one verified success is kept, gained or lost between base and RLVR models,
  for released 1B-14B checkpoints and the authors' own DAPO and SFT runs.
- Lost support outweighs gained support in every model-level aggregate while pass@1 rises. During DAPO on
  DeepSeek-1.5B, Olympiad losses grow from 22 to 61 questions by step 300.
- **Table 3 compares SFT with DAPO on the same data** (DeepMath-103K, Qwen2.5-Math-7B, 256 samples). SFT keeps or
  grows coverage on all six benchmarks. DAPO shrinks it on four.

**ALIGNS.**
- §2 harm: the start policy overtakes the trained one at k = 8, and pass@64 falls.
- §6 harm in N1 and N2: SFT and the protecting arms show no crossover.

**CONFLICTS.** None. It weakens one sentence in `LIT_MINORITY_RISK.md` ("no paper compares RL with supervised training
on the same skewed labels"). That sentence stays true only with "skewed": Invisible Leash already compares RL and
SFT on the same unskewed data and finds the same direction.

**SCOOP RISK: partial** for "RL loses coverage that SFT keeps". None for the skew-driven, cross-prompt version.

**RE-CREATE.** No GPU. Compute their preserved / expanded / shrunk / out-of-support counts per question on existing
logs, using 1 − (1 − s)^n from the stored per-item probabilities (N4 `held_full`, N6 per-item success) at n = 64.
- *What it tells us:* puts the project's harm on their published scale.

**WHAT WE GAIN.** Cite it for the harm measure and for RL against SFT in general. Narrow the "gap" sentence to skewed
labels.

---

## 10. The two ids cited from search

### 2601.04411: Rad et al., *Rate or Fate? RLVεR*

- **Status:** ICML 2026 spotlight per the team's note; venue unverified here; abstract and team note only.
- **What it shows.** Bandit and replicator theory of GRPO with a noisy verifier. The drift on the wrong modes is set
  only by Youden's J = TPR − FPR:
  - J > 0: noise only slows learning ("rate");
  - J = 0: neutral;
  - J < 0: anti-learning.

  Checked on programming tasks with synthetic noise (Qwen2.5-3B).
- **ALIGNS.** It gives the downstream meaning of §6 N6. An "always No" grader has TPR = FPR = 0, so **J = 0**, and a
  generator trained against it has neutral drift: it learns nothing.
- **CONFLICTS / SCOOP:** none.
- **RE-CREATE.** No GPU: report J of every N6 and R/D grader from existing held-out logs.
  - GRPO at 95%: J ≈ 0.
  - SFT: J = TPR − FPR, about 0.6-0.9 by its balanced accuracy.
- **WHAT WE GAIN.** One sentence that turns "the grader collapses" into "the grader's J falls to 0, the neutral
  point of Rad et al., so a policy trained on it stops learning", with a citation instead of an argument.

### 2605.02909: Egashira et al., *Delay, Plateau, or Collapse: Evaluating the Impact of Systematic Verification Error on RLVR* (COLM 2026)

- **What it shows** *(summary)*. Decimal-arithmetic RLVR (Qwen3-1.7B-Base, OLMo3-7B, DAPO-style loss, 500 steps).
  - Systematic false negatives (rejecting correct answers in a format or a language) behave like random noise:
    they delay learning.
  - Systematic false positives can plateau or collapse it ("python" trigger: pass@1 about 1-2).
  - The outcome depends on the error pattern, not the error rate. They note that a verifier which always rejects a
    domain can at most plateau it.
- **ALIGNS.** A collapsed N6 grader is the limiting systematic false-negative verifier on the "Yes" class. Their
  plateau result is the downstream consequence the project asserts.
- **CONFLICTS / SCOOP:** none. They study a fixed verifier with injected errors, not how an RL-trained verifier comes
  to make them.
- **RE-CREATE:** none needed.
- **WHAT WE GAIN.** A causal chain for the introduction: imbalance → an RL-trained grader collapses (ours) → a
  systematic false-negative verifier → a plateau for the generator (Egashira; Rad's J = 0).

---

## (a) The most valuable re-creations, ranked

Costs assume 8 RTX 4090s at 10-20 GPU-min per 500 steps; the switch runs (1,500 steps) cost about 30-50 GPU-min.

| Rank | Experiment | Why first | Engineering | GPU |
|---|---|---|---|---|
| 1 | **A DAPO-as-shipped arm** (dynamic sampling, clip-higher at μ = 4, no KL) plus dynamic sampling only and BD-GRPO; codes 0.95, grader 0.9 and 0.95, multiple choice 0.9; 3 seeds | The reviewers' most predictable question. The answer is genuinely uncertain before absorption, and eXTC suggests dynamic sampling without balancing collapses | about half a day, 40-60 lines | about 8-10 GPU-h (about 3 for the DAPO arm alone) |
| 2 | **An exact RL Tango arm** (per-batch EMA 1/√count, G = 5, reverse KL 1e-3) on the grader at m 0.9/0.95/0.99, **plus a transient skew** (0.95 → 0.6 over 300 steps) for GRPO, Tango and SFT; 3 seeds | It closes the main gap between the project and its closest paper. The transient-skew arm may reconcile them | about half a day, about 40 lines | about 5 GPU-h |
| 3 | **IS-corrected (Guide-style) guided groups against the existing GCPO-style ones**, switch at 300; codes 0.95 and grader 0.99; 3 seeds | A sharp, registered-able test of the "non-vanishing push" mechanism. It turns a known lever into a mechanistic finding | about 2 hours, about 10 lines | about 3-4 GPU-h |
| 4 | **pass@4 → GRPO schedule** (Chen's best recipe) on the three headline cells; 3 seeds | Tests whether pass@k is a lasting fix, and tests N5's bar on fresh cells | a 1-line `apply_switch` fix | about 3 GPU-h |
| 5 | **No-GPU analyses:** Youden's J of every grader (Rad); support-dynamics counts (Invisible Leash) on N4, N6 and G | Free; they place the project's numbers on published scales | about 2 hours of analysis | 0 |

Ranks 1-4 together are about 20 GPU-h, roughly 2.5-3 hours of wall time at the 8-GPU cap. That is within the TMLR
budget in VERDICT, not the course report: GPU work closes Tuesday 15 December and the report is due on the 17th.

## (b) Project claims that survive as new after this comparison

Genuinely new (no paper read here publishes them):
1. **GRPO against SFT on the same *skewed* labels,** where the minority shares the output space with the majority
   (§6 N1, N4, N6). Invisible Leash compares RL and SFT only on unskewed data, and Maniyar and Tango have no
   supervised arm.
2. **A skew sweep with a sharp transition** for an RL-trained grader: it works at 90% and is "always No" at 95% (§6
   N6), with numbers that RL Tango does not give. Note the narrowings: the result holds for a single-token,
   answer-matching grader, and the transition is a race in the first dozen steps.
3. **The revival result.** Only a push on log π(correct) that does not vanish (KL to the pre-RL model, a supervised
   dose, GCPO-style guidance) revives an absorbed minority. Balancing, class weights, G = 64, pass@4 and KL to the
   collapsed model do not (§6 R/D, G). Re-creation 3 would make this mechanistic and set it apart from Guide.
4. **The dependence on the optimiser** (six optimisers, step size against update geometry; §6 O/K), with the
   confounds LIMITATIONS lists.
5. **The quantified insufficiency of 1/√count reweighting** at a sustained skew of 95% or more. It is new because
   Tango has no ablation, but it is fair only after re-creation 2.
6. **The toy theory:** the first-step odds law, the permanence boundary γ against α/β, and pass@k failing at γ > k
   (§3, §4). The attribution caveats in the ledger still apply.

Not new, and to be credited:
- the grader collapse as a phenomenon (RL Tango);
- majority over-prediction in GRPO classifiers from zero-advantage groups, fixed by balancing (eXTC);
- the letter shortcut (Maniyar);
- guidance on all-wrong groups (Guide, GCPO);
- pass@k as an exploration fix (Chen);
- resets (Huang);
- RL losing support that SFT keeps (Invisible Leash);
- discarding all-same groups (DAPO).

## (c) Related-work paragraph

> **Majority takeover in RL with verifiable rewards, and its fixes.** Zha et al. (RL Tango, 2025) report that a
> generative verifier trained with GRPO "quickly collapses" to judging every solution incorrect when most of the
> generator's early solutions are wrong. They counter this by scaling the verifier's advantage by the inverse square
> root of each class's count, but give no measurements of the collapse or of the fix. Zhou et al. (eXTC, 2026) find
> that GRPO on an imbalanced text classifier over-predicts the majority class unless batches are balanced by class
> before all-same groups are dropped. Maniyar et al. (2026) show that GRPO on multiple-choice data whose answer is
> always A teaches models to answer A even when their reasoning finds another option. Domain reweighting
> (DISCO; Zhou et al., 2025) addresses the milder losses of mixed-domain data. A second line of work concerns groups
> in which no sample is correct and the GRPO advantage is zero. DAPO (Yu et al., 2025) discards such groups for
> efficiency. Guide (Nath et al., 2025) and GCPO (Wu et al., 2025) instead inject a hint or a reference solution into
> them. Pass@k training (Chen et al., 2025) and reference resets (Huang et al., 2026) counter the concentration of
> probability that Wu et al. (2025) measure as lost support and Huang et al. analyse as coverage collapse. Rad et al.
> (2026) and Egashira et al. (2026) show what a flawed verifier does to the policy trained on it. We do not propose
> a new fix. We measure, on tasks where one answer earns the majority's reward, when the minority is lost: as a
> function of the skew, the optimiser and prior knowledge, and against supervised training on the same labels, which
> none of these works includes. We then compare the published fixes on the same footing. Reweighting and balancing
> protect only while the minority still produces correct samples, and the inverse-square-root weights were not
> enough at a sustained skew of 95% or more in our setting. Once the minority is absorbed, only a push on the
> correct answer that does not vanish (a supervised term, KL to the pre-RL model, or guidance used without an
> importance correction, as in GCPO) brings it back.

(Edit the last two clauses to match the outcome of re-creations 1-3 if they are run. If the exact Tango arm
protects, replace the clause on inverse-square-root weights.)
