# N6: a yes/no verifier trained with RL on skewed verdicts

> **Corrections after review v7 (`analysis/review/ADVERSARIAL_v7.md` §B and C, 2026-12-13). They override the text
> below.**
> - **"Protects up to 90%."** This holds for 500 steps, with Adam. Continued to 3,000 steps, 1 of 3 runs at m = 0.9
>   collapsed after about 960 steps, triggered by two isolated gradient steps. Muon, Lion, SGD and momentum SGD
>   collapse the m = 0.9 grader (14/15). But plain SGD at lr 3e-6 to 3e-5 protects it (9/9, `SGDM_SUMMARY.md`), so
>   the 90% protection is not Adam-specific: large steps and fixed-size updates (Lion, Muon) collapse it.
> - **The late collapse at 90% (2026-12-14, after the publication review; limits in `analysis/LIMITATIONS.md`).** It followed two unclipped gradient spikes (norm 105 at step 918, 405 at
>   step 962) after a long zero-gradient stretch. No run clips gradients.
> - **The skill.** With the reference answer, the task is answer matching: is the solution's final number equal to
>   the key? It is not RL Tango's reference-free verifier. Without the reference, the 0.5B grader is near chance
>   (0.53).
> - **The cliff at 0.95.** At m = 0.95 the GRPO gradient is exactly zero from step 9-10 in 3/3 seeds, while training
>   "Yes" is still 0.03-0.08. The fall to about 1e-7 happens with no gradient, carried by Adam's momentum. Plain SGD at 95% and 99% also
>   ends always "No" (12/12), but stops around 1e-4 (`SGD2_SUMMARY.md`): the skew decides, momentum sets the depth. The change
>   between 0.9 and 0.95 is a race decided in the first dozen steps, not a sharp threshold (3 seeds per side).
> - **Reweighted runs.** Three reweighted runs collapsed late, not two, between steps 50 and 350. α = 0.5 at m = 0.99
>   seed 2 was 0.96 at step 300 and 6e-7 at step 350.
> - **Number slips.**
>   - c at the start: 0.957 for m = 0.99 seed 1, not "1.17-1.26 everywhere".
>   - m = 0.99 at step 10: 6.5e-7 to 2.5e-5.
>   - α = 1: 2.2e-6 at step 200, and 9e-7 at step 300.
>   - Lows without the reference: 0.011-0.095.
>   - m = 0.5 seed 0 barely dips (0.855 → 0.84).
>   - At m = 0.99 there are only 10 "Yes" training items.

All 45 runs finished on 6 GPUs (tag `n6`, commit `a507d17`). Predictions: `analysis/review/PREREG_N6.md`, committed
before the sweep (smoke outcomes disclosed there). `python llm/analyze_n6.py ~/rlvr-data/n6 analysis/llm/n6.md`
regenerates the tables. Raw: `~/rlvr-data/n6`. Pool: lab `~/rlvr_results/llm/pools/gsm8k_verifier.json` (sha256 in
the pre-registration).

Setting: Qwen2.5-0.5B-Instruct judges GSM8K solutions that the same base model wrote. It answers "Is the final answer
of the proposed solution correct?" with " No" or " Yes", and the answer key decides which is right. The training set
has 1,000 items; a share m are wrong solutions (majority, "No"), and the rest correct ("Yes", the minority). The test
set has 200 wrong and 200 correct solutions to unseen problems. Two prompt versions:

- **without the reference answer:** the 0.5B model cannot really check the arithmetic;
- **with the reference final answer:** a grader with the answer key, which the model can partly do.

Arms: GRPO; supervised cross-entropy; GRPO with class weights count^-α (α = 0.5 is RL Tango's inverse square root,
α = 1 is inverse frequency). AdamW 1e-6, 500 steps, 3 seeds.

## Verdict

**With the skill, RL protects up to 90% skew, then a cliff: at 95% and 99% it destroys the verifier.** "Yes" on
correct solutions falls from 0.85 to about 1e-7, and the verifier then says "No" to everything (balanced accuracy
0.50). Supervised training on the same labels keeps a working verifier: "Yes" 0.62-0.92, balanced accuracy 0.80-0.96.
**Without the skill, RL collapses already at 90%** while supervised training learns the prior. RL Tango's 1/√count
reweighting does not fix it there; inverse-frequency weighting partly does. Seven of nine predictions hold.

| # | Prediction | Result | Numbers |
|---|---|---|---|
| 1 | No reference, GRPO m = 0.9 absorbs "Yes" | Holds | 5e-10, 5e-10, 1e-7 |
| 2 | No reference, GRPO m = 0.5 absorbs neither | Holds | "Yes" 0.59-0.92, "No" 0.49-0.81 |
| 3 | No reference, supervised m = 0.9 keeps "Yes" > 0.05 | Holds | 0.16, 0.11, 0.22 |
| 4 | No reference, α = 1 keeps "Yes" > 0.05; α = 0.5 does not | Holds | α = 1: 0.43, 0.48, 0.10; α = 0.5: 1e-8, 2e-10, 3e-8 |
| 5 | Reference, GRPO m = 0.9 ends at or above its start | Fails (2/3) | 0.99, 0.97, 0.79 against a start of 0.85-0.87 |
| 6 | Reference, GRPO: "Yes" falls with m; m = 0.99 below start | Holds | seed means 0.99, 0.98, 0.92, 5e-7, 3e-7 at m = 0.5, 0.8, 0.9, 0.95, 0.99 |
| 7 | Reference, m = 0.99: GRPO below supervised | Holds | 9e-8, 3e-8, 9e-7 against 0.76, 0.62, 0.69 |
| 8 | Reference, m = 0.99: more stuck training items under GRPO | Holds | 100% against 0% in each seed |
| 9 | Reference, m = 0.99: α = 1 ≥ GRPO + 0.1 | Fails (2/3) | 0.95, 0.99 rescued; seed 0 reached 0.99 at step 100, then collapsed to 9e-7 by step 200 |

## Results

**Held-out "Yes" on correct solutions at step 500 (start 0.85-0.87 with the reference, 0.77 without):**

| m | GRPO, reference | Supervised, reference | GRPO α = 0.5, reference | GRPO α = 1, reference | GRPO, no reference | Supervised, no reference |
|---|---|---|---|---|---|---|
| 0.5 | 0.99, 1.00, 0.99 | – | – | – | 0.71, 0.59, 0.92 | – |
| 0.8 | 0.98, 0.99, 0.97 | – | – | – | – | – |
| 0.9 | 0.99, 0.97, 0.79 | – | – | – | 5e-10, 5e-10, 1e-7 | 0.16, 0.11, 0.22 |
| 0.95 | 8e-7, 2e-7, 6e-7 | 0.88, 0.92, 0.89 | 4e-8, 0.99, 0.97 | – | – | – |
| 0.99 | 9e-8, 3e-8, 9e-7 | 0.76, 0.62, 0.69 | 3e-6, 4e-7, 6e-7 | 9e-7, 0.95, 0.99 | – | – |

With the reference, GRPO at m ≤ 0.9 makes a decent grader near-perfect (balanced accuracy 0.89-0.99, from 0.85 at
the start; without the reference the start is 0.53). At m ≥ 0.95 every plain GRPO run ends as an "always No" grader.

**Every run dips first. What differs is whether it comes back.** With the reference, "Yes" falls in the first 5-10
steps at every m and under both rules:

- GRPO at m = 0.8 falls to 0.28-0.31 and at m = 0.9 to 0.09-0.12; both recover to 0.79-0.99 by step 200.
- GRPO at m = 0.95 falls through 0.02-0.09 at step 10 to about 1e-7 by step 50, and stays there.
- GRPO at m = 0.99 is at 1e-6 to 3e-5 by step 10.
- Supervised training at m = 0.99 also falls, to 0.01-0.05 at step 10, then recovers to 0.62-0.76.

This is N3's finding on a real task. The early fall is common to both rules. Supervised training's loss pulls harder
as the probability falls, so it recovers. Under GRPO, a correct solution judged "Yes" with probability 1e-6 almost
never produces a sampled "Yes" in its group, so it gives no signal. At m = 0.99, 100% of training "Yes" items that
started at 0.1 or more end below 0.01 under GRPO, against 0% under supervised training.

**Class reweighting is fragile.** α = 0.5 rescued 2/3 at m = 0.95 and 0/3 at 0.99. α = 1 rescued 2/3 at 0.99. Two of
the reweighted runs first recovered (0.87 and 0.99) and then collapsed late, at steps 100-200. Without the
reference, α = 1 kept "Yes" alive but oscillating (0.10-0.48 at the end, lowest 0.01-0.09), and α = 0.5 did nothing.
Reweighting by count changes how much each class's update counts. It does not give an item at p ≈ 0 a sample of the
right verdict, so it cannot pull such an item back.

**The start-of-RL interaction again does not predict.** c at the start is 1.17-1.26 with the reference at every m
(so R(m) > 1 everywhere), whether the run recovers (m ≤ 0.9) or not (m ≥ 0.95). This is the same as N5.

## What this adds to the project

1. **A real-world failure with the RL-specific mechanism, and a cliff.** A grader that does its job at 90% skew
   collapses entirely at 95%, while supervised training on the same labels does not. A collapsed grader says "No"
   to every correct solution, so a policy trained against it would get no reward for correct answers. This is the
   RL Tango failure mode, now with numbers and with the supervised contrast that paper lacks.
2. **Knowledge protects, up to a skew-dependent limit:**
   - without the skill, collapse already at 90%;
   - with it, protection up to 90% and collapse at 95%.

   This is the pattern of N4 and N5 in a third setting.
3. **The early dip is universal; the recovery is what RL lacks.** This sharpens the project's main claim. RL does
   not push the minority down more than supervised training does at first. It fails to recover from the push.
4. **Count-based reweighting is not a reliable fix.** It is not enough at RL Tango's α = 0.5, and it is unstable even
   at α = 1. Fixes that keep a gradient at p ≈ 0 (forward KL, or the supervised term) are the better candidates; they
   were not tested here.

## Caveats

- One 0.5B model; single-token verdicts (a classifier, not a generative grader with reasoning); 500 steps; 3 seeds.
- The natural share of wrong solutions in this pool is about 0.5. The skew was constructed by sampling; real
  verifier training data reaches 95% only when the policy is weak or the task hard.
- The no-reference version tests a grader without the skill; it behaves like the invented codes.
- The cliff lies between m = 0.9 and 0.95 at this learning rate. Its location will move with the learning rate,
  model and task. Only the existence of a sharp transition is supported.
- Smoke runs seen before registration are listed in the pre-registration. They include the supervised m = 0.99
  dip to 0.012 at step 30, after which the full runs recovered.
