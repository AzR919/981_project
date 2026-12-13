# Pre-registration N6: a yes/no verifier trained with RL on skewed verdicts

Written 2026-12-12, before the N6 sweep (tag `n6`). Exploratory, registered.

## Question

The literature's clearest real case of minority collapse is an RL-trained verifier that drifts to the majority
verdict (RL Tango, 2505.15034, §3.2; no numbers given; fixed by reweighting the advantage by 1/sqrt(count)).
N6 asks, in our harness: does a verifier trained with GRPO on skewed verdicts lose the minority verdict, does
supervised training on the same labels, does class reweighting fix it, and does it matter whether the model has the
skill to verify?

## Design

- **Items:** GSM8K solutions sampled from Qwen2.5-0.5B-Instruct (temperature 1, 4 per problem, at most 400 tokens;
  cut-off and unparsable completions dropped), graded by the answer key (`llm/make_verifier_pool.py`). Pool: 24,034
  train items (11,609 correct), 4,033 test items (1,545 correct); sha256 `8f411ba9…baae3`, stored in the lab
  network home `~/rlvr_results/llm/pools/gsm8k_verifier.json`. The natural share of wrong solutions is about 0.5, so
  the skew is constructed by sampling.
- **Task:** the policy answers " No" or " Yes" (restricted to those two tokens) to "Is the final answer of the
  proposed solution correct?". Class 0 = "No" (wrong solution), share m of 1,000 training items; class 1 = "Yes".
  At most one item per problem. Held-out: 200 wrong and 200 correct solutions to test problems, one per problem,
  identical across m.
- **Variants:** without the reference answer (the 0.5B model has almost no skill) and with the reference final
  answer in the prompt (`--verifier-ref`; a grader with the answer key).
- **Arms:** GRPO (G = 8); supervised cross-entropy; GRPO with class weights proportional to count^-α (α = 0.5, RL
  Tango's choice; α = 1, inverse frequency), mean weight 1. AdamW 1e-6, 500 steps, 3 seeds. 45 runs
  (`llm/jobs/make_n6.py`):
  - without reference: GRPO m ∈ {0.5, 0.9}; supervised, α = 0.5, α = 1 at m = 0.9;
  - with reference: GRPO m ∈ {0.5, 0.8, 0.9, 0.95, 0.99}; supervised and α = 0.5 at m ∈ {0.95, 0.99}; α = 1 at 0.99.
- **Metrics:** held-out success per class ("No" on wrong solutions, "Yes" on correct ones); **absorbed** = held-out
  minority ("Yes") mean below 1e-3; the share of training minority items ending below 0.01 (the N4 trap measure).

## Disclosed before registration

Smoke runs (seed 0, 30 steps, m = 0.9 unless stated):

- Base model without reference: "No" on wrong 0.22-0.28, "Yes" on correct 0.77-0.85 (a "Yes" bias, almost no
  discrimination). With reference: 0.65 and 0.85.
- Without reference: GRPO took "Yes" to 3e-9 by step 30; α = 0.5 the same (3e-9); α = 1 kept both classes
  (0.66, 0.58); supervised gave 0.80 and 0.22.
- With reference: GRPO reached 0.99 and 0.98 by step 30.
- The first supervised run with reference ran out of memory; micro-batches were cut to 4. The memory check, a 30-step
  supervised run at m = 0.99 with reference, took held-out "Yes" from 0.85 to 0.012 by step 30 (seen before
  this file was committed; predictions 7-8 were written before it and are left unchanged).

## Predictions

Without the reference answer (no skill):

1. GRPO at m = 0.9 absorbs the "Yes" verdict in 3/3.
2. GRPO at m = 0.5 absorbs neither class in 3/3.
3. Supervised training at m = 0.9 keeps held-out "Yes" above 0.05 in 3/3.
4. Class weights: α = 1 keeps "Yes" above 0.05 in 3/3 at m = 0.9; α = 0.5 absorbs it in at least 2/3.

With the reference answer (skill):

5. **Knowledge protects at moderate skew.** GRPO at m = 0.9: held-out "Yes" at step 500 at or above its start
   (0.85 - 0.02) in 3/3.
6. **Dose.** The seed-mean held-out "Yes" success at step 500 is non-increasing in m over {0.5, 0.8, 0.9, 0.95,
   0.99} (one violation of at most 0.02 allowed), and at m = 0.99 it is below its start in at least 2/3.
7. **RL against supervised training at extreme skew.** At m = 0.99, GRPO's held-out "Yes" ends below supervised
   training's in at least 2/3 (the direction of N4).
8. **The trap.** At m = 0.99, the share of training "Yes" items ending below 0.01 is higher under GRPO than under
   supervised training in 3/3.
9. **Class weights at extreme skew.** At m = 0.99, α = 1 ends with held-out "Yes" at least 0.1 above plain GRPO in
   3/3.

## What each outcome means

- 1-4 hold: without the skill the verifier is the invented-code setting again; plain RL collapses, the RL Tango
  weight is not enough at m = 0.9, inverse-frequency weighting is.
- 5 holds and 6-8 hold: with the skill the verifier resists moderate skew and loses only at extreme skew, the N4
  pattern in a second real task.
- 5 holds and 6 fails (no loss even at 0.99): a verifier with real skill does not collapse in our range, which
  bounds the practical risk to verifiers without the skill (or far larger skew).
