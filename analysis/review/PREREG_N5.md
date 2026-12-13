# Pre-registration N5: does the interaction measured after a warm start predict absorption?

Written 2026-12-12, before the N5 sweep (tag `n5`). Exploratory, registered.

## Question

N2 found that a supervised warm start can protect the minority: warm 0.9 protected 6/6 runs at m = 0.8 and 0.95,
and warm 0.7 protected 3/3 at m = 0.8 but only 1/3 at m = 0.95. The proposed mechanism was that the warm start
separates the classes, so a majority step no longer lowers the minority. The first-step odds law predicts
absorption when R(m) = c m / (1 - m) > 1, with c = -(majority step's effect on the minority) / (minority step's
effect on the minority), measured in plain-gradient (SGD) geometry. N5 asks whether c, or a measure in Adam's
geometry, taken after the warm start, predicts which runs are absorbed.

## Design

Invented codes, two labels, Qwen2.5-0.5B-Instruct, GRPO (G = 8), AdamW 1e-6, 1,000 steps, as in N1/N2. Warm start
p0 ∈ {none, 0.6, 0.7, 0.8, 0.9} (class-balanced supervised training until both classes reach p0 on the training
codes), m ∈ {0.8, 0.9, 0.95}, seeds 0-2: 45 runs (`llm/jobs/make_n5.py`). At steps 0 (after the warm start, before
RL), 25 and 100, `--push-at` measures on up to 256 training codes per class:

- **c and R(m)** in SGD geometry (as in N1);
- **sign step:** the change in each class's mean success under a step along sign(m u_A + (1 - m) u_B), where u is a
  class's expected GRPO update. Adam's first step from a fresh state moves every weight by lr times the sign of
  its gradient, so this is the first step in Adam's geometry. dB < 0 says the minority falls.

**Absorbed:** held-out minority mean success below 1e-3 at step 1,000 (N2's definition).

## Disclosed before registration

Two smoke runs (seed 0, 30-60 steps): no warm start at m = 0.95 had c = 1.02 and the minority at 2e-5 by step 30.
Warm 0.7 had c = 5.7 at m = 0.95 and c = 3.1 at m = 0.8 (larger than without a warm start), and the sign step gave
dB < 0 at step 0 for every m with and without a warm start. At step 50 of the warm 0.7, m = 0.8 run, c = -0.22 and
dB > 0 for every m. The m = 0.95 warm 0.7 run had the minority at 2e-5 by step 60. These shaped predictions 3-5.

## Predictions

1. **Replication of N2.** No warm start: absorbed in 9/9 (m = 0.8, 0.9, 0.95). Warm 0.9: absorbed in 0/9.
2. **Dose in the warm start.** At each m, the number of absorbed seeds does not increase from one warm level to the
   next higher one (none, 0.6, 0.7, 0.8, 0.9); 3/3 m satisfy it.
3. **The step-0 measure in SGD geometry does not predict.** R(m) at step 0 exceeds 1 in at least 40 of 45 runs,
   including at least 8 of the runs that are not absorbed (if at least 8 are not absorbed). Median c at step 0 is
   larger with warm 0.7 than with no warm start at each m.
4. **The step-0 sign step does not predict either.** dB < 0 at step 0 in at least 40 of 45 runs.
5. **The step-25 sign step predicts.** Classifying a run as absorbed when dB(m) < 0 at step 25 is correct in at
   least 38 of 45 runs (84%). The real bet: protection, if it comes, is decided in the first few dozen steps, not at
   the start.

## What each outcome means

- 3 and 4 hold, 5 holds: first-order measures at the start cannot see protection; the outcome is set by the early
  dynamics (consistent with N3: KL is needed only early). The report says the odds law describes the start of the
  fall, not whether it happens.
- 5 fails: no cheap early-time predictor; the report keeps the odds law as a description of the base model only.
- 3 or 4 fails (the step-0 measure separates the runs): the mechanism story of N2 is supported directly.
