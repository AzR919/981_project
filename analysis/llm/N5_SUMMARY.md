# N5: does the interaction measured after a warm start predict absorption?

45 runs on 5 GPUs (tag `n5`, commit `e569dd1`, jobs `llm/jobs/n5.txt`), all finished.
Predictions: `analysis/review/PREREG_N5.md`, committed before the sweep (smoke outcomes disclosed there).
`python llm/analyze_n5.py ~/rlvr-data/n5 analysis/llm/n5.md` regenerates the tables. Raw: `~/rlvr-data/n5`.

Setting: invented codes, two labels, Qwen2.5-0.5B-Instruct, GRPO (G = 8), AdamW 1e-6, 1,000 steps (as N1/N2). A
class-balanced supervised warm start to p0 ∈ {none, 0.6, 0.7, 0.8, 0.9}, m ∈ {0.8, 0.9, 0.95}, 3 seeds. At steps 0
(after the warm start), 25 and 100 we measured the first-order interaction two ways: c and R(m) = c m / (1 - m) in
plain-gradient geometry (N1's odds law), and dB, the change in the minority's success under a sign step on the mixed
update (Adam's first step). Absorbed: held-out minority below 1e-3 at step 1,000.

## Verdict

All five registered predictions hold. The finding they add up to is **negative for the first-order theory**: measured
at the start of RL, neither version of the interaction tells protected runs from absorbed ones. Both say "the
minority will fall" in every run, and the push is in fact *stronger* after a warm start. What decides the outcome
is how far the warm start taught the minority, against a bar that rises with the skew. The decision is made within
the first 25 steps.

**A design flaw found in analysis.** The warm start checks its level every 5 steps and often jumps past several
targets at once. Different targets then stop at the same step and give the same model, so 10 of the 45 runs are
exact copies of another run. Below, everything is counted on the 35 distinct runs (17 absorbed), and the warm start
is described by the level it actually reached rather than the target.

| # | Prediction | Result (45 runs as registered; 35 distinct) |
|---|---|---|
| 1 | No warm start absorbed 9/9, warm 0.9 0/9 | Holds: 9/9 and 0/9 |
| 2 | Absorbed count does not rise with the warm level | Holds at every m: [3, 1, 0, 0, 0], [3, 2, 2, 0, 0], [3, 2, 2, 1, 0] |
| 3 | R0 > 1 in ≥ 40, including protected runs; c larger after warm 0.7 | Holds: R0 > 1 in 45/45 (35/35 distinct, all 18 protected runs); median c 3.1-4.7 after warm 0.7 vs 1.0 without |
| 4 | Sign step at step 0 says the minority falls in ≥ 40 | Holds: 45/45 (35/35) |
| 5 | Sign step at step 25 classifies ≥ 38/45 | Holds: 39/45 (31/35), but near-trivially: see below |

## Results

**1. The start-of-RL interaction does not predict.** c and R(m) at step 0 exceed 1 in every run. After a warm start
c is larger, not smaller: 3-190 against 1.0-1.1 without one. c is a ratio. As the warm start lifts the minority,
the minority's own pull (the denominator) shrinks faster than the majority's push on it. So a large c after a warm
start does not mean the classes are more entangled. The sign step (Adam's geometry) also points down for the
minority in every run.

**2. The outcome is settled within 25 steps.** At step 25 the training minority is either below 4e-4 or above 0.98 in
34 of 35 distinct runs. Prediction 5 therefore holds almost by reading the outcome off, and it is not a useful
early warning. One run fell to 3.9e-5 and came back to 1 (m = 0.95, seed 2, warm 0.6), the same kind of recovery
N3 saw near the threshold.

**3. What separates the runs is the knowledge reached, against a bar that rises with m.** The bar is the held-out
minority success after the warm start. A post-hoc threshold on the 26 warm-started distinct runs:

| m | Threshold that best separates | Correct | Runs (start success, A = absorbed, P = protected) |
|---|---|---|---|
| 0.8 | 0.65 | 8/8 | 0.61A, 0.65P, 0.75P, 0.83P, 0.87P, 0.91P, 0.92P, 0.94P |
| 0.9 | 0.78 | 7/8 | 0.57A, 0.63P, 0.67A, 0.74A, 0.78P, 0.86P, 0.92P, 0.92P |
| 0.95 | 0.86 | 8/10 | 0.58A, 0.58P, 0.62A, 0.70A, 0.74P, 0.76A, 0.86P, 0.89P, 0.90P, 0.94P |

Every run that started above 0.86 was protected at every m. Below that a band of about 0.6-0.8 is seed-dependent,
with the band moving up as m rises. These thresholds were fitted after seeing the data on 8-10 runs each.

## What this adds to the project

- **The odds law describes the first step, not the outcome.** Report it as a statement about the base model's
  first update, and drop any suggestion that a first-order interaction measured at the start of training predicts
  collapse. This answers the mechanism question (direction 2) in the negative.
- **Knowledge protects, and the knowledge needed rises with the skew.** This is the same pattern as N4 (confident
  ARC questions protected to m = 0.7, partly at 0.9) and as the verifier smoke runs. It is a useful practical
  statement: the more skewed the reward, the better the model must already be on the rare class.
- **The decision is early.** This is consistent with N3, where KL was needed only in the first 250 steps. A
  protection that acts in the first few dozen steps is enough.
- **Interpretation, not tested:** the majority's own GRPO signal vanishes once it is nearly always right. A
  minority that starts high enough survives until then; one that starts lower falls first and then gets no signal.

## Caveats

- Ten of the 45 runs are copies, so the effective sample is 35, and the warm levels are coarse.
- One task (invented codes), one model, one learning rate; the thresholds are post hoc and noisy (seed matters).
- The interaction is measured on up to 256 training codes per class, in plain-gradient and sign-step geometry;
  Adam's later steps use its running statistics, which neither measure includes.
