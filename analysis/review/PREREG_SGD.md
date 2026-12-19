# Pre-registration: speed-matched SGD on the 90% grader (review v7, C1)

Written before any run. Closes the one optimiser confound the review left open.

## Question

On the grader with the reference answer at m = 0.9, Adam (lr 1e-6) keeps "Yes" working in 3/3 runs. SGD at
lr 1e-4 collapsed it (3/3), but that SGD saturated the majority in 1 step, against Adam's 4-5. Does SGD still
collapse the grader when its speed matches Adam's?

## Speed measure (fixed now, same as in MUON_SUMMARY)

Speed is the first step at which held-out "No" accuracy (class 0 mean) is at least 0.98. Every step from 1 to 30
is evaluated. Measured in the existing runs at m = 0.9:

| Optimiser | Speed (seeds 0, 1, 2) |
|---|---|
| Adam 1e-6 | 5, 5, 4 |
| SGD 1e-4 | 1, 1, 1 |
| momentum SGD 1e-5 | 2, 2, 2 |
| Lion 1e-6 | 4, 4, 4 |
| Muon 1e-5 / 3e-6 | 4 / 10-11 |

## Runs

- Plain SGD (`--opt sgd`) at lr 3e-5, 1e-5 and 3e-6, seeds 0, 1, 2: 9 runs.
- Everything else is exactly as in O: verifier with the reference answer, GRPO, m = 0.9, 500 steps, `--train-micro 4`.
- Evaluation every 25 steps, plus every step from 1 to 30.
- Tag `sgdm`, on 8 SECB GPUs (one host runs two jobs).

## Definitions

- **Matched rate:** a rate whose median speed over its 3 seeds is between 3 and 7 steps (Adam: 4-5). If no rate
  qualifies, the two rates on either side of Adam's speed bracket it, and both are reported.
- **Absorbed:** held-out "Yes" accuracy (class 1 mean) below 1e-3 at step 500, as in O and Muon.

## Predictions

1. **Calibration.** Median speed is ordered 3e-5 ≤ 1e-5 ≤ 3e-6 (a lower rate is slower or equal).
2. **Main.** At the matched rate (or at both bracketing rates), SGD absorbs "Yes" in at least 2 of 3 seeds.

My lean is that prediction 2 holds: Lion and Muon collapse the grader at about Adam's speed or slower. The counter-
evidence is that Adam with ε = 1e-3, which acts more like SGD on small gradients, protected 2/3.

## What each outcome means

- **2 holds:** speed does not explain Adam's protection. The claim becomes "at matched speed, every optimiser other
  than Adam collapses the 90% grader; the protection comes from Adam's per-weight normalisation".
- **2 fails (SGD protects in at least 2/3 at matched speed):** the protection at 90% is a speed effect shared by SGD
  and Adam. The claim narrows to "fast or sign-like updates (SGD at high rates, Lion, Muon) collapse it; slow
  updates do not".
- **Mixed (bracketing rates disagree):** report both; the protection then depends on the rate, and Adam is not
  special.
