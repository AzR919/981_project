# Pre-registration: SGD on the 95% and 99% grader (does Adam's momentum finish the collapse?)

Written before any run, after the speed-matched SGD check (`SGDM_SUMMARY.md`), on 2026-12-14.

## Question

Under Adam at m = 0.95 and 0.99, "Yes" falls 0.85 → 0.02-0.09 by step 10. Review v7 (B3) found the GRPO gradient
exactly zero from step 9-10 at m = 0.95. The rest of the fall, to about 1e-7 by step 50, happens with no gradient,
carried by Adam's momentum. Plain SGD has no momentum and stops when the gradient is zero. Does SGD at moderate rates
stop short of collapse at these skews?

Adam's trajectories (N6, held-out "Yes"):

| | step 4 | step 7 | step 10 | step 50 | end |
|---|---|---|---|---|---|
| m = 0.95, seeds 0-2 | 0.22-0.30 | 0.07-0.10 | 0.02-0.09 | 2e-7 to 9e-7 | 1.5e-7 to 7.5e-7 |
| m = 0.99, seeds 0-2 | 0.17-0.25 | 0.06-0.07 | 6e-7 to 2.5e-5 | 3e-8 to 8e-7 | 3e-8 to 9e-7 |

## Runs

- Plain SGD (`--opt sgd`) at lr 1e-5 and 3e-6 (the rates matched to Adam's speed at m = 0.9), m = 0.95 and 0.99,
  seeds 0, 1, 2: 12 runs.
- Everything else as in the SGD check: grader with the reference answer, GRPO, 500 steps, `--train-micro 4`,
  evaluation every 25 steps plus every step from 1 to 30.
- Tag `sgd2`, on 6 free SECB GPUs (two runs each).

## Definitions

- **Absorbed:** held-out "Yes" (class 1 mean) below 1e-3 at step 500.
- **Lowest:** the minimum of held-out "Yes" over all evaluations.

## Predictions

1. **SGD stops short at 95%.** At m = 0.95, SGD is not absorbed in at least 2 of 3 seeds, at each rate.
2. **SGD falls less deep than Adam.** At both skews, SGD's lowest "Yes" is above Adam's lowest for the same seed,
   in at least 5 of 6 pairs per rate.

I make no registered prediction for absorption at m = 0.99: only 10 training items are "Yes", and the gradient may
vanish while "Yes" is already low.

## What each outcome means

- **1 and 2 hold:** the collapse past the zero-gradient point is an Adam-momentum effect. The cliff between 90% and
  95% is a property of the skew *and* the optimiser. Plain SGD with moderate steps protects further than Adam.
- **1 fails, 2 holds:** SGD also loses the grader at 95%, but less deeply. The skew alone drives "Yes" into the
  zero-gradient region; momentum only decides the depth.
- **2 fails:** SGD falls as deep as Adam, so momentum is not what carries the fall. The review's B3 reading would
  need revisiting.
