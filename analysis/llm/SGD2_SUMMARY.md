# SGD on the 95% and 99% grader: the skew decides, momentum sets the depth

All 12 runs finished on 6 SECB RTX 4090s (tag `sgd2`). Predictions: `analysis/review/PREREG_SGD2.md`, committed
before the runs. `python llm/analyze_sgd2.py ~/rlvr-data/sgd2 ~/rlvr-data/n6 > analysis/llm/sgd2.md` regenerates the
table. Raw: `~/rlvr-data/sgd2`, `~/rlvr-share/sgd2_raw.tar.gz`.

**1 of 2 predictions holds.**

## The question

Under Adam at m = 0.95, the GRPO gradient is exactly zero from step 9-10, while held-out "Yes" is still 0.02-0.09.
The rest of the fall, to about 1e-7, is carried by Adam's momentum with no gradient. Plain SGD has no momentum. Does
it stop short of collapse at 95% and 99%, where Adam collapses 3/3?

## Result

Held-out "Yes" on correct solutions, seeds 0, 1, 2:

| m | Optimiser | Step 10 | Step 30 (Adam: 50) | Lowest | At step 500 | Balanced accuracy | Collapsed (< 1e-3) |
|---|---|---|---|---|---|---|---|
| 0.95 | Adam 1e-6 | 0.02-0.09 | 2e-7 to 9e-7 | 1.5e-7 to 7.5e-7 | same | 0.50 | 3/3 |
| 0.95 | SGD 1e-5 | 0.004-0.04 | 0.001-0.014 | 1.1e-4 to 5.4e-4 | 1.7e-4 to 1.6e-3 | 0.50 | 2/3 |
| 0.95 | SGD 3e-6 | 0.03-0.05 | 0.009-0.014 | 3.3e-4 to 6.1e-4 | 3.5e-4 to 8.5e-4 | 0.50 | 3/3 |
| 0.99 | Adam 1e-6 | 6e-7 to 2.5e-5 | 3e-8 to 8e-7 | 3e-8 to 7e-7 | same | 0.50 | 3/3 |
| 0.99 | SGD 1e-5 | 0.006-0.007 | 0.002-0.004 | 5.6e-5 to 1.8e-4 | same | 0.50 | 3/3 |
| 0.99 | SGD 3e-6 | 0.02 | 0.004-0.008 | 1.4e-4 to 3.7e-4 | same | 0.50 | 3/3 |

- **SGD also loses the grader at 95% and 99%.** It does not stop short: "Yes" keeps falling slowly after step 10 and
  ends at 1e-4 to 1e-3. Every SGD run ends with balanced accuracy 0.50, always "No". One run ended just above the
  1e-3 line (0.0016), so prediction 1 fails 1/3 and 0/3.
- **SGD falls 2-4 orders of magnitude less deep than Adam** in every pair (12/12). Adam drives "Yes" to about 1e-7;
  SGD stops around 1e-4. This is the momentum effect review v7 described, but it changes only the depth.
- **The cliff between 90% and 95% is a property of the skew**, not of Adam. With the same SGD rates, the grader
  survives at 90% (9/9, `SGDM_SUMMARY.md`) and is lost at 95% and 99% (12/12 always "No").

## What changes

- **The prevent-or-not story becomes cleaner.** Whether the grader is lost depends on the skew (and, at 90%, on
  the step size and update rule). How deep it goes depends on the optimiser: momentum and fixed-size updates push it
  further once the gradient is zero.
- **Depth is not a measure of how lost it is.** At 1e-4 the grader is as useless as at 1e-7 (balanced accuracy
  0.50). For revival, 1e-4 gives about 1,000 times more chance of a lucky correct sample than 1e-7, but these runs
  did not test revival.

## Scorecard

| # | Prediction | Result |
|---|---|---|
| 1 | At 95%, SGD not collapsed in ≥ 2/3 at each rate | FAILS: 1e-5 1/3, 3e-6 0/3 |
| 2 | SGD's lowest "Yes" above Adam's, paired, in ≥ 5/6 per rate | HOLDS: 6/6 and 6/6 |

## Caveats

- 3 seeds per cell, 500 steps, one model. At 99% only 10 training items are "Yes".
- The collapse threshold of 1e-3 sits within the range SGD ends in; balanced accuracy (0.50 everywhere) is the
  better measure of a lost grader here.
