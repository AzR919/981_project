# Speed-matched SGD on the 90% grader: Adam is not special

All 9 runs finished on 8 SECB RTX 4090s (tag `sgdm`). Predictions: `analysis/review/PREREG_SGD.md`, committed
before the runs. `python llm/analyze_sgdm.py ~/rlvr-data/sgdm ~/rlvr-data/ok ~/rlvr-data/n6 > analysis/llm/sgdm.md`
regenerates the table. Raw: `~/rlvr-data/sgdm`, `~/rlvr-share/sgdm_raw.tar.gz`.

**1 of 2 predictions holds. The main prediction fails, and that changes a claim.**

## The question

The setting is the grader with the reference answer at m = 0.9 (90% of training solutions are wrong). Before this
check, Adam (lr 1e-6) kept "Yes" working in 3/3 runs, and every other optimiser we ran collapsed it. Review v7
(C1) pointed out that the SGD runs were much faster than Adam: they saturated the majority in 1 step instead of
4-5. Does SGD still collapse the grader at Adam's speed?

## Result

| Optimiser | lr | Steps until "No" ≥ 0.98 | Lowest "Yes" | "Yes" at step 500 | Balanced accuracy | Collapsed |
|---|---|---|---|---|---|---|
| Adam | 1e-6 | 5, 5, 4 | 0.09-0.12 | 0.79-0.99 | 0.89-0.99 | 0/3 |
| SGD (earlier) | 1e-4 | 1, 1, 1 | 4e-6 to 4e-5 | 4e-6 to 1e-4 | 0.50 | 3/3 |
| SGD | 3e-5 | 1, 1, 1 | 0.13-0.27 | 0.87-0.93 | 0.93-0.96 | 0/3 |
| SGD | 1e-5 | 3, 2, 5 | 0.02-0.13 | 0.90-0.94 | 0.94-0.96 | 0/3 |
| SGD | 3e-6 | 7, 5, 6 | 0.04-0.18 | 0.88-0.94 | 0.93-0.96 | 0/3 |

- **SGD protects the 90% grader at every lower rate: 0/9 collapsed.** At the matched rates (1e-5 and 3e-6, speeds
  2-7 steps) it does as well as Adam. "Yes" dips early to 0.02-0.18 and then comes back to about 0.9.
- **Speed to saturate the majority is not what decides it.** SGD at 3e-5 saturates "No" in 1 step, as fast as the
  rate that collapsed, and still protects 3/3. At lr 1e-4 the first steps push "Yes" to about 1e-5, where the
  minority rarely produces a correct sample and its gradient is zero; at 3e-5 it dips only to 0.13-0.27 and
  recovers. *Post hoc, not registered:* the early dip alone does not decide the outcome across optimisers
  (`early_dip.md`: Adam dips to about 0.09 at both 90% and 95% and only the 95% runs collapse; Muon at 3e-6 dips to
  0.3 and still collapses). The skew and whether updates keep moving without a gradient matter too
  (`SGD2_SUMMARY.md`).

## What changes

The earlier claim "on the 90% grader, Adam keeps it working and every other optimiser we ran collapses it" is
withdrawn. The corrected picture:

| Update rule | 90% grader |
|---|---|
| Adam at 1e-6; SGD at 3e-6 to 3e-5 | protected (12/12) |
| Adam with ε = 1e-3 | protected 2/3 |
| SGD at 1e-4; momentum SGD at 1e-5 (effective step about 1e-4) | collapsed (6/6) |
| Lion at 1e-6 | collapsed (3/3) |
| Muon at 1e-5 and 3e-6 | collapsed (5/6), including at a slower speed than Adam |

- **Plain gradient steps of moderate size protect, whether SGD or Adam.** Too large a step overshoots the minority
  into the zero-gradient region in the first few steps.
- **Lion and Muon collapse it even when slow.** Both rescale the update to a fixed size whatever the gradient: Lion
  takes the sign, Muon orthogonalises. So a tiny or stale gradient still moves the weights a full step. Adam and
  SGD shrink their steps as the gradient shrinks.
- This is the same race as the cliff between 90% and 95% (review B3): whether the minority falls below the point
  where correct samples stop appearing in the first dozen steps.
- **The codes result does not change:** every optimiser absorbs the codes minority (72/72) and none recovers.

## Scorecard

| # | Prediction | Result |
|---|---|---|
| 1 | Median speed ordered by rate (3e-5 ≤ 1e-5 ≤ 3e-6) | HOLDS: 1, 3, 6 |
| 2 | At the matched rates SGD collapses "Yes" in ≥ 2/3 | FAILS: 1e-5 0/3, 3e-6 0/3 |

## Caveats

- 3 seeds per rate, 500 steps. N6's Adam run collapsed late once (about step 960) when continued to 3,000 steps;
  these SGD runs were not continued.
- The speed measure was fixed before the runs and is reported as registered. The result shows it was the wrong
  variable to match on: the depth of the early dip is what matters.
