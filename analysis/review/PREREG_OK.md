# Pre-registration O and K: the optimiser, and how much prior knowledge prevents collapse

Written 2026-12-12, before the sweep (tag `ok`, jobs `llm/jobs/make_ok.py`) and before the N4 re-analysis in K7.
Exploratory, registered.

## Questions

- **O (optimiser).** The proof that a collapsed minority stays down assumes plain gradient steps; the toy hinted
  that Adam's per-weight rescaling helps recovery. How complete is the collapse under other optimisers, and does
  any of them recover?
- **K (knowledge).** N5 found, post hoc, that the minority's success after a warm start decides the outcome, against
  a bar that rises with the skew (about 0.65, 0.78, 0.86 at m = 0.8, 0.9, 0.95). K maps this as a grid, tests
  N5's bars out of sample, and asks whether knowledge moves the verifier's cliff.

## Design

**O.** GRPO (G = 8), single-token tasks, 3 seeds. Optimisers at a learning rate matched to Adam 1e-6 by the pilot
(the majority at 0.99 within about 10 steps), plus 0.3 times that rate on the codes:

| Optimiser | Codes learning rates | Verifier learning rate |
|---|---|---|
| Adam (baseline) | 1e-6, 3e-7 | (N6 runs) |
| SGD | 1e-4, 3e-5 | 1e-4 |
| SGD, momentum 0.9 | 1e-5, 3e-6 | 1e-5 |
| Adam, ε = 1e-3 (closer to SGD) | 1e-6, 3e-7 | 1e-6 |
| Lion (sign of momentum: every weight moves by the step size) | 1e-6, 3e-7 | 1e-6 |

- *Codes:* m = 0.8 and 0.95, 3,000 steps (60 runs).
- *Verifier:* with the reference answer, m = 0.9 (where Adam recovers from the early dip) and 0.95 (where it
  collapses), 500 steps (24 runs; Adam from N6).

Measures: the lowest held-out minority value (depth), the end value, and **recovered** = fell below 1e-3 and ended
at 0.5 or more.

**K.**

- *K-codes:* warm start by exactly w supervised steps, w ∈ {0, 5, 10, 15, 20, 30, 40} (fixed step counts, so no two
  levels give the same model, unlike N5), then GRPO Adam 1e-6 for 1,000 steps. m ∈ {0.7, 0.8, 0.9, 0.95, 0.99},
  3 seeds (105 runs). Knowledge = held-out minority success after the warm start.
- *K-verifier:* with the reference answer, warm start w ∈ {0, 5, 10, 20} (class-balanced supervised), then GRPO for
  500 steps at m = 0.95 and 0.99, 3 seeds (24 runs).
- *K7 (no GPU):* N4 re-analysis (below).

Absorbed: held-out minority below 1e-3 at the end. Protected: not absorbed.

## Disclosed before registration

- **Pilot, codes, m = 0.95, seed 0, 200 steps.** Every optimiser and learning rate absorbed the minority. Lowest
  minority by optimiser:
  - Adam 1e-6: 8e-7;
  - SGD 1e-4: 8e-6 (frozen from step 5);
  - SGD 1e-3: 5e-18;
  - SGD with momentum: 3e-9 to 2e-193;
  - Adam ε = 1e-3: 2e-5 (1e-6), 4e-10 (1e-5), 5e-19 (1e-4);
  - Lion: 7e-7 (1e-7), 5e-13 (3e-7), 7e-20 (1e-6).

  SGD at 1e-2 diverged.
- **Pilot, verifier, m = 0.95, seed 0, 60 steps.** Every optimiser collapsed "Yes":
  - SGD 1e-4: 5e-5 (frozen);
  - SGD 1e-3: 3e-12;
  - SGD with momentum: 1e-9 to 3e-12;
  - Adam ε = 1e-3: 3e-6 and 2e-10;
  - Lion: 2e-9 and 4e-12.
- **Smoke run:** a 10-step warm start on the codes at m = 0.95 gave class means of 0.67 and 0.44.

## Predictions

**O:**

1. **Every optimiser absorbs the codes minority at m = 0.95.** 30/30 runs (5 optimisers, 2 rates, 3 seeds).
2. **Depth depends on the optimiser.** At m = 0.95, paired by seed and rate index (6 pairs each):
   - the lowest minority under plain SGD is above Adam's in at least 5/6;
   - under momentum SGD and under Lion it is below Adam's in at least 5/6 each.
3. **No recovery without per-weight normalisation.** SGD and momentum SGD: no run (24, codes, both m) recovers.
4. **Normalisation recovers more.** At m = 0.8 on the codes, Adam and Lion together have more recovered runs than
   SGD and momentum SGD together (12 runs each side).
5. **Verifier, m = 0.9: plain SGD does not recover from the early dip.** "Yes" is absorbed in at least 2/3 (Adam:
   0/3).
6. **Verifier, m = 0.95: every optimiser absorbs.** At least 2/3 for each of the 4.
7. **Verifier, m = 0.9: Lion protects.** End "Yes" at least 0.5 in at least 2/3.

**K:**

8. **Monotone in knowledge.** At each m, the number of absorbed seeds does not increase from one warm level to the
   next (w = 0, 5, 10, 15, 20, 30, 40), with at most one violation per m; holds at 5/5 m.
9. **The knowledge needed rises with m.** The smallest w that protects 3/3 (">40" if none) is non-decreasing over
   m = 0.7, 0.8, 0.9, 0.95, 0.99.
10. **N5's bars hold out of sample.** "Protected if the held-out minority after the warm start is at least 0.65,
    0.78, 0.86 at m = 0.8, 0.9, 0.95" classifies at least 80% of the warm-started (w > 0) runs at those m correctly.
11. **Verifier.** At m = 0.95: no warm start absorbs 3/3 (replicating N6), and w = 20 protects at least 2/3.
12. **Verifier.** For each w, the number protected at m = 0.99 is at most the number at m = 0.95 (4/4 levels).
13. **K7, N4 re-analysis (GRPO, m = 0.5, 0.7, 0.9, training questions whose answer is B-D).** Model stuck (success
    below 0.01 at step 1,000) by logistic regression on the start log-odds and m, pooled over seeds:
    - the coefficient on start log-odds is negative and the one on m positive, each with a 95% interval
      excluding 0;
    - the start success at which P(stuck) = 0.5 increases from m = 0.5 to 0.7 to 0.9 (fits per m).

## What each outcome means

- 1-4 hold: the collapse is not an Adam artefact. Plain SGD freezes the minority (no signal and no step), which is
  the theorem's picture. Normalised optimisers dig deeper but are the only ones that can come back.
- 5 and 7 hold: on a real task the optimiser decides whether the early dip turns into a collapse.
- 8-10 hold: knowledge is a dose: the more skewed the reward, the more prior knowledge is needed, and N5's bars
  carry over.
