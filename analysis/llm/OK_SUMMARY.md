# O and K: other optimisers, and how much prior knowledge prevents collapse

> **Corrections after review v7 (`analysis/review/ADVERSARIAL_v7.md` §A and C, 2026-12-13). They override the text
> below.**
> - **Registration count.** 9 of 12 *registered* predictions hold. K7 (prediction 13) was written after the N4
>   tables showing the same pattern had been published. Report it as post hoc. It is robust: bootstrap intervals for
>   the 50% points are 0.09-0.16, 0.30-0.41 and 0.82-0.92.
> - **Optimisers on the grader (updated after the speed-matched SGD check, `SGDM_SUMMARY.md`).** "Adam-specific"
>   is withdrawn. SGD at lr 3e-6 to 3e-5 protects the 90% grader in 9/9 runs, including at Adam's speed. What
>   collapses it is a large step (SGD 1e-4, momentum SGD 1e-5) or a fixed-size update (Lion; Muon even at a slower
>   speed than Adam). Adam with ε = 1e-3 protects 2/3.
> - **Depth.** Drop "22 orders of magnitude" and "edge of floating point". Depth reflects step size and, for Lion and
>   Muon, drift with zero gradient. The claim is: every optimiser absorbs, and none recovers. Momentum SGD's lows
>   span 5.8e-10 to 1.2e-5.
> - **The K cell at 99%.** The warm start sees only 10 minority codes and memorises them, so held-out knowledge falls
>   (seed 1: 0.40 → 0.14 from w = 5 to 40). That cell measures data scarcity as well as dose. Measured in held-out
>   knowledge, one bar of about 0.72 classifies 46/54, as well as N5's bars that rise with m (45/54). Keep "warm steps
>   needed rise 20 → 40 over 70-95%"; soften "the knowledge bar rises with skew".
> - **Number slips.**
>   - K verifier, w = 5: one of the two protected runs is a weak grader ("Yes" 0.23).
>   - The Adam ε run that recovered is seed 1, which fell to 8.1e-5.
>   - Momentum SGD vs Adam at the matched rate is a tie in seed 1.

**Runs.** All 213 runs finished on 8 SECB RTX 4090s, under tag `ok` plus tag `ok2`. The 03:00 lab reboot cut off
two hosts. Their remaining 46 jobs were rerun over all 8 hosts with `llm/jobs/make_ok2.py`; no run was dropped or
repeated.

**Files.**
- Predictions: `analysis/review/PREREG_OK.md`, committed before the sweep with the pilots disclosed.
- `python llm/analyze_ok.py ~/rlvr-data/ok ~/rlvr-data/n6 > analysis/llm/ok.md` regenerates every table and verdict.
- Prediction 13 (re-analysis of N4) is in `k7.md`.
- Raw data: `~/rlvr-data/ok` and `~/rlvr-share/ok_raw.tar.gz`.

**10 of 13 predictions hold** (9 of 12 here plus K7).

## Verdict in plain words

### O: the optimiser changes how deep the collapse goes, not whether it happens or whether it recovers.

1. **Every optimiser collapses the codes minority, and none brings it back.**
   - Optimisers: plain SGD, SGD with momentum, Adam, Adam with a large ε (closer to SGD), and Lion.
   - Lion is the sign of the momentum: every weight moves by the full step size.
   - Each ran at two learning rates, at 80% and at 95% skew: 60 of 60 runs absorbed, and 0 recovered.
   - The collapse is not an Adam artefact.
2. **Depth spans 22 orders of magnitude** [withdrawn after review v7: see the correction block].

   | Optimiser | Lowest minority |
   |---|---|
   | Plain SGD | about 1e-6 |
   | Adam | about 1e-7 |
   | Momentum SGD | 1e-8 to 1e-10 |
   | Lion | 1e-21 to 1e-28 |

   The runs differ in how they reach their floor:
   - **Plain SGD** freezes where it lands. With a zero gradient and no momentum nothing moves, which is exactly the
     theorem's picture.
   - **Adam** also sits still. Its update decays once the gradients are zero.
   - **Lion** keeps moving every weight by the full step size even on near-zero gradients. It drives the minority
     to the edge of floating point [withdrawn: see the correction block], and it never recovers.
3. **On the verifier, Adam is what made 90% skew safe.**
   - With Adam, the verifier at 90% wrong solutions keeps working: 0/3 absorbed (N6), balanced accuracy 0.89-0.99.
   - Plain SGD, momentum SGD and Lion all collapse it: 9/9 absorbed, balanced accuracy 0.50 (always "No").
   - Adam with a large ε lands in between: 1/3 absorbed. It is also the only run in suite O that recovered: it fell
     to 6e-5 and came back to 0.93.
   - At 95% every optimiser collapses the verifier: 15/15.

   So the 90% result in N6 is specific to Adam. The cliff sits at a lower skew under other optimisers. Per-weight
   normalisation alone is not the protection: Lion is normalised too, and it is the worst.

### K: knowledge is a dose, and the dose needed rises with the skew.

4. **Monotone, with no exceptions.** At every skew, more warm-start steps never increased the number of collapsed
   seeds (0 violations over 5 skews × 6 steps).
5. **The knowledge needed rises with the skew.** The smallest warm start (balanced supervised steps) that protects
   all 3 seeds:

   | Skew | Smallest protecting warm start |
   |---|---|
   | 70% | 20 steps |
   | 80% | 30 steps |
   | 90% | 40 steps |
   | 95% | 40 steps |
   | 99% | more than 40 steps (1 of 3 still collapses at 40) |

   This is the same dose-response as the N4 multiple-choice questions. There, the starting success at which half
   the minority questions end stuck rises 0.12 → 0.36 → 0.88 at 50/70/90% skew (K7).
6. **N5's knowledge bars carry over to new runs.** "Protected if the held-out minority success after the warm
   start is at least 0.65, 0.78 or 0.86 (at 80, 90, 95% skew)" classifies 45 of 54 fresh runs correctly (83%).
   These runs use fixed step counts, so the duplicate-run problem of N5 is gone.
7. **On the verifier, a short warm start moves the cliff.**
   - At 95%: no warm start collapses 3/3; 20 warm-start steps protect 3/3.
   - At 99%: 20 steps protect 2/3.
   - The knowledge measure here is not "Yes" success alone. After 5 warm steps "Yes" is 0.76-0.85, no higher than
     the base model's 0.85, yet 2/3 runs are protected. What the warm start adds is discrimination: the model
     separates correct from wrong solutions.

## The three misses

- **P2, depth vs Adam paired by seed: 4/6 for momentum SGD.** Momentum SGD is deeper than Adam at the matched rate
  (3/3), but only 1/3 at the lower rate. SGD was shallower in 5/6, as predicted, and Lion deeper in 6/6.
- **P4, normalised optimisers recover more at 80%: 0 vs 0.** Nobody recovered on the codes. We had expected Adam
  or Lion to climb back sometimes at the milder skew. They do not: the codes collapse is complete under every
  optimiser.
- **P7, Lion protects the verifier at 90%: 0/3.** Lion collapsed it to 1e-19. Moving every weight by the full step
  amplifies the early dip instead of smoothing it.

## What goes into the report

- **Main text:**
  - "every optimiser collapses the minority; depth differs by 22 orders of magnitude [withdrawn]; none recovers" (one sentence
    and one small table);
  - the K dose-response table (smallest protecting warm start by skew), with the K7 numbers from real
    multiple-choice questions;
  - the verifier result that the 90% safety depends on Adam, as a caveat on N6.
- **Appendix:** the full O tables; the K grids with per-seed knowledge values; the out-of-sample test of N5's bars;
  the verifier warm-start table.

## Caveats

- **Learning rates.** Each optimiser was matched to Adam by the speed at which the majority saturates in a 200-step
  pilot. A different matching rule could shift the verifier results at 90%.
- **Range of steps.** O ran 3,000 steps, K 1,000 (codes) and 500 (verifier). The D suite shows that protected runs
  can collapse late, so "protected" in K means "protected for 1,000 steps".
- **The knowledge measure** for the codes is held-out success after the warm start. At 99% skew it is noisy: it
  fell after warm starts in some seeds, while protection still improved.
