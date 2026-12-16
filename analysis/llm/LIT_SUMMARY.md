# Suite L: experiments re-created from the closest published work

Predictions: `analysis/review/PREREG_LIT.md` (commit `6dd6e90`, before any run). Jobs: `llm/jobs/make_lit.py`
(204 runs, 44 lines, tag `lit` on 4 RTX 4090s, 2026-12-14). Scoring: `llm/analyze_lit.py` → `lit.md` (every number
below, per seed). No-GPU diagnostics on older logs: `llm/analyze_lit_nogpu.py` → `lit_nogpu.md`. Raw:
`~/rlvr-data/lit`. All 204 runs finished; none failed.

**Score: 8 of 14 registered predictions hold, 6 fail.** The failures matter more than the passes: three published
methods do better against the collapse than we predicted, and the claims below are narrowed to match.

## What each paper gives us

| Paper | Use | Result | Effect on our claims |
|---|---|---|---|
| GCPO (2510.07790) vs Guide (2506.13923) | new information | GCPO's guided update revives 8/8 (codes 5/5 to 1.000; grader 3/3 to "Yes" 0.67–0.79). Guide's version, which scales the same push by π(correct), revives 0/8 | Supports R/D: only a push that does not vanish at p → 0 revives. Our `--guided` is GCPO's update; cite it |
| Schaul et al. 2019 (off-policy data) | extension | Uniform 10% exploration without correction revives 2/8 (codes seeds 2, 3). In the other 6 runs the minority falls to about 1e-60 (codes) and 4e-46 (grader), far below the control's 1e-7. With the importance correction: 0/8, unchanged from the control | New: under skew, extra exploration mostly samples the minority label on majority items, where it is wrong and is pushed down. Exploration alone is not a fix |
| Nie et al. (Sign, 2r − 1) | new information | 0/8 revive | Supports R/D |
| DAPO | modern baseline | Codes: dynamic sampling and full DAPO collapse 3/3 each, as GRPO. **95% grader: dynamic sampling and full DAPO protect 3/3 each** (balanced accuracy 0.90–0.96), where GRPO leaves it always "No". 90% grader: protected under every arm | New, against our prediction: dynamic sampling prevents the grader collapse. Not a revival method (codes) |
| eXTC (balance, then filter) | baseline | Protects the codes 3/3 (minority 1.000) and the 95% grader 3/3 | Cited as the strongest fix; agrees with balanced batches (N2) |
| RL Tango (1/√count, EMA) | conflict | **Protects the grader 5/5 under a sustained 95% skew and 5/5 under a fading one**; GRPO collapses 5/5 sustained and 4/5 fading | Narrows N6: 1/√count failed without the reference answer (no skill); with it, Tango's recipe works even at a sustained 95% |
| Fan et al. 2601.15609 (larger G worse) | conflict | Every G from 4 to 32 collapses (40/40), also matched for samples and with the expected update. Larger G ends deeper: Spearman ρ(G, log10 minority) −0.40 at 90% (p 0.08), −0.23 at 95% (p 0.32), below the −0.44 threshold | G changes depth, not the outcome. Reported as depth |
| Chen et al. 2508.10751 (pass@k, then pass@1) | conflict | **Codes: after pass@4, switching to GRPO keeps the minority, 5/5 to 1.000 (majority 1.000 too)**. Grader 95%: the switch collapses "Yes" in 2/3 although it was 0.77–0.85 at the switch. Multiple choice: majority rises 5/5, stuck share rises 5/5, one seed loses the minority entirely | Chen's recipe works on the codes; it fails on the grader in 2/3. The outcome depends on the task |
| Razin et al. (vanishing gradient) | extension, no GPU | On multiple choice at 90%, 46–59% of minority questions are pushed into the stuck state during GRPO; 3–4% were stuck before RL; supervised training leaves 0% | Stuck questions are created by RL under skew, not inherited |
| Invisible Leash (2507.14843) | extension, no GPU | Held-out minority items within reach (p ≥ 1e-3) after training: grader 95% GRPO 0.00 vs supervised 0.93–0.97; multiple choice 90% 0.21–0.37 vs 0.48–0.50 | Support shrinks with skew, to zero |
| Rad et al. (Youden J) | metric, no GPU | Every collapsed grader has J = 0.00 | A collapsed grader gives a generator no signal |

## Scorecard

| Id | Prediction | Result | Verdict |
|---|---|---|---|
| L1 | guided and uncorrected mixing revive ≥ 6/8 each; the other four ≤ 1/8 each | guided 8/8, mixing 2/8; Guide, IS-corrected mixing, Sign, control 0/8 each | fails (only mixing) |
| L2.1 | codes: dyn and DAPO collapse 3/3 each | 3/3, 3/3 | holds |
| L2.2 | 95% grader: dyn and DAPO collapse 3/3 each | 0/3, 0/3 | fails |
| L2.3 | 90% grader: DAPO collapses ≥ 2/3 (low confidence) | 0/3 | fails |
| L2.4 | balance+dyn: codes 3/3 kept, 95% grader ≥ 2/3 protected | 3/3, 3/3 | holds |
| L2.5 | multiple choice: stuck share under dyn and DAPO ≥ GRPO's − 0.05 in 3/3 | dyn 3/3, DAPO 1/3 (DAPO lower by 0.09–0.11 in seeds 0, 2) | fails |
| L3.1 | Tango sustained worse than Tango fading in ≥ 4/5 | 3/5 (both protect 5/5; differences in the third decimal) | fails |
| L3.2 | fading: Tango protects ≥ 2 more runs than GRPO | 5/5 vs 1/5 | holds |
| L3.3 | fading: GRPO collapses ≥ 3/5 | 4/5 | holds |
| L4.1 | every G collapses at 95% (20/20); at 90% counts differ by ≤ 2/5 | 20/20; 5/5 at every G | holds |
| L4.2 | Fan not supported (ρ ≤ −0.44 at both m needed) | ρ −0.40, −0.23 | holds |
| L4.3 | time to collapse not longer at larger G | all 40 below 0.01 at the first evaluation (step 25) | holds, uninformative |
| L5.1 | codes: pass@4 keeps ≥ 0.5 at the switch 5/5, collapses after it ≥ 4/5 | 5/5 kept; 0/5 collapse | fails |
| L5.2 | multiple choice: stuck share and majority both rise after the switch ≥ 4/5 | 5/5, 5/5 | holds |

Deviation, stated in the code: per-question values are saved only at the start and the end, so L5.2's stuck share
at the switch uses the logged share below 1e-3 instead of 0.01. L4.3's test (no larger G with a longer median time)
was fixed at analysis time; the registration named none.

## How the failures fit together

The three fixes that worked against our predictions (dynamic sampling and Tango on the grader, GRPO after pass@4 on
the codes) have one thing in common. Each keeps minority items with mixed rewards in the batch through the first
steps, when the majority saturates. In every run the outcome is decided in that window (L4: all 40 collapsed runs
are below 0.01 by step 25; L3: every one of the 20 runs has the same verdict, protected or collapsed, at step 300
as at the end).
- **Dynamic sampling** drops groups with equal rewards. On the grader the minority ("Yes") starts at about 0.86, so
  its groups are mixed. As the majority's groups become all-correct and are dropped, each batch fills with minority
  items. In the first 25 steps GRPO takes "Yes" from 0.86 to 0.00, while dynamic sampling takes it to 0.82–0.92 and
  "No" to 0.99–1.00. After that almost every group is uniform and training stops (kept groups reach 0 of 512 drawn).
  On the codes the minority's groups are all-wrong within a few steps, so there is nothing left to keep.
- **Tango** gives the minority about √19 ≈ 4.4 times the weight per item, about 19% of the gradient at a 95% share.
  With the reference answer that is enough. Without it (N6, plain class weights rather than Tango's per-batch EMA,
  at 90%), 1/√count was not enough; this suite does not say why.
- **Pass@4, then GRPO**: pass@4 brings the codes minority to 0.86–0.95 before the switch. From there GRPO keeps it on
  the codes. On the grader it does not: "Yes" was at 0.77–0.85 at the switch, about where it starts, and GRPO
  collapses it in 2/3, as it does from the start.

So the claim narrows from "GRPO collapses the minority under skew, and the published fixes do not help" to three
statements:
- **Under plain GRPO,** a skew of 95% or more collapses the minority within the first 25 steps (on the codes at
  every group size from 4 to 32, and on the grader with the reference).
- **Some published fixes prevent it, and which ones depends on the task:**
  - Balanced batches then filtering (eXTC), and pass@4 while it is applied, protect on every task tested.
  - Dynamic sampling (DAPO) and 1/√count weights (Tango) protect the grader with the reference.
  - Dynamic sampling fails on the codes, and 1/√count weights failed on the grader without the reference (N6).
  - On the codes, the minority's groups turn all-wrong within about 8 steps, faster than the majority saturates.
- **Switching back to GRPO after pass@4** keeps the codes minority (5/5) but loses the grader's in 2/3.
- **Once absorbed, the minority comes back only under a push that does not vanish at p → 0:** GCPO's guided update,
  KL to the start, or a supervised dose. Guide, IS-corrected mixing and Sign revive nothing.

## Caveats

- One 0.5B model. Suite B (1.5B grader, `BIG_SUMMARY.md`) has since finished: at 1.5B the 95% grader is protected 3/3 and the 99% grader collapses 3/3, so the collapse point moves from 95% to 99%.
- 3 seeds for L2 and the grader parts of L1 and L5.
- The grader runs keep one pool of 1,000 GSM8K solutions.
- L4.3 cannot separate speeds at an evaluation interval of 25 steps.
- The "keeps mixed groups through the early window" reading was formed after seeing the results. It is not tested
  here; a test would log the minority's share of kept groups per step.
