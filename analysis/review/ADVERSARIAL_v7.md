# Adversarial review v7: the real-task results (N4, N6) and the newest suites (K7, R/D, O/K, Muon)

**Started:** 2026-12-13. Gap 1 of `GAP_PLAN.md`.

**Method:** three read-only Opus reviewers, with nothing run on a GPU. Each recomputed the cited numbers from the
raw files and then attacked the reading. The check scripts are in `analysis/review/v7/`.

**Status:** section A is complete; B and C are pending.

## A. Multiple choice (N4) and its re-analysis (K7)

### Verdict

The numbers hold. `llm/analyze_n4.py` and `llm/analyze_k7.py` regenerate `n4.md` and `k7.md` byte for byte, and
every table range in `N4_SUMMARY.md` recomputes from the 36 raw files apart from five rounding or transcription
slips.

The readings are stronger than the data in three places:

1. **The held-out loss.** On held-out questions, the drop for the minority is almost all probability moved to A. GRPO's
   "excess damage" over supervised training is a stronger A bias: compared at the same A-rate, the two lose the same
   minority.
2. **The training-set trap.** The trap is real and grows with the skew, but it is not a place "where the label prior
   does not apply". The prior is what pushes those questions down. The clean measure is the excess over balanced
   GRPO at the same start success. Comparing with supervised training is not that measure: supervised training
   cannot get stuck, by construction.
3. **K7's registration.** K7 is not a true pre-registration. It was committed after the N4 tables showing the same
   pattern had been published. As a statistic it is robust.

### Findings, most damaging first

| # | Claim | What is wrong | Evidence | Severity |
|---|---|---|---|---|
| 1 | "GRPO does more damage than supervised training on the same labels at every m ≥ 0.5" (`N4_SUMMARY` verdict; `FINAL_RESULTS`) | The held-out loss is mass moved to A. Mass on the *wrong* B-D letters falls. At equal A-rate, GRPO and supervised training lose the same minority. A GRPO-supervised gap exists even when balanced | Wrong non-A mass on minority prompts: start 0.29-0.31; at m = 0.9, GRPO ends at 0.021-0.031, supervised at 0.07-0.12. Compare GRPO at m = 0.7 (A-rate 0.44-0.51, minority 0.42-0.48) with supervised at m = 0.9 (A-rate 0.47-0.50, minority 0.41-0.45). Supervised minus GRPO at m = 0.25: +0.03 to +0.06. Computed from class-mean `held_dist`, so approximate. G2 tests it per prompt | major |
| 2 | K7 "Prediction 13: HOLDS", counted in "10 of 13 hold" | Not a true registration. The N4 results (`d64a803`, 12-12 20:03) already gave the stuck share by m with a split at start ≥ 0.1. PREREG_OK (`7d5382a`, 23:42) came after them and did not disclose that the tables had been seen. K7 itself was committed at 23:49 | git log (checked) | major (registration status) |
| 3 | "The cleanest evidence is on the training questions, where the label-prior explanation does not apply … supervised learns all of them" | Supervised cross-entropy has a gradient whenever p < 1, so "0% stuck" is built in. The A prior is what drives the trap. Balanced GRPO already traps 13-15% of minority training questions | Stuck share by start success at m = 0.25: 0.53, 0.30, 0.12, 0.04, 0.02, 0.01. Excess over balanced GRPO at the same start success: +0.06 to 0.11 at m = 0.5, +0.16 to 0.20 at 0.7, +0.36 to 0.48 at 0.9 | major (headline wording) |
| 4 | "About 5% stuck balanced; skew multiplies about 10×" | Balanced is 5.4-7.4% (mean 6.3%). The ratio at m = 0.9 is 5.9-10.6× per seed (mean 7.8×). Without the start ≥ 0.1 filter it is 13-15% to 50-62%, about 4× | `v7/a3.py` | minor |
| 5 | "No minority group has both a right and a wrong sample in the last 200 steps" | The share of such groups is 0.0000-0.0023, with a maximum of 0.095. The majority's share is just as low, so this reflects convergence, not a trap specific to the minority | `per_step.mixed_*` | minor |
| 6 | Number slips | Prediction 7: "0.19-0.32 below start" should be 0.22-0.32. Supervised A-rate at m = 0.9: "0.48-0.50" should be 0.47-0.50. GRPO at m = 0.25, mean: "0.67" should be 0.66. Confident held-out questions lost at m = 0.9: "a third to a half" should be 0.28-0.60. Prediction 1: C drops by 0.10 in seed 2, so "B or C drop slightly" understates it. `LLM_CONSOLIDATED` l.187: "1 of 6 cells" should be 1 of 9 | recomputed | minor |
| 7 | "Mean Δ log-odds +9.8 to +14.9" (confident questions) | Dominated by clipping at 1e-12 and float saturation. Medians: confident +11 to +20, weak −12 to −16 | `v7/a5.py` | minor |
| 8 | K7's x-axis read as "knowledge" | Start success mixes knowledge with letter bias. With letter and source dummies, D gets −2.15 ± 0.38. The prediction still holds: log-odds −0.97 ± 0.09, m 7.3 ± 1.0 | `v7/a4.py` | minor |
| 9 | Reproducibility | No committed script produces the stuck table, the forward-KL stuck shares, the mixed-group shares or the Easy/Challenge split. The reviewer's scripts reproduce them | `v7/` | minor |
| 10 | "n 229" in the confident/weak table | This counts prompts, not questions: 229 prompts are about 99 questions, each shown at three letters. No test treats the prompts as independent | `held_qid` | minor |

### What held up

- **The N4 predictions.** Dose Spearman −0.96, as reported. All 8 verdicts are correct, and the failed predictions
  are reported as failed. All cells of the stuck table match.
- **The trap is mostly not questions the model never answered.** At m = 0.9, only 19-29% of stuck questions
  started below 0.1. 15% of questions that started at 0.9 or above end stuck, against 1% when balanced.
- **Same questions, rising skew.** Within a seed, the minority sets are nested (the m = 0.9 set is inside the
  m = 0.7 set, which is inside the m = 0.5 set). On the same questions, 20-41 per seed become stuck going from
  m = 0.5 to 0.9, and about 1 goes the other way.
- **K7 is robust.**
  - Its 2,700 rows are 1,337 unique questions. Bootstrapping whole questions widens the standard errors by only
    1.02-1.16×.
  - The 50% points have intervals [0.09, 0.16], [0.30, 0.41] and [0.82, 0.92]. They are ordered in 1,000 of 1,000
    resamples and in each seed.
- **Other checks.**
  - Confident vs weak holds within both Easy and Challenge questions.
  - Easy > Challenge in every run at m ≤ 0.9.
  - The forward-KL stuck shares are verified.
- **N4's registration.** PREREG_N4 was committed at 18:30 and amended at 18:39, before the job list (18:51). No
  prediction was reworded.

### Narrower wording to adopt

1. "On held-out questions the skew moves probability to A; mass on the wrong B-D letters falls (0.30 → 0.02-0.03
   under GRPO at m = 0.9). GRPO shifts further toward A than supervised training on the same labels. At equal
   A-rate the minority success is similar, so on held-out questions we see a stronger label prior under RL, not a
   loss of knowledge."
2. "K7 (post hoc, written after the N4 tables were seen): the start success at which half the minority training
   questions end stuck rises 0.12 → 0.36 → 0.88 (bootstrap intervals 0.09-0.16, 0.30-0.41, 0.82-0.92)." Count O/K
   as 9 of 12 registered, with K7 descriptive.
3. "Under GRPO, rewarded minority training questions can get stuck at zero, where they receive no gradient.
   Balanced GRPO already traps 13-15%, mostly questions that started near zero. Compared with balanced GRPO at the
   same start success, the skew adds 6-11, 16-20 and 36-48 points at m = 0.5, 0.7 and 0.9. Supervised training
   cannot get stuck by construction, so it is a reference, not a control."

## B. The verifier (N6 and the verifier arms of R/D)

Pending.

## C. Codes revival, optimisers, knowledge dose, Muon

Pending.
