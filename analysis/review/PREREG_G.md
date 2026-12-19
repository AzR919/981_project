# Pre-registration G: multiple-choice prevention and revival (G1), the RL-specific share of the multiple-choice
# loss (G2), late collapse with more seeds (G4)

Written 2026-12-13, before the sweep (tag `g`, jobs `llm/jobs/make_g.py`; plan `GAP_PLAN.md`). Exploratory,
registered. G3 (adversarial review v7) has no predictions.

## Setting and measures

**G1** uses N4's setting:

- Qwen2.5-0.5B-Instruct on ARC multiple choice with 4 letters.
- A share m of 1,000 training questions has its answer moved to A.
- 200 test questions, each shown 4 times, with the answer at each letter.
- GRPO G = 8, AdamW 1e-6, 1,000 steps (revival: 1,500, switch after step 300), seeds 0-2.

Measures, taken at the end of the run:

| Symbol | Measure |
|---|---|
| **H** | Held-out minority success: mean p(correct) over test presentations whose answer is B, C or D |
| **S** | Stuck share: share of minority training questions (answer B-D) with p(correct) < 0.01 |
| **M** | Held-out majority success: mean p(correct) over test presentations whose answer is A |

N4 values at m = 0.9, the reference for the predictions:

| Arm | H | S | M |
|---|---|---|---|
| GRPO | 0.17-0.32 | 0.50-0.62 | about 0.99 |
| Supervised | 0.41-0.45 | 0.00 | – |
| Forward KL 0.03 | 0.28-0.41 | 0.11-0.22 | – |

The start is H ≈ 0.60.

## Disclosed before registration

Nothing in G has been run. The arms were chosen from the codes and verifier results (`RD_SUMMARY.md`,
`OK_SUMMARY.md`), which are known. The code changed since N4 (commit `e618000`) in ways that should not alter N4
runs: Muon added, micro-batched warm start, a skip for runs already saved, logging of every letter on the test
set. Prediction 1 checks this.

## Predictions

**G1, baselines:**

1. **N4 reproduces.** GRPO, supervised and forward KL 0.03 at m = 0.9 match N4's H for the same seed within 0.02,
   in 9/9.

**G1, prevention from step 0, m = 0.9:**

2. **Dose and guided groups un-stick the training questions.** Supervised dose 0.1 and guided groups: S ≤ 0.05 and
   M ≥ (GRPO's M for the same seed) − 0.02, in 3/3 each.
3. **Up to the supervised level, not back to the start.** Dose 0.1 and guided groups: H ≥ 0.41 in at least 2/3 each,
   and H < 0.55 in 3/3 each. The learned prior "the answer is usually A" stays.
4. **Class weights cancel the prior too.** Class weights (α = 1): H ≥ 0.45 in 3/3, and S ≤ 0.10 in 3/3.
5. **Strong KL protects at the majority's cost.** Forward KL β = 1: H ≥ 0.50 in 3/3, and M ≤ 0.90 in 3/3.
6. **Weaker KL un-sticks most questions.** Forward KL β = 0.1: S ≤ 0.10 in 3/3.
7. **pass@4 helps.** pass@4: S below plain GRPO's S for the same seed, in 3/3.

**G1, prevention at m = 0.7:**

8. Dose 0.1, guided groups and class weights: S ≤ 0.05 in 3/3 each (9/9).

**G1, revival (switch after step 300, end 1,500):**

9. **Without a switch, the questions stay stuck.** Control (no switch): S ≥ 0.40 at the end in 3/3.
10. **Dose and guided groups revive.** Guided groups and dose 0.1 after the switch: S ≤ 0.05 at the end in 3/3 each.
11. **KL to the pre-RL model mostly revives.** Forward KL 0.1 to the pre-RL model after the switch: S ≤ 0.15 at
    the end in at least 2/3.

**G2, the RL-specific share** (analysis fixed now; it uses the G1 baselines, which log every letter):

The correction, for each run:

- For each letter L, b_L = mean over all 800 test presentations of log p(L | x).
- Corrected prediction = argmax over L of [log p(L | x) − b_L].
- Raw accuracy and corrected accuracy are argmax accuracy on minority presentations (answer B-D).

12. **The RL excess survives the correction, but shrinks.** At m = 0.9, paired by seed:
    - corrected accuracy of supervised training minus that of GRPO is > 0 in 3/3;
    - that difference is smaller than the raw difference in 3/3.

    In plain words: part of RL's excess loss is a stronger A-prior, and part remains after removing any
    letter-level prior.

**G4, late collapse:**

Arms, seeds 3-8 (6 new seeds each):

- codes, reverse KL β = 1 switched off after step 250, m = 0.95, 10,000 steps;
- verifier with the reference answer, plain GRPO, m = 0.9, 3,000 steps.

Definitions:

- *Delayed:* minority ≥ 0.5 at the 1,000-step mark (verifier: 500), then below 1e-3 at the end.
- *Abrupt:* the fall from ≥ 0.5 to < 1e-3 happens between two consecutive evaluations, 100 steps apart.

13. **Late collapse replicates.** At least 1 of the 6 new seeds is delayed, in each arm.
14. **Late collapses are abrupt.** Every delayed run (new and old) falls abruptly.

The pooled rate over 9 seeds is reported with a Wilson 95% interval.

## What each outcome means

- **2-3 and 10 hold:** prevention and revival carry over to a real task. The training questions behave like the
  codes; held-out accuracy recovers only to what supervised training on the same skewed labels reaches.
- **4 holds:** class weights are the fix that also removes the prior.
- **12 holds:** the report can state a size for the RL-specific part of the held-out loss.
- **13 fails:** late collapse is rare; it stays a caveat, not a main-text claim.
