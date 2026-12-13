# Plan: closing the gaps before the report (target: Thursday 2026-12-17)

Written Sunday 2026-12-13. Covers the three gaps that affect the main claim (adversarial review of the real-task
results; prevention and revival on multiple choice; what part of the multiple-choice loss is RL-specific) and the
scope limits. Each experiment below gets a pre-registration before launch, like every suite since N4.

## Summary

| # | Work | Gap | GPU | Wall time | When |
|---|---|---|---|---|---|
| G1 | Multiple choice at 90% skew: prevention arms, revival arms, baselines rerun with full letter distributions | 2, 3 | 48 runs, about 1 h on 8 GPUs | evening | Sun |
| G2 | Prior-corrected accuracy on multiple choice (uses G1's baselines) | 3 | none | 1 h | Mon |
| G3 | Adversarial review v7 of the real-task results (N4, N6, K7) and the newest suites (R/D, O/K, Muon) | 1 | none; 3 Opus agents | 3-4 h | Sun night / Mon |
| G4 | Late collapse with 9 seeds instead of 3 | scope | 12 runs, about 1.2 h on 8 GPUs | evening | Sun or Mon |
| S | Scope limits stated in the report, not run | scope | none | – | Tue (writing) |

Mon night and Tue night are kept free as a buffer: reruns that G3 asks for, or a reviewer's fix. Wed is the numbers
freeze; Wed/Thu are writing only.

## G1. Prevention and revival on multiple choice (gaps 2 and 3)

**Why.** Right now "collapse and prevention" is shown in full only for the codes and the grader. On multiple choice
(N4, m = 0.9) only forward KL β = 0.03 was tried. It rescued most stuck training questions (stuck share 0.50-0.62 →
0.11-0.22) but lifted held-out minority success only to 0.28-0.41, against 0.60 at the start. Revival was never
tried on multiple choice.

**Setting.** As N4: Qwen2.5-0.5B-Instruct, ARC with 4 options, answer letter moved to A for a share m of 1,000
training questions, 200 test questions shown with the answer at every letter, GRPO G = 8, AdamW 1e-6. 1,000 steps
(revival 1,500), 3 seeds. Measures: held-out minority success; share of minority *training* questions stuck below
0.01; mass on A when the answer is B-D; majority (answer A) success.

| Block | Arms | Runs |
|---|---|---|
| Baselines, rerun at the current commit (also checks N4 reproduces) and logging all four letters | GRPO, supervised, forward KL 0.03 | 9 |
| Prevention from step 0, m = 0.9 | supervised dose 0.1; guided groups; forward KL 0.1; forward KL 1; inverse class weights (α = 1); pass@4 | 18 |
| Prevention at m = 0.7 (does the fix hold where collapse is partial?) | dose 0.1; guided; class weights | 9 |
| Revival: plain GRPO to step 300, then switch; 1,500 steps | control; guided; dose 0.1; forward KL 0.1 to the pre-RL model | 12 |
| **Total** | | **48** |

**What would count as closing the gap** (to be fixed in the pre-registration):

- *Prevention holds on a real task* if an arm keeps the stuck share of minority training questions at or below
  0.05 **and** keeps held-out minority success at or above supervised training's (0.41-0.45), with majority success
  within 0.02 of GRPO's.
- *Revival holds on a real task* if, after the switch, the stuck share falls from about 0.5 to 0.05 or less.

**Expected outcome** (to be registered as predictions):

- Dose and guided groups rescue the stuck training questions in every seed, at no cost to the majority. This is
  the codes result.
- Held-out success is a different matter. The held-out loss is partly a learned prior "the answer is usually A",
  which every method learns from the skewed labels. Dose and guided groups should bring GRPO up to about the
  supervised level, not back to 0.60.
- Class weights cancel the skew in the reward. They are the arm most likely to beat the supervised level on
  held-out questions, because they also undo the prior.
- Forward KL 1 keeps held-out near 0.60, but caps the majority.

## G2. How much of the multiple-choice loss is RL-specific (gap 3)

**Why.** Supervised training on the same skewed labels also lowers held-out minority success (0.60 → 0.41-0.45 at
m = 0.9). Part of the drop is the label prior, which any method learns. Only the rest is RL's doing.

**Method (no new runs beyond G1's baselines).** Each test question appears four times, once with its answer at each
letter, and G1 now logs the probability of every letter.

1. Estimate the run's letter bias b_L: the mean log-probability of letter L over all 800 test presentations (the
   "contextual calibration" correction).
2. Recompute accuracy with the bias removed: argmax over L of log p(L | x) − b_L.
3. Read the result:

   | Measure | What it is |
   |---|---|
   | Raw drop | Start accuracy minus end accuracy |
   | Prior-explained drop | Raw drop minus the corrected drop |
   | RL-specific drop | Corrected drop of GRPO minus corrected drop of supervised training |

**Report wording, whatever G2 shows:**

> Skewed labels lower held-out minority accuracy under any training rule; RL adds an excess on top (0.43 → 0.24 at
> 90%), and only RL leaves rewarded training questions stuck with no gradient.

G2 puts a number on "the excess" and says whether it survives the prior correction.

## G3. Adversarial review v7 (gap 1)

**Why.** The real-task results (N4 multiple choice, N6 grader) and everything since (K7, R/D, O/K, Muon) have had
no adversarial pass. The last one, v6 on N1/N2, narrowed several claims.

**How.** Three Opus reviewers, run at most three at a time, nothing on a GPU. Each recomputes every number its
summary cites from the raw files, then attacks the reading.

| Reviewer | Reads | Probes in particular |
|---|---|---|
| A | `N4_SUMMARY.md`, `k7.md`, raw `~/rlvr-data/n4`, `PREREG_N4.md` | label prior vs RL (gap 3); whether "stuck" questions are ones the base model never answers; Easy/Challenge mix; held-out set construction; pre-registration timing |
| B | `N6_SUMMARY.md`, `RD_SUMMARY.md` (verifier arms), raw `n6`, `rd`, pool stats | whether "with the reference answer" reduces grading to number matching; pool built from the same model; balanced accuracy from `below_half`; the "exact fixed point" claim; the late collapse at m = 0.9 |
| C | `RD_SUMMARY.md` (codes), `OK_SUMMARY.md`, Muon results, raw `rd`, `ok`, `muon` | learning-rate matching for optimisers; Adam state carried through the switch; K's knowledge measure at m = 0.99; whether the N6 baseline used for Adam at m = 0.9 is comparable (older commit); counts in every verdict |

A second pass re-checks the five most damaging findings. Output: `analysis/review/ADVERSARIAL_v7.md`, then the
summaries are narrowed where needed before any report text is written.

## G4. Late collapse, more seeds (scope)

**Why.** "Protection without an ongoing anchor can fail late and suddenly" is a candidate main-text claim. It rests
on 1 of 3 seeds in two arms. Six more seeds per arm turn "1/3" into a rate with an interval.

| Arm | Steps | Seeds | Runs |
|---|---|---|---|
| Codes, reverse KL β = 1 switched off after 250 steps, m = 0.95 | 10,000 | 3-8 | 6 |
| Verifier with reference, plain GRPO, m = 0.9 | 3,000 | 3-8 | 6 |

## S. Scope limits: state, do not run

These are not closable by Thursday. Each goes in the limitations paragraph with the result that bounds it.

| Limit | Wording / bound |
|---|---|
| One model, 0.5B | All LLM results are Qwen2.5-0.5B-Instruct. A 1.5B full fine-tune does not fit a 24 GB card with AdamW (the 1.5B arm of N4 was dropped for this reason). Future work |
| Single-token answers | Codes, letters and Yes/No isolate the mechanism; RLVR on multi-step reasoning chains is not tested. The verifier is the closest real use |
| 3 seeds | Rates such as late collapse are reported per seed; G4 raises the two key ones to 9 |
| Optimiser matching | One matching rule (speed of majority saturation); depth ordering is robust across 2 rates per optimiser |
| Mechanism measure | The first-order push measure does not predict collapse (N5); the predictor is knowledge reached (K, K7), which is empirical. The theory explains why a threshold exists, not its value |

## Schedule

| Day | GPU | Other |
|---|---|---|
| Sun (today) | Muon finishes (running). Pre-register G1 + G4, launch both on 8 GPUs, done by about 17:00 lab time | Start G3 reviewers A and B (C after Muon is analysed) |
| Mon | Free (buffer for reruns G3 asks for) | Analyse G1, G2, G4; finish G3; narrow summaries |
| Tue | Free | Write the report: main text from `LLM_CONSOLIDATED.md`, appendix tables |
| Wed | – | Freeze numbers; figures; pass over claims against `ADVERSARIAL_v7.md` |
| Thu | – | Submit |

Lab notes: the 03:00 lab reboot (04:00 laptop time) kills running jobs, so every batch is sized to finish before
it. Overnight relaunches need the SFU VPN up.
