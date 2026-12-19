# G: multiple-choice prevention and revival, the RL-specific share, late collapse with 9 seeds

> **Corrections (2026-12-14, after the publication review; limits in `analysis/LIMITATIONS.md`).**
> - Read "a gradient that does not need a correct sample" as "a push on the correct answer that does not vanish at
>   zero success" (supervised dose, guided groups, KL to the pre-RL model). NSR-type rules give a gradient that
>   shrinks with the probability and stay absorbed (N3, 18/18).
> - Do not rank the levers for prevention with dose and guided groups on top. Class weights give the best held-out
>   minority (0.53-0.57); strong forward KL buys its held-out gain by freezing the model (majority 0.74-0.79). Dose
>   and guided groups are best at un-sticking training questions and at revival.

All 60 runs finished on 8 SECB RTX 4090s (tag `g`). Predictions: `analysis/review/PREREG_G.md`, committed before
the sweep. `python llm/analyze_g.py ~/rlvr-data/g ~/rlvr-data/n4 ~/rlvr-data/rd > analysis/llm/g.md` regenerates
the tables. The corrected accuracy of every arm (post hoc, not registered) comes from
`python analysis/review/v7/g_corrected_all.py ~/rlvr-data/g`. Raw: `~/rlvr-data/g`, `~/rlvr-share/g_raw.tar.gz`.

**7 of 14 registered predictions hold.** Most failures are thresholds missed narrowly or the majority paying a
bigger cost than predicted. No direction failed. The one substantive failure is prediction 13: late collapse did not
replicate in any of the 12 new seeds.

## Terms

- **H:** held-out minority success. It averages, over held-out questions whose correct answer is B, C or D, the
  probability of the correct letter.
- **S:** the share of minority training questions that are stuck, with success below 0.01 at the end. A stuck
  question gets no gradient from GRPO.
- **M:** held-out majority success (answer A).
- **Corrected accuracy:** first, for each letter, subtract that letter's average log-probability over all 800 test
  presentations. Then take the highest letter. This removes any fixed preference for a letter, such as "the answer
  is usually A", and keeps what the model knows about each question.
- **Base model:** raw minority accuracy 0.64, corrected 0.62.

All runs are Qwen2.5-0.5B with Adam at lr 1e-6 and K = 4 answer letters. Results are at the end of each run, for
seeds 0, 1, 2.

## Verdicts in plain words

### 1. Prevention on multiple choice works (gap 2)

At m = 0.9, plain GRPO leaves 50-62% of minority training questions stuck. Every lever lowers that:

| Arm (m = 0.9) | Stuck (S) | Held-out minority (H) | Majority (M) | Corrected accuracy |
|---|---|---|---|---|
| plain GRPO | 0.50-0.62 | 0.17-0.32 | 0.98-0.99 | 0.32-0.43 |
| supervised only | 0 | 0.41-0.45 | 0.92-0.96 | 0.47-0.49 |
| supervised dose 0.1 | **0** | 0.33-0.38 | 0.93-0.97 | 0.39-0.44 |
| guided groups | **0** | 0.34-0.43 | 0.95-0.97 | 0.41-0.47 |
| forward KL 0.03 | 0.12-0.19 | 0.30-0.38 | 0.96-0.97 | 0.46-0.51 |
| forward KL 0.1 | 0.04-0.07 | 0.30-0.39 | 0.93-0.96 | 0.50-0.57 |
| forward KL 1 | 0.02-0.03 | 0.45-0.49 | **0.74-0.79** | **0.59-0.65** |
| class weights α = 1 | 0.12-0.19 | **0.53-0.57** | 0.80-0.87 | 0.55-0.59 |
| pass@4 | 0.04-0.09 | 0.39-0.44 | 0.91-0.95 | **0.56-0.62** |

- **Supervised dose and guided groups un-stick every question (S = 0 in 6/6).** Both supply a correct answer
  without needing the model to sample one. On held-out questions they recover to about the supervised level, not
  to the start. The majority pays 0.01-0.06.
- **Forward KL to the pre-RL model trades the majority for the minority.** As β rises, fewer questions stay stuck
  and the held-out minority rises, but the majority falls (0.97 → 0.77).
- **Class weights raise held-out success the most (0.53-0.57) but leave 12-19% stuck.** They multiply a gradient
  that is zero on a stuck question, so they cannot rescue those questions. They do weaken the A-prior, which helps
  every question that still gets some signal. This matches the R/D result: class weights prevent where there is
  signal and cannot revive where there is none.
- **pass@4 keeps the most knowledge per question.** Its corrected accuracy (0.56-0.62) is about the base model's
  0.62. Its raw accuracy is lower only because the A-prior remains.

At m = 0.7, dose and guided groups again leave 0 stuck (6/6). Class weights leave 13-14% stuck.

### 2. Revival works on multiple choice too

These runs switched levers after 300 steps of plain GRPO and ended at 1,500 steps.

| Arm | Stuck (S) at the end |
|---|---|
| no switch (control) | 0.50-0.57 |
| switch to guided groups | 0 (3/3) |
| switch to supervised dose 0.1 | 0 (3/3) |
| switch to forward KL 0.1 | 0.03-0.07 (3/3) |

Same rule as on the codes and the grader: what revives is a gradient that does not need a correct sample.

### 3. Part of RL's damage is the letter prior, and part is RL-specific (gap 3, review A1)

| m = 0.9 | Raw accuracy | Corrected accuracy |
|---|---|---|
| base model | 0.64 | 0.62 |
| GRPO | 0.17-0.32 | 0.32-0.43 |
| supervised | 0.42-0.45 | 0.47-0.49 |
| supervised minus GRPO | +0.13 to +0.25 | +0.06 to +0.17 |

- Removing a fixed letter preference closes about half the gap between GRPO and supervised training, but not all
  of it (3/3 seeds).
- So the review was right that much of the held-out loss is a stronger "answer A" prior. But GRPO also loses
  per-question knowledge that supervised training on the same labels keeps.
- Post hoc: GRPO's corrected accuracy (0.32-0.43) is far below the base model's 0.62. Every lever with a gradient
  that does not need a correct sample lifts it (0.39-0.65). pass@4 and strong KL bring it back to about the base
  level.

### 4. Late collapse is rare (gap D, review C3)

Delayed collapse means the minority is still at 0.5 or more at the mark (codes: step 1,000; grader: step 500) and
below 1e-3 at the end.

| Arm | Delayed, seeds 0-2 (earlier) | Delayed, seeds 3-8 (new) | Pooled rate, Wilson 95% interval |
|---|---|---|---|
| codes, m = 0.95, reverse KL off at step 250, 10,000 steps | 1 (seed 2, steps 6,900-7,000) | 0 / 6 | 1/9, 0.02-0.44 |
| grader, m = 0.9, plain GRPO, 3,000 steps | 1 (seed 1, steps 900-1,000) | 0 / 6 | 1/9, 0.02-0.44 |

- **Prediction 13 fails:** no new seed collapsed late.
- **Prediction 14 holds:** both late collapses fall abruptly, between two evaluations 100 steps apart. Their
  gradient events were examined in review v7 (C3): isolated gradient steps after long zero-gradient stretches,
  moved by Adam.
- **What this means for prevent vs delay:** protection that holds at the start holds in about 8 of 9 runs. The
  late failure is a rare event, not a slow decay. Our 9 seeds give a 2-44% interval, so the rate is uncertain. With
  Adam, "protected at step N" is still not a guarantee.

## Scorecard

| # | Prediction | Result | Note |
|---|---|---|---|
| 1 | N4 baselines reproduce within 0.02 in 9/9 | FAILS | 7/9; largest difference 0.032 (same seeds; GPU runs are not bit-for-bit reproducible) |
| 2 | Dose and guided: S ≤ 0.05 and M within 0.02 of GRPO | FAILS | S = 0 in 6/6; the majority cost 0.01-0.06, more than 0.02 in 4/6 |
| 3 | Dose and guided: H ≥ 0.41 in ≥ 2/3 and < 0.55 in 3/3 | FAILS | H < 0.55 in 6/6; ≥ 0.41 only for guided seed 1 (dose 0.33-0.38) |
| 4 | Class weights: H ≥ 0.45 and S ≤ 0.10 in 3/3 | FAILS | H 0.53-0.57 holds; S 0.12-0.19 |
| 5 | Forward KL 1: H ≥ 0.50 and M ≤ 0.90 in 3/3 | FAILS | M 0.74-0.79 holds; H 0.45-0.49, just under |
| 6 | Forward KL 0.1: S ≤ 0.10 in 3/3 | HOLDS | 0.04-0.07 |
| 7 | pass@4: S below GRPO's, paired, 3/3 | HOLDS | 0.04-0.09 vs 0.50-0.62 |
| 8 | m = 0.7: dose, guided, class weights S ≤ 0.05 in 9/9 | FAILS | dose and guided 6/6; class weights 0/3 (0.13-0.14) |
| 9 | Revival control stays stuck, S ≥ 0.40 | HOLDS | 0.50-0.57 |
| 10 | Guided and dose revive, S ≤ 0.05 | HOLDS | 0 in 6/6 |
| 11 | KL 0.1 revives, S ≤ 0.15 in ≥ 2/3 | HOLDS | 0.03-0.07 in 3/3 |
| 12 | RL excess survives the letter correction but shrinks | HOLDS | raw +0.13 to +0.25, corrected +0.06 to +0.17 |
| 13 | Late collapse replicates in ≥ 1 of 6 new seeds, each arm | FAILS | 0/6 and 0/6 |
| 14 | Every delayed run falls abruptly | HOLDS | 2/2 |
