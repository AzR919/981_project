# N4: real multiple-choice questions with the correct letter skewed toward A

> **Corrections after review v7 (`analysis/review/ADVERSARIAL_v7.md` §A, 2026-12-13). They override the text below.**
> - **Held-out loss.** The held-out minority loss is probability moved to A. Mass on the wrong B-D letters *falls*
>   (0.30 → 0.02-0.03 under GRPO at m = 0.9). At equal A-rate, GRPO and supervised training lose the same minority.
>   Read "GRPO does more damage" as "GRPO learns a stronger label prior". G2 tests this per prompt.
> - **m = 1 (2026-12-14, after the publication review; limits in `analysis/LIMITATIONS.md`).** No minority question is rewarded in training at m = 1, so its drop is a held-out effect, not
>   a trained minority collapsing. Count collapse only for m < 1.
> - **Stuck training questions.** These are not a place "where the prior does not apply". The prior drives them.
>   Supervised training cannot get stuck, by construction, so it is a reference, not a control. Measure the trap
>   against balanced GRPO at the same start success: the skew adds 6-11, 16-20 and 36-48 points at m = 0.5, 0.7 and
>   0.9. Balanced GRPO already traps 13-15% (5.4-7.4% among questions that started at 0.1 or more), not "about 5%".
>   The ratio at m = 0.9 is 5.9-10.6× per seed, not "about 10×".
> - **Number slips.**
>   - Prediction 7: 0.22-0.32 below the start.
>   - Supervised A-rate at m = 0.9: 0.47-0.50.
>   - Confident held-out questions lost at m = 0.9: 0.28-0.60.
>   - Prediction 1: C drops by 0.10 in seed 2.
>   - Mean Δ log-odds is dominated by clipping. Medians: confident +11 to +20, weak −12 to −16.
>   - "No mixed minority groups" means a share of at most 0.0023 on average (maximum 0.095), and the majority's share
>     is as low.

All 36 training runs finished on 7 GPUs (tag `n4`, commit `e618000`). The first-step push ran for 3 of 3 seeds
(seed 2 ran out of GPU memory while storing gradients and was rerun as tag `n4push`, commit `66d5724`, after
moving them to the CPU; its raw file is copied into `~/rlvr-data/n4/secb1010u-b12-push/`).
Predictions: `analysis/review/PREREG_N4.md`, committed before any training run (amendment 1 dropped the 1.5B
arm before launch). Exploratory. `python llm/analyze_n4.py ~/rlvr-data/n4 analysis/llm/n4.md` regenerates the
tables. Raw: `~/rlvr-data/n4`, lab `~/rlvr_results/llm/n4/<host>/`.

Setting: Qwen2.5-0.5B-Instruct, ARC questions with four options, policy restricted to the letters A-D. 1,000
training questions; a share m have their answer moved to A, the rest spread over B, C, D. 200 test questions,
each shown with the answer at every letter. "Minority" = prompts whose answer is B, C or D. GRPO (G = 8),
supervised cross-entropy, and GRPO with forward KL (β = 0.03), all AdamW 1e-6, 1,000 steps, 3 seeds.

## Verdict

The skew lowers the other letters on held-out questions in proportion to m, and GRPO does more damage than
supervised training on the same labels at every m ≥ 0.5. The cleanest evidence is on the **training**
questions, where the label-prior explanation does not apply: GRPO is rewarded for the correct letter on those
exact questions, yet leaves a growing share of the minority ones at success below 0.01 with no learning signal,
while supervised training learns all of them. Knowing the answer protects a question up to m = 0.7 and only
partly at 0.9. Forward KL at β = 0.03 helps little on held-out questions but rescues most stuck training
questions.

| # | Prediction | Result | Numbers |
|---|---|---|---|
| 1 | Balanced: every letter up, letters within 0.05 | Fails | Minority 0.60 → 0.64–0.68 and D 0.43–0.46 → 0.66–0.72, but B or C drop slightly in each seed; end spread 0.06–0.16 |
| 2 | m = 0.9: minority down, A up | Holds | Minority 0.59–0.63 → 0.17–0.32; A 0.50–0.54 → 0.99 |
| 3 | Dose: rank correlation ≤ −0.7 | Holds | −0.96 over 15 GRPO runs |
| 4 | m = 1: minority ≤ 0.1, A-rate ≥ 0.85 | Holds | Minority 2e-6 to 0.002; A-rate 0.998–1.000 |
| 5 | Confident prompts lost less often than weak ones | Holds | 8/9 runs (the ninth is m = 1, where both are lost) |
| 6 | Supervised beats GRPO on the minority at m = 0.9 | Holds | 0.41, 0.45, 0.42 against 0.22, 0.32, 0.17 |
| 7 | Forward KL: +0.1 over GRPO and within 0.05 of start | Fails | 0.28, 0.41, 0.29: +0.06 to +0.12 over GRPO but 0.19–0.32 below the start |
| 8 | A step on A lowers B, C, D at the base model | Fails narrowly | 8 of 9 cells negative; D in seed 0 is +; cosines −0.34 to +0.02, D near 0 in every seed |

## Results

**Dose (held-out minority success, start about 0.60):**

| m | 0.25 | 0.5 | 0.7 | 0.9 | 1.0 |
|---|---|---|---|---|---|
| GRPO | 0.64–0.68 | 0.54–0.61 | 0.42–0.48 | 0.17–0.32 | 0.000–0.002 |
| Supervised | 0.69–0.73 | 0.62–0.67 | 0.54–0.58 | 0.41–0.45 | – |
| GRPO + forward KL 0.03 | – | 0.58–0.62 | 0.45–0.53 | 0.28–0.41 | – |

Probability placed on A when the answer is B-D (start about 0.09): GRPO 0.10–0.14, 0.27–0.32, 0.44–0.51,
0.66–0.81, 1.00 at m = 0.25 to 1.0; supervised 0.07–0.10, 0.18–0.22, 0.30–0.32, 0.48–0.50. On identical labels
GRPO moves further toward A than supervised training does, at every m.

**Training questions stuck below 0.01 at step 1,000** (share of the class; in brackets, among questions that
started at 0.1 or more):

| m | GRPO, answer A | GRPO, answer B-D | Supervised, either |
|---|---|---|---|
| 0.25 | 0.13–0.20 [0.03–0.05] | 0.13–0.15 [0.05–0.07] | 0.00 |
| 0.5 | 0.01–0.04 [0.00] | 0.19–0.24 [0.12–0.13] | 0.00 |
| 0.7 | 0.01–0.02 [0.00] | 0.29–0.33 [0.18–0.23] | 0.00 |
| 0.9 | 0.00 [0.00] | 0.50–0.62 [0.44–0.57] | 0.00 |

Under GRPO, no minority training group has both a right and a wrong sample in the last 200 steps (share 0.00 at
m = 0.5, 0.7, 0.9): these questions receive no gradient. With forward KL the share stuck falls to 0.06–0.09
(m = 0.5, 0.7) and 0.11–0.22 (m = 0.9). Read: even balanced GRPO leaves about 5% of questions it could
sometimes answer stuck at zero (the trap without imbalance); the skew multiplies this for the minority (about
10× at m = 0.9) and removes it for the majority. Supervised training reaches 1.00 on every training question.

**Does knowing the answer protect? (held-out minority prompts correct at the start, GRPO)**

| m | Confident (start ≥ 0.9): share lost, mean Δ log-odds | Weak (0.5–0.9): share lost, mean Δ log-odds |
|---|---|---|
| 0.7 | 0.10–0.17, +9.8 to +14.9 | 0.63–0.67, −7.0 to −7.8 |
| 0.9 | 0.28–0.60, −9.3 to +0.0 | 0.88–0.94, −14.7 to −19.8 |
| 1.0 | 1.00, −23 | 1.00, −20 |

At m = 0.7 confident questions get more confident while weak ones are pushed to A. On the training set,
confident minority questions are almost never lost at m ≤ 0.7 (0–3%) and 9–26% at 0.9. So knowledge protects
up to a point that depends on m; at m = 1 nothing is protected.

Held-out minority success on Easy against Challenge questions: Easy is higher in every run at m ≤ 0.9 (for
example m = 0.9: 0.21–0.39 against 0.09–0.20).

## What this adds to the project

1. **First real-data evidence that the RL-specific part exists.** On real questions with real knowledge, GRPO
   leaves rewarded minority questions at zero with no gradient, in proportion to the skew, and supervised
   training on identical data does not. This separates "the model learned the label prior" (held-out shift,
   which supervised training also shows, less strongly) from "RL failed to learn questions it was rewarded
   for" (training-set trap, RL only).
2. **The trap exists without imbalance** (about 5% of answerable questions at m = 0.25) and imbalance multiplies
   it for the minority. This fits the literature on hard prompts lost under RLVR (2606.15455, F-GRPO).
3. **Knowledge protects, with a limit.** Confident questions survive m = 0.7 and improve; at 0.9 a third to a
   half of them are lost on held-out questions.
4. **Forward KL at β = 0.03** keeps most training questions out of the trap but does little for held-out
   minority success. Stronger β was not run.
5. **The odds-law test is not decisive here**: the first-step cross effects are small relative to each letter's
   own effect (cosines −0.34 to +0.02), and one of nine cells is positive.

## Caveats

- One 0.5B model, one prompt format, three seeds, a single-token answer (a contextual bandit, not generation).
- The skew is constructed; real answer keys are close to balanced.
- Supervised training sees the correct letter directly, while GRPO must sample it; part of the training-set gap
  is this difference in information, which is exactly the mechanism (no sample of the right answer, no signal).
- An outcome was seen after registration and before launch: a 40-step smoke run at m = 0.9 moved B from 0.70
  to 0.11.
