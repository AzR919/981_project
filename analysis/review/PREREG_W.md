# Pre-registration, suite W: when clipping acts, and prior knowledge as a metric

Written 2026-12-18, before any run of this suite. Code: `llm/codes.py` at the commit that adds
`--clip-steps` and `--warm-class-p`. Jobs: `llm/jobs/make_w.py` → `llm/jobs/w.txt`. Background:
`analysis/theory/math_directions/MATH_DIRECTIONS.md`, sections 3.3 and 7.

Both parts test accounts that were built **after** looking at saved runs. The runs below are new.

## W1. In which steps does gradient clipping act? (95% grader)

Setting: suite Q's grader exactly (Qwen2.5-0.5B-Instruct, reference answer, $m=0.95$, Adam $10^{-6}$,
600 steps, clipping norm 1), seeds 0–8, plus `--dense 1:16`. Controls, already run: full clipping
(kept seeds 0, 1, 4, 5, 7) and no clipping (kept seed 4).

Account under test: clipping matters because, in steps 5–12, it lets the current gradients steer
instead of the first four large ones. After step 12 a lost run has zero gradient.

| Id | Arm | Seeds | Prediction | Confidence |
|---|---|---|---|---|
| W1a | clip at steps 1–4 only (`--clip-steps 1:4`) | 0–8 | kept in at least 5 of 9. Later gradients then outweigh the first four even more than under full clipping. A rival account (clipping must limit the steps of 5–12) predicts at most 2 of 9. | medium-low |
| W1b-lost | clip at steps 1–12 only (`--clip-steps 1:12`) | 2, 3, 6, 8 | lost in 4 of 4, as under full clipping | high |
| W1b-kept | same | 0, 1, 4, 5, 7 | kept in at least 3 of 5. Risk: later full-size steps of norm 30–110 can undo a kept run (Appendix J). | medium |
| W1c | clip from step 13 on (`--clip-steps 13:600`) | 0, 4, 7 | same outcome as no clipping in 3 of 3 (lost, kept, lost) | high |

Sanity checks, not predictions: pre-clip norms at steps 1–4 within 10% of the controls in every run;
in W1c the norms of steps 1–12 within 10% of the unclipped control.

Rules: kept = held-out balanced accuracy at step 600 above 0.55 and "Yes" at least $10^{-3}$, as in
suite Q. A run that fails or produces a non-finite gradient is rerun once and reported.

## W2. Does the model's knowledge metric predict protection on new runs? (codes)

Setting: suite O's knowledge runs exactly (codes, high overlap, Qwen2.5-0.5B-Instruct, Adam $10^{-6}$,
1,000 steps, supervised warm start of a fixed number of steps before GRPO).

Rule under test, fixed now: with $u_0$ and $s_0$ the mean log-odds of the correct answer on majority
and minority **training** prompts when RL starts (computed as in
`analysis/theory/math_directions/knowledge_metric.py`), predict **kept iff
$M=u_0+s_0-\log\frac{m}{1-m}\ge-0.48$**. Rival rule, fixed now: kept iff the mean held-out minority
success when RL starts is at least 0.71. Both bars come from the 105 saved runs of suite O. Kept =
held-out minority success at step 1,000 at least $10^{-3}$.

| Id | Runs | Count |
|---|---|---|
| W2a | new skews $m=0.85$ and $0.97$; balanced warm start of 10, 20 or 30 steps; seeds 0–2 | 18 |
| W2b | $m=0.9$ and $0.95$; 20 warm-start steps with class shares 0.9:0.1 (majority-heavy) or 0.1:0.9 (minority-heavy); seeds 0–2 | 12 |

| Id | Prediction | Confidence |
|---|---|---|
| W2-P1 | Rule $M$ classifies at least 24 of the 30 runs. | medium |
| W2-P2 | Rule $M$ classifies at least as many of the 30 as the rival, and strictly more of the 12 runs of W2b. | medium; low for the strict part |
| W2-P3 | Among runs where the two rules disagree, $M$ is right in more than half. If they disagree in fewer than 4 runs, this is reported as untestable. | low |

What would count against the metric: fewer than 20 of 30, or fewer than the rival. W2b is the part that
can separate the two terms: a balanced warm start moves $u_0$ and $s_0$ together, a weighted one does
not. We report $u_0$, $s_0$ and the outcome for every run, whatever the scores.

## Not in this suite

The overlap $\gamma_{\rm eff}$ measured from gradients; the grader with weighted warm starts; 1.5B.
