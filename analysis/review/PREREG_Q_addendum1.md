# Pre-registration addendum 1 to suite Q: more seeds for gradient clipping, and clipping on codes

Written and committed on 2026-12-16 before any run of this addendum, **after** suite Q's results were seen. Q3a
failed: with the gradient norm clipped to 1, the 95% grader was kept in 2 of 3 seeds, against 0 of 3 without
clipping. Three seeds are too few to say how often clipping keeps it. Jobs: `llm/jobs/make_q.py` → `llm/jobs/qx.txt`
(15 runs, tag `qx`). Settings as in `PREREG_Q.md`; codes as in suite M (M1).

**Arms.** Each seed changes the training subset and the held-out set, so new clipped seeds need unclipped runs on the
same seeds.

| Id | Arm | Seeds | Compared with |
|---|---|---|---|
| Q4a | grader 95%, GRPO, gradient norm clipped to 1 | 3–8 | Q4b on the same seeds |
| Q4b | grader 95%, GRPO, no clipping | 3–8 | Q4a; suite L's seeds 0–2 (collapsed 3/3) |
| Q4c | codes 95%, GRPO, gradient norm clipped to 1, 1,000 steps | 0–2 | suite L's GRPO on seeds 0–2 (collapsed 3/3) |

Definitions as `PREREG_Q.md`: grader collapsed = balanced accuracy ≤ 0.55 at step 600, kept (protected) ≥ 0.6;
codes collapsed = held-out minority mean below 0.01 at the end.

## Predictions

| Id | Prediction | Holds if | Confidence |
|---|---|---|---|
| Q4a | clipping keeps the 95% grader in at least half the new seeds | kept ≥ 3/6 | low. Q3a gives 2/3; the outcome is settled in the first 10 steps and may be close to a coin flip |
| Q4b | without clipping the 95% grader collapses | collapsed ≥ 5/6 | high (3/3 on seeds 0–2) |
| Q4c | clipping does not prevent the codes collapse | collapsed ≥ 2/3 | moderate. On codes the minority starts at chance and the gradient norm stays above 1 for longer than on the grader |

**How the report should read it.** Over seeds 0–8, clipping keeps the grader in k of 9 runs and no clipping in j of
9. The clipping caveat is firm if k − j ≥ 4. If Q4b fails (no clipping also keeps some new seeds), the 95% headline
itself is weaker than 3 seeds suggested, and the report must say so.
