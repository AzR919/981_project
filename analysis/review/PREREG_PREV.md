# Pre-registration: suite P, prevention from step 0 with the gradient-at-zero levers

Written and committed before any suite-P run. Jobs: `llm/jobs/make_prev.py` → `llm/jobs/prev.txt` (28 runs, about
7 GPU-hours). Results: `~/rlvr_results/llm/prev_NN/`. Qwen2.5-0.5B-Instruct, `llm/codes.py`, Adam 1e-6, no gradient
clipping, as in suite L.

**Why.** Suite L showed that DAPO's dynamic sampling and RL Tango's weights prevent the grader collapse but not the
codes collapse, and that neither can revive. The levers our analysis predicts should work, a push on the correct
answer that does not vanish at p → 0, revive on both tasks (R/D: guided groups 3/3 and 3/3, KL to the start 3/3 and
3/3, supervised dose 3/3 and 2/3). Prevention from step 0 has only been shown for KL to the start on the codes (N2,
R/D, 3/3 to 10,000 steps) and for guided groups and the dose on multiple choice (G). This suite fills the missing
cells: guided groups and the dose on the codes, and all three on the grader.

**What each lever needs to know.** Guided groups need the correct answer of an all-wrong item (the same answer key
that gives the reward). The supervised dose is applied to minority items only, so it needs each item's class, as
balancing and class weights do. KL to the start needs neither.

**Arms** (each from step 0, no switch):
- P1, codes m = 0.95, 1,000 steps, 5 seeds: `--guided`, `--sft-dose 0.1`.
- P2, grader with the reference, m = 0.95 and 0.99, 600 steps, 3 seeds: `--guided`, `--sft-dose 0.1`,
  `--kl-beta 0.1 --kl-dir forward`.

Controls are the existing plain-GRPO runs in suite L (codes m = 0.95, 5 seeds: collapsed 5/5; grader m = 0.95 and
0.99, 3 seeds each: collapsed 3/3 and 3/3), same settings.

**Definitions** (as `PREREG_LIT.md`): codes kept = held-out minority mean success at least 0.5 at the end; grader
protected = balanced held-out accuracy at least 0.6 at the end, collapsed = at most 0.55.

## Predictions

| Id | Arm | Prediction | Holds if |
|---|---|---|---|
| P1a | codes, guided | kept | 5/5 |
| P1b | codes, dose 0.1 | kept | 5/5 |
| P2a | grader 0.95, guided / dose / KL 0.1 | protected | at least 2/3 in each arm |
| P2b | grader 0.99, guided / dose | protected | at least 2/3 in each arm |
| P2c | grader 0.99, KL 0.1 (lower confidence: the majority push is 99 to 1) | protected | at least 2/3 |
| P3 | guided and dose, both tasks | the majority is kept: held-out majority mean at least 0.95 at the end | in every run |

The claim "the gradient-at-zero levers prevent the collapse on both the codes and the grader" holds if P1a, P1b and
P2a hold. KL's majority cost is reported, not predicted (R/D: KL 0.1 to the start kept the codes majority at 0.98,
KL 1 cost up to 0.25).

Reported descriptively: the lowest minority value reached in each run and its step (whether the early dip of N6 still
happens before the lever takes hold), and balanced accuracy at step 25.

**Not run.** 3B or larger models; the dose applied to all items rather than to the minority (a label-free variant).
