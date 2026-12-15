# Pre-registration: suite M, modern GRPO variants on the collapse

Written and committed before any suite-M run. Jobs: `llm/jobs/make_mod.py` → `llm/jobs/mod_short.txt` (codes, 40
runs, about 3.3 GPU-hours) and `mod_long.txt` (grader, 24 runs, about 8.4 GPU-hours). Results:
`~/rlvr_results/llm/mods_NN/` and `modl_NN/`. Qwen2.5-0.5B-Instruct, `llm/codes.py`, Adam 1e-6, no gradient
clipping, as in suites L and P.

**Why.** Most post-GRPO algorithms change things other than what happens on an all-wrong group. Our analysis says
that is what decides the collapse. Suite L tested DAPO; these three are the other common changes:
- **Dr. GRPO** (`--adv mean`): the group mean is subtracted, with no division by the group's standard deviation. An
  all-wrong group still gets zero.
- **A REINFORCE++-style batch baseline** (`--adv batch`, new): (r − batch mean) / batch std over every sample, with
  no group baseline. An all-wrong group's samples get a negative advantage, so the wrong label is pushed down. On
  two labels this pushes the correct label up, but in proportion to π(correct), which vanishes, as with NSR (N3).
  With `--train-micro 4` the baseline is computed per micro-batch of 16 prompts × 8 samples (stated deviation).
- **An entropy bonus** (`--ent-coef β`, new): β × the exact entropy of the label distribution is subtracted from the
  loss. Its push on a rare correct label is about β·π·log(1/π), which also vanishes. β = 0.01 is a typical
  coefficient; β = 0.1 is a strong one.

**Arms and settings.** Each arm is run from step 0 (prevention) and switched on after GRPO has collapsed the
minority (revival). The settings copy suites L and P exactly, so their GRPO runs are the controls.
- M1, codes m = 0.95, 1,000 steps, 5 seeds, from step 0. Control: `high_m0.95_grpo_adam1e-06` (collapsed 5/5).
- M2, grader with the reference, m = 0.95, 600 steps, 3 seeds, from step 0. Control:
  `ver_m0.95_grpo_adam1e-06_ref_T600` (collapsed 3/3).
- M3, codes m = 0.95, GRPO for 300 steps, then the arm, to step 1,500, 5 seeds. Control: L1's
  `high_m0.95_grpo_adam1e-06_T1500` (0/5 revived).
- M4, grader m = 0.99, GRPO for 100 steps, then the arm, to step 600, 3 seeds. Control: L1's
  `ver_m0.99_grpo_adam1e-06_ref_T600` (0/3 revived).

**Definitions** (as `PREREG_LIT.md`): codes collapsed = held-out minority mean below 0.01 at the end, revived ≥ 0.5;
grader collapsed = balanced held-out accuracy ≤ 0.55, protected ≥ 0.6, revived = held-out "Yes" ≥ 0.5 at the end.

## Predictions

| Id | Arm | Prediction | Holds if | Confidence |
|---|---|---|---|---|
| M1a | codes, Dr. GRPO | collapses | ≥ 4/5 | high: zero on uniform groups, as GRPO; Adam removes most of the scale difference |
| M1b | codes, batch baseline | collapses | ≥ 4/5 | moderate: as NSR from step 0 (N3: 18/18 fell) |
| M1c | codes, entropy 0.01 | collapses | ≥ 4/5 | moderate |
| M1d | codes, entropy 0.1 | collapses | ≥ 3/5 | low (see the Adam caveat) |
| M2a | grader 95%, Dr. GRPO | collapses | ≥ 2/3 | high |
| M2b | grader 95%, batch baseline | **protected** | ≥ 2/3 | low: "Yes" starts at about 0.86, and all-correct "Yes" groups get a positive advantage instead of zero. This keeps a push on the minority while it is correct, as dynamic sampling does (L2) |
| M2c | grader 95%, entropy 0.01 | collapses | ≥ 2/3 | moderate |
| M2d | grader 95%, entropy 0.1 | collapses | ≥ 2/3 | low |
| M3 | codes revival, each of the four arms | not revived | ≤ 1/5 per arm | high for Dr. GRPO and the batch baseline; moderate for entropy |
| M4 | grader revival, each of the four arms | not revived | ≤ 1/3 per arm | as M3 |

The claim "post-GRPO variants that do not add a push on the correct answer at π → 0 cannot revive the minority" holds if
M3 and M4 hold for Dr. GRPO and the batch baseline. Prevention results (M1, M2) are reported against suite L's
finding that prevention depends on the task.

**The Adam caveat, stated before the runs.** In the collapsed state the GRPO gradient is about zero, so the entropy
bonus is almost the only gradient left. Adam rescales a small, consistent gradient to steps of about the learning
rate. So the entropy bonus may move the minority more than its size suggests, and β = 0.1 could revive it. If it does,
that is evidence about the optimiser's normalisation, not against the vanishing-push account. It will be reported
alongside the majority's cost.

**Reported, not predicted:** the majority held-out mean at the end; the lowest minority value and its step; the
share of groups with both outcomes.

**Not run:** GSPO and CISPO. On a single-token answer, a sequence-level ratio equals the token ratio, so GSPO is
GRPO here. CISPO changes only the clipping, and we do not clip (one update per rollout).
