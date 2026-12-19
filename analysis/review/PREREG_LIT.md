# Pre-registration: suite L, experiments re-created from the closest published work (2026-12-14)

Written and committed before any run of the suite. The paper-by-paper comparison behind it is on the branch
`publication-review` (`publication/novelty/COMPARE_MECHANISM.md`, `COMPARE_FIXES.md`, `NOVELTY.md`). Each sub-suite
uses one paper's method or claim in our harness (Qwen2.5-0.5B-Instruct, `llm/codes.py`, Adam at 1e-6, no gradient
clipping, as in R/D and G). The arms are new code in `llm/codes.py`; all ten were smoke-tested for a few steps on one
GPU before registration (they run, log and save; no outcome was looked at beyond step 4).

**Definitions** (held-out minority mean success, as in `PREREG_RD.md`): absorbed below 1e-3 at the end; revived at
least 0.5 at the end; collapsed below 0.01 at the end. Grader: collapsed = balanced held-out accuracy at most 0.55
(always "No"); protected = at least 0.6. Stuck (multiple choice) = share of rewarded minority training questions
below 0.01, as in N4 and G.

## L1. Which push revives: Guide vs GCPO, Schaul's off-policy data, Nie's Sign

Claim under test (ours, R/D): only a push on the correct answer that does not vanish at zero success revives an
absorbed minority. Each published rule below either keeps that push or multiplies it by π(correct) ≈ 1e-7.

Design: as R in R/D. Codes m = 0.95, plain GRPO to step 300, switch, 1,500 steps, 5 seeds. Grader with the
reference answer, m = 0.99, switch at 100, 600 steps, 3 seeds. Arms after the switch:

| Arm | Paper | Push on the correct answer at p → 0 | Prediction |
|---|---|---|---|
| none (control) | — | none | absorbed |
| `--guided` (GCPO's update) | GCPO 2510.07790 | √(G−1) ∇log π: does not vanish | revives |
| `--guided-iw` (importance-weighted, as Guide) | Guide 2506.13923 | × π(correct): vanishes | absorbed |
| `--mix-eps 0.1` (uniform behaviour data, no correction) | Schaul et al. 2019 | sampled with prob ≥ 0.05: does not vanish | revives |
| `--mix-eps 0.1 --mix-is` (importance-corrected) | — | × π/μ: vanishes | absorbed |
| `--adv sign` (fixed baseline, 2r − 1) | Nie et al. | pushes only the wrong answer down; ∝ π(correct) | absorbed |

- **L1 holds** if guided and uncorrected mixing revive in at least 6/8 runs each, and Guide-style, corrected mixing,
  Sign and the control revive in at most 1/8 each.
- Lower confidence: uncorrected mixing on the 99% grader. Only about a third of its all-"No" groups get a "Yes"
  sample, against every group under guided.

## L2. DAPO: dynamic sampling, clip-higher, sample reuse

Claim under test (ours): dropping all-wrong groups cannot revive an absorbed minority (it rescales GRPO's direction);
large effective steps collapse the 90% grader (Lion, Muon).

Tasks: codes m = 0.95 (1,000 optimiser steps), multiple choice m = 0.9 (1,000), grader with reference m = 0.9 and
0.95 (600). 3 seeds. Arms:
- GRPO (control);
- `--dyn-sample`: on-policy, groups with equal rewards dropped and more prompts drawn (at most 8 draws);
- DAPO: `--dyn-sample --rollout-mult 4 --clip-low 0.2 --clip-high 0.28`: one rollout batch of 4 × 64 prompts, 4
  optimiser steps on it, clipped ratio, no KL. Steps count rollout batches, so 250 (codes, multiple choice) and 150
  (grader) give the same number of optimiser steps and fresh prompts per update as GRPO;
- balance then filter (eXTC 2605.29076): `--balance --dyn-sample`.

Predictions:
1. Codes: dynamic sampling and DAPO collapse the minority (3/3 each), as GRPO does.
2. 95% grader: dynamic sampling and DAPO collapse it (3/3 each), as GRPO does.
3. 90% grader (GRPO protects it under Adam): DAPO collapses it in at least 2/3 (lower confidence; the reason would be
   the larger effective step, 1/(share of mixed groups) and four steps per rollout).
4. Balance then filter prevents on the codes (minority at least 0.5 at the end, 3/3) and protects the 95% grader
   (2/3 or more).
5. Multiple choice: the stuck share under dynamic sampling and DAPO is at least GRPO's minus 0.05, in 3/3 paired seeds.

## L3. RL Tango's exact reweighting, under a sustained and a fading skew

Claim under test (ours, N6): count-based weights at 1/√count are not a reliable fix under a sustained 95% skew; ours
predicts that a skew that fades still locks in unless the early push is held off.

Grader with reference, built at m = 0.6 (600 "No", 400 "Yes" training items, so the minority pool is not tiny), with
the class of each batch item drawn at random: sustained share 0.95 of "No" (`--class-p 0.95`), or fading from 0.95
to 0.6 over 300 steps (`--class-p 0.95:0.6:300`). Every arm uses Tango's settings: G = 5, reverse KL 0.001 to the
start. Arms: GRPO, `--tango` (1/√count from per-batch counts, EMA 0.8, mean weight 1). 600 steps, 5 seeds.

Predictions:
1. Tango under the sustained skew does worse than Tango under the fading skew: lower final balanced accuracy in at
   least 4/5 paired seeds.
2. Under the fading skew, Tango protects the grader in more runs than GRPO (by at least 2 of 5).
3. GRPO under the fading skew collapses in at least 3/5 (the outcome is decided in the first steps, at a share near
   0.95; rebalancing later cannot revive, R/D).

If 1 and 2 hold, Tango's fix and our failure result are both right, each in its own regime.

## L4. Group size (Fan et al. 2601.15609: "larger G exacerbates")

Our expected flow (`synthetic_rl/theory.advantage_gap`) scales the push at both ends by the same factor of G
(p(1−p)W_G(p) at p = 0.01: 0.017, 0.026, 0.037, 0.051 for G = 4, 8, 16, 32; identical at p = 0.99). So G should
change the speed near the extremes, not whether the minority collapses.

Codes, 1,000 steps, 5 seeds: m ∈ {0.9, 0.95} × G ∈ {4, 8, 16, 32} at 64 prompts per step; samples matched at
m = 0.95 (G × prompts = 512: G = 4 with 128, G = 16 with 32, G = 32 with 16); expected-update rule (`--rule exact`)
at m = 0.95, G ∈ {4, 8, 16, 32}, 2 seeds.

Predictions:
1. The outcome does not depend on G: at m = 0.95 every G collapses (20/20 sampled at 64 prompts). At m = 0.9 the
   share collapsed differs by at most 2 of 5 between any two G.
2. Fan's direction is tested on the final held-out minority mean log10 success: Spearman ρ with G over the 20
   sampled runs at each m. Fan's claim is supported if ρ ≤ −0.44 (one-sided p < 0.05) at both m. We predict it is not
   supported at the level of outcome; a faster fall at large G, if seen, is reported as speed, not as a lever.
3. Time to collapse (first evaluation with the held-out minority below 0.01) is not longer at larger G (no
   prediction on shorter; the flow allows it).

## L5. Pass@k then pass@1 (Chen et al. 2508.10751)

Claim under test: Chen et al. report that pass@k training followed by pass@1 training recovers pass@1 without loss.
Ours: pass@k protects the minority only while it is applied.

Codes m = 0.95 and multiple choice m = 0.9 (1,000 steps, switch at 500, 5 seeds); grader with reference m = 0.95
(600 steps, switch at 300, 3 seeds). Arms: GRPO; `--adv rloo_k --passk 4` throughout; pass@4 then
`--switch-at <half> --switch='--adv grpo'` (needs the `apply_switch` fix in this commit).

Predictions:
1. Codes: pass@4 keeps the minority (at least 0.5 at the switch, 5/5); after the switch it collapses (below 0.01 at
   the end, at least 4/5).
2. Multiple choice: after the switch the stuck share rises (end above the switch value, at least 4/5) and the
   majority rises (Chen's recovery, at least 4/5). Both papers' effects at once.
3. Grader: no prediction registered (pass@4 was not run from the start on the grader); reported descriptively.

## Not run, and why

- The same effects on a 1.5B to 7B model: only Qwen2.5-0.5B is cached on the lab machines; a larger model needs a
  download, which is left to the user to approve.
- eXTC's reasoning-before-the-label setting: our harness scores one answer token; generation-based RL is future work.
  eXTC is cited as outside evidence that the collapse survives reasoning.
- No-GPU analyses (Razin's per-question reward spread, Youden J per grader, Invisible Leash support counts) run on
  existing logs and are reported with this suite, without registered predictions.
