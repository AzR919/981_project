# Pre-registration: N3, the checks on N1/N2 asked for by adversarial review v6

Written 2026-12-09 and committed before any N3 code path was run on a GPU (the smoke test that follows this
commit runs 6 steps per option, to check that the code runs, not to look at outcomes). Code: `llm/codes.py` and
`llm/jobs/make_n3.py` (`n3.txt`) on `vermillion`. Exploratory; no error control across predictions; 3 seeds per
cell, which are 3 tasks.

## Why

`ADVERSARIAL_v6.md` found that N1/N2 do not separate the cross-prompt push from three cheaper explanations: a step
that is too large, the base model's preference for one label, and sampled GRPO having no gradient once every group
is all-right or all-wrong. N3 closes those holes in the same setting. It does **not** address the review's other
main point (with two labels the odds-law match is close to built in); that needs a different task.

## Setting

N1's: Qwen2.5-0.5B-Instruct, codes of invented words, policy restricted to the K label tokens, overlap "high",
sampled GRPO with G = 8 under AdamW lr 1e-6 unless stated, batches of 64, held-out codes (200 per class).
"Minority" is class 1 (classes 1 and 2 for K = 3). "Absorbed": held-out minority mean success below 1e-3 at the
last step. "Fell": the lowest logged held-out minority mean is below 1e-3. New per-step records: gradient norm,
loss, and the share of sampled groups that contain both outcomes ("mixed"), overall and per class.

| Block | Runs | What changes |
|---|---|---|
| A. The fall resolved | 15 | Evaluate at every step for steps 1–100: GRPO at m = 0.5, 0.8, 0.95; exact update (SGD 1e-4) at 0.8; supervised at 0.95 |
| B. Step size | 18 | GRPO Adam 1e-7 (3,000 steps; m = 0.5, 0.8) and 3e-8 (10,000 steps; m = 0.8); exact update SGD 1e-5 (3,000; m = 0.5, 0.8) and 1e-6 (10,000; m = 0.8) |
| C. Labels | 30 | Label-to-class assignment swapped (m = 0.8, 0.65); header order reversed (m = 0.65); both (m = 0.65); label pairs screened so both classes start at 0.4 or more (m = 0.55–0.8) |
| D. Rules with a gradient on all-wrong groups | 18 | `nsr`, `virtual`, `pm_alpha` at m = 0.8, 0.95 |
| E. KL, then no KL | 12 | Reverse KL β = 1 to the base model for the first 50 or 250 steps, then plain GRPO; m = 0.8, 0.95 |
| F. The late fall | 8 | Warm start 0.99, m = 0.95, seed 1 again with every step evaluated in 650–850; the same with Adam eps 1e-6; warm starts 0.9 and 0.99 run for 3,000 steps, 3 seeds |
| G. K = 3 | 18 | Label triples screened so every class starts at 0.2 or more: m = 1/3, 0.5, 0.7, 0.9; supervised at 0.9; first-step push |

## What was seen before writing this

N1 and N2 in full, and the review. Nothing from N3.

## Predictions

1. **The fall is a monotone slide, not a spike (A).** GRPO at m = 0.8 and 0.95: the held-out minority mean is below
   its start at step 5 in 6/6 runs and first goes below 1e-3 between steps 5 and 25 in 6/6. At m = 0.5 neither
   class goes below 0.05 in the first 100 steps in at least 2/3 seeds.
2. **Zero gradient follows the fall (A).** In the same 6 runs, the share of minority groups that are mixed is
   below 0.05 at every step after the first step at which the minority is below 1e-3.
3. **A smaller step does not prevent it (B).** m = 0.8: absorbed in 3/3 under Adam 1e-7 and in 3/3 under SGD 1e-5
   (exact update); m = 0.5 at the same two rates: both classes end at 0.9 or more in 3/3 each.
   *If instead the minority survives at m = 0.8 at the lower rates, N1's collapse was an effect of step size.*
   The two 10,000-step arms (Adam 3e-8, SGD 1e-6) are reported without a prediction: they may not have finished
   falling.
4. **Time scales with the step (B).** For the exact update under SGD, (first step below 1e-3) × (learning rate) at
   1e-5 is within a factor of 3 of its value at 1e-4 (seed medians; block A gives the 1e-4 value).
5. **Near the threshold the label's base prior decides (C).** At m = 0.65, seed 1 (absorbed in N2, minority base
   0.26) is not absorbed once the labels are swapped. Over all 27 runs at m ≤ 0.7 in block C, the rank correlation
   between the minority's base held-out mean and its final log10 success is positive.
   At m = 0.8 with swapped labels the minority is still absorbed in 3/3.
6. **A dose curve remains with balanced priors (C).** Screened pairs: absorbed 0/3 at m = 0.55 and 3/3 at
   m = 0.8; the first m with at least 2/3 absorbed is 0.6, 0.65 or 0.7.
   Validity: a seed whose screen does not reach 0.4 for both classes is reported separately.
7. **A gradient on all-wrong groups does not bring the minority back within 1,000 steps (D).** It fell in at least
   15/18 runs and is absorbed at step 1,000 in at least 12/18. Reason for the bet: the gradient that remains is
   proportional to the minority's success, which is far below Adam's eps per weight. Confidence is low (about
   60%). *If most runs recover, "stays down" in N1 was a sampling effect, not a persistent push.*
8. **Early survival, not the reset, is what protected (E).** KL off after 250 steps: both classes end at 0.9 or
   more in at least 5/6 runs. KL off after 50 steps at m = 0.95: absorbed in at least 2/3.
   *If the 250-step arm fails where resets every 250 steps succeeded (N2: 6/6), the resets themselves matter.*
9. **The late fall is one sparse gradient under Adam (F).** The rerun falls again between steps 700 and 800.
   Within the 10 steps before the minority first drops below 0.5 there is a step with a non-zero gradient, a
   mixed majority group and no mixed minority group, after at least 20 steps of zero gradient. With Adam
   eps 1e-6 there is no fall by step 1,000. Over the six 3,000-step warm-start runs at least one more late fall
   occurs (from 0.99 or more to below 1e-3 within 50 steps, after step 200). Confidence in the last part: about
   50%.
10. **K = 3 with valid labels (G).** m = 1/3: no class absorbed in 3/3. m = 0.7 and 0.9: both minority classes
    absorbed in 3/3 each. Supervised at 0.9: both minority classes at 0.9 or more in 3/3. First step: for each
    seed, class and m, the sign of Σ_d w_d·δ_cd from the push file (w = class shares, δ from `push`) matches the
    sign of that class's change in held-out mean from step 0 to step 1 in at least 80% of the 36 cells.
    Validity: a run where any class's base held-out mean is below 0.2 is reported separately.

Everything else (header order, m = 0.5 at K = 3, the supervised early dip, harm measures, the 10,000-step arms) is
descriptive.

## Not covered

One model; single-token labels; the same template for both classes; no free-form generation. Changing the
evaluation grid does not change the random numbers that training uses, so block A's runs should reproduce N1's
at the shared steps; any difference is reported.
