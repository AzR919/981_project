# N3: is the collapse in the code setting real? Checks on N1 and N2

All 119 jobs finished on 6 GPUs (tag `n3`, commit `8612594`, 0 failed): 116 training runs and 3 first-step
measurements. The predictions are in `analysis/review/PREREG_N3.md`, committed before any run. Exploratory.
`python llm/analyze_n3.py ~/rlvr-data/n3 analysis/llm/n3.md` regenerates the tables in `n3.md`. Raw:
`~/rlvr-data/n3`, lab `~/rlvr_results/llm/n3/<host>/`.

Why it ran: the adversarial review (`analysis/review/ADVERSARIAL_v6.md`) listed ways the N1/N2 result ("on
confusable prompts the minority collapses in the LLM too") could be an artefact: a step that is too large, a
minority label the base model already disliked, a freeze caused only by GRPO's zero gradient, and three-label runs
with invalid labels. N3 tests each.

Setting: N1's (`N1_SUMMARY.md`). Qwen2.5-0.5B, codes of invented words, the answer is one of two (or three)
invented single-token labels, success is the exact probability of the right label on 200 held-out codes per class.
m is the majority's share of the training prompts. "Fell" means the held-out minority mean went below 1e-3 at some
logged step; "absorbed" means it is below 1e-3 at the end. Three seeds per cell.

## Verdict

The collapse is not an artefact of the step size, of the choice of labels, or of invalid three-label sets. Three
things claimed in N1/N2 are weaker than stated: the threshold is a band (m ≈ 0.6 to 0.8) and not a line, "fell" does
not imply "stays down" near that band (11 of 82 falls recovered), and the one late fall after a warm start is an
optimiser event. One thing is new: supervised training also drives the minority down early at m = 0.95, and what
separates it from GRPO is that it comes back.

| # | Prediction (short) | Result | Numbers |
|---|---|---|---|
| 1 | The fall is a slide over several steps | Holds | m = 0.8 and 0.95: below the start at step 5 in 6/6, first below 1e-3 at step 9 or 10 in 6/6. m = 0.5: lowest class mean in the first 100 steps 0.31, 0.23, 0.39 |
| 2 | No minority group with both outcomes after the fall | Fails on the letter | 4 of 6 runs: none in 991 steps. 2 of 6 runs: one step each (step 27, share 0.08; step 885, share 0.25). Zero gradient on 980 to 991 of the 990 to 991 steps after the fall |
| 3 | A 10× smaller step does not prevent it | Fails narrowly | m = 0.8 absorbed: exact update SGD 1e-5 3/3; sampled GRPO Adam 1e-7 2/3 (seed 2 fell to 6.5e-4 at step 675 and was back above 0.5 by step 1,250). m = 0.5: both classes at 0.9 or more in 6/6 |
| 4 | Time to the fall scales as 1 / step size | Holds | Exact update: first below 1e-3 at steps 7, 1, 5 (SGD 1e-4), 75, 50, 50 (1e-5), 500, 400, 400 (1e-6); step × rate 1e-4 to 7.5e-4 throughout |
| 5 | Near the threshold the label's base probability decides | Fails | m = 0.65, seed 1 is absorbed under all four label arrangements (minority base 0.26, 0.65, 0.35, 0.74). Rank correlation of base probability and final log success over the 24 runs at m ≤ 0.7: −0.11. m = 0.8 with swapped labels: absorbed 3/3 |
| 6 | A dose curve remains with balanced label pairs | Fails narrowly | Absorbed 0/3, 0/3, 1/3, 2/3, 2/3 at m = 0.55, 0.6, 0.65, 0.7, 0.8 (predicted 3/3 at 0.8). First m with 2/3: 0.7, as predicted |
| 7 | A gradient on all-wrong groups does not bring the minority back | Holds | `nsr`, `virtual`, `pm_alpha` at m = 0.8 and 0.95: fell 18/18, absorbed at step 1,000 18/18, gradient non-zero at every step |
| 8 | Protection is needed only early | Holds | Reverse KL (β = 1) switched off after 250 steps: both classes at 0.9 or more in 6/6. Switched off after 50 steps: m = 0.95 absorbed 2/3, m = 0.8 absorbed 0/3 |
| 9 | The late fall is one sparse gradient under Adam | Fails on the mechanism | It reproduces (step 756). The trigger is two consecutive steps, not one, and the first has a mixed minority group. No second late fall in the six 3,000-step runs |
| 10 | K = 3 with valid labels behaves like K = 2 | Holds | m = 1/3: no class absorbed 3/3. m = 0.5, 0.7, 0.9: both minorities absorbed 9/9. Supervised keeps all three at 1.00. First-step sign agreement 32/36 |

Five hold and five fail. Of the five that fail, 3 and 6 miss by one seed, 2 misses by two steps out of about 5,950,
and 5 and 9 are wrong about the mechanism.

## What each check says

**A. The shape of the fall.** With the minority logged at every step, the fall is a smooth slide: 0.37 → 0.33 → 0.24
at steps 0, 1, 2, then 0.04 at step 5 and 2.6e-4 at step 10 (m = 0.8, seed 0). It is the same at m = 0.95 and for all
three seeds. It is not one bad step. At m = 0.5 both classes rise together and are above 0.9 by step 25 to 50.

**Supervised training dips too.** At m = 0.95 the supervised minority goes 0.37 → 0.05 at step 5 → 0.0016 at step 15
(lowest per seed: 1.5e-3, 6.3e-3, 4.7e-4), then returns: 0.05 at step 50, 0.84 to 0.99 at step 100, 1.00 at the end.
So the early push on the minority is not specific to reinforcement learning. It comes from the imbalance and the
shared parameters. What is specific is what happens next: the supervised loss on a prompt is largest when its
success is near zero, while GRPO's update needs at least one correct sample in the group and has none.

**After the fall GRPO has almost no gradient.** In the six runs of block A, 980 to 991 of the roughly 990 steps after
the fall have a gradient of exactly zero. A minority group with both outcomes appears at 2 steps out of about 5,950.

**B. Step size.** The exact update (expected gradient, SGD) absorbs the minority in 9/9 at rates 1e-4, 1e-5 and
1e-6, and the time to the fall grows in proportion (step × rate stays between 1e-4 and 7.5e-4). Sampled GRPO under
Adam absorbs it in 2/3 at 1e-7 and 2/3 at 3e-8; in both, seed 2 dips (6.5e-4 and 1.3e-3) and recovers. Seed 2 is the
seed whose minority label starts ahead (0.60). The collapse is a property of the direction of the update, not of a
step that overshoots. At m = 0.5 nothing is absorbed at any rate.

**C. Labels.** Swapping which label is the minority leaves m = 0.8 absorbed in 3/3. At m = 0.65 the outcome follows
the seed, not the label's base probability: seed 1 is absorbed under all four arrangements and seeds 0 and 2 dip
and recover under all four (lowest 1.0e-5 to 3.7e-3). With label pairs screened so that neither starts far ahead
(lowest base 0.36 to 0.49, pairs without the label `nim` that every N1 pair contained), the dose curve is still there but softer than N2's: absorbed
0/3 at m = 0.55 and 0.6, 1/3 at 0.65, 2/3 at 0.7 and 0.8. All three seeds fall at m = 0.8; seed 2 fell to 5.0e-5 at
step 300 and was back above 0.5 by step 675.

**Falls that recover.** Over all N3 runs without supervised training, a minority class fell 82 times and ended at
0.9 or more in 11 of them. All 11 are near the threshold or under a weakened push: m = 0.6 or 0.65 (7), screened
labels at m = 0.8 (1), Adam 1e-7 (1), and after the KL penalty was switched off (2). The deepest recovery started at
1.0e-5. No fall at m ≥ 0.8 with N1's labels and N1's step size recovered, and none with three labels.

**D. Rules that keep a gradient when every sample is wrong.** Three advantage rules that do so (`nsr`, `virtual`,
`pm_alpha`, at the defaults in `synthetic_rl/trainer.py`) have a non-zero gradient at every step and still leave
the minority at 3e-8 to 2e-5 in 18/18 runs, no higher than plain GRPO (6e-8 to 2e-6). The zero gradient is therefore
not the only thing holding the minority down: a rule that keeps pushing still does not bring it back in 1,000
steps. Limit: the gradient that remains is small (median norm 2e-6 to 2e-3 after step 100, against 90 to 330 at the
first step), and only the default strengths were run.

**E. KL penalty, then nothing.** With reverse KL at β = 1 for the first 250 steps and no penalty afterwards, both
classes reach 0.9 or more in 6/6 (one run dipped to 2.5e-4 after the switch-off and recovered). With the penalty for
only 50 steps, the outcome follows where the minority stood at the switch-off: at m = 0.95 it stood at 0.15 and 0.05
(absorbed) and 0.49 (fell to 1.4e-5, recovered); at m = 0.8 it stood at 0.46 to 0.92 and survived in 3/3. The
penalty is needed while the model is learning to tell the prompts apart, not as a permanent anchor. This matches
N2's result that resets every 250 steps protected.

**F. The late fall (warm start to 0.99, m = 0.95, seed 1).** It reproduces, at step 756. After the warm start only
9 of the first 711 steps have a non-zero gradient. At step 754 one minority group is mixed (gradient norm 77) and the
majority drops from 1.00 to 0.76. At step 755, 29% of the majority groups are mixed (norm 807), and the minority
goes 1.00 → 0.66 → 1.8e-8 over the next two steps. It is an overshoot after a long quiet stretch, and the majority
wins the correction because it is 95% of the batch. None of the other five 3,000-step warm-start runs (to 0.9 or
0.99) has a late fall; they have 7 to 43 steps with a non-zero gradient in 3,000 and end at 1.00.
The run with Adam eps 1e-6 does not fall, but it is not a clean control: its trajectory differs from the baseline
from step 9 on, so the triggering batch at step 754 never occurs.

**G. Three labels.** With label sets screened so that no label starts near zero (base 0.21 to 0.49; N2 had 3
valid runs, N3 has 15 of 15), GRPO at equal shares leaves all three at 1.00, and at m = 0.5, 0.7 and 0.9 it absorbs
both minority classes in 9/9, each first below 1e-3 between steps 8 and 22. Supervised training at m = 0.9 keeps all
three at 1.00. The first-step interaction between every pair of classes is negative (cosine of the push −0.04 to
−0.71), including between the two minorities, where N2's invalid label sets had given +0.32 to +0.46. The sign of
the predicted first-step change (the share-weighted sum of pushes) matches the measured change in 32 of 36 cells.
Unregistered observation: at K = 3 the minorities are absorbed at m = 0.5, where each minority has half the
majority's share. At K = 2 the same 2 : 1 ratio is m = 0.67, inside the threshold band.

## What changes in the project's account

1. **Keep:** on prompts the model cannot yet tell apart, with a single-token answer, GRPO drives the minority's
   success to about 1e-6 and supervised training does not. This holds across step sizes (factor 100 for the exact
   update, 33 for sampled GRPO), label choices and two or three labels.
2. **Restate the mechanism in two parts.** (i) Early push: the majority's update lowers the minority through the
   shared parameters. Supervised training does this too. (ii) No way back: once the minority's success is near zero,
   GRPO has no signal for it, and the rules that keep a signal on all-wrong groups did not bring it back either.
3. **Replace "threshold at m = 0.6 to 0.7" by a band.** Between m ≈ 0.6 and 0.8 the outcome depends on the seed, and
   falls to 1e-4 or 1e-5 can recover. From m = 0.8 with N1's labels, and from m = 0.5 with three labels, it did not
   recover in any run.
4. **Drop the warm-start "fails 1/3 at 0.99" as evidence of collapse.** That run is an overshoot after 700 steps
   without gradient. Warm starts to 0.9 and 0.99 protected in 5 of 6 runs over 3,000 steps.
5. **KL and resets:** protection matters early. A minority that has reached about 0.5 before the penalty is removed
   survived in every run.

Not settled by N3: with two labels the match to the odds law is close to guaranteed (raising one label lowers the
other), so the first-step numbers of N1 are weak evidence for the law. The three-label sign test (32/36) is a first
check that is not guaranteed, and it has no magnitude comparison. N3 also does not connect this setting to the
GSM8K runs (C2, C10), where the minority improved.

## Errata and disclosures

- Prediction 5 says "all 27 runs at m ≤ 0.7 in block C". The block has 24 such runs. The test was run on 24.
- The 6-step smoke test before launch (after the predictions were committed) showed one outcome: screened labels,
  m = 0.8, seed 2, minority 0.028 at step 6.
- Prediction 4 compares rates logged at different resolutions: every step at 1e-4, every 25 steps at 1e-5, every
  100 at 1e-6. The factor-3 test is passed with room, but the ratio "1.00" in `n3.md` is no more precise than that.
- Prediction 9, last part ("at least one more late fall"): the only late fall in the six 3,000-step runs is the
  same seed's same event, so it is counted as not met.
- Hosts: six of nine reachable machines; three were skipped because another user was logged in.
