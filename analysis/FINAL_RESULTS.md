# Final results (2026-11-25; updated 2026-11-26 with batch `v3r`)

The single reference for the report: every claim we can make, its status, its numbers and the file it comes from.
All experiments up to suite P have finished and are analysed (last: suites L, B and P and the check batch `chk`, 2026-12-15); suites M and S were still running when this line was updated (see `docs/EXPERIMENTS.md`). Where a row and a summary's correction block differ, the correction block wins. Scope limits, design confounds and intervals for the headline counts are in `analysis/LIMITATIONS.md`. The "x of y hold" tallies are descriptive: no correction is applied across about 95 LLM predictions, and some were informed by disclosed pilots or smoke runs (O/K, N1, N5), so read them as counts, not as a combined test.

**Update of 2026-11-26.** After the instructor's feedback we added a two-prompt minimal example
(`analysis/theory/minimal_example.md`), harm measures on the confirmatory runs (`analysis/v3o/HARM.md`) and batch
`v3r` (T30–T33, `analysis/v3r/SUMMARY.md`, pre-registered in `analysis/review/PREREG_v3d_addendum11.md`). Of its 22
registered predictions, 19 hold and 3 fail; the failures are named below.

**Scope labels** (promised vs extra) are given per section; definitions in `docs/EXPERIMENTS.md`, "Promised vs extra".

**Status labels:**
- **Confirmatory:** pre-registered as a primary test with error control, and passed.
- **Replicated:** an exploratory finding that held again on fresh tasks or in a second environment, without being a
  primary test.
- **Exploratory:** pre-registered, but not a primary test.
- **Refuted:** a pre-registered prediction that failed.
- **In-sample:** a fit to data the model's author had seen.
- **Known:** already in the literature; we reproduce it.

## 1. The milestone hypotheses

**Scope: Promised.**

| | Claim | Status | Evidence | Source |
|---|---|---|---|---|
| H1 | The expected GRPO update is W_G(p)·∇p | Known (Davis & Recht); reproduced | 414 configurations, vector test, cosine ≥ 0.989 | `analysis/base/FINDINGS.md` |
| H2 | G moves the objective from p toward 2 arcsin √p | Known; reproduced (tabular) | Mixing share λ = 0, 0.015, 0.22, 0.63 at G = 2, 4, 16, 64 (fitted to the tabular runs; exact 0, 0.016, 0.23, 0.65); with sharing, 93–97% of each prompt's change comes from other prompts | `analysis/phase_a/A1.md`, `analysis/base/FINDINGS.md`, `analysis/review/a.md` |
| H3 | One effective step decides stability | **Refuted** | Best candidate misses by up to 4.7 decades; correlated tasks collapse at η = 0.003 and at a fixed flow time | `analysis/base/FINDINGS.md`, `analysis/review/SUMMARY.md` |
| H4(a) | KL fixed points at finite G | Known (Vojnovic & Yun); reproduced | Median error about 1e-4 (960 runs) | `analysis/base/FINDINGS.md` |
| H4(b) | Fluctuations scale with η/β | Refuted | Scale with η, but not as 1/β (pooled slopes 0.40, 0.79) | same |
| H4 stretch | Two stable KL states at G ≥ 16 | Exploratory (extends Mroueh) | Basin boundary at the predicted unstable root | `analysis/stretch/FINDINGS.md` |
| H5 | The best G depends on difficulty | Weak | The direction survives with the tie-break fixed (32, 16, 4, 2), but many G values tie | `analysis/review/a.md` |

## 2. Minority collapse (the main finding)

**Scope: Core follow-up** (it grew out of H3's failure; the report's main finding).

| Claim | Status | Evidence | Source |
|---|---|---|---|
| Class imbalance causes the minority to collapse under shared parameters (P1) | **Confirmatory, twice** | Original: 16/16 cells, Holm p 0.049. Fresh tasks (A1): 20/20 tasks in all 16 cells, Holm p 4.8e-6 | `analysis/v3a/P1_TASK_LEVEL.md`, `analysis/v3o/SUMMARY.md` |
| Without sharing (tabular), no prompt ever decreases | Proved (Lean) + 2,268 runs | 0 decreases | `formal/`, `analysis/base/FINDINGS.md` |
| Collapse follows the answer class, not difficulty | Exploratory | Hard majority prompts are never absorbed (M4) | `analysis/v3d/SUMMARY.md` |
| The majority actively pushes the minority down | Exploratory | A majority-only step lowers the minority in every run; push 4–17 times the minority's own gain | `analysis/v3d/SUMMARY.md` |
| Removing the harmful component prevents collapse | Exploratory | Projection prevents it in 16/16 | `analysis/v3d/SUMMARY.md` |
| P2: sampling noise is negligible | Refuted | The kick size matters | `analysis/v3a/SUMMARY.md` |
| P3: early drift predicts the victims | Refuted | ΔAUC 0.009 against a bar of 0.03 | `analysis/v3b/SUMMARY.md` |
| With non-negative interactions between prompts' features, no prompt ever falls (softmax-linear policy, expected-update flow, any rule with non-negative weights) | Proved (three lines; the condition is the instructor's); **Confirmatory** at full size (T30, prediction 1) | 60 of 60 block-feature tasks at s = 0: the largest fall of any prompt's success is exactly 0 over flow times to 1e8 | `analysis/theory/minimal_example.md`, `analysis/v3r/SUMMARY.md` |
| Breaking that condition with one shared feature brings the collapse back | Exploratory (T30, predictions 3–5 hold) | Majority share 0.9: absorbed share 0 for shared scale s ≤ 2 and 1 for s ≥ 4 within the run; nothing absorbed at balance at any s; same under sampled GRPO | `analysis/v3r/SUMMARY.md` |
| The collapse survives in a two-prompt example (two answers, two weights, always separable) | Derivation with numerical checks, not registered | Three regimes by the overlap γ at share 0.9: never falls (γ ≤ 0), falls and recovers (lowest 0.17 at γ = 0.5, 5e-4 at γ = 0.9), stays down (1e-17 at γ = 1.2 at flow time 1e14). Same outcome under the mean rule and GRPO at G = 2, 8 and ∞; sampled GRPO: 20 of 20 runs below 1e-3 at γ = 1.2 | `analysis/theory/minimal_example.md` |
| Losing the minority is harmful by published measures | Descriptive, on the confirmatory runs | Majority share 0.9: the start policy overtakes the trained one at k = 8 in 16 of 16 cells and 20 of 20 tasks (pass@64 falls from 1.00 to 0.90–0.95); worst-class pass@1 below 1e-3 in 13 of 16 cells; coverage E[1/p] from 3 to 10^3.9–10^21. The start policy is uniform by construction | `analysis/v3o/HARM.md` |

## 3. Theory

**Scope: Core follow-up**, except the Lean proofs and the Adam ℓ∞ hint (**Extra**).

| Claim | Status | Evidence | Source |
|---|---|---|---|
| First-step law R = c·m/(1 − m), c from feature-kernel blocks | Proved (Lean, 6 theorems), plus numerical checks | Median error 0.14% (1,080 runs); out of sample in the transformer env (slope 1.00) and with junk answers; extends to 4-token answers (320/320 within 5%) | `analysis/theory/odds_law.md`, `analysis/v3h/SUMMARY.md`, `analysis/v3j/SUMMARY.md`, `analysis/v3n/SUMMARY.md` |
| The first step does not decide the outcome | Exploratory | Junk answers move the threshold as predicted, but collapse happens from m = 0.6; absorption needs more imbalance than the first decline | `analysis/v3j/SUMMARY.md`, `analysis/v3e/SUMMARY.md` |
| Late sinking rate set by the majority's ℓ2 max-margin direction (run level) | Exploratory, replicated | Rank 0.78 (T12), then 0.86 pre-registered (T24) | `analysis/v3l/SUMMARY.md`, `analysis/theory/late_time.md` |
| Per-prompt late model | Refuted | Median Spearman 0.28 against 0.8 | `analysis/v3l/SUMMARY.md` |
| **Theory of the fall** (class-level ODE, no fitted parameter) | In-sample: passes almost everything. **Held-out: mixed** | Unseen runs: all rules pass on the KL and warm-start grids. On the P1 grid it fails depth rank (0.755) because of large-step runs; at η ≤ 1, rank 0.988, level within 0.03–0.07 decades, accuracy 0.93–0.96, threshold right in 15/16 cells | `analysis/theory/fall_results.md` |
| Whether the minority stays down: a collapsed branch exists only when the overlap γ exceeds α/β, the ratio of how fast the majority's push and the minority's pull fade (1 for REINFORCE and GRPO at any G, k for pass@k, none for supervised learning), and the fall must also be deep enough | Proved for the tail system of the two-prompt example (SymPy); checked against the exact flow | Late decay of the minority's success matches time^(−γ/α) to three digits; the boundary is a straight line in the tail, and 20 of 20 flows started on either side go the predicted way. Where a fall from the uniform start lands is computed, not derived | `analysis/theory/minimal_example.md` |
| Adam follows a different (ℓ∞) geometry | Hint only | Under Adam at small ε, ℓ∞ γ ranks the late rate better (0.89–0.92 against 0.77–0.79); 10 tasks per correlation | `analysis/v3p/SUMMARY.md` |
| Permanent or plateau (exact flow to 1e14) | Per-prompt predictions refuted (T25: 1–3 fail); task-level finding post hoc | Mostly a plateau: recovery at 1e2–1e5 for ρ ≤ 0.5, 1e7.5–1e12 for ρ ≥ 0.9 (training ~1e3–1e4); nothing recovers at ρ = 0.95, m = 0.9. γ_min ≥ 1: 3 of 30 tasks recover; < 1: 51 of 70 (p 1e-11) | `analysis/v3m/SUMMARY.md` |

## 4. Prevention levers

**Scope: Core follow-up** (KL comes from the promised H4, group size from H5), except Adam's normalisation (**Extra**).

| Claim | Status | Evidence | Source |
|---|---|---|---|
| Forward KL to the start policy prevents absorption (β 0.03–0.3) | **Confirmatory** (A2) | 20/20 fresh tasks; 480/480 runs with no minority prompt absorbed at 1e-3; partial at 1e-2 for β = 0.03 | `analysis/v3o/SUMMARY.md`, `analysis/v3g/SUMMARY.md` |
| … but only while the reference still solves the minority | Exploratory (G) | Anchors after the fall never restore it (180/180) | `analysis/v3p/SUMMARY.md` |
| Reverse KL does not help at usual strengths | Exploratory | 100% absorbed at β ≤ 0.1 | `analysis/v3g/SUMMARY.md` |
| pass@4 protects at matched progress, at a speed cost | **Confirmatory** (A3) | Minority 0.28–0.44 against GRPO's 5e-5 to 5e-3; majority slower | `analysis/v3o/SUMMARY.md`, `analysis/v3f/SUMMARY.md` |
| A class-balanced warm start at p0 = 0.5 protects at m = 0.7 | **Confirmatory** (A5) | 20/20; absorbed share 0.0003–0.022 | `analysis/v3o/SUMMARY.md` |
| … but not at m = 0.9 | Exploratory | 0.99 linear, 0.69 MLP absorbed | `analysis/v3k/SUMMARY.md` |
| Group size is not a lever | Exploratory | It cannot change the first step; no protection | `analysis/v3g/SUMMARY.md` |
| No second resting point after release | Exploratory | The minority returns when a restoring force remains | `analysis/v3g/SUMMARY.md` |
| Adam's per-coordinate normalisation drives its extra recovery | Registered prediction refuted (4/8); post hoc support | Recovery switches off between ε = 1e-3 and 1e-2 at fixed lr | `analysis/v3p/SUMMARY.md` |
| With one knob changed and one yardstick, some lever fully protects (final minority ≥ 0.9, majority ≥ 0.9, none absorbed at 1e-2) | **Refuted as registered** (T31, prediction 5: "fails") | Standard linear cell, 100,000 steps, 20 fresh tasks: no arm meets the bar in more than 3 tasks. Post hoc: every protecting arm is still rising at the end, and supervised training on similar tasks ends the minority at 0.75 | `analysis/v3r/SUMMARY.md` |
| KL to the latest policy (reference resets) shields the minority, if each reset has enough steps | Exploratory (T31, predictions 1 and 6 hold) | Reverse KL, strength ≥ 1, ≥ 1,000 steps per reset: minority 0.79–0.83 at the end with a lowest logged value of 0.12–0.28 (medians), majority 0.99, mean pass@1 up to 0.977 (plain GRPO: minority 1.3e-6, majority 1.00, pass@1 0.901). ≤ 100 steps per reset collapses like plain GRPO; resetting every step is identical to it | `analysis/v3r/SUMMARY.md` |
| A fixed reverse KL either fails to protect or caps the majority | Exploratory (T31, prediction 3 holds) | Strength ≤ 0.1: minority about 2e-6. Strength 1 and 3: majority capped at 0.78 and 0.46. Best, 0.3: minority 0.80 after falling to 6e-4, majority 0.987 | `analysis/v3r/SUMMARY.md` |
| pass@k removes the long-time collapse on our tasks | Exploratory (T32, predictions 1–3 hold; 4 holds narrowly and depends on interpolating between grid points) | Exact flow to 1e14 on the 100 T25 tasks: pass@2 and pass@4 recover 100 of 100 (GRPO 54), including 30 of 30 with γ_min ≥ 1 (GRPO 3) | `analysis/v3r/SUMMARY.md` |
| … at a cost in majority speed and pass@1 | Exploratory (T33, prediction 2 holds; T31, prediction 7 fails in its k = 2 part) | The majority never reaches 0.99 within 100,000 steps under unscaled pass@k (0.97, 0.89, 0.70 for k = 2, 4, 8; 0.98, 0.95, 0.89 with a matched initial step). At GRPO's 0.99 point mean pass@1 under pass@k is lower in every pair. pass@2 keeps the final minority ≥ 0.5 in only 15 of 20 tasks | `analysis/v3r/SUMMARY.md` |
| From a uniform start pass@k slows the majority but never reverses it | **Refuted** (T33, prediction 1) | Exact pass@2: the majority falls 0.03–0.04 below its peak in 20 of 20 tasks; sampled runs: within 0.05 of the peak in only 301 of 600 (mostly fluctuations at larger steps) | `analysis/v3r/SUMMARY.md` |
| Switching to pass@k after a collapse lowers pass@1 while pass@k rises (the trade Barakat et al. predict), and pass@4 rescues the minority | Exploratory (T33, predictions 4–7 hold) | Median largest fall of the majority 0.09, 0.31, 0.48 for k = 2, 4, 8; under k = 8 mean pass@1 falls while pass@8 rises in 20 of 20 tasks; under k = 4 the minority is back above 0.5 in 20 of 20 | `analysis/v3r/SUMMARY.md` |
| Every lever has a constructed failure | Derivation with numerical checks (two-prompt example), not registered | pass@k: a collapsed state with γ > k stays down (pass@4 at γ = 5). KL to the start policy: a weak reverse KL, or a reference taken after the collapse for either direction. Resets: too few steps per reset | `analysis/theory/minimal_example.md` |

## 5. A second environment (small transformer, Li, Pandey & Chen)

**Scope: Extra** (a second setting beyond the promised toy task).

| Claim | Status | Evidence | Source |
|---|---|---|---|
| Their paper replicates | Replication | Their figure code: 494/494 numbers; our rerun: 130 identical, 193 within 2% (base models not bit-identical) | `tools/literature/replication/RESULT.md` |
| Collapse and the first-step law carry over | Exploratory (law), **confirmatory** (share effect, A4) | Law slope 1.00; A4 20/20 fresh seeds under Adam | `analysis/v3h/SUMMARY.md`, `analysis/v3o/SUMMARY.md` |
| The share effect also holds under small-step SGD | Exploratory (J) | Class 0 absorbed 0/80, minority 80/80 at high share, 4/40 at balance | `analysis/v3q/SUMMARY_J.md` |
| Forward KL prevents it there | Exploratory | All 8 cells at β = 0.3 | `analysis/v3i/SUMMARY.md` |

## 6. Small LLMs (Qwen2.5-0.5B and 1.5B, Llama-3.2-1B; for the short transfer section)

**Scope: Extra** (the milestone and the instructor's feedback set a toy-only project).

| Claim | Status | Evidence | Source |
|---|---|---|---|
| P4: GRPO loses training problems | Refuted | 0 of 1,000 lost, both models, 3 seeds | `analysis/llm/C1_C5_SUMMARY.md` |
| P5: the minority procedure declines with the share | Refuted | Improves +0.36 to +0.41; trend p 0.0536 | `analysis/llm/C2_SUMMARY.md` |
| Majority-only training raises the minority procedure | Exploratory | +0.25 and +0.26 in all 6 runs | `analysis/llm/C10_SUMMARY.md` |
| A few unseen problems decline | Exploratory | 8–12 of 300 decline, 1–5 lost | `analysis/llm/C1_C5_SUMMARY.md` |
| KL removes those declines | Exploratory | 14–26 declines without KL, 0–4 with β ≥ 0.02; forward ≈ reverse; G = 16 settles above G = 4; per-problem fixed points add nothing beyond base success | `analysis/llm/C7_C8_SUMMARY.md` |
| With confusable prompts (N1: invented-word codes, one cue word, two invented labels) the minority collapses in the LLM too | Exploratory, registered (7 of 8 predictions hold) | m ≥ 0.8: minority below 1e-3 by step 25 in 54/54 GRPO and exact-update runs, on training and held-out codes, while supervised training keeps it at ~1; first-step c = 1.00–1.06 against 1 predicted; word overlap makes no difference | `analysis/llm/N1_SUMMARY.md` |
| Harm in the LLM setting follows the minority | Descriptive (N1, N2) | GRPO at m = 0.95: training-mix pass@1 0.51 → 0.95 but pass@64 0.999 → 0.950, start model wins from k = 16, coverage 10^0.5 → 10^6; supervised training and every arm that keeps the minority show no crossover | `analysis/llm/n1_harm.md`, `n2_harm.md` |
| The toy's levers carry over to the LLM code setting | Exploratory, registered (N2: 4 of 8 hold) | Forward KL to the base protects at β 0.03-1 (0/24 absorbed; majority 0.995 → 0.76-0.87 as β grows); reverse KL ≤ 0.1 absorbs 12/12, β = 1 caps the majority at 0.81-0.96; pass@4 keeps the minority at 0.92-0.98 and slows the majority; resets every 250 steps (m = 0.95) or 50 (m = 0.8) end with both classes at 1.00, every 10 steps behaves like GRPO | `analysis/llm/N2_SUMMARY.md` |
| A supervised warm start can protect in the LLM, unlike the toy | Exploratory (N2, prediction 6 fails) | m = 0.95: warm start to 0.9 keeps the minority at 1.00 in 3/3, to 0.7 fails 2/3, to 0.99 fails 1/3. N3: the 0.99 failure is an optimiser overshoot at step 756 after 700 steps with almost no gradient; over 3,000 steps warm starts to 0.9 and 0.99 protect in 5/6 | `analysis/llm/N2_SUMMARY.md`, `N3_SUMMARY.md` |
| The code-setting collapse is not an artefact of step size, label choice or invalid K = 3 labels | Exploratory, registered (N3: 5 of 10 predictions hold) | Exact update absorbs at SGD 1e-4, 1e-5, 1e-6 (9/9; time to the fall ∝ 1 / rate); sampled GRPO at Adam 1e-7 and 3e-8 absorbs 2/3 each; swapped labels at m = 0.8 absorb 3/3; K = 3 with screened labels: equal shares keep all three, m = 0.5-0.9 absorbs both minorities 9/9, supervised keeps all | `analysis/llm/N3_SUMMARY.md` |
| The threshold in the code setting is a band, and falls near it can recover | Exploratory (N3, predictions 5 and 6 fail) | Screened label pairs: absorbed 0/3, 0/3, 1/3, 2/3, 2/3 at m = 0.55-0.8; at m = 0.65 the outcome follows the seed under four label arrangements (rank correlation with the label's base probability −0.11); 11 of 82 falls below 1e-3 ended at 0.9 or more, the deepest from 1.0e-5 | `analysis/llm/N3_SUMMARY.md` |
| The early push is shared with supervised training; the lack of recovery is specific to the RL update | Exploratory (N3, descriptive) | m = 0.95: supervised minority falls to 5e-4 to 6e-3 by step 12-15 and is back at 0.84-0.99 by step 100; GRPO has zero gradient on 980-991 of ~990 steps after the fall; rules with a gradient on all-wrong groups (`nsr`, `virtual`, `pm_alpha`) stay absorbed 18/18 | `analysis/llm/N3_SUMMARY.md` |
| KL protection is needed only early | Exploratory, registered (N3, prediction 8 holds) | Reverse KL β = 1 switched off after 250 steps: both classes at 0.9 or more in 6/6; off after 50 steps at m = 0.95: absorbed 2/3, by where the minority stood (0.05, 0.15 absorbed; 0.49 survived) | `analysis/llm/N3_SUMMARY.md` |
| An RL-trained yes/no answer-matching grader loses the minority verdict at high skew, and supervised training on the same labels does not | Exploratory, registered (N6: 7 of 9 hold); narrowed by review v7 | With the reference answer (the task reduces to matching the final number to the key): at 95% and 99% wrong solutions GRPO drives "Yes" 0.85 → about 1e-7 (always "No"), and supervised keeps 0.62-0.92. At 95% the gradient is exactly zero from step 9-10 while training "Yes" is still 0.03-0.08, so the fall is carried by Adam's momentum. At 90%, Adam and SGD at moderate rates keep it for 500 steps (12/12; one Adam run collapses at about 960 steps when continued, right after two unclipped gradient spikes of norm 105 and 405; no run clips gradients); SGD at 1e-4, momentum SGD, Lion and Muon collapse it (14/15). At 95% and 99% plain SGD also ends always "No" (12/12) but stops near 1e-4: the skew decides, momentum sets the depth. Without the reference the base grader is near chance (0.53) and GRPO collapses it at 90% | `analysis/llm/N6_SUMMARY.md`, `ADVERSARIAL_v7.md` |
| A collapsed minority revives only under a push on the correct answer that does not vanish at zero success (KL to the pre-RL model, a supervised dose, an inserted correct answer); rules whose gradient shrinks with the probability (NSR-type) stay absorbed 18/18 | Exploratory, registered (R/D: 9 of 12 hold); narrowed by review v7 | After collapse to about 1e-7: KL to the pre-RL model, supervised dose 0.1-1 or guided groups revive 23/24 runs (codes and grader; revived graders reach balanced accuracy 0.74-0.93, around the untrained 0.85). Balanced batches, G = 64, class weights, KL to the collapsed model and pass@4 receive no update at all within 1,200 steps (expected correct samples about 0.03), so they cannot revive within the horizon; one seed at 2e-5 revived through single lucky samples. The collapsed grader is an exact zero-gradient state. Protection from the start held in 20/21 runs over 10,000 steps; the failure was a late, abrupt collapse after isolated gradient steps following about 5,200 zero-gradient steps (an Adam step after sparse gradients) | `analysis/llm/RD_SUMMARY.md`, `ADVERSARIAL_v7.md` |
| The collapse is not an Adam artefact, and prior knowledge protects in a dose | Exploratory, registered (O/K: 9 of 12 registered hold; K7 post hoc; Muon 6 of 6; SGD check 1 of 2); narrowed by review v7 | SGD, momentum SGD, Adam, Adam ε 1e-3, Lion and Muon all absorb the codes minority (72/72, none recovers); depth depends on step size, not a measure of completeness. On the 90% grader, moderate steps protect it (Adam 1e-6 3/3; SGD 3e-6 to 3e-5 9/9, speed-matched check), while large steps (SGD 1e-4, momentum SGD 1e-5) and fixed-size updates (Lion, Muon) collapse it (14/15). Warm-start steps needed to protect 3/3 rise 20 → 40 over 70-95% skew (the 99% cell is confounded by memorising 10 minority codes); in held-out knowledge, a single bar of about 0.72 classifies 46/54 runs. On N4's questions (post hoc) the start success at which half end stuck rises 0.12/0.36/0.88 at 50/70/90% | `analysis/llm/OK_SUMMARY.md`, `MUON_SUMMARY.md` |
| A first-order interaction measured at the start of RL predicts which runs collapse | **No** (N5, registered, 5 of 5 hold; the predictions said it would not) | After warm starts, R(m) > 1 and the Adam-style sign step point down in all 35 distinct runs, including all 18 protected; the outcome is settled by step 25; the minority success reached decides it, with the bar rising with m (about 0.65, 0.78, 0.86 at m = 0.8, 0.9, 0.95, post hoc) | `analysis/llm/N5_SUMMARY.md` |
| On real multiple-choice questions with a skewed answer letter, GRPO leaves rewarded minority questions stuck with no gradient, and learns a stronger letter prior than supervised training | Exploratory, registered (N4: 5 of 8 hold); narrowed by review v7 | Held-out minority 0.60 → 0.24 at m = 0.9 (supervised 0.43), but this is probability moved to A (wrong B-D mass falls 0.30 → 0.02-0.03); at equal A-rate GRPO and supervised lose the same. Training questions: balanced GRPO already traps 13-15% of minority questions; the skew adds 6-11, 16-20 and 36-48 points at m = 0.5, 0.7, 0.9 over balanced GRPO at the same start success; 15% of questions that started at 0.9 or above end stuck at m = 0.9 (1% balanced). Supervised training cannot get stuck by construction | `analysis/llm/N4_SUMMARY.md`, `ADVERSARIAL_v7.md` |
| On multiple choice, a non-vanishing push on the correct answer (supervised dose, guided groups) un-sticks and revives stuck questions, while class weights give the best held-out minority but leave 12-19% stuck; part of RL's held-out loss is RL-specific beyond the letter prior; late collapse is rare | Exploratory, registered (G: 7 of 14 hold; misses are mostly thresholds and majority cost) | m = 0.9: stuck minority training questions 50-62% under GRPO; 0 with supervised dose 0.1 or guided groups (6/6, majority cost 0.01-0.06), 0.04-0.07 with forward KL 0.1, 0.04-0.09 with pass@4, 0.12-0.19 with class weights (highest held-out, 0.53-0.57). Switching after 300 steps: guided and dose revive to 0 stuck (6/6), KL 0.1 to 0.03-0.07. Removing a fixed letter preference shrinks supervised minus GRPO from +0.13-0.25 to +0.06-0.17 (3/3). Late collapse: 0 of 12 new seeds; pooled 1/9 per arm (Wilson 0.02-0.44), both abrupt | `analysis/llm/G_SUMMARY.md` |
| Published methods re-created against the collapse (suite L) | Exploratory, registered (L: 8 of 14 hold) | GCPO-style guided groups revive 8/8 (Guide's π-scaled version 0/8); dynamic sampling and full DAPO protect the 95% grader 3/3 but collapse the codes 3/3; RL Tango's weights protect the grader 5/5; every G from 4 to 32 collapses (40/40); after pass@4 a switch to GRPO keeps the codes minority 5/5 | `analysis/llm/LIT_SUMMARY.md` |
| The grader at 1.5B | Exploratory, registered (B: 5 of 6 hold) | 90% protected 3/3; **95% protected 3/3** (predicted to collapse); 99% collapses 3/3 ("Yes" 1e-9 to 3e-6); supervised keeps 95% 3/3; guided groups from step 100 revive 99% 3/3; 8-bit AdamW at 0.5B matches full precision | `analysis/llm/BIG_SUMMARY.md` |
| Prevention from step 0 with the levers that keep a push at zero success | Exploratory, registered (P: 6 of 6 hold) | Codes 95%: guided and dose 0.1 keep the minority 5/5 (GRPO 0/5); grader 95% and 99%: guided, dose and KL 0.1 each protect 3/3 (balanced accuracy 0.74–0.97; GRPO 0/3); majority 1.000 in all 22 guided/dose runs | `analysis/llm/PREV_SUMMARY.md` |
| Shared skills explain the transfer (toy test) | Not tested fairly | Neutral shared positions dilute but don't prevent collapse; the test of positive transfer did not apply | `analysis/v3n/SUMMARY.md` |

## 7. What not to claim

- **Not new:** the identity (Davis & Recht), the KL fixed points (Vojnovic & Yun), and interference through shared
  parameters in general (Schaul et al. 2019, "ray interference"; read before writing the related work).
- Not "the fall is explained": the fall model is supported out of sample only in the small-step regime.
- Not "collapse is permanent" in general: it is a plateau whose length grows steeply with feature similarity; effectively permanent (to 1e14) only where γ_min ≥ 1.
- Not "LLMs are immune": N1 collapses Qwen2.5-0.5B on confusable codes with a single-token answer. Not "LLMs collapse on real tasks" either: on GSM8K procedures that the model already tells apart and that share most steps (C2, C10) the minority improved. Which of C2's two features protects (separation at the start or shared skills) is not
  separated: N1 removes both at once.
- Not "a sharp threshold" and not "a fall is permanent" in the code setting: between m ≈ 0.6 and 0.8 the outcome depends on the seed and 11 of 82 falls recovered (N3). Not "the fall is specific to RL" either: supervised training dips the minority early at m = 0.95; only the lack of recovery is specific.
- Not "the odds law is confirmed in the LLM": with two labels the first-step match is close to guaranteed. The only test that is not guaranteed is N3's sign check with three labels (32/36 cells).
- Not "forward KL fixes it": only while the reference still solves the minority (G).
- Not "reference resets fix it": the registered verdict is "fails" at the 0.9 bar within 100,000 steps. What holds is
  narrower: with enough steps per reset they keep the minority near 0.8 and never let it fall far.
- Not "pass@k prevents collapse" in general: a collapsed state with γ > k stays down, pass@k slows the majority, and
  after a collapse pass@8 lowers pass@1. On our tasks every γ_min is below 2, which is why pass@2 and pass@4 recover.
- Not ours: the non-negative-interaction condition (the instructor's, unpublished), the kernel ⟨∇p_x, ∇p_x′⟩ and the
  pass@k-against-pass@1 conflict (Barakat et al. 2026), reference resets (Huang et al. 2026). Huang et al.'s coverage
  collapse is a different mechanism (one prompt, graded rewards, no sharing).
- Not "the two-prompt example is new": the instructor's submitted paper may contain a similar counterexample; ask
  before the report claims it.
- Not "the start policy beats the trained one at k = 8" as a general number: the start policy is uniform by
  construction, and the crossover k depends on it.
- Every LLM claim is exploratory. The report's main body is the toy ladder, plus one short transfer section.
