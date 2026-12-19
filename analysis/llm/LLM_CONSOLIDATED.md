# The LLM experiments in one place (C1–C10, N1–N4)

Written 2026-12-12 for the final report. Nothing new was run. Every number comes from the files cited next to it
(paths relative to `analysis/llm/` unless they start with `analysis/` or `docs/`). Every LLM result is exploratory
in the sense of `analysis/FINAL_RESULTS.md`: the two registered primary tests (P4, P5) failed, and everything else
was pre-registered as exploratory or not registered at all.

**Terms used throughout.**
- *RLVR*: reinforcement learning with verifiable rewards; the reward is 1 if the answer is right, else 0.
- *GRPO*: the RL rule used here. It samples a group of G answers per prompt and moves the model toward the
  answers that scored above the group's mean. A group where every answer is right, or every answer is wrong,
  gives no gradient.
- *Supervised*: cross-entropy training on the correct answer, the comparison for RL on identical labels.
- *Exact update*: the expected GRPO update computed exactly (no sampling), trained with SGD.
- *Majority / minority, share m*: prompts are split into classes with different correct answers; m is the
  majority's share of the training prompts.
- *Fell / absorbed* (codes): the minority's held-out mean success went below 1e-3 at some logged step / is below
  1e-3 at the end.
- *Declined / lost* (GSM8K): a problem's success fell significantly (BH-tested, 256 samples) / fell to 0.05 or less.
- *Push ratio R = c·m/(1 − m)* ("odds law"): first-step size of the majority's push on the minority against the
  minority's own pull; c measures how the two classes' gradients relate.
- *Forward / reverse KL*: a penalty that keeps the policy near a reference model, in either direction.
  *Reset*: the reference is replaced by the current policy every N steps.
- *pass@k*: the chance that at least one of k samples is right. *Crossover k*: the smallest k at which the
  start model beats the trained one.

## 1. The story in one paragraph

On GSM8K word problems with Qwen2.5-0.5B (and Llama-3.2-1B for C1), GRPO did not collapse anything: at the primary
learning rate no training problem was lost, a minority solution procedure improved even at a 5% share, and
training only on the majority procedure raised it (positive transfer). The cost that did appear is small: a few
percent of unseen problems decline, and any KL penalty removes them. When the task is reduced to a one-token
choice the model has no prior for (codes of invented words mapped to two invented labels), the minority falls to
about 1e-6 at m ≥ 0.8, while supervised training on the same data keeps it. N3 showed this is not an artefact of
the step size, the labels or invalid three-label sets, but split the mechanism in two: an early push that
supervised training shares, and a failure to recover that is specific to GRPO, because after the fall no group
contains a correct answer and the gradient is zero. N3 also turned the threshold into a band (m ≈ 0.6–0.8) inside
which falls can recover. N4 moved to real ARC multiple-choice questions with the correct letter skewed toward A:
the other letters fall in proportion to the skew, GRPO loses more than supervised training on identical labels,
and GRPO leaves a growing share of minority *training* questions, which it is rewarded on, stuck below 0.01 with
no gradient; supervised training leaves none. So the defensible claim is a regime statement: collapse appears
when the minority competes for the same short output, starts with low success, and gets sparse binary reward with
no anchor; it does not appear on GSM8K procedures the model already tells apart. All of this is one 0.5B model
(two for C1), three seeds per cell, and a single-token bandit for N1–N4.

## 2. Experiment table

Qwen2.5-0.5B-Instruct, all weights trained, AdamW lr 1e-6, 3 seeds, unless stated.

| Batch | Question | Setting | Main result | Status | Source |
|---|---|---|---|---|---|
| C1 / C5 | Does GRPO lose training problems (P4)? What drives losses? | GSM8K, 1,000 training and 300 held-out problems; GRPO G = 8, 64 prompts per step, 500 steps; lr 1e-6 (primary), 3e-6; Llama-3.2-1B at 1e-6; C5: verifier flips 20%, sign rule, lr 1e-5; rejection-sampling control | 0 of 1,000 training problems lost in all 6 primary runs (training success 0.49 → 0.98 Qwen, 0.42 → 0.99 Llama). Held-out: 8–13 of 300 decline, 1–9 lost (null 0). lr 3e-6: 15, 12, 1 lost. lr 1e-5: collapse to unparsable output. Flips and sign rule learn less, lose nothing. Control: 0 held-out declines, but it reached only 0.65 training success | P4 registered, primary: **fails** (0 of 1). C5 and control exploratory | `C1_C5_SUMMARY.md` |
| C2 | Does the minority procedure decline as m grows (P5)? | GSM8K, two procedures (`each`, `total`) on one template; m ∈ {0.5, 0.8, 0.95}; both roles; 16 main runs, 12 matched-minority runs (4 minority + 4/16/76 majority prompts), 10 seed reruns; 500 steps | Trend p = 0.0536 and 0.0071 (needs both < 0.05). Minority held-out success rises +0.36 to +0.45 in 15 of 16 runs (one run +0.13); 2–9% of 300 decline; never toward the other procedure's answer. No dependence on the number of majority prompts (Spearman −0.36, −0.72) | P5 registered, primary: **fails** (0 of 1) | `C2_SUMMARY.md` |
| C10 | What sign does the majority's update have on the minority? | GSM8K procedures; 100 steps; arms mixed (76 + 4), majority-only (76), minority-only (4) prompts; both roles; 18 runs | Majority-only training **raises** the minority by +0.11 to +0.34 (means +0.26, +0.25), in all 6 runs; minority-only +0.30 to +0.35; mixed +0.37, +0.42 | Registered, exploratory: 1 of 3 predictions hold | `C10_SUMMARY.md` |
| C7 / C8 | Does a KL penalty remove the held-out declines? Forward against reverse? | C1 setting; reverse KL β ∈ {0, 0.02, 0.1, 0.5} × G ∈ {4, 16}, forward β ∈ {0.1, 0.5} at G = 16; 800 steps; 2 seeds | No KL: 14–26 held-out declines, 3–10 lost. Any β ≥ 0.02: 0–4 declines, 0 lost; held-out success falls to 0.58–0.62 at β = 0.5. Forward ≈ reverse. G = 16 settles above G = 4. Three runs broke numerically and were replaced or left out | C7 exploratory (its main prediction holds); C8 registered: **not supported** | `C7_C8_SUMMARY.md` |
| C9 | Does token-level loss aggregation change losses? | C1 setting, token instead of sequence aggregation | 0 training problems lost; held-out declines 5, 13, 12 (C1: 12, 8, 9) | Exploratory | `EXTRAS_2026-11-24.md`, `c9.md` |
| N1 | Does collapse appear once the classes are confusable? | Codes of invented words, two classes differing by one cue word (or more), two invented single-token labels; exact label probability; m ∈ {0.5, 0.8, 0.95}; GRPO (Adam, SGD), exact update, supervised; 1,000 steps; 135 runs | m ≥ 0.8: minority below 1e-3 by the first evaluation (step 25) in 54 of 54 GRPO and exact-update runs, ending at 4.9e-8 to 2.3e-6 (Adam), majority 1.00; supervised ends at 0.91–1.00; m = 0.5 learns both. First-step c = 1.00–1.06 | Registered: 7 of 8 hold (the review discounts this, see section 4) | `N1_SUMMARY.md`, `analysis/review/ADVERSARIAL_v6.md` |
| N2 | Do the toy's levers, dose curve and K = 3 carry over? | N1 setting, overlap "high", GRPO Adam; m ∈ {0.8, 0.95}: forward/reverse KL, resets every 10/50/250 steps, pass@2/4/8, warm start to 0.7/0.9/0.99; dose m = 0.55–0.75; K = 3; 159 runs | Forward KL protects at every β (0 of 24 absorbed); reverse KL ≤ 0.1 absorbs 12 of 12; pass@4 protects 6 of 6 and slows the majority; resets every 250 steps (m = 0.95) end with both classes at 1.00; warm start to 0.9 protects 3 of 3. Dose: absorbed 0/3, 1/3, 1/3, 3/3 at m = 0.55, 0.6, 0.65, 0.7 | Registered: 4 of 8 hold | `N2_SUMMARY.md` |
| N3 | Is the N1/N2 collapse an artefact (step size, labels, zero gradient, invalid K = 3)? | N1 setting; per-step logging; 10× to 100× smaller steps; swapped and screened labels; three rules with a gradient on all-wrong groups; reverse KL switched off after 50 or 250 steps; warm-start rerun; K = 3 with screened labels; 116 runs | Exact update absorbs 9 of 9 at SGD 1e-4, 1e-5, 1e-6 (time to fall ∝ 1/rate); sampled GRPO absorbs 2 of 3 at Adam 1e-7 and at 3e-8. Swapped labels at m = 0.8: 3 of 3. Screened labels: 0/3, 0/3, 1/3, 2/3, 2/3 at m = 0.55–0.8. 11 of 82 falls recovered. Supervised dips to ~1e-3 by step 15 at m = 0.95 and recovers by step 100. KL for the first 250 steps: 6 of 6 survive. K = 3 valid: both minorities absorbed 9 of 9 at m ≥ 0.5 | Registered: 5 of 10 hold | `N3_SUMMARY.md` |
| N4 | Does it reach real questions the model partly knows? Does RL lose more than supervised on the same labels? | ARC, four options, policy restricted to A–D; share m ∈ {0.25, 0.5, 0.7, 0.9, 1.0} of 1,000 training questions have the answer moved to A; 200 test questions shown at every letter; GRPO, supervised, GRPO + forward KL 0.03; 1,000 steps; 36 runs | Held-out minority (answer B–D) 0.60 → 0.67, 0.57, 0.44, 0.24, 0.001 under GRPO at m = 0.25–1.0; supervised 0.71, 0.63, 0.56, 0.43. Minority training questions that started at ≥ 0.1 and end below 0.01: about 5% at m = 0.25, 12%, 21%, 49% at m = 0.5, 0.7, 0.9 under GRPO, 0% supervised | Registered: 5 of 8 hold | `N4_SUMMARY.md`, `n4.md` |

Side diagnostic (`EXTRAS_2026-11-24.md`): the early SmolLM2 failures were a sampler–trainer mismatch; with truncated
importance weights SmolLM2 trains normally (reward 0.81–0.84). It is not part of the story.

## 3. Findings, ranked by strength

**F1. GSM8K procedures: no collapse; the minority improved; majority-only training lifted it.** *Strongest:
two registered primary tests, two model families, several controls.*
- Evidence: P4 fails: 0 of 1,000 training problems lost at lr 1e-6 in both families (`C1_C5_SUMMARY.md`). P5
  fails; the minority procedure rises +0.36 to +0.45 in 15 of 16 runs, including m = 0.95 at about 3 minority
  prompts per step (`C2_SUMMARY.md`). Matched-minority runs show no dependence on the number of majority prompts.
  C10: majority-only training raises the minority by +0.11 to +0.34 in all 6 runs (`C10_SUMMARY.md`).
- Limits: one 0.5B model for C2/C10, one pair of procedures, 500 (C2) or 100 (C10) steps at lr 1e-6. At lr 3e-6
  Qwen loses 15, 12 and 1 training problems, which look like random large-step losses onto one wrong answer, not
  minority collapse. A few percent of unseen problems decline in every run; more of them at m = 0.95 than at 0.5
  on one draw (17–23 against 6–11, unregistered, `C2_SUMMARY.md`), which tracks the minority's own sample count.
  Under 8-bit AdamW the C10 arms are not additive and R = −0.79 is not comparable with the toy; only the sign
  stands. Why there is no collapse (aligned updates, or a base model that already separates the procedures) is not
  settled.

**F2. Confusable single-token codes: the minority collapses under GRPO, not under supervised training.** *Strong
within the bandit: 54 of 54 runs, three optimisers or rules, survived N3's checks.*
- Evidence: at m ≥ 0.8 the minority ends at 4.9e-8 to 1.8e-5 on held-out codes (4e-8 to 2e-5 on training codes)
  under sampled GRPO (Adam and SGD) and the exact update; supervised training at the same rates ends at 0.91–1.00 (`N1_SUMMARY.md`).
  The exact update rules out sampling noise.
- Limits: a two-label bandit with a transformer as the feature map. The base model separates the cue words; what
  it lacks is a prior from cue to label (`ADVERSARIAL_v6.md`, finding 10). Held-out codes share the cue word.

**F3. N3: not an artefact, but a two-part mechanism with a band, not a line.** *Strong on the artefact checks;
the band is three seeds per cell.*
- Not step size: exact update absorbs 9 of 9 at SGD 1e-4, 1e-5, 1e-6, with time to the fall ∝ 1/rate; sampled
  GRPO absorbs 2 of 3 at Adam 1e-7 and at 3e-8. The fall is a slide (below start at step 5, below 1e-3 at step 9
  or 10 in 6 of 6), not one bad step. Not labels: swapped labels at m = 0.8 absorb 3 of 3; at m = 0.65 the outcome
  follows the seed under all four label arrangements (rank correlation with the label's base probability −0.11).
  Not invalid K = 3: with screened labels, m = 1/3 absorbs nothing, m = 0.5–0.9 absorbs both minorities 9 of 9.
- Two parts: (i) an early push through shared parameters, which supervised training shares (minority 0.37 → 0.05
  at step 5 → 0.0016 at step 15 at m = 0.95; lowest per seed 4.7e-4 to 6.3e-3); (ii) no way back under GRPO
  (supervised is back at 0.84–0.99 by step 100). After the fall 980–991 of about 990 GRPO steps have exactly zero
  gradient. Rules that keep a gradient on all-wrong groups (`nsr`, `virtual`, `pm_alpha`) still stay absorbed in
  18 of 18 runs, so the zero gradient is not the only thing holding it down (their remaining gradient is tiny,
  and only default strengths ran).
- Band: screened label pairs absorb 0/3, 0/3, 1/3, 2/3, 2/3 at m = 0.55, 0.6, 0.65, 0.7, 0.8; 11 of 82 falls below
  1e-3 ended at 0.9 or more, all near the band or under a weakened push. None recovered at m ≥ 0.8 with N1's labels
  and step size, and none with three labels.
- KL needed only early: reverse KL β = 1 for the first 250 steps, then none: 6 of 6 survive. Off after 50 steps:
  the outcome follows where the minority stood (m = 0.95: 2 of 3 absorbed; m = 0.8: 0 of 3).

**F4. N4: on real ARC questions the minority falls with the skew, and GRPO is worse than supervised.** *Moderate:
one batch, 3 seeds, constructed skew; the training-set result is the cleanest part.*
- Held-out: rank correlation of m and the minority's change −0.96 over 15 GRPO runs. On identical labels GRPO ends
  lower than supervised in every seed at every m ≥ 0.5 (m = 0.9: 0.17–0.32 against 0.41–0.45); per `n4.md` it is
  also lower at m = 0.25 (0.64–0.68 against 0.69–0.73). Probability on A for B–D questions: GRPO 0.66–0.81,
  supervised 0.48–0.50 at m = 0.9 (`N4_SUMMARY.md`).
- Training-set trap: minority training questions that started at ≥ 0.1 and end below 0.01 under GRPO are 0.05–0.07
  at m = 0.25, 0.12–0.13, 0.18–0.23, 0.44–0.57 at m = 0.5, 0.7, 0.9 (means 12%, 21%, 49% in
  `analysis/FINAL_RESULTS.md` and `docs/EXPERIMENTS.md`); supervised leaves 0 at every m. No minority group has
  both outcomes in the last 200 steps at m = 0.5–0.9: these questions get no gradient although they are rewarded.
  The trap exists without imbalance (about 5% at m = 0.25, which is balanced for four letters) and the skew
  multiplies it for the minority (about 10× at m = 0.9) and removes it for the majority.
- Knowledge protects up to m = 0.7: held-out minority questions the base model answered with ≥ 0.9 are lost in
  10–17% of cases at m = 0.7 and grow more confident (Δ log-odds +9.8 to +14.9); weak ones (0.5–0.9) are lost in
  63–67%. At m = 0.9 confident ones are lost in 28–60%, at m = 1 all.
- Limits: supervised sees the correct letter, GRPO must sample it (this is the mechanism, but also an information
  difference). Part of the held-out shift is label-prior learning, which supervised also shows. Prediction 1
  (balanced: every letter up) and the odds-law check (prediction 8; 8 of 9 cells negative, cosines −0.34 to +0.02) failed narrowly.

**F5. Levers.** *Moderate: each arm 3 seeds (2 for C7/C8).*
- Forward KL to the base: protects at every β tried on codes (0 of 24 absorbed; majority 0.995 at β = 0.03,
  0.76–0.87 at β = 1, `N2_SUMMARY.md`). On ARC at β = 0.03 it helps held-out little (+0.06 to +0.12 over GRPO, still
  0.19–0.32 below the start) but cuts the stuck training share to 0.06–0.09 (m = 0.5, 0.7) and 0.11–0.22 (m = 0.9)
  (`N4_SUMMARY.md`). On GSM8K any KL removes the held-out declines; forward ≈ reverse (`C7_C8_SUMMARY.md`).
- Reverse KL: ≤ 0.1 absorbs 12 of 12 on codes; β = 1 protects only by capping the majority (0.81–0.96).
- pass@k (reward a group if any of k samples is right): pass@4 keeps the minority at 0.92–0.98 in 6 of 6 and slows
  the majority; pass@8 caps the majority (0.90–0.96).
- Resets: every 250 steps (m = 0.95) or 50 (m = 0.8) end with both classes at 1.00; every 10 behaves like GRPO.
  N3's KL switch-off suggests the reason is early protection, not the resets themselves.
- Warm start (balanced supervised phase first): to 0.9 protects 3 of 3 at m = 0.95; to 0.7 fails 2 of 3. Over 3,000
  steps warm starts to 0.9 and 0.99 protect in 5 of 6; the one failure is an optimiser overshoot (`N3_SUMMARY.md`).

**F6. Harm by pass@k.** *Weakest: the base model is near a coin flip.*
- Plain GRPO at m = 0.95 on codes: training-mix pass@1 0.51 → 0.95 but pass@64 0.999 → 0.950; the start model wins
  from k = 16 (`analysis/FINAL_RESULTS.md`, `n1_harm.md`); arms that lose the minority cross over at k = 12–16
  (`N2_SUMMARY.md`). On GSM8K (C1) the paired pass@k gap stays positive to k = 64.
- Limits: with two labels the start model's pass@k is ≈ 1 by k ≈ 7, so any policy that drops a class "loses"; and
  "arms that keep the minority have no crossover" is false (warm 0.9 crosses at k = 32–64 in single seeds;
  `ADVERSARIAL_v6.md`, finding 9).

## 4. Claims that must change in the report and slides

| Earlier claim | Where | Corrected wording | Why |
|---|---|---|---|
| "Falls by step 25 and stays down for 975 steps" | `N1_SUMMARY.md` | "Falls over steps 5–10 as a smooth slide; afterwards GRPO has zero gradient on 980–991 of ~990 steps, so 'stays down' means 'receives no update'" | Review finding 1; N3 block A |
| "Supervised keeps the minority at ~1" / "the fall is specific to RL" | `N1_SUMMARY.md`; FINAL_RESULTS N1 row | "Supervised training also pushes the minority to ~1e-3 by step 15 at m = 0.95, then recovers by step 100; only the lack of recovery is specific to GRPO" | N3 block A |
| "Odds law with nothing fitted: c = 1.00–1.06, R ≈ 19" | `N1_SUMMARY.md`; FINAL_RESULTS N1 row; slides 18–19 | "With two labels the first-step match is close to built in. The only non-guaranteed check is N3's three-label sign test (32 of 36 cells), with no magnitude test; N4's check failed narrowly" | Review finding 2; N3; N4 prediction 8 |
| "Word overlap makes no difference" | `N1_SUMMARY.md`; FINAL_RESULTS N1 row | "The overlap knob did not change c (cos ≈ −0.98 at all overlaps), so overlap was never really varied" | Review finding 2 |
| "Not the optimiser: Adam and SGD both collapse" | `N1_SUMMARY.md` | "Collapses at every step size tried: exact update at SGD 1e-4 to 1e-6 (9 of 9), sampled GRPO at Adam 1e-7 and 3e-8 (2 of 3 each)" | Review finding 3; N3 block B |
| "Confusable prompts" | N1, N2, FINAL_RESULTS | "Prompts whose cue the model reads but has no prior mapping to a label" | Review finding 10 |
| "7 of 8 predictions hold" (N1) | `N1_SUMMARY.md`; FINAL_RESULTS N1 row | "7 of 8, but written 18 s before launch after a smoke test showed the main result; the one real bet (2c) failed" | Review finding 12 |
| "Absorption starts at m = 0.6 and is certain from 0.7" | `N2_SUMMARY.md`; EXPERIMENTS N2 row | "A band, m ≈ 0.6–0.8: outcome depends on the seed; screened labels absorb 2 of 3 at 0.7 and 0.8; 11 of 82 falls recovered" | Review finding 6; N3 predictions 5–6 |
| "Fell" read as "permanent" in the code setting | N1, N2 | "Falls near the band can recover (deepest from 1.0e-5); none recovered at m ≥ 0.8 with N1's labels and step size" | N3 |
| "K = 3: both minorities absorbed 9/9" | `N2_SUMMARY.md` | "Holds with valid, screened labels (N3: 9 of 9 at m = 0.5–0.9; none absorbed at m = 1/3). N2's 9/9 had only 3 valid runs" | Review finding 7; N3 block G |
| "K = 3 seed 2 absorbs at balance" / slides 15, 23: "imbalance is necessary" vs review's "it is not" | `N2_SUMMARY.md`; review slide table | "With valid labels nothing is absorbed at balance in the code setting (3 of 3). Imbalance is not necessary for the N4 training-set trap (about 5% at m = 0.25)" | N3 block G; N4 |
| Slide 17: "different correct answers interact negatively" (review: false, minority pair cos +0.32 to +0.46) | slides; review | "With valid labels every pair's first-step interaction is negative (cos −0.04 to −0.71); N2's positive values came from invalid label sets. In the toy it does not hold in general (FINAL_RESULTS section 2, T30)" | N3 block G; FINAL_RESULTS section 2 |
| "Resets every 250 steps are the best lever" | `N2_SUMMARY.md`; FINAL_RESULTS N2 row | "Protection is needed only early: reverse KL β = 1 for 250 steps then none protects 6 of 6, same as resets every 250" | Review finding 5; N3 prediction 8 |
| "A warm start can protect, against T23; 0.99 fails 1/3, unexplained" | `N2_SUMMARY.md`; FINAL_RESULTS warm row | "Warm starts to 0.9 and 0.99 protect in 5 of 6 over 3,000 steps; the 0.99 failure is an Adam overshoot after ~700 steps with almost no gradient" | Review finding 4; N3 block F |
| "Every arm that keeps the minority has no crossover" / "loses to the base at k = 16" | `N2_SUMMARY.md`; FINAL_RESULTS harm row | "With two labels the base is near a coin flip, so crossover is near automatic; warm 0.9 crosses at k = 32–64 in single seeds. Report harm as descriptive only" | Review finding 9 |
| "N1 closes the gap left by C2" / "C2's protection came from the task" | `N1_SUMMARY.md` | "N1 shows collapse can be produced; it does not say which of six differences protected C2" | Review section 4; FINAL_RESULTS section 7 |
| "Collapse in the LLM" (unqualified) | slides; FINAL_RESULTS N1 row | "Collapse in a single-token bandit on a pretrained 0.5B model; on real ARC letters a dose-dependent fall and a training-set trap under GRPO, not a fall to ~1e-6 below m = 1" | N1–N4 limits; `n4.md` |
| "GRPO loses minority questions it is rewarded for" (N4) with "5%, 12%, 21%, 49%" | FINAL_RESULTS N4 row; EXPERIMENTS | Keep, but state "among questions that started at ≥ 0.1"; these are seed means of 0.05–0.07, 0.12–0.13, 0.18–0.23, 0.44–0.57 | `N4_SUMMARY.md` gives ranges |
| P5: "Improves +0.36 to +0.41" | FINAL_RESULTS P5 row | "+0.36 to +0.45 in 15 of 16 runs; one run +0.13". (+0.36 to +0.41 is the seed-rerun range) | `C2_SUMMARY.md` |
| P4: "0 of 1,000 lost, both models" | FINAL_RESULTS P4 row | Add "at lr 1e-6; at 3e-6 Qwen loses 15, 12, 1" | `C1_C5_SUMMARY.md` corrections |
| C10: "c has the other sign" | `C10_SUMMARY.md`; `C2_SUMMARY.md` | "One reading; the other is that the base model already separates the procedures" | C10 correction 2 |
| Slide 25: "LLMs as future work only" | slides | Add C1, C2, C10 (null results) and N1–N4 as one short transfer section | Review slide table |
| N1 rounding: "4e-8" | `N1_SUMMARY.md` | 4.9e-8 | Review section 1 |

Slides 14, 15/23 (necessary conditions), 17 vs 23 (step size), 18–19 ("exactly when R > 1") and 19/22 ("stays down")
are toy claims; their corrections are in `ADVERSARIAL_v6.md` section 3 and FINAL_RESULTS section 7.

## 5. Open confounds

- **Codes against GSM8K differ in six things at once** (`ADVERSARIAL_v6.md` section 4): the answer space (free
  number against two shared tokens); base competence (≈ 0.5 with skills against chance with no mapping); whether
  the minority's only wrong answer is the majority's right answer (never against always); multi-token sampling
  against one exact token; template-dominated features; learning rate and effective horizon. Which one protected
  C2 is not known. The review's "c dial" experiment (N1 → C2 in one harness) was not run.
- **The two-label odds-law match is near built in** (p_B = 1 − p_A). Three-label sign agreement (32 of 36) is the
  only non-trivial check and has no magnitude comparison; N4's first-step check failed in 1 of 6 cells.
- **Single-token bandit, not generation**, for all of N1–N4. No chain of thought, exact probabilities instead of
  sampled text. The review's free-form generation on codes was not run.
- **One 0.5B model** for everything after C1 (Llama-3.2-1B only in C1; N4's 1.5B arm was dropped for memory).
- **Label-prior learning against RL failure.** On held-out ARC questions both rules shift toward A; only the
  training-set trap separates them, and there supervised sees the right letter while GRPO must sample it.
- **Freeze against persistent push.** Zero gradient explains why GRPO stays down, but rules with a gradient on
  all-wrong groups also stay down (18 of 18) with very small gradients and default strengths only.
- **Seeds as tasks.** Three seeds are three label pairs and data draws, not independent repeats of one task
  (review finding 8); at m = 0.65 the seed decides the outcome.
- **Optimiser events.** The one late fall is an Adam overshoot after sparse gradients; training did not clip
  gradient norms, and three GSM8K KL runs broke numerically after extreme updates (`C7_C8_SUMMARY.md`).
- **GSM8K held-out declines are not explained.** The rejection-sampling control trained much less (0.65 against
  0.98), so "specific to GRPO" is confounded.
- **N4's skew is constructed**; real answer keys are close to balanced. A 40-step smoke run at m = 0.9 was seen
  before launch.
- **Literature context** (`analysis/review/LIT_MINORITY_RISK.md`): no paper shows a majority driving a minority
  to near-zero in realistic RLVR; the closest are RL-trained yes/no verifiers (RL Tango, no numbers) and a 100%
  letter skew (Maniyar et al., no supervised baseline). N4's GRPO-against-supervised comparison on the same skewed
  labels is the gap it names.

## 6. Suggested figures for the report

1. **C10 sign bars**: change in held-out minority success for majority-only, minority-only and mixed arms, both
   roles, seeds as points (`c10_runs.csv`). Shows positive transfer.
2. **C2 minority change against m**, with the matched-minority arm alongside (`c2_runs.csv`, `c2_seeds_runs.csv`).
   Shows no fall at any share.
3. **Code setting, GRPO against supervised over time** at m = 0.95, log scale, first 100 steps logged every step,
   with steps of zero gradient marked (N3 block A, raw `~/rlvr-data/n3`, tables in `n3.md`). The key mechanism
   figure: both dip, only supervised recovers.
4. **Dose band**: absorbed fraction against m for N2 (N1's labels) and N3 (screened labels), with recovered falls
   marked (`n2.md`, `n3.md`).
5. **N4 dose**: held-out minority success against m for GRPO, supervised and GRPO + KL, seeds as points (`n4.md`
   tables A–C).
6. **N4 training-set trap**: share of minority training questions stuck below 0.01 against m, GRPO against
   supervised (`N4_SUMMARY.md` table; raw `~/rlvr-data/n4`). The cleanest real-data figure.
7. **N4 confident against weak questions**: share lost and mean Δ log-odds at m = 0.7, 0.9, 1.0 (`n4.md`).
8. **Levers on codes**: final minority against majority at step 100 per arm (`N2_SUMMARY.md` lever table, `n2.md`),
   plus the N3 KL switch-off arms (`n3.md`).
9. **GSM8K KL**: held-out declines and held-out success against β, forward and reverse (`c78_runs.csv`).
10. Optional, with its caveat in the caption: pass@k curves for plain GRPO, supervised and a protecting arm
    (`n1_harm.md`, `n2_harm.md`).

## Disagreements between source files

- P5 gain: `analysis/FINAL_RESULTS.md` says +0.36 to +0.41; `C2_SUMMARY.md` says +0.36 to +0.45 in 15 of 16 main
  runs (one +0.13); +0.36 to +0.41 is the range of the seed reruns.
- N4 first-step push: seed 2 first ran out of memory and was rerun as tag `n4push`; all three seeds are now in
  `N4_SUMMARY.md` and `n4.md` (prediction 8: 8 of 9 cells negative).
- N4 trap and dose numbers: `analysis/FINAL_RESULTS.md` and `docs/EXPERIMENTS.md` give seed means (12%, 21%, 49%;
  0.24 at m = 0.9); `N4_SUMMARY.md` gives seed ranges. They agree; quote which one is used.
- N1 minimum: "4e-8" in `N1_SUMMARY.md` is 4.9e-8 in the raw files (`ADVERSARIAL_v6.md`).
- N2/FINAL_RESULTS "every arm that keeps the minority has no crossover" against `ADVERSARIAL_v6.md` finding 9
  (warm 0.9 crosses at k = 32–64 in single seeds).

## Added after this file was written

- **N5** (`N5_SUMMARY.md`): the first-order interaction measured after a warm start does not predict collapse (R > 1
  and the sign step point down in all 35 distinct runs, including the 18 protected ones). The minority success
  reached decides the outcome, against a bar that rises with m; the outcome is settled within 25 steps. Report the
  odds law as a statement about the first step only.
- **N6** (`N6_SUMMARY.md`): an RL-trained yes/no verifier of GSM8K solutions. With the reference answer (the model has
  the skill) GRPO keeps and improves the grader up to 90% wrong solutions, then collapses it at 95% and 99% ("Yes"
  about 1e-7, always "No"); supervised training on the same labels keeps a working grader. Without the skill GRPO
  collapses at 90%. Every run dips in the first 10 steps; only GRPO fails to recover. Count-based reweighting is not
  a reliable fix [narrowed by suite L: without the reference; with it, RL Tango's 1/√count EMA weights protect at a sustained 95%, 5/5]. This is the strongest real-world result of the LLM part and belongs in the main report.
- **R and D** (`RD_SUMMARY.md`, 9 of 12 predictions hold): after GRPO collapsed the minority (about 1e-7), only
  changes that supply a gradient when no correct sample exists revive it: KL to the pre-RL model, a supervised dose,
  guided groups (23/24 runs). Balanced batches, larger groups, class weights, KL to the collapsed model and a pass@4
  switch revive 1/33 (that seed was at 2e-5 [counts as absorbed under the 1e-3 rule; review v7]). On the verifier the collapsed state is an exact fixed
  point: all advantages are zero. Class weights prevent collapse from the start (3/3 for 10,000 steps) but cannot
  revive. Over 10x longer runs, 20/21 protected code runs stay protected; the failures are abrupt late collapses
  (within 100 steps, after thousands of protected steps) in arms without an ongoing anchor [explanation dropped by review v7: an Adam step after sparse gradients]. Main report.
- **Suite L** (`LIT_SUMMARY.md`, 8 of 14 hold): one experiment per closest paper. GCPO's guided update revives
  8/8; Guide's π-weighted version, IS-corrected mixing and Sign 0/8; uncorrected uniform mixing 2/8, the other runs
  fall to about 1e-60. Dynamic sampling and full DAPO protect the 95% grader (3/3 each) but not the codes; eXTC's
  balance-then-filter protects both. Tango's weights protect the grader at a sustained 95% (5/5). Every group size
  from 4 to 32 collapses the codes (40/40); larger G only ends deeper. Pass@4 then GRPO keeps the codes minority
  (5/5) but loses the grader's in 2/3. The claim narrows: plain GRPO collapses within 25 steps; some published fixes
  prevent it, task-dependent; only a push that does not vanish at p → 0 revives. Main report.
- **Suite B** (`BIG_SUMMARY.md`, 5 of 6 hold): at Qwen2.5-1.5B (full fine-tuning, 8-bit AdamW) the grader cliff moves from between 90% and 95% to between 95% and 99%: GRPO keeps the 95% grader 3/3 and leaves the 99% grader always "No" 3/3. Guided revival (3/3) and supervised protection (3/3) transfer. The 8-bit optimiser does not change the 0.5B outcome. The 1.5B model starts as a better grader (0.97–0.98 balanced accuracy, against 0.84); with O/K's knowledge dose, this is a plausible reason the cliff moved, not tested. Main report, as a second model size.
- **Suite P** (`PREV_SUMMARY.md`, 6 of 6 hold): from step 0, guided groups and a supervised dose keep the codes minority (5/5 each) and protect the grader at 95% and 99% (3/3 each); forward KL 0.1 to the start protects both grader skews (3/3 each, majority −1 to −2 points). These levers succeed on the codes, where dynamic sampling (DAPO) fails, and the label-free ones (KL, guided) need no class labels, unlike eXTC's balancing and Tango's counts. The minority still dips at step 25 before recovering. Main report.
- **O and K** (`OK_SUMMARY.md`, 10 of 13 predictions hold incl. K7 [9 of 12 registered; K7 post hoc]): every optimiser (SGD, momentum SGD, Adam, Adam
  with large eps, Lion) absorbs the codes minority at 80% and 95% skew (60/60, 0 recover); depth ranges from about
  1e-6 (SGD, frozen) to 1e-28 (Lion). On the verifier the 90%-skew safety of N6 is Adam-specific [withdrawn by the SGD check below: speed-matched SGD also protects]: SGD, momentum SGD
  and Lion collapse it 9/9. Knowledge is a dose: the warm start needed to protect 3/3 rises 20, 30, 40, 40, >40 steps
  at 70-99% skew with no monotonicity violation; N5's knowledge bars classify 83% of fresh runs; 20 warm steps move
  the verifier's cliff past 95%. Main report (dose-response table and the Adam caveat on N6).
- **Muon** (`MUON_SUMMARY.md`, 6 of 6 hold): Muon absorbs the codes minority (12/12, none recovers) and collapses the
  grader at 95% (6/6) and at 90% (5/6, including 2/3 at a rate slower than Adam's), where Adam keeps it 3/3. Depth
  falls between Adam and Lion. Adds the optimiser used to train large models to "every optimiser collapses".
- **Review v7** (`analysis/review/ADVERSARIAL_v7.md`): all numbers reproduce; about ten readings are narrowed (see its
  cross-cutting conclusions). Where this file and v7 disagree, v7 wins.
- **G** (`G_SUMMARY.md`, 7 of 14 hold): on multiple choice at m = 0.9, supervised dose and guided groups leave 0 minority training questions stuck (GRPO 50-62%) and revive them after 300 steps; forward KL trades the majority (0.97 → 0.77 at β = 1) for the minority; class weights give the best held-out minority (0.53-0.57) but cannot un-stick 12-19%. A letter-bias correction closes about half of the GRPO-supervised held-out gap; +0.06 to +0.17 remains (3/3), so part of the loss is RL-specific. Late collapse did not replicate in 12 new seeds (pooled 1/9 per arm, both abrupt).
- **SGD check** (`SGDM_SUMMARY.md`, 1 of 2 hold): at lr 3e-6 to 3e-5, plain SGD protects the 90% grader in 9/9 runs, including at Adam's speed. This withdraws "only Adam keeps it working": moderate SGD and Adam steps protect it; large steps (SGD 1e-4, momentum SGD 1e-5) and fixed-size updates (Lion, Muon) collapse it. The deciding variable is how deep the first steps push "Yes", not how fast the majority saturates.
- **SGD at 95% and 99%** (`SGD2_SUMMARY.md`, 1 of 2 hold): plain SGD, which has no momentum, also leaves the grader always "No" at 95% and 99% (12/12), but stops around 1e-4 instead of Adam's 1e-7. So the 90/95% cliff is set by the skew, and momentum only sets the depth. The "early dip decides" reading in the SGD check is post hoc and does not hold across optimisers (`early_dip.md`).
- **Corrections (2026-12-14, after the publication review; limits in `analysis/LIMITATIONS.md`):**
  - Revival needs a push on the correct answer that does not vanish at zero success. "A gradient that does not need a correct sample" is too loose: NSR-type rules give all-wrong groups a gradient, but it shrinks with the probability, and they stay absorbed (18/18, N3).
  - Prevention is not a ranking with KL, dose and guided groups on top. Class weights give the best held-out minority on multiple choice (0.53-0.57) and prevent 3/3 on the codes; strong forward KL partly prevents by freezing the model (majority 0.74-0.79). Dose and guided groups win on un-sticking and reviving stuck questions.
  - The one late grader collapse (90%, about step 960) followed two unclipped gradient spikes (norm 105 at step 918, 405 at step 962) after a long zero-gradient stretch. No run clips gradients; this is likely an instability that clipping would prevent, not evidence about protection decaying.
  - On the codes and on the grader without the reference, the minority starts at chance: it is a minority the model can learn, not one it already solves.
  - At m = 1 no minority question is rewarded in training; the m = 1 multiple-choice drop is a held-out effect only.
