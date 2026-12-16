# Adversarial review v7: the real-task results (N4, N6) and the newest suites (K7, R/D, O/K, Muon)

**Started:** 2026-12-13. Gap 1 of `GAP_PLAN.md`.

**Method:** three read-only Opus reviewers, with nothing run on a GPU. Each recomputed the cited numbers from the
raw files and then attacked the reading. The check scripts are in `analysis/review/v7/`.

**Status:** complete (sections A, B and C and the cross-cutting conclusions).

## A. Multiple choice (N4) and its re-analysis (K7)

### Verdict

The numbers hold. `llm/analyze_n4.py` and `llm/analyze_k7.py` regenerate `n4.md` and `k7.md` byte for byte, and
every table range in `N4_SUMMARY.md` recomputes from the 36 raw files apart from five rounding or transcription
slips.

The readings are stronger than the data in three places:

1. **The held-out loss.** On held-out questions, the drop for the minority is almost all probability moved to A. GRPO's
   "excess damage" over supervised training is a stronger A bias: compared at the same A-rate, the two lose the same
   minority.
2. **The training-set trap.** The trap is real and grows with the skew, but it is not a place "where the label prior
   does not apply". The prior is what pushes those questions down. The clean measure is the excess over balanced
   GRPO at the same start success. Comparing with supervised training is not that measure: supervised training
   cannot get stuck, by construction.
3. **K7's registration.** K7 is not a true pre-registration. It was committed after the N4 tables showing the same
   pattern had been published. As a statistic it is robust.

### Findings, most damaging first

| # | Claim | What is wrong | Evidence | Severity |
|---|---|---|---|---|
| 1 | "GRPO does more damage than supervised training on the same labels at every m ≥ 0.5" (`N4_SUMMARY` verdict; `FINAL_RESULTS`) | The held-out loss is mass moved to A. Mass on the *wrong* B-D letters falls. At equal A-rate, GRPO and supervised training lose the same minority. A GRPO-supervised gap exists even when balanced | Wrong non-A mass on minority prompts: start 0.29-0.31; at m = 0.9, GRPO ends at 0.021-0.031, supervised at 0.07-0.12. Compare GRPO at m = 0.7 (A-rate 0.44-0.51, minority 0.42-0.48) with supervised at m = 0.9 (A-rate 0.47-0.50, minority 0.41-0.45). Supervised minus GRPO at m = 0.25: +0.03 to +0.06. Computed from class-mean `held_dist`, so approximate. G2 tests it per prompt | major |
| 2 | K7 "Prediction 13: HOLDS", counted in "10 of 13 hold" | Not a true registration. The N4 results (`d64a803`, 12-12 20:03) already gave the stuck share by m with a split at start ≥ 0.1. PREREG_OK (`7d5382a`, 23:42) came after them and did not disclose that the tables had been seen. K7 itself was committed at 23:49 | git log (checked) | major (registration status) |
| 3 | "The cleanest evidence is on the training questions, where the label-prior explanation does not apply … supervised learns all of them" | Supervised cross-entropy has a gradient whenever p < 1, so "0% stuck" is built in. The A prior is what drives the trap. Balanced GRPO already traps 13-15% of minority training questions | Stuck share by start success at m = 0.25: 0.53, 0.30, 0.12, 0.04, 0.02, 0.01. Excess over balanced GRPO at the same start success: +0.06 to 0.11 at m = 0.5, +0.16 to 0.20 at 0.7, +0.36 to 0.48 at 0.9 | major (headline wording) |
| 4 | "About 5% stuck balanced; skew multiplies about 10×" | Balanced is 5.4-7.4% (mean 6.3%). The ratio at m = 0.9 is 5.9-10.6× per seed (mean 7.8×). Without the start ≥ 0.1 filter it is 13-15% to 50-62%, about 4× | `v7/a3.py` | minor |
| 5 | "No minority group has both a right and a wrong sample in the last 200 steps" | The share of such groups is 0.0000-0.0023, with a maximum of 0.095. The majority's share is just as low, so this reflects convergence, not a trap specific to the minority | `per_step.mixed_*` | minor |
| 6 | Number slips | Prediction 7: "0.19-0.32 below start" should be 0.22-0.32. Supervised A-rate at m = 0.9: "0.48-0.50" should be 0.47-0.50. GRPO at m = 0.25, mean: "0.67" should be 0.66. Confident held-out questions lost at m = 0.9: "a third to a half" should be 0.28-0.60. Prediction 1: C drops by 0.10 in seed 2, so "B or C drop slightly" understates it. `LLM_CONSOLIDATED` l.187: "1 of 6 cells" should be 1 of 9 | recomputed | minor |
| 7 | "Mean Δ log-odds +9.8 to +14.9" (confident questions) | Dominated by clipping at 1e-12 and float saturation. Medians: confident +11 to +20, weak −12 to −16 | `v7/a5.py` | minor |
| 8 | K7's x-axis read as "knowledge" | Start success mixes knowledge with letter bias. With letter and source dummies, D gets −2.15 ± 0.38. The prediction still holds: log-odds −0.97 ± 0.09, m 7.3 ± 1.0 | `v7/a4.py` | minor |
| 9 | Reproducibility | No committed script produces the stuck table, the forward-KL stuck shares, the mixed-group shares or the Easy/Challenge split. The reviewer's scripts reproduce them | `v7/` | minor |
| 10 | "n 229" in the confident/weak table | This counts prompts, not questions: 229 prompts are about 99 questions, each shown at three letters. No test treats the prompts as independent | `held_qid` | minor |

### What held up

- **The N4 predictions.** Dose Spearman −0.96, as reported. All 8 verdicts are correct, and the failed predictions
  are reported as failed. All cells of the stuck table match.
- **The trap is mostly not questions the model never answered.** At m = 0.9, only 19-29% of stuck questions
  started below 0.1. 15% of questions that started at 0.9 or above end stuck, against 1% when balanced.
- **Same questions, rising skew.** Within a seed, the minority sets are nested (the m = 0.9 set is inside the
  m = 0.7 set, which is inside the m = 0.5 set). On the same questions, 20-41 per seed become stuck going from
  m = 0.5 to 0.9, and about 1 goes the other way.
- **K7 is robust.**
  - Its 2,700 rows are 1,337 unique questions. Bootstrapping whole questions widens the standard errors by only
    1.02-1.16×.
  - The 50% points have intervals [0.09, 0.16], [0.30, 0.41] and [0.82, 0.92]. They are ordered in 1,000 of 1,000
    resamples and in each seed.
- **Other checks.**
  - Confident vs weak holds within both Easy and Challenge questions.
  - Easy > Challenge in every run at m ≤ 0.9.
  - The forward-KL stuck shares are verified.
- **N4's registration.** PREREG_N4 was committed at 18:30 and amended at 18:39, before the job list (18:51). No
  prediction was reworded.

### Narrower wording to adopt

1. "On held-out questions the skew moves probability to A; mass on the wrong B-D letters falls (0.30 → 0.02-0.03
   under GRPO at m = 0.9). GRPO shifts further toward A than supervised training on the same labels. At equal
   A-rate the minority success is similar, so on held-out questions we see a stronger label prior under RL, not a
   loss of knowledge."
2. "K7 (post hoc, written after the N4 tables were seen): the start success at which half the minority training
   questions end stuck rises 0.12 → 0.36 → 0.88 (bootstrap intervals 0.09-0.16, 0.30-0.41, 0.82-0.92)." Count O/K
   as 9 of 12 registered, with K7 descriptive.
3. "Under GRPO, rewarded minority training questions can get stuck at zero, where they receive no gradient.
   Balanced GRPO already traps 13-15%, mostly questions that started near zero. Compared with balanced GRPO at the
   same start success, the skew adds 6-11, 16-20 and 36-48 points at m = 0.5, 0.7 and 0.9. Supervised training
   cannot get stuck by construction, so it is a reference, not a control."

## B. The verifier (N6 and the verifier arms of R/D)

### Verdict

The numbers are right: `analyze_n6.py` and `analyze_rd.py` reproduce `n6.md` and `rd.md` byte for byte. The
contrast between supervised training and GRPO at m = 0.95 and 0.99 is solid. The "exact fixed point" holds; it is
not a switch that failed to apply.

Four readings go further than the data. None of them reverses a headline:

1. "RL protects up to 90%" ignores a late collapse in that same run.
2. The variant with the reference answer is a number-matching task, not RL Tango's grader.
3. At m = 0.95 the collapse finishes with the gradient exactly zero, so the "cliff" is a race decided around steps
   8-12.
4. The "revived" graders mostly end no better than the untrained model.

### Findings, most damaging first

| # | Claim | What is wrong | Evidence | Severity |
|---|---|---|---|---|
| 1 | "RL protects up to 90% skew" (N6_SUMMARY, LLM_CONSOLIDATED, FINAL_RESULTS, EXPERIMENTS) | The D run at m = 0.9 seed 1 is the N6 run continued (bit-identical at shared steps), and it collapsed after about 960 steps. Between steps 700 and 1000 it had only 2 steps with a nonzero gradient (919, 963), each from a single mixed group. The D runs that "held" got their last nonzero gradient at steps 791, 724 and 1400, so running them to 3,000 steps tests nothing beyond that point. O/K adds that only Adam protects at 90% | `per_step.grad_norm`; held "Yes" 0.965 at step 900, 2.4e-9 at step 1000 | major |
| 2 | "The model has a grading skill"; "the RL Tango failure mode … strongest real-world result" | With `--verifier-ref` the label is exactly "the solution's final number equals the key", and the prompt shows that number. The task is to find the final number and compare. The setting that matches RL Tango (no reference) starts near chance (0.53), so the collapse there destroys a grader that was almost useless already. Whether RL Tango's verifier sees a reference: not verified | `data.py` `reward`/`extract_answer`; `codes.py` `verifier_prompt` | major |
| 3 | A "cliff" between 0.90 and 0.95; "the early dip is universal; the recovery is what RL lacks" | At m = 0.95 the GRPO gradient is exactly zero from step 9-10 in 3/3 seeds, while training "Yes" is still 0.03-0.08 (**checked**: last nonzero gradient at step 9, 9, 8; training "Yes" at step 10 is 0.083, 0.030, 0.025). The fall to about 1e-7 then happens with zero gradient, carried by optimiser state (Adam's momentum; inferred). At m = 0.9 the lows were similar (0.09-0.11), but minority items kept producing mixed groups. With 3 seeds per side this is a race, not a sharp threshold | per-step gradient norms, training "Yes" | major |
| 4 | R: "guided groups restore a working grader 3/3 (0.83-0.90)"; "dose 0.1 2/3"; "KL to start, majority dropping to 0.85-0.89" | The base model's balanced accuracy is 0.845 ("Yes" recall 0.945). After revival, "Yes" recall is 0.67-0.79 under guided groups and 0.49-0.76 under the dose, with "No" at 1.000. 3 of 6 guided/dose runs end below the untrained model. "Dose 2/3" is a threshold artefact: the third run ended at 0.489. KL to the start gives the best grader (0.91-0.93); its 0.85-0.89 is mean confidence on "No", while "No" *accuracy* is 0.98-0.995. All 10 training "Yes" items end memorised | `log[*].held.*.below_half`, per-prompt values | major |
| 5 | "Two reweighted runs recovered then collapsed late, at steps 100-200"; D: "α = 1 seeds 1-2 held to 3,000" | There were three such runs, falling between steps 50 and 350: α = 0.5 at m = 0.99 seed 2 was 0.96 at step 300 and 6e-7 at 350. D α = 1 seed 1 dipped to 0.045 at step 1100 and recovered; the fixed marks in the table hide this | held "Yes" series; `grad_norm` | moderate |
| 6 | "Exact fixed point" | **Holds.** Every step after the switch in control, balance, α = 1 and pass@4 has gradient norm 0.0 and mixed share 0 (12 runs), and the switch records show it applied. Caveat: the *protected* state is an equally exact zero-gradient state. The small movement in the KL-to-switch arm is a small nonzero gradient (cause unverified) | `switch`, `per_step` | minor |
| 7 | Numbers and wording | (i) "c at start 1.17-1.26 at every m": m = 0.99 seed 1 is 0.957. (ii) "1e-6 to 3e-5 by step 10" should be 6.5e-7 to 2.5e-5. (iii) P6 mean "3e-7" should be 3.5e-7. (iv) α = 1 "9e-7 by step 200" was 2.2e-6 at 200 and 9e-7 at 300. (v) "0.01-0.09" should be 0.011-0.095. (vi) "Every run dips": m = 0.5 seed 0 dips only 0.855 → 0.84. (vii) RD calls α = 1 seed 0's collapse "early" while N6 calls it "late". (viii) "After thousands of protected steps" is about 900 on the verifier. (ix) PREREG_RD's wording on α = 1 is garbled. (x) m = 0.99 has only 10 "Yes" training items | recomputed | minor |

### What held up

- **Reproduction.** Both tables reproduce exactly.
- **Data split.**
  - Counts are [round(1000m), rest], with "No" = wrong; m applies to training only (test is 200/200 in every run).
  - Train and test share no problem ids and contain no duplicate problems (near-duplicates not checked).
  - The test set is identical across m and arms within a seed.
- **Balanced accuracy.** With two labels, p > 0.5 is the argmax, and there are no ties.
- **Pre-registration timing.**
  - PREREG_N6 was committed at 20:41; the first result is from 20:56.
  - PREREG_RD was committed at 23:34; the first result is from 23:36.
  - Neither was edited afterwards.
- **Supervised training.** It never has a zero gradient, and it recovers in 6/6 runs.
- **Verifier no-signal arms.** "15/15 absorbed" is exact.

### Narrower wording to adopt

1. "With the reference answer and Adam, GRPO kept the grader working at m ≤ 0.9 for 500 steps (3/3). Continued to
   3,000 steps, one of three m = 0.9 runs collapsed after about 960 steps, triggered by two isolated gradient
   steps; the two that held had stopped receiving any gradient after steps 724-791. Under SGD and Lion the m = 0.9
   grader collapsed in all runs."
2. "With the reference answer, grading reduces to checking whether the solution's final number matches the key: an
   answer-matching grader, closer to reference-based answer checkers than to RL Tango's reference-free verifier.
   Without the reference, the 0.5B grader is near chance (0.53), and GRPO collapses it at m = 0.9 while supervised
   training keeps 0.55-0.59."
3. "At m = 0.95 the GRPO gradient became exactly zero by step 10 in all seeds, while training 'Yes' was still
   0.03-0.08; the fall to about 1e-7 happened with no gradient, most likely carried by Adam's momentum. At m = 0.9
   the lows were similar but minority items kept supplying signal. With 3 seeds per side the change between 0.9
   and 0.95 is a race decided in the first dozen steps, not a sharp threshold."
4. "After the collapse, guided groups, a 0.1 supervised dose and KL to the pre-RL model brought 'Yes' back (≥ 0.5
   at step 600 in 3/3, 2/3 (third 0.49) and 3/3). Guided and dose graders reach balanced accuracy 0.74-0.90, around
   the untrained model's 0.85, and miss 21-51% of correct solutions; KL to the start gives the best grader
   (0.91-0.93)."

## C. Codes revival, optimisers, knowledge dose

Muon is reviewed in its own summary.

### Verdict

The numbers hold, but several readings don't. `rd.md` and `ok.md` regenerate byte-identical, and every count
rechecked matches (23/24, 32/33, 20/21, 60/60, 9/9, 15/15, 45/54, 0 monotonicity violations). The switch logic is
correct. Five readings go beyond the data:

1. **Optimisers on the verifier.** "Adam is what made 90% safe" is confounded by step size.
2. **Depth.** "Depth spans 22 orders of magnitude" mostly measures step size, and Lion's drift with zero gradient.
3. **Late collapse.** It is an Adam event after thousands of zero-gradient steps. It is not evidence that only
   levers with an ongoing anchor protect.
4. **Revival.** "Cannot rescue an absorbed minority" is untestable in 1,200 steps at p ≈ 1e-7.
5. **The 99% cell of K.** "99% needs more than 40 warm steps" is confounded by the warm start memorising only 10
   minority codes.

### Findings, most damaging first

| # | Claim | What is wrong | Evidence | Severity |
|---|---|---|---|---|
| 1 | "On the verifier, Adam is what made 90% safe"; "only Adam keeps it working" | Learning rates were not matched on the verifier. Optimisers that match Adam's speed split: Adam with ε = 1e-3 protects 2/3, Lion 0/3. Only one SGD rate was run | **Checked:** steps until the majority reaches 0.99 at m = 0.9: Adam 6/5/7, Adam ε 7/6/7, Lion 6/4/6, SGD 1/1/1, momentum SGD 2/2/2. Held "Yes" at step 2: about 0.73 under Adam, 0.00 under SGD. Repeats v6 finding 3 | major |
| 2 | "Depth spans 22 orders of magnitude"; Lion "to the edge of floating point" | Depth is set by step size: SGD's depth is fixed by its first step (the pilot at 1e-3 gave 5e-18). Lion moves on the sign of stale momentum while the gradient is zero (8 nonzero-gradient steps in 3,000). 1e-28 is far from float underflow. The row for momentum SGD is also wrong | Lion m = 0.8 seed 1: log10 minority −5.8 at step 20, −28 at step 1,750, −15 at step 3,000. Momentum SGD lows span 5.8e-10 to 1.2e-5, not "1e-8 to 1e-10" | major |
| 3 | RD verdict 4: "protection from a term that keeps supplying a gradient held; the arm without an ongoing anchor failed late" | pass@4 and resets supply essentially no gradient after step 1,000 (median norm 0 and 5e-6). Warm start and class weights have no anchor and held 6/6. The single late collapse followed isolated gradient events after about 5,200 zero-gradient steps, when Adam's second moment had decayed: an Adam step after sparse gradients (v6 finding 4). Similar bursts in other runs did no harm | Reverse KL off, seed 2: gradient events at steps 6600, 6725, 6944 (norm 56) and 6951 (norm 160), then 1e-13 and zero gradient for good. Warm 0.9 seed 2 (norms 92-110 at steps 3660-3664) and class weights seed 2 (norms up to 670) survived. Saturated arms have a nonzero gradient in 0.1-0.3% of steps | major |
| 4 | "Nothing else revives it"; "rebalancing can rescue a minority that is low but not absorbed" | At 1e-7 the no-signal arms received *no update at all*, so the test cannot separate "cannot" from "too slow". 2e-5 counts as absorbed under the registered 1e-3 definition. In seeds 0 and 2, the five no-signal arms are one identical zero-update replay, so 32/33 overstates the independent evidence | 0 nonzero-gradient steps after the switch (seeds 0, 2). Expected correct minority samples over 1,200 steps with balanced batches: 32 × 8 × 1e-7 × 1,200 ≈ 0.03. Seed 1 revived through a chain of 27 single-sample events | major |
| 5 | K: warm steps needed "rise 20/30/40/40/>40"; "the knowledge measure at 99% is noisy" | At m = 0.99 the warm start sees only 10 minority codes and memorises them, so held-out knowledge falls systematically; this is not noise. Measured in knowledge rather than steps, the bar does not clearly rise with skew | **Checked:** m = 0.99 seed 1, held-out knowledge for w = 0-40: 0.26, 0.40, 0.33, 0.27, 0.19, 0.14, 0.14. The highest knowledge among absorbed runs is 0.67-0.70 at every m. A single bar of 0.72 classifies 46/54, against 45/54 for N5's bars that rise with m | major (99% cell, "rises with skew") |
| 6 | O "60/60 absorbed, 0 recover"; D "prevent over 10× longer" | After the fall these runs barely update, so a long horizon adds little (v6 finding 1) | Adam m = 0.8 seed 0: 11 nonzero-gradient steps in 3,000; Lion 8 | moderate |
| 7 | K verifier "2/3 protected after 5 warm steps" | One of the two is a weak grader. Outcomes per seed are not monotone in w | m = 0.95, w = 5, seed 2 ends at "Yes" 0.23 (balanced accuracy 0.61). Seed 2 is protected at w = 5 but absorbed at w = 10 | minor |
| 8 | "Adam ε fell to 6e-5 and came back to 0.93" | The recovered run is seed 1, which fell to 8.1e-5 | raw logs | minor |
| 9 | "Momentum SGD deeper than Adam at the matched rate, 3/3" | Seed 1 is a tie | 4.5e-8 vs 4.7e-8 | minor |
| 10 | "Fell to 2.5e-4 at step 300 under plain GRPO" | Evaluation every 100 steps cannot place the fall after step 250, when KL was switched off | 0.63 at step 200 | minor |
| 11 | Provenance | `codes.py` changed during the rd sweep (verifier warm-start micro-batching, the skip logic), and ok2 ran at a later commit. The raw configs do not record the commit. PREREG_OK was committed 9 minutes after the verifier pilot launched; its disclosed values match. Predictions 1 and 6 were all but known from the pilots | git log | minor |
| 12 | Loader | `analyze_ok.py` loaded N6 after ok, so the rows with the same name came from N6 (values differ in the 2nd digit). **Fixed** below | — | minor |

### What held up

- **Tables and counts.** Every table and count regenerates. ok/ok2 hold 213 unique runs.
- **Switches.** Each R run has exactly one switch at step 300, changing only the intended options. Before the
  switch, the codes trajectories are identical to the control.
- **R class weights are truly zero-signal.**
- **D class weights prevent from the start.** At α = 1 and m = 0.95 the effective class share is 0.5, so the arm
  amounts to balanced GRPO.
- **Adam state at the switch** does not explain revival. Gradient norms after the switch are comparable to early
  training, and only 300 steps passed (inferred, since optimiser state was not saved).
- **No numerical failure.** There is no NaN or underflow. Logits are computed in bf16, so log-probabilities are
  quantised by about 0.25-0.5 nats.
- **The N6 Adam baseline** reproduces at the new commit to 2 significant figures, so the older commit is not a
  confound.
- **K monotonicity** holds even per seed.

### Narrower wording to adopt

1. "At the rates we ran, plain and momentum SGD saturate the verifier's majority in 1-2 steps and collapse 'Yes'
   (6/6). Lion, which matches Adam's speed, also collapses (3/3); Adam with ε = 1e-3 protects 2/3. SGD was not run
   at a rate matched to Adam, so the 90% safety is shown for Adam-type updates, not shown to be unique to Adam."
2. "Every optimiser absorbs the minority within the first ~50 steps; how deep it goes depends on step size and, for
   Lion, on drift with zero gradient." Drop "22 orders" and "edge of floating point".
3. "In arms that end saturated (warm start, class weights, reverse KL off), the gradient is exactly zero in ≥ 99.7%
   of steps; 1 of these 9 runs collapsed late, triggered by isolated gradient events after about 5,200
   zero-gradient steps, consistent with an Adam step after sparse gradients. Forward KL, the only lever with a
   gradient at most steps, held 6/6. 'Protected at step N' is not 'protected'."
4. "At p ≈ 1e-7 the no-signal arms received no update in 1,200 steps (expected correct minority samples about
   0.03), so they could not revive within the horizon. With balanced batches, a seed at 2e-5 revived through a
   chain of single correct samples."
5. "At 70-95% skew, the warm steps needed to protect 3/3 rise from 20 to 40. At 99% the warm start on 10 minority
   codes memorises them and held-out knowledge falls, so that cell measures data scarcity as well as dose.
   Measured in held-out knowledge, one bar of about 0.72 classifies as well as N5's bars that rise with skew
   (46 vs 45 of 54)."

## Cross-cutting conclusions (after A, B, C)

1. **Every number reproduces.** No table changes; about 20 small slips are listed above.
2. **The core mechanism survives, stated more exactly:**
   - The skew pushes the minority down early, and RL's sampled advantage then gives exactly zero gradient.
   - From then on nothing moves except through optimiser state.
   - Several "falls" finish with zero gradient, carried by Adam's momentum: the verifier at m = 0.95 (B3) and the
     late collapse (C3).
3. **Claims to drop or narrow:**
   - "Adam-specific" (C1);
   - "22 orders of magnitude" (C2);
   - "ongoing anchor" as the reason for prevention (C3);
   - "cannot revive" (C4, now "no update within the horizon");
   - "more damage than supervised" on held-out questions (A1: a stronger prior);
   - "safe up to 90%" (B1);
   - "grading skill" (B2: answer matching);
   - "revived grader" quality (B4);
   - the 99% cell of K (C5);
   - K7's registration status (A2).
4. **Open items that G answers tonight:**
   - G2 tests A1 per prompt.
   - G4 tests C3 with 9 seeds, and its gradient logs show whether new late collapses are also sparse-gradient
     events.
