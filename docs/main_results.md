# Main results (for our version of the final report)

Written 2026-12-15. Every result we can use, in the order the report should tell them, with its status, its numbers
and where it comes from. Nothing here is new: the numbers are copied from `analysis/FINAL_RESULTS.md` (the audited
version on branch `md-audit-vermillion`, 2026-12-15) and the summaries it cites. Where this file and a summary
disagree, the summary wins.

**Where the files are.** The toy results and LLM batches N1–N2 are on `main`. The later LLM batches (N3–N6, G, L, B,
P, R/D, O/K) and `analysis/LIMITATIONS.md` are only on branch `vermillion`, which is not merged into `main`; those
sources are marked *(vermillion)*. Suites M and S were still running on 2026-12-15 and are not included.

**Status labels.**
- **Confirmatory:** pre-registered as a primary test with error control, and passed.
- **Registered, exploratory:** predictions written before the runs, no error control. "x of y hold" is a count, not a test.
- **Derived:** a proof or derivation, with the numerical check named.
- **Post hoc / descriptive:** found or measured after seeing the data.
- **Refuted:** a registered prediction that failed. It stays failed in the report.
- **Known:** already published; we reproduce it.

---

## 0. The plot in one paragraph

GRPO theory, worked out one prompt at a time or with tabular policies, says a prompt's own update can only raise its
success. We tested whether that guarantee survives when prompts share one model. In a synthetic task where every
quantity is exact, it does not: with shared parameters a prompt is moved mostly by the other prompts, and **a
majority answer class pushes a correct minority class to near-zero success**, which is harmful by standard coverage
measures. A two-prompt model says when the fall starts, when it cannot happen (a condition on the data) and when it
lasts. Fixes that work from the start (forward KL, pass@k, long-interval resets) each cost something, and none fully
protects on one yardstick. The same collapse appears in a 0.5B LLM on short-answer tasks where one answer earns the
majority's reward (invented codes, skewed multiple-choice letters, a yes/no grader), while supervised training on the
same labels keeps the minority. Once collapsed, only updates that keep pushing the correct answer at zero success
revive it. On free-form GSM8K, the minority improved instead.

---

## 1. The special cases reproduce (the milestone's corners)

Checks of known results. In the instructor's words, H1 and H2 are "true by definition"; we present them as sanity
checks of the simulator.

| Result | Status | Numbers | Source |
|---|---|---|---|
| The expected update is W_G(p)·∇p at finite G (H1) | Known (Davis & Recht); reproduced | 414 configurations, cosine ≥ 0.989, error at the level of sampling noise | `analysis/base/FINDINGS.md` |
| G moves GRPO's objective from p toward 2 arcsin √p (H2) | Known; reproduced (tabular) | Mixing share λ = 0, 0.015, 0.22, 0.63 at G = 2, 4, 16, 64 (exact values 0, 0.016, 0.23, 0.65) | `analysis/phase_a/A1.md`, `analysis/base/FINDINGS.md` |
| KL resting points at finite G (H4a) | Known (Vojnovic & Yun); reproduced | Median error about 1e-4 over 960 runs | `analysis/base/FINDINGS.md` |
| Two stable KL resting points at G ≥ 16 | Exploratory (extends Mroueh) | Basin boundary at the predicted unstable root; SGD keeps the side it starts on | `analysis/stretch/FINDINGS.md` |
| Fluctuations around the resting point scale with η/β (H4b) | **Refuted** | They scale with η but not as 1/β (pooled slopes 0.40, 0.79) | `analysis/base/FINDINGS.md` |
| The best G depends on difficulty (H5) | Weak | Direction survives with the tie-break fixed (32, 16, 4, 2), many G tie; with a wide step grid the best G is 2 almost everywhere | `analysis/review/a.md`, `analysis/v3a/SUMMARY.md` |

---

## 2. The guarantee holds without sharing and fails with it

| Result | Status | Numbers | Source |
|---|---|---|---|
| Without sharing (tabular), no prompt's success ever decreases | Derived (Lean) + 2,268 runs | 0 decreases | `formal/`, `analysis/base/FINDINGS.md` |
| With sharing, a prompt is moved mostly by the other prompts | Exploratory | 93–97% of each prompt's change comes from other prompts; the full shared drift explains it (R² 0.999) | `analysis/base/FINDINGS.md` |
| One effective step per prompt decides stability (H3, our main hypothesis) | **Refuted** | Best candidate misses by up to 4.7 decades; correlated tasks collapse at η = 0.003 and under the exact (noise-free) update | `analysis/base/FINDINGS.md`, `analysis/review/SUMMARY.md` |

The prompts that collapsed were exactly those whose correct answer was a minority class. That is where the rest of
the project comes from.

---

## 3. Minority collapse in the toy

**Definitions.** Prompts are grouped by their correct answer; class A has share m, the other classes split the rest.
A prompt is *absorbed* when its success falls below 1e-3. "Majority" means the class whose push on the other beats
that class's own pull (R > 1 below), which with similar features is the larger class. Full definition:
`docs/story.md` §5.

| Result | Status | Numbers | Source |
|---|---|---|---|
| Imbalance causes the minority to collapse (P1) | **Confirmatory, twice** | Original tasks: 16/16 cells, Holm p 0.049. Fresh tasks (A1): absorption higher at m = 0.9 than at balance in 20/20 tasks in all 16 cells, Holm p 4.8e-6 | `analysis/v3a/P1_TASK_LEVEL.md`, `analysis/v3o/SUMMARY.md` |
| Supervised training on the same tasks loses nothing | Exploratory | 0 absorbed in all 16 cells | `analysis/v3a/SUMMARY.md` |
| Collapse follows the answer class, not difficulty | Exploratory | Hard majority prompts are never absorbed (M4) | `analysis/v3d/SUMMARY.md` |
| The majority actively pushes the minority down (not starvation) | Exploratory | A majority-only step lowers the minority in every run; the push is 4–17× the minority's own gain (T11) | `analysis/v3d/SUMMARY.md` |
| Removing the majority's harmful component prevents it | Exploratory | Projection prevents collapse in 16/16 | `analysis/v3d/SUMMARY.md` |
| Losing the minority is harmful by published measures | Descriptive, on the confirmatory runs | m = 0.9: the start policy overtakes the trained one at k = 8 in 16/16 cells and 20/20 tasks (pass@64 1.00 → 0.90–0.95); worst-class pass@1 below 1e-3 in 13/16; coverage E[1/p] from 3 to 10^3.9–10^21. The start policy is uniform by construction | `analysis/v3o/HARM.md` |
| Sampling noise is negligible (P2) | **Refuted** | The kick size matters | `analysis/v3a/SUMMARY.md` |
| Early drift predicts which prompts are lost (P3) | **Refuted** | ΔAUC 0.009 against a bar of 0.03 | `analysis/v3b/SUMMARY.md` |

Figures: `figures/out/dose_response.png`, `trajectory.png`, `harm.png`, `push.png`.

---

## 4. Why it happens, when it cannot, whether it lasts

| Result | Status | Numbers | Source |
|---|---|---|---|
| **Odds law:** at the first step the push ratio is R = c·m/(1−m), c from feature-kernel blocks; the minority starts to fall when m > 1/(1+c) | Derived (Lean, 6 theorems) + checks | Median error 0.14% over 1,080 runs, nothing fitted; slope 1.00 in the transformer environment; 4-token answers 320/320 within 5% | `analysis/theory/odds_law.md`, `analysis/v3h/SUMMARY.md`, `analysis/v3n/SUMMARY.md` |
| The first step does not decide the outcome | Exploratory | With junk answers the first push shrinks as 1/(K−1) yet absorption starts at m = 0.6; absorption needs more imbalance than the first decline | `analysis/v3j/SUMMARY.md`, `analysis/v3e/SUMMARY.md` |
| **Two-prompt example:** the collapse survives with two prompt kinds, two answers, two weights | Derived, numerical checks, not registered | Three regimes by the overlap γ at m = 0.9: γ ≤ 0 never falls; 0 < γ ≤ 1 falls and recovers (lowest 0.17 at γ = 0.5, 5e-4 at γ = 0.9); γ > 1 stays down (1e-17 at γ = 1.2 at flow time 1e14). Same under the mean rule and GRPO at G = 2, 8, ∞; sampled GRPO 20/20 below 1e-3 at γ = 1.2 | `analysis/theory/minimal_example.md` |
| **The data condition:** if every pair of prompts' feature differences has non-negative inner product, no prompt's success ever falls (softmax-linear, any rule with non-negative weights) | Derived (three lines; the condition is the instructor's); **Confirmatory** at full size (T30) | 60/60 block-feature tasks at s = 0: the largest fall is exactly 0 to flow time 1e8 | `analysis/theory/minimal_example.md`, `analysis/v3r/SUMMARY.md` |
| Breaking the condition with one shared feature brings collapse back | Registered, exploratory (T30) | m = 0.9: nothing absorbed for s ≤ 2, everything from s = 4; nothing at balance at any s; same under sampled GRPO | `analysis/v3r/SUMMARY.md` |
| **Whether it stays down:** a collapsed state persists only if γ > α/β (1 for GRPO and REINFORCE at any G, k for pass@k, never for supervised training) and the fall is deep enough | Derived for the tail system (SymPy), checked on the exact flow | Late decay matches time^(−γ/α) to three digits; 20/20 flows started on either side of the boundary go the predicted way | `analysis/theory/minimal_example.md` |
| At full size the collapse is mostly a long plateau | Post hoc (task level); per-prompt predictions refuted (T25) | Recovery at flow time 1e2–1e5 for ρ ≤ 0.5, 1e7.5–1e12 for ρ ≥ 0.9 (training runs ~1e3–1e4); none at ρ = 0.95, m = 0.9. γ_min ≥ 1: 3/30 recover; < 1: 51/70 (p 1e-11) | `analysis/v3m/SUMMARY.md` |
| The majority itself cannot fall far (surrogate ratchet) | Derived + check | The share-weighted surrogate never falls; bound on the majority's lowest point holds in every run checked | `analysis/theory/ratchet_check.md` |
| Class-level model of the fall (no fitted parameter) | In-sample: passes. **Held-out: mixed** | Fails depth rank on the P1 grid (0.755) because of large steps; at η ≤ 1, rank 0.988 and threshold right in 15/16 cells | `analysis/theory/fall_results.md` |
| Late sinking rate set by the majority's max-margin direction | Exploratory, replicated | Rank 0.78 (T12), then 0.86 registered (T24); the per-prompt version is refuted (Spearman 0.28 vs 0.8) | `analysis/v3l/SUMMARY.md` |

**Vocabulary and answer length** (the K = 3 objection): more answer classes make collapse easier (T15: absorption
from m ≈ 0.32–0.40 at K = 5); 18 unused tokens delay the competition but make the collapse more complete (T22:
absorbed from m = 0.6); 4-token answers keep it (T26: 98–100% absorbed in 6 of 8 cells). Details: `docs/story.md` §6.

Figures: `figures/out/two_prompt_phase.png`, `t30_condition.png`.

---

## 5. Fixes in the toy

| Result | Status | Numbers | Source |
|---|---|---|---|
| Forward KL to the start policy prevents absorption (β 0.03–0.3) | **Confirmatory** (A2) | 20/20 fresh tasks; 480/480 runs with no minority prompt absorbed at 1e-3 | `analysis/v3o/SUMMARY.md` |
| … but only while the reference still solves the minority | Exploratory | Anchors taken after the fall never restore it (180/180) | `analysis/v3p/SUMMARY.md` |
| pass@4 protects at matched progress, at a speed cost | **Confirmatory** (A3) | Minority 0.28–0.44 against GRPO's 5e-5 to 5e-3; majority slower | `analysis/v3o/SUMMARY.md` |
| A class-balanced warm start (p0 = 0.5) protects at m = 0.7 | **Confirmatory** (A5) | 20/20; absorbed share 0.0003–0.022 | `analysis/v3o/SUMMARY.md` |
| … but not at m = 0.9 | Exploratory | 0.99 (linear), 0.69 (MLP) absorbed | `analysis/v3k/SUMMARY.md` |
| Reverse KL does not help at usual strengths; strong reverse KL caps the majority | Exploratory | β ≤ 0.1: 100% absorbed. β = 1 and 3: majority capped at 0.78 and 0.46 | `analysis/v3g/SUMMARY.md`, `analysis/v3r/SUMMARY.md` |
| KL to the latest policy (resets) shields the minority if each reset is long enough | Registered, exploratory (T31) | Reverse KL β ≥ 1, ≥ 1,000 steps per reset: minority 0.79–0.83, majority 0.99. ≤ 100 steps per reset behaves like plain GRPO | `analysis/v3r/SUMMARY.md` |
| pass@k removes the long-time collapse on our tasks | Registered, exploratory (T32) | Exact flow to 1e14 on 100 tasks: pass@2 and pass@4 recover 100/100 (GRPO 54), including 30/30 with γ_min ≥ 1 (GRPO 3) | `analysis/v3r/SUMMARY.md` |
| … at a cost in pass@1 and majority speed | Registered, exploratory (T33) | At GRPO's 0.99 point pass@1 under pass@k is lower in every pair; switching to pass@8 after a collapse lowers pass@1 while pass@8 rises (20/20) | `analysis/v3r/SUMMARY.md` |
| Group size is not a lever | Exploratory | It cannot change the first step; no protection | `analysis/v3g/SUMMARY.md` |
| **With one knob changed and one yardstick, some lever fully protects** | **Refuted** (T31, registered) | Standard cell, 100,000 steps, 20 fresh tasks: no arm reaches final minority ≥ 0.9 and majority ≥ 0.9 in more than 3 tasks | `analysis/v3r/SUMMARY.md` |
| Every lever has a constructed failure | Derived (two-prompt example) | pass@k fails when γ > k; KL fails if weak (reverse) or taken after the collapse; resets fail if too short | `analysis/theory/minimal_example.md` |

Figure: `figures/out/t31_levers.png`.

---

## 6. A second environment: a small transformer

| Result | Status | Numbers | Source |
|---|---|---|---|
| Li, Pandey & Chen's paper replicates | Replication | Their figure code: 494/494 numbers; our rerun: 130 identical, 193 within 2% | `tools/literature/replication/RESULT.md` |
| Collapse and the odds law carry over | **Confirmatory** (share effect, A4); law exploratory | A4: 20/20 fresh seeds under Adam; law slope 1.00 | `analysis/v3h/SUMMARY.md`, `analysis/v3o/SUMMARY.md` |
| Forward KL prevents it there | Exploratory | All 8 cells at β = 0.3 | `analysis/v3i/SUMMARY.md` |

---

## 7. LLMs (Qwen2.5-0.5B unless stated)

All LLM results are exploratory. Most cells have 3 seeds.

### 7.1 Where it does not happen: GSM8K

| Result | Status | Numbers | Source |
|---|---|---|---|
| GRPO loses training problems (P4) | **Refuted** (registered primary) | 0 of 1,000 lost in both families (Qwen 0.5B, Llama 1B), 3 seeds | `analysis/llm/C1_C5_SUMMARY.md` |
| The minority procedure declines with its share (P5) | **Refuted** (registered primary) | It improves +0.36 to +0.41; trend p 0.0536 | `analysis/llm/C2_SUMMARY.md` |
| Majority-only training raises the minority procedure | Exploratory | +0.25 and +0.26 in all 6 runs | `analysis/llm/C10_SUMMARY.md` |
| A few unseen problems decline; any KL removes them | Exploratory | 8–12 of 300 decline; 14–26 without KL vs 0–4 with β ≥ 0.02; forward ≈ reverse | `analysis/llm/C1_C5_SUMMARY.md`, `C7_C8_SUMMARY.md` |

### 7.2 Where it does: short answers that one choice can win

| Result | Status | Numbers | Source |
|---|---|---|---|
| **Codes (N1):** with confusable prompts (invented words, two invented labels) the minority collapses; supervised keeps it | Registered (7 of 8 hold) | m ≥ 0.8: minority below 1e-3 by step 25 in 54/54 GRPO and exact-update runs, on training and held-out codes; supervised ends at 0.91–1.00; c = 1.00–1.06 | `analysis/llm/N1_SUMMARY.md` |
| Not an artefact of step size, labels or K = 3 (N3) | Registered (5 of 10 hold) | Exact update absorbs at SGD 1e-4, 1e-5, 1e-6 (9/9); swapped labels absorb 3/3; K = 3 with screened labels absorbs both minorities 9/9 at m = 0.5–0.9 | `analysis/llm/N3_SUMMARY.md` *(vermillion)* |
| The threshold is a band (m ≈ 0.6–0.8), and falls near it can recover | Registered (N3) | Absorbed 0/3, 0/3, 1/3, 2/3, 2/3 at m = 0.55–0.8; 11 of 82 falls recovered | `analysis/llm/N3_SUMMARY.md` *(vermillion)* |
| Two parts: an early push that supervised training shares, and a lack of recovery specific to GRPO | Descriptive (N3) | Supervised dips to 5e-4–6e-3 by step 12–15 and is back at 0.84–0.99 by step 100; GRPO has zero gradient on 980–991 of ~990 steps after the fall | `analysis/llm/N3_SUMMARY.md` *(vermillion)* |
| **Multiple choice (N4):** with the correct letter skewed to A, GRPO leaves rewarded minority questions stuck at zero gradient | Registered (5 of 8 hold) | Held-out minority 0.60 → 0.24 at m = 0.9 (supervised 0.43); skew adds 36–48 points of stuck minority questions at m = 0.9 over balanced GRPO; supervised cannot get stuck | `analysis/llm/N4_SUMMARY.md` *(vermillion)* |
| **Grader (N6):** an RL-trained yes/no grader loses the minority verdict at high skew; supervised does not | Registered (7 of 9 hold) | 95% and 99% wrong solutions: "Yes" 0.85 → about 1e-7 (always "No"); supervised keeps 0.62–0.92. 90%: kept at moderate step sizes | `analysis/llm/N6_SUMMARY.md` *(vermillion)* |
| At 1.5B the grader threshold moves up | Registered (B: 5 of 6 hold) | 90% and 95% protected 3/3 (95% was predicted to collapse); 99% collapses 3/3 | `analysis/llm/BIG_SUMMARY.md` *(vermillion)* |
| Not an Adam artefact | Registered (O/K: 9 of 12) | SGD, momentum SGD, Adam, Adam ε 1e-3, Lion and Muon all absorb the codes minority (72/72) | `analysis/llm/OK_SUMMARY.md`, `MUON_SUMMARY.md` *(vermillion)* |
| A first-step measure at the start of RL predicts which runs collapse | **No** (N5; registered that it would not) | R > 1 in all 35 runs, including the 18 protected; what decides it is the minority success reached early | `analysis/llm/N5_SUMMARY.md` *(vermillion)* |
| Harm follows the minority | Descriptive (N1, N2) | m = 0.95: pass@1 0.51 → 0.95 but pass@64 0.999 → 0.950; start model wins from k = 16; arms that keep the minority show no crossover | `analysis/llm/n1_harm.md`, `n2_harm.md` |

### 7.3 Fixes in the LLM: prevention and revival

| Result | Status | Numbers | Source |
|---|---|---|---|
| The toy's levers carry over (N2) | Registered (4 of 8 hold) | Forward KL protects at β 0.03–1 (0/24 absorbed); reverse KL ≤ 0.1 absorbs 12/12; pass@4 keeps 0.92–0.98 and slows the majority; resets every 250 steps (m = 0.95) end with both classes at 1.00 | `analysis/llm/N2_SUMMARY.md` |
| A supervised warm start can protect (unlike the toy) | Exploratory | Warm start to 0.9 keeps the minority 3/3 at m = 0.95; over 3,000 steps 0.9 and 0.99 protect 5/6 | `analysis/llm/N2_SUMMARY.md`, `N3_SUMMARY.md` |
| KL is needed only early | Registered (N3) | Reverse KL β = 1 switched off after 250 steps: both classes ≥ 0.9 in 6/6 | `analysis/llm/N3_SUMMARY.md` *(vermillion)* |
| Prevention from step 0 with levers that keep a push at zero success | Registered (P: 6 of 6) | Codes 95%: guided groups and supervised dose 0.1 keep the minority 5/5 (GRPO 0/5); grader 95% and 99%: guided, dose and KL 0.1 each protect 3/3 | `analysis/llm/PREV_SUMMARY.md` *(vermillion)* |
| **Revival after a collapse needs a push that does not vanish at zero success** | Registered (R/D: 9 of 12 hold) | KL to the pre-RL model, supervised dose 0.1–1 or guided groups revive 23/24 runs; balanced batches, G = 64, class weights, KL to the collapsed model and pass@4 get no update within 1,200 steps (1/33 revive overall); NSR-type rules stay absorbed 18/18 | `analysis/llm/RD_SUMMARY.md` *(vermillion)* |
| Published methods re-created (suite L) | Registered (8 of 14 hold) | GCPO-style guided groups revive 8/8; DAPO protects the 95% grader 3/3 but collapses the codes 3/3; RL Tango's weights protect the grader 5/5; every G from 4 to 32 collapses (40/40) | `analysis/llm/LIT_SUMMARY.md` *(vermillion)* |
| On multiple choice, a non-vanishing push un-sticks questions; class weights give the best held-out minority but leave some stuck | Registered (G: 7 of 14 hold) | m = 0.9: stuck 50–62% under GRPO; 0 with supervised dose or guided groups; 0.12–0.19 with class weights | `analysis/llm/G_SUMMARY.md` *(vermillion)* |

**The prevention/revival distinction in one line:** many fixes prevent the collapse when used from the start, but
after it the collapsed state has exactly zero gradient, so only a push on the correct answer that does not shrink with
that answer's probability can bring it back.

---

## 8. What is known and what is ours

| Known (cite) | Ours (the measurements) |
|---|---|
| The identity and finite-G surrogate (Davis & Recht) | Exact tests of the special cases on one controlled task, up a sharing ladder |
| KL fixed points (Vojnovic & Yun) | Two stable KL points at large G; the η/β fluctuation claim refuted |
| Interference through shared parameters, winner-take-all (Schaul et al. 2019, "ray interference") | Majority share as a controlled, confirmed cause of collapse of a *correct* minority; GRPO compared with supervised training on the same labels |
| The vanishing softmax gradient, lock-in (Razin et al. 2024; Mei et al.) | The first-step odds law R = c·m/(1−m) with the kernel correction c |
| The kernel ⟨∇p_x, ∇p_x′⟩, "prompt interference", pass@k vs pass@1 (Barakat et al. 2026) | The full-size test of the non-negative-interaction condition (T30); the permanence threshold γ > α/β and pass@k failing when γ > k |
| Reference resets (Huang et al. 2026) | The levers on one yardstick (T31); the prevention vs revival grid; the six-optimiser study |
| The non-negative-interaction condition (the instructor, unpublished) | The harm measures; the skew sweeps and the grader threshold |
| Grader collapse and class reweighting (RL Tango, 2505.15034); push-down of wrong answers (Li, Pandey & Chen 2026) | |

**Still to read before citing:** Fan et al. (2601.15609, "semantic coupling"), the closest prior work on cross-prompt
effects.

---

## 9. What not to claim

- The mechanism is new. (It is ray interference plus a vanishing softmax gradient; ours are the measurements.)
- The fall is explained. (The fall model holds out of sample only at small steps.)
- Collapse is permanent. (Toy: mostly a long plateau; permanent only for large overlap. LLM: 11 of 82 falls recovered near the band.)
- A sharp threshold. (In the LLM it is a band, m ≈ 0.6–0.8, and it moves up with model size.)
- The fall is specific to RL. (Supervised training also dips early; only the lack of recovery is RL-specific.)
- LLMs are immune, or LLMs collapse on real tasks. (Short-answer tasks with one winning choice collapse; GSM8K did not.)
- Forward KL / resets / pass@k fix it. (Each has a cost and a failure case; none passes T31.)
- The odds law is confirmed in the LLM. (With two labels the first-step match is close to guaranteed.)
- "With finite groups" as part of the cause. (It happens at G = ∞ too.)
- The start policy beats the trained one at k = 8 in general. (The start policy is uniform by construction.)
- The two-prompt example is new. (The instructor's paper may contain a similar counterexample; ask him.)

---

## 10. Main limitations

From `analysis/LIMITATIONS.md` *(vermillion)*:
1. **Only shortcut-answer tasks collapse.** Every LLM collapse is a 2–4 label choice with no generated reasoning,
   where one answer earns the majority's reward. We say nothing about chain-of-thought RL.
2. **Small models.** Almost all LLM results are one 0.5B model; at 1.5B the 95% grader is protected.
3. **The skew is imposed.** We set the 80–99% imbalances; the grader is the closest natural case.
4. **Thin LLM statistics.** Mostly 3 seeds, few intervals, no correction across about 95 predictions; rerunning a
   seed moves results by up to 0.03.
5. **Known confounds:** no gradient clipping in the LLM code; the warm-start pool shrinks with skew; the seed picks
   the label words; GRPO and supervised training are not matched on step size or progress.

---

## 11. Open before writing

- Merge `vermillion` (or `md-audit-vermillion`) into `main`, so every source above is on one branch.
- Suites M (Dr. GRPO, batch baseline, entropy bonus) and S (a cyber-request filter) were still running on 2026-12-15.
- Ankush's draft (`report/ankush.md`, `report/latex/report.pdf`) frames the report around skewed graders and
  prevention vs revival; our version starts from the per-prompt guarantee and the sharing ladder (`docs/story.md`).
  Both use the same results above.
