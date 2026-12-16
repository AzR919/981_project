# Final report: outline

> **Superseded (2026-12-15):** the report itself is now `report/ankush.md` and `report/appendix.md` on `main`. This outline is kept as the 2026-11-29 record; its statements (for example "Two small LLMs show no collapse" and the pending A1–A5 items) predate N1–N6 and v3o.

Written 2026-11-29 as a support document for writing the final report. It does not replace any write-up: every
number below is quoted from the file named next to it, and `analysis/FINAL_RESULTS.md` is the index of truth.

**Paths** are those on `main` as of `3a16f5d`. Draft PR #24 (branch `mainv2`) may move the post-milestone analysis
under `extra/`; if it merges, these paths need updating.

**Status labels used below**

| Label | Meaning |
|---|---|
| Reg-held (conf.) | Registered as a confirmatory test, with error control, and held |
| Reg-held | Registered prediction in an exploratory batch, and held |
| Reg-failed | Registered prediction that failed. It stays failed in the report |
| Known | Replication of published work; a validation, not a contribution |
| Proof | A derivation; where it is checked numerically, the check is named |
| Post hoc | Stated or found after the data were seen (this includes every number of the two-prompt example) |
| Exploratory | Labelled exploratory in `FINAL_RESULTS.md`, or descriptive with no pass rule |

---

## 1. The argument in one paragraph

The milestone asked whether the per-prompt theory of GRPO predicts what training does in a toy where p and ∇p are
exact. That theory rests on one identity, E[ĝ] = W_G(p)∇p. Its per-prompt consequences hold: the identity at finite G
(H1), the move of the objective toward 2 arcsin √p as G grows (H2) and the finite-G KL resting points (H4). All three
are published (Davis & Recht; Vojnovic & Yun), so the report presents them as validations. The one prediction that
was the project's own failed: H3, that a single effective step decides stability. What replaced it is the main
finding. With parameters shared across prompts, a majority answer class pushes a correct minority class to p ≈ 0
(absorption). This is confirmatory on fresh tasks, and harmful by published measures: the start policy overtakes
the trained one at pass@8, the worst class ends below 1e-3 and coverage grows by orders of magnitude. The collapse
survives every simplification down to a two-prompt, two-answer, two-weight example. It is absent exactly when the
instructor's non-negative-interaction condition holds. It stays down when the overlap γ exceeds α/β, the ratio of how
fast the majority's push and the minority's pull fade. With one knob changed in a standard cell, no lever meets the
registered bar. Reference resets and pass@k keep the minority near 0.6–0.8, at a cost in majority speed and pass@1,
and every lever has a constructed failure. Two small LLMs show no collapse; there, a KL penalty removes small
held-out declines.

---

## 2. Format and weights

- **Format:** NeurIPS style, as the milestone (`latex/milestone.tex`, `latex/neurips_2022.sty`). The report
  continues the milestone: it states H1–H5 as promised, says what happened to each, then follows the main finding.
- **Page limit:** not known; see open question Q1. The weights below are shares of the main text, not pages.
- **Main body:** the toy work. The LLM work gets one short section (with the transformer environment).

| # | Section | Share of main text |
|---|---|---|
| 1 | Introduction | 8% |
| 2 | Setting, the identity, and H1, H2, H4, H5 | 10% |
| 3 | H3 as planned, and why it failed | 8% |
| 4 | Minority collapse at full size, and why it is harmful | 12% |
| 5 | What the collapse needs: the ladder down to two prompts | 24% |
| 6 | Prevention with one knob changed | 14% |
| 7 | pass@k over long times and on pass@1 | 8% |
| 8 | Beyond the toy: a small transformer and two small LLMs | 6% |
| 9 | Related work: what is known and what is ours | 5% |
| 10 | Limitations and conclusion | 5% |

**Order, against the suggested spine.** The suggested spine was: the ladder, the harm measures, T31, pass@k, the LLM
section. This outline keeps that order, with one change: the harm measures come before the ladder, in section 4,
next to A1. Three reasons:
1. The harm measures are computed on the A1, A2 and A3 runs themselves (`analysis/v3o/HARM.md`, "Runs").
2. The ladder's first row is A1 ("nothing removed: still collapses", `analysis/theory/minimal_example.md`, section 6).
3. `HARM.md` opens by saying that absorption alone does not show harm, because collapsing onto the correct answer is
   the goal of RL with a verifier. The reader needs that answered before the long mechanism section.

If the team prefers the original spine, sections 4.2 and 5 swap with no other change (Q6).

**How the instructor's feedback of 2026-11-26 is answered** (`docs/EXPERIMENTS.md`, section 8):

| Request | Where | Source |
|---|---|---|
| A stylized minimal example | Section 5 (two-prompt example; the ladder) | `analysis/theory/minimal_example.md` |
| His non-negative-interaction condition | Section 5.2; credited to him, not presented as ours | same, section 1; T30 in `analysis/v3r/SUMMARY.md` |
| KL to the latest policy (reference resets, Huang et al.) | Section 6 | T31 in `analysis/v3r/SUMMARY.md` |
| pass@k training measured on pass@1 (Barakat et al.) | Section 7 | T32, T33 in `analysis/v3r/SUMMARY.md` |
| Few, systematic experiments | One standard cell and one knob at a time (T31); everything else to the appendix or cut | `analysis/v3r/SUMMARY.md` |

---

## 3. Section by section

### Section 1. Introduction (8%)

**Purpose.** RLVR and GRPO; the per-prompt theory (Mroueh; Suk & Duan; Thrampoulidis et al.) and the identity that
links them; the question; the answer in brief; what is known and what is ours.

**Claims.** No new claims. The contribution list must match section 9 and `FINAL_RESULTS.md`, section 7, "What not
to claim". In particular:
- H1, H2 and the H4 fixed points are validations.
- The non-negative-interaction condition is the instructor's.
- The kernel κ and "prompt interference" are Barakat et al.'s.
- Reference resets are Huang et al.'s.
- Whether the two-prompt example may be claimed is open (Q4).

### Section 2. Setting, the identity, and H1, H2, H4, H5 (10%)

**Purpose.** Define the toy (feature-vector prompts, K answer tokens, L positions, the reward, the sharing levels,
exact and sampled updates), the advantage rules and W_G. **Define "advantage gap" explicitly:** Jia et al. use the
term for a different quantity (`analysis/review/a.md`, section 3). Then give the fate of the milestone hypotheses
other than H3.

| Claim | Status | Key numbers | Source |
|---|---|---|---|
| H1: E[ĝ] = W_G(p)∇p at finite G | Known (Davis & Recht prove it at finite G) | 414 configurations, vector test, cosine ≥ 0.989 | `analysis/FINAL_RESULTS.md` §1; `analysis/base/FINDINGS.md` |
| H1, calibrated tight test | Known | No \|b∥/SE\| > 3.9; pooled bias ≤ 1e-4 per rule | `analysis/review/a.md` (H1a row), `analysis/stretch/FINDINGS.md` |
| H1b: rules whose W_G differ by a constant match after rescaling | Only the trivial case checked | Mean against RLOO holds by construction; GRPO = RLOO at G = 2 observed, with 5.1% of 648 pairs diverging (chaotically) at η ≥ 0.1 | `analysis/review/a.md` (H1b row, item 8) |
| H2: G moves the objective from p toward 2 arcsin √p | Known (Davis & Recht §6, Fig. 3); reproduced, tabular | Mixing share λ = 0, 0.23, 0.63, 0.89 at G = 2, 4, 16, 64 (**disputed number**, see contradiction C1) | `analysis/FINAL_RESULTS.md` §1; `analysis/review/a.md` |
| H2 with sharing: a prompt's own W_G no longer sets its progress | Exploratory (a new measurement in Barakat et al.'s terms) | 93–97% of each prompt's change comes from other prompts | `analysis/FINAL_RESULTS.md` §1; `analysis/review/c.md` row 7 |
| H4(a): SGD with KL settles at the finite-G fixed point | Known (Vojnovic & Yun, Eq. 11) | Median error about 1e-4 (960 runs). State the denominator: 104 of 960 runs from p_ref = 0.01 had not converged. The G → ∞ root is missed by a median 0.076 at G = 2 | `analysis/FINAL_RESULTS.md` §1; `analysis/review/a.md` (H4 row) |
| H4(b): fluctuations scale with η/β | Reg-failed (in the plan, not in the milestone text) | They scale with η but not as 1/β; pooled slopes 0.40, 0.79 | `analysis/FINAL_RESULTS.md` §1; `analysis/base/FINDINGS.md` |
| H4 stretch: two stable KL states at G ≥ 16 | Exploratory (extends Mroueh, who notes non-unique fixed points at G → ∞) | Basin boundary at the predicted unstable root. Without noise the update never switches basin (99 of 99 runs) | `analysis/stretch/FINDINGS.md`; T8 in `analysis/v3a/SUMMARY.md` |
| H5: the best G depends on difficulty | Weak. Registered pass on the original table, but that table was a tie-break artefact. With the smallest tied G, the best G still falls with p₀ (32, 16, 4, 2). The many ties mean G matters little. **Conflicts with the T4 rerun** (contradiction C2) | Ties at 32,000 samples for G = 32–128 (p₀ = 0.01) and at 6,400 for every G at p₀ = 0.3 | `analysis/FINAL_RESULTS.md` §1; `analysis/review/a.md` item 4 |
| φ = 1 − p^G − (1 − p)^G, the share of informative groups | Known (He et al., App. F) | Measured over predicted 1.000–1.001 | `analysis/review/a.md` (S3 row) |
| Milestone side promise: Heckel weights as a test of the mechanism (T9) | Exploratory; prediction too strong | Minority collapse 0.10 → 0.06 at η = 0.1, no effect at η = 1; absorption doubles with big steps | `docs/EXPERIMENTS.md` (T9 row) |

Suggested length: one table (milestone hypothesis, what happened, status) plus one paragraph each for H2 with sharing
and H4. H1 and the H4 basins can go to the appendix.

### Section 3. H3 as planned, and why it failed (8%)

**Purpose.** State H3 as registered in the milestone, report it as failed, and show what the failure pointed to.
Keep the original and the restated H3 apart (`docs/Azaan.md`, "Original H3 and restated H3").

| Claim | Status | Key numbers | Source |
|---|---|---|---|
| H3(a): one effective step ηW_G(p)p(1−p)/B plus interference decides stability | **Reg-failed** | 13,608 runs. The best candidate is s̄ alone, and the levels still miss by up to 4.69 decades (2.38 with L ≤ 2). Correlated tasks collapse at η = 0.003 and at a fixed flow time | `analysis/FINAL_RESULTS.md` §1; `analysis/review/a.md` (H3 row); `analysis/base/FINDINGS.md` |
| H3(b): without sharing nothing collapses | Reg-held; also proved (Lean) | 2,268 tabular runs, 0 per-prompt decreases, at every η up to 1000 | `analysis/FINAL_RESULTS.md` §2; `formal/`; `analysis/base/FINDINGS.md` |
| H3(c): initialisation quantities carry L and p₀ | Not supported | The interference candidates (ii)–(iv) do not remove the shifts | `docs/Azaan.md`, H3 section |
| The failure has separate routes: large per-prompt kicks (Suk & Duan's kind) and drift onto the majority answer | Post hoc | The correlated level c09 absorbs about 20% at η = 0.003, flat over 7 decades of η. Every absorbed c09 prompt had a minority answer | `analysis/base/FINDINGS.md` §4b; `analysis/review/SUMMARY.md`; `docs/Azaan.md` |
| Milestone sentence "Suk and Duan's failure shows up as prompts pushed to p ≈ 0 … recovery is slow" | Needs qualifying | At c09 absorption is not a step-size failure; the linear level largely recovers (final over peak absorbed fraction 0.15) | `analysis/review/a.md` (H3-link row) |

Two routes or three: `docs/Azaan.md` and `docs/presentation.md` give two; `analysis/review/a.md` and
`analysis/review/c.md` give three (drift, overshoot, batch noise). See Q7.

### Section 4. Minority collapse at full size, and why it is harmful (12%)

**Purpose.** Establish the phenomenon on the full toy (512 prompts, linear and MLP, SGD and Adam, exact and sampled),
with the confirmatory battery. Then show that losing the minority is a harm and not just collapse onto the right
answer.

**4.1 The phenomenon**

| Claim | Status | Key numbers | Source |
|---|---|---|---|
| Class imbalance makes the minority collapse under shared parameters (P1 / A1) | **Reg-held (conf.), twice** | Original: 16 of 16 cells, Holm p 0.049. Fresh tasks (A1): 20 of 20 tasks in all 16 cells, Holm p 4.8e-6. Per-minority-prompt rate at m = 0.9: 0.37–1.00 (originally 0.54–1.00); at balance at most 0.045 | `analysis/FINAL_RESULTS.md` §2; `analysis/v3a/P1_TASK_LEVEL.md`; `analysis/v3o/SUMMARY.md` |
| The effect is smaller on fresh tasks in three ρ = 0.5 cells | Reported with A1 | Linear Adam 0.37 and 0.41 against 0.54; MLP Adam exact 0.70 against 0.84 | `analysis/v3o/SUMMARY.md`, "A1" |
| Collapse follows the answer class, not difficulty | Exploratory | Hard majority prompts are never absorbed (M4) | `analysis/v3d/SUMMARY.md` |
| The majority actively pushes the minority down | Exploratory | A majority-only step lowers the minority in every run; the push is 4–17 times the minority's own gain (T11) | `analysis/v3d/SUMMARY.md` |
| P2: sampling noise is negligible | **Reg-failed** | The kick size matters | `analysis/v3a/SUMMARY.md` |
| P3: early drift predicts the victims | **Reg-failed** | ΔAUC 0.009 against a bar of 0.03 | `analysis/v3b/SUMMARY.md` |

**4.2 Why it is harmful** (all descriptive, on the confirmatory runs; no p-values)

| Claim | Status | Key numbers | Source |
|---|---|---|---|
| At m = 0.9 the start policy overtakes the trained one at k = 8 | Exploratory (descriptive) | k* = 8 in 16 of 16 cells and 20 of 20 tasks. Trained pass@1 0.90–0.93 against 0.333; pass@8 falls from 0.961 to 0.896–0.941; pass@64 from 1.000 to 0.896–0.951 | `analysis/v3o/HARM.md`, "Reading" |
| Worst-class pass@1 separates the shares; mean pass@1 does not | Exploratory (descriptive) | Worst class below 1e-3 in 13 of 16 cells at m = 0.9; 0.64–1.00 at m = 1/3. Mean pass@1 at m = 0.9 is higher than at 1/3 in 10 of 16 cells | same |
| Coverage collapses | Exploratory (descriptive) | log10 C from 0.48 (C = 3) to 3.9–21 at m = 0.9; 0.1–6.2 at m = 1/3 | same |
| Forward KL and pass@4 keep coverage | Exploratory (descriptive) | Forward KL: log10 C 0.18–0.30, pass@64 0.993–0.996. pass@4: log10 C 0.09–0.11, pass@64 1.000, mean pass@1 0.82–0.85 against GRPO's 0.896 | same |

Caveats the text must carry (`HARM.md`, "Limits"):
- The start policy is uniform by construction, so k* = 8 is not a general number (`FINAL_RESULTS.md` §7).
- p is stored as float32: below 1e-30 the coverage is a lower bound set by the clip.
- k is resolved only to a power of two.

### Section 5. What the collapse needs: the ladder down to two prompts (24%)

**Purpose.** The instructor's stylized example. Remove one ingredient at a time and check that the collapse stays.
Arrive at two prompt kinds, two answers and two weights, where everything is explicit. Then go back up to full size
to test the condition (T30) and the permanence threshold (T25).

**5.0 The ladder (roadmap table)** (`analysis/theory/minimal_example.md`, section 6):

| What is removed | Still collapses? | Status | Source |
|---|---|---|---|
| Nothing (MLP, sampled GRPO, Adam) | yes | Reg-held (conf.) | A1, `analysis/v3o/SUMMARY.md` |
| The nonlinearity (linear policy) | yes | Reg-held (conf.) | A1 |
| Sampling noise (exact expected update) | yes | Reg-held (conf.) | A1; H3 in `analysis/base/FINDINGS.md` |
| The step size (gradient flow) | yes | Exploratory | T25, `analysis/v3m/SUMMARY.md` |
| Finite G (G = ∞) | yes | Post hoc | `minimal_example.md` §3 |
| The standard-deviation normalisation (mean rule) | yes | Exploratory / post hoc | `analysis/v3f/SUMMARY.md`; `minimal_example.md` |
| Everything but two prompt kinds, two answers, two weights | yes | Post hoc | `minimal_example.md` |
| Negative interactions (γ ≤ 0) | no | Proof; Reg-held (conf.) at full size | `minimal_example.md` §1; T30 |
| Sharing (tabular) | no | Proof (Lean) + 2,268 runs | `formal/`; `analysis/base/FINDINGS.md` |

**5.1 Setting.** K = 2 answers. The majority prompt has features a = (1, 0) and share m; the minority prompt has
b = (γ, 0.5), where γ = a·b/|a|² is the overlap. The policy is softmax(Wφ(x)) from W = 0. The rules are the mean rule,
GRPO at G = 2, 8 and ∞, and unbiased pass@k. The example is **not registered**: its numbers were seen while it was
built (`minimal_example.md`, "Status").

**5.2 A sufficient condition: non-negative interactions**

| Claim | Status | Key numbers | Source |
|---|---|---|---|
| If ⟨d(x, y), d(x′, y′)⟩ ≥ 0 for every pair of different prompts, then under the expected-update flow with W ≥ 0 no prompt's success ever decreases (softmax-linear policy) | Proof (three lines; SymPy and 300 random policies). **The condition is the instructor's (unpublished); the kernel κ is Barakat et al.'s (Def. 3.1).** What the note adds: the short proof, the class-label reading, the K = 2 converse | 506 of 506 runs with γ ≤ 0 never fall | `minimal_example.md` §1, "Credit" |
| In the class-label toy the condition requires within-class inner products ≥ 0, and across classes = 0 for K ≥ 3, ≤ 0 for K = 2 | Proof | In the example it reads γ ≤ 0 | same |
| K = 2 converse: with a negative inner product a prompt falls once n′ > \|d_x\|²/\|⟨d_x, d_x′⟩\| | Proof; checked | 12 of 12 cases around the threshold | same |
| At full size (block features, 512 prompts, s = 0) no prompt ever falls | **Reg-held (conf.)** (T30, prediction 1) | 60 of 60 tasks; the largest fall over all prompts and 221 flow times to 1e8 is exactly 0 | `analysis/v3r/SUMMARY.md`, T30 |
| Scope | — | The flow only: not finite steps, not sampling noise, not Adam | `minimal_example.md` §1 |

**5.3 The first step**

| Claim | Status | Key numbers | Source |
|---|---|---|---|
| The minority starts to fall exactly when R = γm/((1 − m)\|b\|²) > 1, the same for every rule | Proof (identity) | Agrees with the exact flow in 3,263 of 3,263 runs with R ≠ 1 | `minimal_example.md` §2 |
| General odds law R = c·m/(1 − m), c from feature-kernel blocks | Proof (Lean, 6 theorems) plus checks | Median error 0.14% (1,080 runs); out of sample in the transformer (slope 1.00) and for 4-token answers (320 of 320 within 5%) | `analysis/FINAL_RESULTS.md` §3; `analysis/theory/odds_law.md`; `analysis/v3h/SUMMARY.md`; `analysis/v3n/SUMMARY.md` |
| The first step does not decide the outcome | Exploratory | Junk answers move the threshold as predicted, but collapse happens from m = 0.6. In the example, R is largest at γ = 0.5, which recovers fastest. In T30, R > 1 from s = 1, but nothing is absorbed until s = 4 | `analysis/v3j/SUMMARY.md`; `minimal_example.md` §3; `analysis/v3r/SUMMARY.md` |

**5.4 Three regimes** (mean rule, G = 8, m = 0.9, exact flow to τ = 1e14)

| Claim | Status | Key numbers | Source |
|---|---|---|---|
| γ ≤ 0: never falls. 0 < γ ≤ 1: falls and recovers. γ > 1 with a deep enough fall: stays down | Post hoc (derivation with numerical checks) | Lowest minority success 10^−0.78 at γ = 0.5 (back at τ = 282), 10^−3.3 at γ = 0.9 (back at 5.3e4), 10^−9.2 at γ = 1.0 (back at 4.2e10), 10^−17.0 at γ = 1.2 (still down at 1e14) | `minimal_example.md` §3 |
| Nothing stays down below m = 0.67, although γ > 1 and R > 1 are possible from m > 5/9 | Post hoc | 71 × 46 grid of (γ, m) | `minimal_example.md` §3; `minimal_example/phase.csv` |
| Neither finite G nor the standard-deviation normalisation is needed | Post hoc | The outcome class is the same under the mean rule and GRPO at G = 2, 8 and ∞ in 36 of 36 cells | `minimal_example.md` §3 |
| Sampled GRPO agrees | Post hoc | γ = 1.2: 20 of 20 seeds below 1e-3 (median final 1.6e-5); γ = 0.5: none (median lowest 0.15) | `minimal_example.md` §3 |

**5.5 Why it stays down**

| Claim | Status | Key numbers | Source |
|---|---|---|---|
| A collapsed branch exists only when γ > α/β; α/β = 1 for REINFORCE, the mean rule and GRPO at any G, k for pass@k, none for supervised learning | Proof for the tail system (SymPy); checked against the exact flow | Late decay matches τ^(−γ/α) to three digits; the separatrix is a straight line in the tail, and 20 of 20 flows started on either side of it go the predicted way | `minimal_example.md` §4; `analysis/FINAL_RESULTS.md` §3 |
| Where a fall from the uniform start lands relative to that line | Computed, not derived | Five runs that are down at 1e14 are predicted to recover later | `minimal_example.md` §4 and "What this does and does not show" |
| At full size, per-prompt permanence predictions (T25) | **Reg-failed** (predictions 1–3) | 48% of 4,403 "never recover" prompts recovered (bar ≤ 5%); 67% of 4,179 (bar ≥ 80%); timing Spearman 0.34 | `analysis/v3m/SUMMARY.md` |
| At full size, γ_min decides it at the task level | Post hoc | γ_min ≥ 1: 3 of 30 tasks recover; < 1: 51 of 70 (p 1e-11). Recovery at 1e2–1e5 for ρ ≤ 0.5 and 1e7.5–1e12 for ρ ≥ 0.9, against ~1e3–1e4 in training; nothing recovers at ρ = 0.95, m = 0.9 | `analysis/v3m/SUMMARY.md`; `analysis/FINAL_RESULTS.md` §3 |
| Late sinking rate set by the majority's ℓ2 max-margin direction (run level) | Exploratory, replicated (pre-registered in T24) | Rank 0.78 (T12), then 0.86 (T24) | `analysis/v3l/SUMMARY.md`; `analysis/theory/late_time.md` |
| Per-prompt late model | Reg-failed | Median Spearman 0.28 against 0.8 | `analysis/v3l/SUMMARY.md` |

Wording rule (`FINAL_RESULTS.md` §7): not "collapse is permanent". It is a plateau whose length grows steeply with
feature similarity, effectively permanent (to 1e14) only where γ_min ≥ 1.

**5.6 Back to full size: breaking the condition (T30)**

| Claim | Status | Key numbers | Source |
|---|---|---|---|
| s = 0, discrete exact runs: nothing absorbed, every class above 0.99 | Reg-held (pred. 2) | 118 of 120 (two misses at 0.985 and 0.990) | `analysis/v3r/SUMMARY.md`, T30 |
| m = 0.9: absorbed share 0 at s = 0 and above it at s = 8 | Reg-held (pred. 3) | 20 of 20 at 0; 20 of 20 above; median 1.00 | same |
| m = 1/3: nothing absorbed at any s | Reg-held (pred. 4) | 24 of 24 cells at 0 | same |
| Sampled GRPO gives the same picture | Reg-held (pred. 5) | 0 at s = 0, 1.00 at s = 8, at both η̃ | same |
| The dose–response is a step, not a ramp | Reported | m = 0.9: median absorbed share 0 for s ≤ 2 and 1 for s ≥ 4; m = 0.7: 0 for s ≤ 4, 1 at s = 8 | same |

Caveat: T30 runs at large s stop earlier in flow time (435 at s = 8 against 6,000 at s = 0). At s = 4 every run ends
absorbed, but the flows are back at 1.00 by 1e8. At s = 8 the flows are still absorbed at 1e8 although γ_min < 1 in
19 of 20 tasks (see Q9).

Optional, appendix only: the class-level theory of the fall. It passes in sample; held out it is mixed (rank 0.755 on
the P1 grid because of large-step runs; 0.988 at η ≤ 1) (`analysis/theory/fall_results.md`). Not "the fall is
explained" (`FINAL_RESULTS.md` §7).

### Section 6. Prevention with one knob changed (14%)

**Purpose.** The instructor's "few, systematic experiments". One standard cell (linear, ρ = 0.9, m = 0.9, exact
update, SGD η = 0.1, 100,000 steps), one yardstick ("protected and learned": final minority ≥ 0.9, final majority
≥ 0.9, no minority prompt absorbed at 1e-2), one knob changed per arm. Then the confirmatory lever tests on fresh
tasks, and a constructed failure for each lever.

**6.1 The one-knob table (T31)**

| Claim | Status | Key numbers | Source |
|---|---|---|---|
| With one knob changed, some lever fully protects | **Reg-failed** (pred. 5: verdict "fails") | Largest c = 3 of 20 tasks, in three cells; all 15 reset cells have c ≤ 4. The registered expectation ("protects" at β ≥ 1, N ≥ 1,000) was wrong | `analysis/v3r/SUMMARY.md`, T31 |
| Resetting every step reproduces plain GRPO | Reg-held (pred. 1, identity) | 60 of 60 runs; largest difference 3.3e-16 | same |
| Plain GRPO loses the minority | Reg-held (pred. 2) | 20 of 20; median final minority 1.3e-6; majority 1.000; pass@1 0.901 | same |
| A fixed reverse KL either fails to protect or caps the majority | Reg-held (pred. 3) | c = 0, 0, 1, 0, 0 at β = 0.03 … 3. β ≤ 0.1: minority 1.6e-6 and 2.7e-6. β = 1 and 3: majority 0.78 and 0.46. Best, β = 0.3: minority 0.80 after falling to 5.8e-4, majority 0.987 | same |
| A fixed forward KL keeps the minority off the floor but never meets the bar | Reg-held (pred. 4) | None absorbed at 1e-3 in 20 of 20 at every β; c = 0 at every β | same |
| Resets need enough steps per reset | Reg-held (pred. 6) | β = 1: final minority 0.79 at N = 1,000 against 1.4e-6 at N = 10, in 20 of 20 tasks. N ≤ 100 collapses like plain GRPO | same |
| Best reset arms (reverse, β ≥ 1, N ≥ 1,000) | Reported | Minority 0.83 (lowest 0.17–0.27), majority 0.993, pass@1 0.977 | same (main table) |
| Unscaled pass@k: minority ≥ 0.5 for k = 2 and 4, majority slower than GRPO | **Reg-failed** (pred. 7, its k = 2 part) | Minority ≥ 0.5 in 15 of 20 (k = 2) and 20 of 20 (k = 4). The majority never reaches 0.99 within 100,000 steps for any k (0.966, 0.894, 0.696 for k = 2, 4, 8) | same |
| Every protecting arm is still rising at step 100,000 | Post hoc | Minority rose by > 0.005 between steps 80,000 and 100,000 in 20 of 20 tasks per arm; so "fails" means "not within 100,000 steps" | same, "Post hoc context" |
| Shield or floor: resets and pass@4/8 never let the minority fall far; fixed anchors let it fall and bring it back | Post hoc | Lowest minority 0.17–0.27 (medians) against 5.8e-4 (reverse β = 0.3) and 4.9e-3 (forward β = 0.03) | same |
| The 0.9 bar was strict for this cell | Post hoc; rough reference only (other tasks and horizon) | Supervised runs on similar tasks (A1) end the minority at 0.754 (0.59–0.81); no task reaches 0.9 | same |
| Robustness rows | Reported | MLP, exact update: fixed forward KL β = 0.1 protected and learned in 20 of 20; reverse β = 0.3 and resets in 8 of 20. Linear, sampled: at most 2 of 20 in every arm | same |

Wording rule (`FINAL_RESULTS.md` §7): not "reference resets fix it". What holds is narrower: with enough steps per
reset they keep the minority near 0.8 and never let it fall far.

**6.2 Confirmatory lever tests on fresh tasks, and their limits**

| Claim | Status | Key numbers | Source |
|---|---|---|---|
| Forward KL to the start policy prevents absorption at 1e-3 (β 0.03–0.3) (A2) | **Reg-held (conf.)** | 20 of 20 tasks; 480 of 480 runs with no minority prompt absorbed at 1e-3; at 1e-2 only 442 of 480 (β = 0.03: 123 of 160). The minority still falls to about 0.02 while the majority is learned | `analysis/v3o/SUMMARY.md`, A2 |
| … but only while the reference still solves the minority (G) | Exploratory (registered prediction held) | Anchors taken after the fall never restore it (180 of 180) | `analysis/v3p/SUMMARY.md` |
| Reverse KL does not help at usual strengths | Exploratory | 100% absorbed at β ≤ 0.1 | `analysis/v3g/SUMMARY.md` |
| pass@4 protects at matched progress, at a speed cost (A3) | **Reg-held (conf.)** | Minority 0.28–0.44 when the majority reaches 0.80, against GRPO's 5e-5 to 5e-3 | `analysis/v3o/SUMMARY.md`, A3 |
| A class-balanced warm start at p0 = 0.5 protects at m = 0.7 (A5) | **Reg-held (conf.)** | 20 of 20; absorbed share 0.0003–0.022 | `analysis/v3o/SUMMARY.md`, A5 |
| … but not at m = 0.9 | Exploratory | 0.99 (linear) and 0.69 (MLP) absorbed | `analysis/v3k/SUMMARY.md` |
| Group size is not a lever | Exploratory | It cannot change the first step; no protection | `analysis/v3g/SUMMARY.md` |
| Projecting out the harmful component prevents collapse | Exploratory | 16 of 16 (needs class labels) | `analysis/v3d/SUMMARY.md` |

**6.3 Every lever has a constructed failure** (two-prompt example; post hoc)

| Lever | Constructed failure | Source |
|---|---|---|
| pass@k | A collapsed state with γ > k stays down (pass@2 from the start at γ = 2.5; pass@4 after a collapse at γ = 5 and 6) | `minimal_example.md` §5 |
| Fixed reverse KL | Weak β_KL (β_KL = 0.03, 0.01 still falling at 1e14), or a reference taken after the collapse (ends at 10^−2.2 to 10^−6.0) | same |
| Fixed forward KL | A reference taken after the collapse: the floor becomes p_ref | same |
| Reference resets | Too few steps per reset (N = 1 is the unregularised run), or β_KL ≤ 0.1 at γ = 1.2 (no threshold up to N = 3,000). N* ∝ 1/β_KL is observed; its constant is unexplained | same |

Appendix only: Adam's per-coordinate normalisation (Reg-failed 4 of 8, post hoc support;
`analysis/v3p/SUMMARY.md`), release tests T12/T18 (`analysis/v3g/SUMMARY.md`).

### Section 7. pass@k over long times and on pass@1 (8%)

**Purpose.** The instructor's pass@k request. Does pass@k remove the long-time collapse? What does it cost on
pass@1? Is Barakat et al.'s pass@k-against-pass@1 trade visible?

| Claim | Status | Key numbers | Source |
|---|---|---|---|
| pass@2 and pass@4 recover the T25 tasks at long times | Reg-held (T32 preds. 1–3) | Exact flow to 1e14: 100 of 100 under both (GRPO: 54), including 30 of 30 with γ_min ≥ 1 (GRPO: 3). Median lowest minority 10^−0.99 (pass@2) and 10^−0.64 (pass@4), against 10^−7.67 | `analysis/v3r/SUMMARY.md`, T32 |
| pass@2 recovers earlier than GRPO | Reg-held **narrowly** (pred. 4), and only under the registered interpolation rule | 49 of 54 (90.7%; bar 90%). On grid points alone 48 earlier, 4 tied, 2 later (88.9%), which would fail. The text must say this | same, Deviation 5 |
| The cost is a slower majority | Reported | Majority at flow time 1e2: 0.999 (GRPO), 0.867 (pass@2), 0.680 (pass@4) | same |
| Why pass@k recovers here: every task has γ_min < 2, so γ ≥ k never occurs | Reading, linked to the tail threshold γ > k | — | same; `minimal_example.md` §5 |
| From a uniform start pass@k slows the majority but never reverses it | **Reg-failed** (T33 pred. 1, both parts) | Sampled: within 0.05 of the peak in only 301 of 600 runs (largest fall 0.41). Exact pass@2: 0 of 20 within 0.02 (largest fall 0.040) | `analysis/v3r/SUMMARY.md`, T33(a) |
| At GRPO's 0.99 point, mean pass@1 under pass@k is lower | Reg-held (pred. 2) | k = 4: 360 of 360 pairs; k = 8: 120 of 120 | same |
| Switching to pass@k after a collapse lowers pass@1 while pass@k rises (the trade Barakat et al. predict) | Reg-held (preds. 4–6) | k = 8: majority falls ≥ 0.05 in 20 of 20 (median 0.48). Ordered 0.089 < 0.31 < 0.48 for k = 2, 4, 8. Mean pass@1 below and pass@8 above the switch value in 20 of 20 | same, T33(b) |
| pass@4 after a collapse rescues the minority | Reg-held (pred. 7) | 20 of 20 above 0.5 (median 0.60); k = 8: 0 of 20. Final majority 0.97, 0.89, 0.70. No switch run is protected and learned | same |
| In the two-prompt example, after a collapse the minority stays down exactly when γ > k | Post hoc | 72 of 72 rows | `minimal_example.md` §5 |

Wording rule (`FINAL_RESULTS.md` §7): not "pass@k prevents collapse" in general. A collapsed state with γ > k stays
down, pass@k slows the majority, and after a collapse pass@8 lowers pass@1.

### Section 8. Beyond the toy: a small transformer and two small LLMs (6%)

**Purpose.** One short section: carry-over to a shared transformer, then the boundary in small LLMs. Every LLM claim
is exploratory (`FINAL_RESULTS.md` §6, §7).

| Claim | Status | Key numbers | Source |
|---|---|---|---|
| Li, Pandey & Chen's paper replicates | Known (replication) | Their figure code: 494 of 494 numbers; our rerun: 130 identical, 193 within 2% | `tools/literature/replication/RESULT.md` |
| The share effect carries over to their transformer (A4) | **Reg-held (conf.)** | 20 of 20 fresh seeds under Adam; mean difference 0.89. At balance about a fifth of each class's prompts are absorbed, so "not when balanced" holds at the class level only | `analysis/v3o/SUMMARY.md`, A4 |
| The first-step law carries over | Exploratory | Slope 1.00 | `analysis/v3h/SUMMARY.md` |
| The share effect also holds under small-step SGD (J) | Exploratory | Class 0 absorbed 0 of 80; minority 80 of 80 at high share, 4 of 40 at balance | `analysis/v3q/SUMMARY_J.md` |
| Forward KL prevents it there | Exploratory | All 8 cells at β = 0.3 | `analysis/v3i/SUMMARY.md` |
| P4: GRPO loses training problems | **Reg-failed** | 0 of 1,000 lost, both models, 3 seeds | `analysis/llm/C1_C5_SUMMARY.md` |
| P5: the minority procedure declines with the share | **Reg-failed** | It improves by +0.36 to +0.41; trend p 0.0536 (number disputed, C4) | `analysis/llm/C2_SUMMARY.md` |
| Majority-only training raises the minority procedure | Exploratory | +0.25 and +0.26 in all 6 runs (number disputed, C5) | `analysis/llm/C10_SUMMARY.md` |
| A few unseen problems decline | Exploratory | 8–12 of 300 decline, 1–5 lost (C1 runs) | `analysis/llm/C1_C5_SUMMARY.md` |
| KL removes those declines | Exploratory (C7) | Without KL 14–26 declines and 3–10 lost; with β ≥ 0.02, 0–4 declines and 0 lost. β = 0.02 keeps held-out success within about 0.02 of no KL | `analysis/llm/C7_C8_SUMMARY.md` |
| Forward keeps more problems near base than reverse (C8) | **Reg-failed** ("not supported") | Equal β, G = 16: training success 0.83 against 0.82–0.83 (β = 0.1), 0.65 against 0.64 (β = 0.5) | same |
| Per-problem finite-G fixed points predict end success | Holds as stated, but beats no baseline | Logit slope 1.04–1.09 (G = 4); R² 0.71–0.96; base success alone gives the same R² within 0.03; β_eff grows roughly like √β | same |
| G = 16 settles above G = 4 at equal β | Exploratory (aggregate only) | 0.94 against 0.91–0.92 at β = 0.02 | same |
| Shared skills explain the transfer (toy test) | Not tested fairly | Neutral shared positions dilute but do not prevent collapse | `analysis/v3n/SUMMARY.md` |

Note for the text: reverse KL β = 0.02 at G = 16 broke in 2 of 3 attempts (no gradient clipping, by design)
(`C7_C8_SUMMARY.md`, "Numerical failures"). Wording rule: not "LLMs are immune".

### Section 9. Related work: what is known and what is ours (5%)

**Known; credit in the text** (`FINAL_RESULTS.md` §7; `minimal_example.md`, "Relation to prior work"):
- The identity and the finite-G surrogate: Davis & Recht.
- The H4 stationary equations: Vojnovic & Yun, Eq. 11.
- φ: He et al., App. F.
- Non-unique KL fixed points at G → ∞: Mroueh.
- Interference through shared parameters and plateaus: Schaul et al. 2019, "ray interference". The
  push-down of rarely rewarded answers through shared parameters, and the first-step decomposition: Li, Pandey & Chen.
- The kernel κ, prompt interference and pass@k against pass@1: Barakat et al.
- Reference resets, and the coverage definition: Huang et al. Their coverage collapse is a different mechanism: one
  prompt, graded rewards, no sharing.
- The non-negative-interaction condition: the instructor (unpublished).
- Ordering-based feature conditions in a single-prompt bandit: Mei et al. 2023; a condition of a different kind.
- log t margin growth on separable data: Soudry et al. 2018.

**Ours** (pending Q4 for the two-prompt items):
- The majority share as a controlled driver of the collapse of a correct minority under GRPO, confirmatory on fresh
  tasks.
- The kernel correction c in the odds law.
- The harm measures on the confirmatory runs.
- The two-prompt example as a tabulated object, with the three-line proof and the K = 2 converse.
- The tail threshold γ > α/β, with the straight-line separatrix and the exponent −γ/α.
- The one-knob lever comparison, with a constructed failure for each lever.
- The long-time pass@k flows.

### Section 10. Limitations and conclusion (5%)

Draw on:
- `analysis/LIMITATIONS.md` (not reread for this outline);
- `FINAL_RESULTS.md` §7;
- `minimal_example.md`, "What this does and does not show";
- `HARM.md`, "Limits".

Must include:
- the list of failed predictions: H3(a), H4(b), P2, P3, the per-prompt late and permanence models (T24, T25), T31
  predictions 5 and 7, T33 prediction 1, P4, P5, C8;
- the toy's independence of answer tokens and binary rewards;
- the uniform start;
- the flow-only scope of the condition;
- the 1e8 and 1e14 horizons.

### Appendix candidates

H1 detail and the calibrated test; H4 basins; H5 tables; T11 push and projection; the fall model; Adam (T28); release
tests (T12, T18); the T31 robustness rows and the c(β, N) grid; the transformer replication; the LLM census details;
a ledger of every registered prediction with its verdict (from `FINAL_RESULTS.md` and `analysis/v3r/results.csv`).

---

## 4. Figures and tables

Azaan's scripts: `figures/make_figures.py` (from committed tables) and `figures/compute_figures.py` (needs new runs),
described in `figures/README.md`. "Reuse" means that an existing output fits as it is.

### Figures

| ID | Section | What it shows | Built from | Script |
|---|---|---|---|---|
| F1 | 2 | W_G(p) for each rule and G | `synthetic_rl/theory.py` (analytic) | **Reuse** `s03_advantage_gap.png` |
| F2 | 2 | The sharing levels (tabular → linear → correlated → MLP) | schematic | **Reuse** `s05_ladder.png` (this is the sharing ladder, not the removal ladder of section 5) |
| F3 | 2 / appendix | H1: error against sampling noise; cosine per rule | `analysis/base/tables/h1_runs.csv` | **Reuse** `s08_h1_identity.png` |
| F4 | 2 | H2: tabular on the W_G line; drift from other prompts by level | `analysis/base/tables/h2_*.csv` | **Reuse** `s09_h2_sharing.png` (if λ appears on it, settle C1 first) |
| F5 | 2 | H4: measured against predicted p\* | `analysis/base/tables/h4_a_runs.csv` | **Reuse** `s10_h4_fixed_points.png` |
| F5b | appendix | H4 stretch basins | stretch analysis | Existing `analysis/stretch/figures/s_eq_basins.png` (not Azaan's script) |
| F6 | 3 | H3: thresholds by level; the shift one s̄ would need | `analysis/base/tables/h3_thresholds.csv`, `h3_collapse.csv` | **Reuse** `s12_h3_thresholds.png` |
| F7 | 4 | Absorbed share of minority prompts against m, fresh tasks (A1) with the originals | `analysis/v3o/a1_cells.csv` (columns `rate_m0.333` … `rate_m0.9`, `orig_rate_*`) | **Adapt** `s16_dose_response.png`, which now reads `analysis/v3a/P1_TASK_LEVEL.md` (original tasks only) |
| F8 | 4 | Class means over training at m = 1/3, 0.7, 0.9 | 3 new runs | **Reuse** `s16_trajectory.png` (`compute_figures.py trajectory`, about 3 minutes) |
| F9 | 4 or 5.3 | T11 push ratio against m; odds law measured against predicted | `analysis/v3d/tables/t11_cells.csv`, `analysis/theory/odds_law_runs.csv` | **Reuse** `s15_push.png` |
| F10 | 4 | Harm: pass@k against k, start against final, at m = 0.9 and 1/3 (optionally the forward-KL and pass@4 arms) | `analysis/v3o/harm_cells.csv` | **New** |
| F11 | 5 | Two-prompt phase diagram over (γ, m): never falls / falls and recovers / stays down, with the R = 1 line | `analysis/theory/minimal_example/phase.csv` | **New** |
| F12 | 5 | Two-prompt minority success against flow time for several γ (the three regimes) | Trajectories are not saved: `regimes.csv` holds summaries only | **New**; needs a local rerun of `experiments/minimal_example.py` that saves trajectories (or use table T3 instead) |
| F13 | 5 / appendix | Tail plane: the separatrix βv − αu = log ρ\* and flows on either side | Flows from `experiments/check_minimal_example.py` (not saved as a table) | **New**; needs a run. Optional |
| F14 | 5 | T30: absorbed share against shared scale s at m = 1/3, 0.7, 0.9 (exact and sampled) | `analysis/v3r/t30_cells.csv` | **New** |
| F15 | 5 / 7 | Permanence: final minority against γ_min for the 100 T25 tasks, GRPO against pass@2 and pass@4 | `analysis/v3m/runs.csv`, `analysis/v3r/t32_tasks.csv` | **New** |
| F16 | 6 | T31 trade-off: final minority against final majority, one point per arm (start policy and plain GRPO marked) | `analysis/v3r/t31_arms_end.csv` | **New** |
| F16b | 6 (optional) | T31 minority over training for the protecting arms (steps 2,000 / 20,000 / 60,000 / 100,000) | `t31_runs.csv` has only step 2,000 and the end; the 20,000 and 60,000 values need the raw v3r runs | **New**; needs raw data |
| F17 | 7 | T33(b): majority fall and pass@1 against pass@8 after the switch, by k | `analysis/v3r/t33b_cells.csv`, `t33b_switch_runs.csv` | **New** (or a table) |
| F18 | appendix | Forward against reverse KL; cost of forward KL (T17) | `analysis/v3g/t17_runs.csv` | **Reuse** `s17_levers.png`; superseded in the main body by table T6 |

Not reused in the main body: `s08_h1_norms_*` (Simon's norm plots, appendix at most).

### Tables (all new as LaTeX; the numbers are already tabulated in the named file)

| ID | Section | Content | From |
|---|---|---|---|
| T1 | 2 | Milestone hypotheses H1–H5: promised, what happened, status | `analysis/FINAL_RESULTS.md` §1 |
| T2 | 5.0 | The ladder: what is removed, still collapses? | `analysis/theory/minimal_example.md` §6 |
| T3 | 5.4 | Two-prompt regimes: γ, R, lowest minority success, outcome | `minimal_example.md` §3 (`regimes.csv`) |
| T4 | 5.5 | Tail exponents α, β and α/β per rule | `minimal_example.md` §4 |
| T5 | 4.2 | Harm at m = 0.9 against 1/3 (condensed), plus the A2 and A3 arms | `analysis/v3o/HARM.md` |
| T6 | 6.1 | The one-knob table (trimmed columns) | `analysis/v3r/SUMMARY.md` main table; `t31_arms_end.csv` |
| T7 | 6.1 / appendix | c(β, N) for the reverse resets | `analysis/v3r/t31_p5_grid.csv` |
| T8 | 4.1 / 6.2 | Confirmatory battery A1–A5 | `analysis/v3o/SUMMARY.md`, "Results" |
| T9 | 7 | T32 recovery by γ_min, GRPO against pass@k; majority at 1e2–1e4 | `analysis/v3r/SUMMARY.md`, T32 |
| T10 | 8 | LLM KL settings: training and held-out success, declines, losses | `analysis/llm/C7_C8_SUMMARY.md` |
| T11 | appendix | Every registered prediction and its verdict | `analysis/FINAL_RESULTS.md`; `analysis/v3r/results.csv` |

**Gaps (new figures):** F10, F11, F12, F13, F14, F15, F16, F16b and F17, plus the data-source change to F7. F12, F13
and F16b need runs or raw data; the others are re-plots of committed CSVs. Suggestion: add them as new targets in
`figures/make_figures.py`, so the report and the slides share one script (Q12).

---

## 5. Citations

`latex/ref.bib` keys: `ahmadian2024rloo`, `bay2026grpostd`, `boyd2004convex`, `cobbe2021gsm8k`,
`davis2025objective`, `ge2026normalization`, `guo2025deepseekr1`, `heckel2026asymmetric`, `huang2026coverage`,
`liu2025drgrpo`, `mroueh2025rlvr`, `nie2026starvation`, `ouyang2022instructgpt`, `plyusov2026fgrpo`,
`shao2024deepseekmath`, `suk2025gradientgap`, `thrampoulidis2026passk`, `yue2025doesrl`.

Some missing entries exist in `../papers/papers.bib` (outside the repo, not in git). `analysis/review/c.md`, section
3, notes that the two files use different keys for the same paper (for example `suk2025gradientgap` and
`suk2025rlvr`), so the entries should be merged into `ref.bib` under one set of keys.

**Read before citing details:** these five have been read at abstract level only. Chen et al. (arXiv 2508.10751),
Mei et al. (NeurIPS 2023), Hashimoto et al. 2018, Sagawa et al. 2020, Yu et al. 2020.

### Needed, and whether present

| Reference | Sections | In `ref.bib`? | Notes |
|---|---|---|---|
| Guo et al. (DeepSeek-R1) | 1 | yes, `guo2025deepseekr1` | |
| Shao et al. (DeepSeekMath, GRPO) | 1, 2 | yes, `shao2024deepseekmath` | |
| Mroueh 2025 | 1, 2, 6 | yes, `mroueh2025rlvr` | H4; non-unique fixed points; "Mirror GRPO" (KL to the previous iterate) is related to resets (`analysis/review/a.md`, item 7) |
| Suk & Duan 2025 | 1, 3 | yes, `suk2025gradientgap` | |
| Thrampoulidis et al. 2026 | 1, 2, 7 | yes, `thrampoulidis2026passk` | pass@k rules (RLOO_k) |
| Davis & Recht 2025 | 1, 2, 9 | yes, `davis2025objective` | Finite-G identity and surrogate; fix the milestone wording (section 6 below) |
| Liu et al. (Dr. GRPO); Ahmadian et al. (RLOO) | 2 | yes | |
| Heckel et al. 2026 | 2 (T9) | yes, `heckel2026asymmetric` | |
| Bay & Yearick; Nie et al. | 2 (H5) | yes | |
| Huang et al. 2026 | 4.2, 6, 9 | yes, `huang2026coverage` | Coverage definition; reference resets; a different collapse mechanism |
| Yue et al. 2025 | 4.2 | yes, `yue2025doesrl` | pass@k crossover against the base model |
| Plyusov et al. (F-GRPO) | 9 | yes, `plyusov2026fgrpo` | In `ref.bib` but never cited (`c.md` §3); forgetting rare answers is close to our topic |
| Cobbe et al. (GSM8K) | 8 | yes, `cobbe2021gsm8k` | |
| Ge et al. 2026 | 3 (optional) | yes, `ge2026normalization` | |
| Vojnovic & Yun 2025 (arXiv 2502.18548) | 2, 9 | **missing**; in `papers.bib` as `vojnovic2025alignment` | Eq. 11, H4 stationary equations |
| He et al. 2026 (arXiv 2605.21125) | 2 | **missing**; `papers.bib` `he2026advantage` | App. F, φ |
| Jia et al. 2026 (arXiv 2611.05942) | 2 | **missing**; `papers.bib` `jia2026reward` | Only to note their different use of "advantage gap" |
| Barakat et al. 2026 (arXiv 2602.21189) | 5.2, 7, 9 | **missing**; `papers.bib` `barakat2026prompt` | Kernel κ, Def. 3.1; pass@k against pass@1 |
| Schaul et al. 2019, ray interference (arXiv 1904.11455) | 4, 9 | **missing**; not in `papers.bib` | `FINAL_RESULTS.md` §7: read before writing the related work |
| Li, Pandey & Chen 2026, "Wrong the Same Way" (NeurIPS 2026 workshop) | 4, 5.3, 8, 9 | **missing**; not in `papers.bib` | arXiv id probably 2611.13218 (cited as "Li et al." in `analysis/review/PREREG_v3d_addendum1.md`); confirm |
| Soudry et al. 2018 | 5.5 | **missing** | Implicit bias on separable data (`analysis/theory/late_time.md`) |
| Mei et al., NeurIPS 2023 | 5.2, 9 | **missing**; **read before citing details** | Ordering-based conditions (`minimal_example.md`). Not the same as `papers.bib` `mei2024small` (NeurIPS 2024, arXiv 2502.07141), which `c.md` uses for tabular baselines |
| Sagawa et al., ICLR 2020 | 4.2 | **missing**; **read before citing details** | Worst-group accuracy (`HARM.md`, "Definitions") |
| Hashimoto et al. 2018 | 4.2 or 9 | **missing**; **read before citing details** | Not cited in any write-up I read. Probably for minority groups losing out under repeated training (inference; confirm the paper and its use) |
| Yu et al. 2020 | 6.2 | **missing**; **read before citing details** | Not cited in any write-up I read. Probably gradient projection between conflicting tasks, for the projection lever (inference; confirm) |
| Chen et al. (arXiv 2508.10751) | 7 | **missing**; **read before citing details** | Not cited in any write-up I read. Probably pass@k training (inference from where it would fit; confirm) |
| Qwen2.5 and Llama 3.2 model reports | 8 | **missing** | Models of section 8 |
| The instructor's condition | 5.2, 9 | n/a (unpublished) | Credit as his; how to cite is Q4 |

**Optional** (named in `analysis/review/c.md` §3 or `docs/Azaan.md`; add only if the text uses them):
- Song et al. (arXiv 2607.01083) and Two Clocks (`li2026two`, arXiv 2610.18853), for the 1/η law if section 3
  discusses the drift route;
- Baudry et al. and `mei2024small`, as tabular baselines for "needs sharing";
- Ghosh et al. (`ghosh2026predictable`), whose G-invariance we contradict;
- Zhou et al., Nguyen et al. and Khatri et al., for H5;
- Zhang et al. 2505.17508, and the KL-direction papers 2509.07430 and 2510.20817.

---

## 6. Wording fixes carried over from the milestone

The report continues the milestone, so these milestone statements must not be repeated as they stand
(`analysis/review/a.md`, section 3; `analysis/review/c.md`, row 1):

| `milestone.tex` line | Now says | Fix |
|---|---|---|
| 258–260 | "Davis & Recht and Heckel use this form for infinite groups. We compute W_G exactly for finite G" | Davis & Recht derive the identity at finite G (their Eqs. 4.1–4.2) and give the finite-G surrogate; we verify it |
| 322–324 | Davis & Recht give "the infinite-group version of (1)" | The same error |
| 256–258 | "We call W_G the advantage gap" | Keep, but note that Jia et al. use the term for a different quantity |
| 306–309 (H1, H2) | Presented as tests of claims | Replications of Davis & Recht §4 and §6 (Fig. 3) |
| 311–315 (H4) | "settles at the finite-G fixed point" | Cite Vojnovic & Yun Eq. 11; say "a stable root", because at G ≥ 16 there can be two |
| 309–311 (H3) | One effective step sets stability | Reported as failed; see section 3 |
| 316–319 | Suk & Duan's failure shows up as prompts pushed to p ≈ 0, recovery is slow | At c09 it is not a step-size failure; the linear level largely recovers |
| 289–292 | The weight that sets the objective also sets a larger step | Weak support; soften (`a.md`) |
| 325–331 | Heckel weights and Huang resets as future tests | Both were done: T9 and T31 |

---

## 7. Claims the report must not make

From `analysis/FINAL_RESULTS.md` §7, kept here so that every section writer sees them:
- **Not new:** the identity, the KL fixed points, interference through shared parameters in general.
- **Not** "the fall is explained", "collapse is permanent", "LLMs are immune", "forward KL fixes it", "reference
  resets fix it" or "pass@k prevents collapse".
- **Not ours:** the non-negative-interaction condition, the kernel κ, the pass@k-against-pass@1 conflict, reference
  resets.
- **Not** "the two-prompt example is new" until the instructor has been asked (Q4).
- **Not** k* = 8 as a general number.
- **Not** "with shared parameters and finite groups" without a qualifier: the ladder shows the collapse at G = ∞ too
  (`minimal_example.md` §3, §6). Finite G matters for the sampled update and for H4, not for the collapse (Q8).

---

## 8. Notes for Azaan: where his files are now out of date

These are notes only; his files have not been edited.

**`docs/presentation.md`**

| Where | What it says | What the results now say | Source |
|---|---|---|---|
| Header (line 5) | Results marked *pending* wait on A1–A5 | The battery finished on 2026-11-25; all five confirmed (Holm p 4.8e-6 each) | `analysis/v3o/SUMMARY.md` |
| Header (line 3), slide 4, slide 20 | "Toy results only", "no LLM", "Not tested: whether this happens in real LLM training" | Two small LLMs were run: no collapse, KL removes held-out declines (all exploratory). The report has one short section | `analysis/FINAL_RESULTS.md` §6 |
| Slide 4 | The feedback covered is the proposal comment | The feedback of 2026-11-26 (minimal example, his condition, resets, pass@k on pass@1, few experiments) shaped T30–T33 and is not on any slide | `docs/EXPERIMENTS.md` §8 |
| Slide 9 | λ = 0, 0.02, 0.22, 0.63; "over 90%" | `FINAL_RESULTS.md` has λ = 0, 0.23, 0.63, 0.89 and 93–97% (C1) | `analysis/FINAL_RESULTS.md` §1; `analysis/review/a.md` |
| Slide 11 | "Our first 'best G' table was an artefact of the step-size grid"; best G is 2 almost everywhere | `FINAL_RESULTS.md`: H5 is weak, not an artefact. The tie-break artefact is fixed, and the smallest tied G still falls with p₀ (32, 16, 4, 2), with many ties. The slide follows the T4 rerun, which disagrees (C2). Two different artefacts are in play: the tie-break (base H5) and the η grid (T4) | `analysis/FINAL_RESULTS.md` §1; `analysis/v3a/SUMMARY.md` (T4) |
| Slide 13 | Two routes to collapse | The reviews give three mechanisms (drift, overshoot, batch noise) (Q7) | `analysis/review/a.md`, `c.md` |
| Slide 14 | Restated H3 "exploratory so far; its replication on 20 fresh tasks is pending" | A1 confirmed: 20 of 20 tasks in all 16 cells | `analysis/v3o/SUMMARY.md` |
| Slide 15 | Push 4–5× at m = 0.7 | `docs/Azaan.md` gives 3.6–4.8× (C6) | `docs/Azaan.md`; `analysis/v3d/SUMMARY.md` |
| Slide 16 | "54–100% of minority prompts lost at 90% majority"; figure reads `v3a/P1_TASK_LEVEL.md` | Those are the original tasks; on fresh tasks the rate at m = 0.9 is 0.37–1.00. Switch F7 to `analysis/v3o/a1_cells.csv` | `analysis/v3o/SUMMARY.md` |
| Slide 16 | "Why the minority stays down" | Now: mostly a plateau (T25), effectively permanent to 1e14 only where γ_min ≥ 1 (3 of 30 tasks recover); the two-prompt tail threshold γ > α/β | `analysis/v3m/SUMMARY.md`; `minimal_example.md` §4 |
| Slide 17 | Levers table | Missing: reference resets (T31), the registered T31 verdict "fails" at the 0.9 bar, warm start (A5), and "forward KL works only while the reference still solves the minority" (180 of 180). Fixed reverse KL at β = 1 caps the majority at 0.78 in T31. pass@k costs pass@1 and never brings the majority to 0.99 within 100,000 steps. A constructed failure exists for each lever | `analysis/v3r/SUMMARY.md`; `analysis/v3p/SUMMARY.md`; `minimal_example.md` §5 |
| Slide 18 | Transformer results unqualified | A4 is now confirmatory (20 of 20 seeds, mean difference 0.89) | `analysis/v3o/SUMMARY.md` |
| Slide 19 | Known / ours | Known also: Barakat et al. (κ, prompt interference, pass@k against pass@1), Huang et al. (resets, coverage), He et al. (φ), the instructor's condition. Ours could add the harm measures and, pending Q4, the two-prompt tail threshold | `analysis/FINAL_RESULTS.md` §7 |
| Slide 20 | "Pending: confirmatory replication (A1–A5), about 180 CPU-hours" | Done | `analysis/v3o/SUMMARY.md` |
| Slide 21, takeaway 4 | "Forward KL and hard-prompt weighting prevent it, at a cost" | Qualify as in `FINAL_RESULTS.md` §7: forward KL only while the reference solves the minority; pass@k not when γ > k, and it lowers pass@1 after a collapse; no lever meets the registered bar in T31 | `analysis/FINAL_RESULTS.md` §7 |
| Throughout | — | No slide covers the harm measures, the two-prompt example, T30, T31, T32, T33 or T25 | `docs/EXPERIMENTS.md` §7, §8 |

**`docs/Azaan.md`** (dated 2026-11-25, before batch v3r)
- Section 1 and section 3 ("Weak or open") list A1–A5, v3p and the fall model's held-out test as pending. All are
  done (`analysis/v3o/SUMMARY.md`; `analysis/v3p/SUMMARY.md`; `analysis/theory/fall_results.md`: held-out mixed).
- Section 2, "The fall", says the held-out test is pending. It is done, with mixed results.
- Section 4 advises not to start T25. T25 ran (`analysis/v3m/SUMMARY.md`), and T30–T33 followed the instructor's
  feedback.
- Section 5 says "Huang et al.'s reference resets: dropped". They were run in T31.
- Section 5, H2 row: λ = 0, 0.015, 0.22, 0.63 (C1). H5 row: best G is 2 almost everywhere (C2).
- LLM in short: C2 "+0.36 to +0.45" and C10 "18 of 18 runs" differ from `FINAL_RESULTS.md` (C4, C5).
- The suggested report outline (section 4) predates the harm measures, the two-prompt example and T30–T33. This
  outline supersedes it.

**`figures/README.md`**
- `s16_dose_response.png` reads the original P1 tasks; the report needs A1 (F7).
- `s17_levers.png` reads T17; in the report's main body the T31 table replaces it.

---

## 9. Contradictions found between write-ups (not resolved)

| # | Topic | Version A | Version B |
|---|---|---|---|
| C1 | H2 mixing share λ at G = 2, 4, 16, 64 | 0, 0.23, 0.63, 0.89 (`analysis/FINAL_RESULTS.md` §1; `analysis/review/a.md`, H2 row and item 3) | 0, 0.02, 0.22, 0.63 (`docs/presentation.md`, slide 9); 0, 0.015, 0.22, 0.63 (`docs/Azaan.md`, section 5, H2 row) |
| C2 | H5, best G against p₀ | With the smallest tied G the best G falls with p₀ (32, 16, 4, 2); weak (`analysis/FINAL_RESULTS.md` §1; `analysis/review/a.md` item 4; `docs/EXPERIMENTS.md`, H5 row) | T4 rerun with η up to 1000: "Tabular GRPO's best G is 2 at every p₀; the old 32/16/4/2 pattern was an η-grid artifact", with best η at the grid edge for small G (`analysis/v3a/SUMMARY.md`, T4). T4 edge (η to 10,000): best G stays 2, most cells now have an interior optimum (`analysis/v3b/SUMMARY.md`; `docs/EXPERIMENTS.md`, T4 and T4 edge rows). Followed by `docs/presentation.md` slide 11 and `docs/Azaan.md` |
| C3 | Lowest logged minority under the reset arms (medians) | 0.12–0.28 (`analysis/FINAL_RESULTS.md` §4, reference-resets row) | 0.17–0.27 for the resets and pass@4/8, with 0.27 and 0.17 for the two best reset arms (`analysis/v3r/SUMMARY.md`, main table and "Shield or floor"). May be different arm sets (`t31_p5_grid.csv` has all cells) |
| C4 | C2 (P5): improvement of the minority procedure | +0.36 to +0.41 (`analysis/FINAL_RESULTS.md` §6) | +0.36 to +0.45 (`docs/Azaan.md`, "LLM, in short") |
| C5 | C10: majority-only training raises the minority | "+0.25 and +0.26 in all 6 runs" (`analysis/FINAL_RESULTS.md` §6) | "in 18 of 18 runs" (`docs/Azaan.md`, "LLM, in short") |
| C6 | T11 push ratio | 4–17× (`analysis/FINAL_RESULTS.md` §2); 4–5× at m = 0.7, 11–17× at 0.9 (`docs/presentation.md`, slide 15) | 3.6–4.8× at m = 0.7, 10.7–17.1× at 0.9 (`docs/Azaan.md`, "What we ran to follow this up", item 3). Probably rounding |
| C7 | Number of H3 failure routes | Two (`docs/Azaan.md`; `docs/presentation.md`, slide 13) | Three: drift, overshoot, batch noise (`analysis/review/a.md`, H3 row; `analysis/review/c.md`, row 4 and section 4) |
| C8 | H4 denominators | 960 runs (`analysis/FINAL_RESULTS.md` §1; `analysis/review/a.md`) | 856 converged runs (`analysis/review/SUMMARY.md`); `a.md` says 104 of 960 had not converged. Consistent, but the report must say which |
| C9 | P1 original p-value | Holm p 0.049 (`analysis/FINAL_RESULTS.md` §2) | Wilcoxon, all cells p ≤ 0.0098 (`analysis/v3o/SUMMARY.md`, A1 row; `docs/Azaan.md`). Probably the same test before and after Holm (5 × 0.0098 = 0.049); this is my inference |
| C10 | Main claim wording | The framing used since the literature review (2026-11-20): the collapse comes "with shared parameters and finite groups" | The collapse also occurs at G = ∞ (`analysis/theory/minimal_example.md` §3, §6) |

Not contradictions, but they need a sentence in the text:
- **LLM no-KL baselines.** The C1 runs give 8–12 of 300 declines and 1–5 lost (`C1_C5_SUMMARY.md`); the C7 no-KL
  runs give 14–26 declines and 3–10 lost (`C7_C8_SUMMARY.md`). Different runs; say which.
- **Older review statements.** `analysis/review/a.md` lists Heckel weights and Huang resets as not done; both were
  done later (T9, T31).

---

## 10. Open questions for the team

1. **Q1. Page limit.** Unknown. Do references and appendices count? The weights in section 2 assume a main text plus
   an appendix.
2. **Q2. H5.** `FINAL_RESULTS.md` (direction survives with the tie-break fixed) and the T4/T4-edge reruns (best G = 2
   at every p₀) disagree (C2). Which does the report state? Either way, the report should say that G matters little.
3. **Q3. H2 λ values** (C1). Which set is right, and which G values does each refer to?
4. **Q4. The two-prompt example and the condition.** The instructor's submitted paper may contain a similar
   counterexample. Ask him before the report claims the example, the K = 2 converse or the tail threshold as ours.
   How does he want the condition credited (personal communication, or his paper if it becomes citable)?
5. **Q5. One absorption definition.** `v3r` uses "below 1e-3 over the last 20% of training", `HARM.md` the final
   snapshot, and A2's 1e-2 secondary uses the v3k definition. `docs/Azaan.md` also notes two thresholds (v3e, v3g).
   Pick one and a sensitivity threshold (1e-3, with 1e-2 as sensitivity, is the suggestion in `docs/Azaan.md`).
6. **Q6. Order.** Harm before the ladder (this outline) or after it (the suggested spine)?
7. **Q7. Two or three routes** for H3's failure (C7)?
8. **Q8. "Finite groups" in the main claim** (C10). Drop it, or say what finite G adds (the sampled update and the
   lack of a correct sample in a group at p ≈ 0)?
9. **Q9. T30 at s = 8.** The flows stay absorbed at 1e8 although γ_min < 1 in 19 of 20 tasks, while at full size
   T25 links permanence to γ_min ≥ 1 at 1e14. The horizons differ (1e8 against 1e14). Say so, or drop the flow
   column from the T30 table?
10. **Q10. How much theory in the main body.** Keep the fall model and the late-time probe in the appendix, or cut
    them?
11. **Q11. LLM section.** Which no-KL baseline to quote. Do C8 (failed) and the numerical failures of reverse
    KL β = 0.02 belong in the main text or the appendix?
12. **Q12. Figures.** Who builds F10–F17? Should they go into `figures/make_figures.py`, so that the slides and the
    report use one script? F12, F13 and F16b need runs or raw data; are they worth it?
13. **Q13. Reading.** Who reads Chen et al. (2508.10751), Mei et al. 2023, Hashimoto et al. 2018, Sagawa et al. 2020
    and Yu et al. 2020 beyond the abstract before they are cited? Schaul et al. 2019 also needs a read before the
    related work (`FINAL_RESULTS.md` §7).
14. **Q14. Bibliography.** Merge the needed `papers.bib` entries into `latex/ref.bib`, with one set of keys.
15. **Q15. Paths.** If PR #24 (`mainv2`) merges first, the paths in the report's footnotes and in this outline move
    under `extra/`.
16. **Q16. T31's bar.** T31 has no supervised arm. Keep the post hoc supervised reference (0.754, other tasks and
    horizon) in the text, as a caveat?
17. **Q17. Li, Pandey & Chen.** Confirm the arXiv id and the venue.
18. **Q18. Section owners.** `docs/Azaan.md` proposes a split: Ankush on mechanism, levers and LLM; Simon on H1/H2
    and the transformer; Azaan on the introduction, theory, related work and synthesis. Does it still fit sections
    1–10 here?
