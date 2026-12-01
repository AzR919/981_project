# The story of the project (2026-12-01)

For the three of us before the presentation and the report. Figures are in `figures/out/` (git-ignored; build them
with `python figures/make_figures.py` and `python figures/compute_figures.py`). This file adds no results. It puts what we found in an
order we can present and defend, and records what we agreed about wording. The index of truth for numbers is
`analysis/FINAL_RESULTS.md`. Ankush's report plan is `latex/report_outline.md`. The milestone comments are in
`docs/milestone_feedback.md`. The slides are in `docs/presentation.md`.

---

## 0. The plot in one paragraph

The goal behind RLVR is better LLMs. One thing good training should do is not lose prompts the model could solve: a
prompt at zero success gives GRPO no learning signal (every group is all wrong), and the model loses coverage. GRPO
theory, worked out one prompt at a time or with tabular policies, says this cannot happen, because each prompt's own
update only pushes it up. **We test whether that guarantee survives when prompts share one model**, in a toy where
every quantity is exact. It does not. With shared parameters, a prompt's progress is set mostly by the other prompts.
The sharpest case is a **majority answer class pushing a correct minority to zero success**, which is harmful by
standard coverage measures. We find **when** this happens (sharing, interference between classes, enough
imbalance), **when it cannot** (the instructor's non-negative-interaction condition), **whether it lasts** (usually a
long plateau; permanent only for large overlap), and **what each fix costs** (no single lever fully protects). Two
small LLMs did not show it, and we have a plausible, untested reason why.

---

## 1. What we set out to do

**The question (proposal and milestone).** GRPO now has theory: what it optimizes (Thrampoulidis et al.), where it
stops under KL (Mroueh), and whether it is stable (Suk & Duan). Each is worked out one prompt at a time. **Does that
theory predict what training does once many prompts share one model?**

**The setting.** The instructor's proposal comment ("trying to do too much … fix the setting … relate everything")
led us to one synthetic task with no LLM. Success p and its gradient ∇p are exact there, and parameter sharing can be
raised step by step: tabular → linear → correlated linear → MLP.

**The milestone hypotheses.** H1 the identity E[ĝ] = W_G(p)∇p at finite G; H2 group size moves the objective
toward 2 arcsin √p; **H3 (our main bet)** one effective step per prompt, ηW_G·p(1−p)/B plus interference, decides
stability; H4 KL sets where training stops; H5 group size and escape from p ≈ 0.

**What the project is not.** It was not a study of how to prevent prompts from disappearing, and not an LLM study.
Prevention came later, once we knew why prompts disappear. "Prompts disappearing during RLVR" is the *motivation*
slide, not the goal slide.

**Wording agreed (2026-12-01):**
- Say "preserving coverage is one thing good training should do", not "this is how to improve LLM training": our own
  results show a trade-off with pass@1.
- Say the theory is right for its setting (we reproduce it); what fails is carrying it over to shared parameters. Not
  "the theory is wrong".
- Not "no matter what, some answers disappear": it needs three conditions (section 4).
- Not "we can prevent it": partly, each fix with a cost and a failure case.

---

## 2. What the instructor asked for

**Milestone comments (the PDF, 48 comments; `docs/milestone_feedback.md`).**
1. **"One equation behind three papers" (Table 1) is forced.** Relate the papers as special cases of a grid of
   settings: Mroueh is tabular, G = ∞, many prompts; Suk & Duan is one prompt; Thrampoulidis et al. is many prompts,
   G = ∞.
2. **H1 and H2 are true by definition.** They are sanity checks, not hypotheses.
3. **The realistic setting:** tabular/linear/NN policies, many prompts, finite G, KL in all four forms (forward and
   reverse, to π_ref and to π_t). Reproduce the special cases, **find data-dependent assumptions that prevent
   coverage collapse**, and compare pass@1 with pass@k.
4. Many writing fixes: undefined policy, reward and batch; the KL term missing from the update; math written as words.

**Meeting of 2026-11-26.** One simple setting with one cause; his non-negative-interaction condition; KL to the
latest policy (reference resets, Huang et al.); pass@k training measured on pass@1 (Barakat et al.); few,
systematic experiments.

**Both point at the problem we had already found.** His "coverage collapse" is our minority collapse, and item 3 is,
almost line by line, what the project ended up doing. So the story is told in his frame.

| Setting | Policy | Prompts | G | KL | Metric |
|---|---|---|---|---|---|
| Mroueh | tabular | many | ∞ | reverse, to π_ref | pass@1 |
| Suk & Duan | (one prompt; check their assumption) | one | finite | none | pass@1 |
| Thrampoulidis et al. | (check their assumption) | many | ∞ | none | pass@k surrogates |
| **Ours** | **tabular → linear → correlated → MLP** | **many** | **finite and ∞** | **forward/reverse, to π_ref and π_t** | **pass@1 and pass@k** |

No email to the instructor: this is a class presentation. We credit the condition to him on the slide. If the
two-prompt example overlaps his submitted paper, we talk to him after class.

---

## 3. What happened, in order

| When | What | Outcome |
|---|---|---|
| Base batch (~20,000 runs) | H1–H5 on the planned grid; H3 alone 13,608 runs | H1, H2, H4 hold (known results). **H3 refuted.** H5 weak |
| Follow-ups (~30,000 runs, v3a–v3n) | Why H3 failed | Minority collapse: cause, mechanism (T11), first-step law (odds law), levers, plateau (T25) |
| Battery A (11-25) | Confirmatory replication on 20 fresh tasks (A1–A5) | **All five confirmed**, Holm p 4.8e-6 each |
| Harm measures (11-26) | Is losing the minority actually bad? | Yes: at m = 0.9 the start policy beats the trained one at pass@8 (16/16 cells), worst class < 1e-3 (13/16), coverage E[1/p] from 3 to 10^3.9–10^21 |
| Two-prompt example (11-26) | The instructor's "one simple setting" | Collapse survives down to 2 prompts, 2 answers, 2 weights; three regimes by overlap γ |
| T30 (11-26) | His condition at full size | **Confirmatory:** condition holds → no prompt falls (60/60). One shared feature brings collapse back |
| T31 (11-26) | 49 levers, one knob each, one yardstick | **No lever fully protects** (registered prediction fails) |
| T32, T33 (11-26) | pass@k over long times; pass@k measured on pass@1 | pass@k recovers 100/100 tasks but lowers pass@1 |
| Report outline (11-29) | Ankush's plan for the report | 10 sections, claim status, what not to claim, open questions |

---

## 4. The story in five steps

1. **The special cases reproduce.** Without sharing, the per-prompt theory is exact: the update is W_G(p)∇p
   (cosine ≥ 0.989), GRPO's weight moves toward the arcsin surrogate as G grows, the KL resting points match the
   finite-G formula (median error 1e-4), with two stable points at large G. These are **checks** (Davis & Recht,
   Vojnovic & Yun have them). Without sharing no prompt ever loses success (2,268 runs; proved in Lean).

   ![H1: the identity](../figures/out/h1_identity.png)
   ![H4: KL resting points](../figures/out/h4_fixed_points.png)
2. **The guarantee does not survive sharing, and our H3 failed.** With sharing, 93–97% of a prompt's movement comes
   from other prompts. Prompts collapse even at the smallest step and with the exact update, so no per-prompt step
   size predicts it (misses up to 4.7 decades). The prompts lost are those whose correct answer is a minority class.

   ![H2: tabular on the W_G line; with sharing, other prompts drive the change](../figures/out/h2_sharing.png)
   ![H3: thresholds by sharing level](../figures/out/h3_thresholds.png)
3. **The finding: minority collapse.** A majority answer class pushes a correct minority down to p ≈ 0, where GRPO
   gets almost no signal from it.
   - **Cause:** confirmatory twice (16/16 cells; then 20/20 fresh tasks in every cell).
   - **Harmful:** coverage collapses; the untrained policy beats the trained one at pass@8.
   - **Mechanism:** active pushing, not starvation: 4–17× the minority's own gain (T11). At the first step the push
     ratio is R = c·m/(1−m) (odds law: proved, 1,080 runs with nothing fitted).

   ![A1: absorption against majority share](../figures/out/dose_response.png)
   ![Class means over training](../figures/out/trajectory.png)
   ![Harm: pass@k and coverage](../figures/out/harm.png)
   ![The push: T11 and the odds law](../figures/out/push.png)
4. **When it happens, when it cannot, whether it lasts** (his "data-dependent assumptions").
   - **Needs all three:** shared parameters (tabular never collapses); negative interaction between classes (similar
     prompts, different correct answers); enough imbalance (R > 1; nothing absorbed at balance).
   - **Cannot happen** if every pair of prompts' feature differences has non-negative inner product (his condition;
     a three-line proof; T30 60/60).
   - **Survives** down to two prompts; three regimes by the overlap γ.
   - **Lasts** only when γ > α/β; otherwise a plateau that recovers, slowly (T25: 1e2 to 1e12 flow time, against
     ~1e3–1e4 in training).

   ![Two-prompt phase plot](../figures/out/two_prompt_phase.png)
   ![T30: the condition at full size](../figures/out/t30_condition.png)
5. **What each fix costs** (his KL forms and pass@k).
   - Forward KL to π_ref protects (confirmatory), but only while π_ref still solves the minority.
   - Reverse KL to π_ref: no help at usual β; caps the majority at large β.
   - KL to π_t (reference resets): minority ≈ 0.8 with ≥ 1,000 steps per reset.
   - pass@k: recovers on our tasks; costs pass@1 and majority speed; fails when γ > k.
   - Class-balanced warm start: protects at m = 0.7, not at 0.9.
   - Group size: not a lever.
   - On one yardstick (T31), none fully protects.

   ![T31: every lever on one yardstick](../figures/out/t31_levers.png)

**Epilogue.** A small transformer shows the same collapse (confirmatory). Two small LLMs do not (exploratory), plausibly
because their answers share most tokens (section 6).

---

## 5. The majority/minority grouping, defined

**Short version.** We group prompts by their correct answer, because sharing a correct answer is exactly what decides
whether two similar prompts help or hurt each other. "Majority" means the class that pushes harder, not the bigger
head count. The two coincide when classes have similar feature statistics, and the odds law's c corrects for the
rest. In our K = 3 runs the "minority" is classes 1 and 2 together. Every claim is class-level.

### 5.1 Definitions

- **Task.** Prompts x with share π_x (uniform 1/n), features φ(x) and one correct answer c(x) (L = 1 for now).
  Class C_k = {x : c(x) = k}, share m_k. In our grids class 0 is A with share m; classes 1…K−1 are B, each with share
  (1−m)/(K−1) (`in_a = correct[:,0] == 0` in `experiments/run.py`).
- **Construction.** Answers are argmax(Wφ(x) + b). Changing m only re-calibrates the offset b; prompts and rule W
  are identical for every m. The classes are linearly separable, so the policy can represent a perfect solution: a
  collapsed minority is never one the model could not learn. Changing m is a clean manipulation.
- **Dynamics.** κ(x, x′) = ⟨∇p_x, ∇p_x′⟩. Under the expected update θ̇ = Σ_x π_x W(p_x)∇p_x,
  ṗ_y = Σ_x π_x W(p_x) κ(y, x).
- **Push and pull.** For a set S, P_S(y) = Σ_{x∈S} π_x W(p_x) κ(y, x). B is pushed when the average push from A is
  negative and larger than B's own pull: R = |P_A| / P_B > 1. **A is the majority for B when R > 1.**
- **Absorbed:** p_x < 1e-3 having started above it. **Minority collapse:** as m grows the absorbed share of B rises
  while A is not absorbed.

### 5.2 Why the correct answer is the right cut

- **The sign flips at the class boundary.** At the uniform start ⟨∇p_y, ∇p_x⟩ = (1/K²)(δ_{c(y)c(x)} − 1/K)·k(y, x),
  with k = φ(y)·φ(x). Same answer: positive (1 − 1/K). Different answers: negative (−1/K). Feature similarity only
  scales it. So correlated features (every k > 0) collapse and tabular features (k = 0) never do.
- **Someone must pay.** Σ_x π_x W(p_x) ṗ_x = |θ̇|² ≥ 0 always: the share×W-weighted mean success never falls. Any
  loss is paid for by bigger-share gains. Without sharing no trade is possible.
- **Evidence it is causal.** Hard majority prompts are never absorbed (M4: class, not difficulty). A majority-only
  step lowers B in every run (T11). Projecting out A's part of the update prevents collapse (16/16).

### 5.3 The simplest case (two prompts)

K = 2. Majority features a = (1, 0), answer 0, share m. Minority b = (γ, ½), answer 1, share 1−m; |b|² = γ² + ¼.
At the uniform start:
- minority: ṡ ∝ (1−m)|b|² − mγ, so it falls iff R = γm / ((1−m)|b|²) > 1;
- majority: u̇ ∝ m − (1−m)γ, so it falls iff (1−m)γ > m.
- **At most one falls.** Both would need |b|² < γ², impossible since |b|² = γ² + ¼ (Cauchy–Schwarz in general).
- **Head count vs push.** At m = 0.9 the head-count majority falls instead once γ > 9 (the minority prompt's gradient
  is then much larger). Derived, not run (the phase grid stops at γ = 3). This is why "majority" means push.
- **Afterwards:** γ ≤ 0 never falls (the condition holds); 0 < γ ≤ 1 falls and recovers; γ > 1 (γ > α/β) with a
  deep enough fall stays down. Same under the mean rule and GRPO at G = 2, 8, ∞.

The phase plot (section 4, step 4: `two_prompt_phase.png`) shows all three regimes over (γ, m). Its black curve is
R = 1, where the first step changes sign.

### 5.4 The full task

The odds law: R = c·m/(1−m), c = (K−1)k_BA / [(K−1)k_same − (K−2)k_diff]. B is pushed exactly when
**m > m\* = 1/(1+c)**, not when m > ½. With features that carry no class information, c = K−1 and m\* = 1/K.

### 5.5 Grouping in harder cases

General rule: **two prompts are in the same group when their net interaction is positive, competing groups when it
is negative.** Class labels are the special case where one answer token sets the sign.

| Case | Grouping | Who is at risk | Status |
|---|---|---|---|
| Classes of different gradient size | By answer, but "majority" by R not m | The side with R > 1 | Have it (c in the odds law) |
| Many answer classes, uneven shares | One group per answer | Any class whose summed push from all others beats its own pull | Ours are symmetric; per-class reporting is a cheap re-analysis |
| Large vocabulary | By answer; unused tokens define no group, they set the push strength | The same classes, after a delay | T22 |
| Multi-token answers | By the positions where answers differ; agreeing positions pull groups together | A group whose differing positions outweigh agreeing ones | T26 (chance-level agreement only) |
| Learned features (MLP, transformer) | Same rule, kernel at the current time | First step exact; later class-level only | v3h, A4 |
| Free-form answers (LLMs) | No labels: a declared structure (procedure, as in C2), or cluster prompts by the sign of the gradient kernel κ from per-prompt ∇log p (last layer, LoRA, random projection) | A set whose outside push beats its own pull; none if κ ≥ 0 | Not run; a next step |
| Individual prompts | — | Not predicted (P3, per-prompt late model refuted); A1 loses 37–100% of B at m = 0.9 | Keep claims class-level |

---

## 6. The K = 3 objection: vocabulary size and answer length

**The objection.** Real models have ~10^5 tokens and long answers; K = 3 with one-token answers is too simple.

**What "K" means.** The pairwise label factor in general is
a(x, x′) = ⟨e_{y\*_x} − π_x, e_{y\*_x′} − π_x′⟩ = − π_x′(c) − π_x(c′) + ⟨π_x, π_x′⟩ for c ≠ c′. It depends on how
much each prompt puts on the *other* class's answer, not on the vocabulary size V. So separate C (answers that are
correct for some prompt) from V (all tokens). V only sets where the wrong mass sits: spread mass weakens the first
push; training concentrates it and the push returns.

**What we ran.**

| Test | Varied | Result |
|---|---|---|
| T15 (1,080 runs) | Used classes K = 2, 3, 5 | Odds law 12/12 cells (slope 0.98–1.05); m\* just above 1/K; absorption from 0.62 (K = 2), 0.45–0.53 (K = 3), 0.32–0.40 (K = 5) at ρ = 0.9. **More classes: easier collapse** |
| T22 (1,280 runs) | Junk tokens, K = 2, 3, 6, 20 with 2 live classes | First push shrinks exactly as 1/(K−1) (R at m = 0.9: 8.3 → 0.45), yet at K = 20 the minority is **fully absorbed from m = 0.6** (0.56 with no junk). **Large vocabulary delays, does not prevent** |
| T26 (320 runs) | 4-token answers, k class positions, 4 − k shared | Odds law 320/320 within 5% (median 0.2%). Shared positions dilute R (3.5–17 → 2–9) but absorption stays 98–100% in 6/8 cells |
| Transformer env (Li, Pandey & Chen) | Token prompts, learned 2-layer transformer, K = 2, 3 | Odds law slope 1.00; collapse confirmatory (A4) |
| Small LLMs (Qwen 0.5B, Llama 1B) | Real vocabulary, long answers, two GSM8K procedures | **No collapse**; the minority procedure improves (+0.36 to +0.41). Exploratory |

T22 also rules out "wrong answers spread over a big vocabulary, so classes don't compete": at K = 20 a minority
prompt starts with 5% on the majority's answer, close to the LLM's 0.6–5.4%, and still collapses.

**Answer length.** The log-likelihood is a sum over tokens, so a(x, x′) is a sum of per-position terms: positions
where correct answers differ push, positions where they agree pull together, positions that agree only by chance
contribute ≈ 0. T26's shared positions agreed only by chance (≈ 1/K), so they could only dilute. **The untested case**
is answers that agree well above chance, like two GSM8K procedures that share format, arithmetic and "The answer is".
There most positions pull together, the net interaction can be positive, and the instructor's condition holds in
part: then no prompt falls. This fits the LLM result. It is a plausible reading, not a test.

**Also different in LLMs:** they start already solving the minority about half the time (our warm start protects at
m = 0.7, not 0.9), and tokens depend on the prefix (autoregression), which the toy does not model.

**What we say:** K = 3 is not what causes the collapse. More answer classes make it easier, a 20-token vocabulary
makes it more complete, 4-token answers keep it. What would protect real models is how much their answers agree; we
predict that, have not tested it, and it fits our LLM result.

---

## 7. What is ours, what is not, what never to say

| Not ours (cite) | Ours |
|---|---|
| The identity and finite-G surrogate (Davis & Recht) | Exact tests of the special cases on one controlled task |
| KL fixed points (Vojnovic & Yun) | Two stable KL points at large G; the η/β fluctuation claim refuted |
| Interference via shared parameters, in general (Schaul et al. 2019) | Majority share as a controlled cause of collapse of a *correct* minority (confirmatory) |
| Kernel ⟨∇p_x, ∇p_x′⟩, "prompt interference", pass@k vs pass@1 (Barakat et al. 2026) | The odds law R = c·m/(1−m), with the kernel correction c |
| Reference resets (Huang et al. 2026) | Harm measures on the confirmatory runs |
| Non-negative-interaction condition (instructor, unpublished) | Its full-size test (T30); the levers on one yardstick (T31) |
| Possibly the two-prompt counterexample (instructor's paper) | The tail threshold γ > α/β, if it does not overlap |

**Never say:** the fall is explained; collapse is permanent; forward KL / resets / pass@k fix it; LLMs are immune;
"with finite groups" as part of the cause (it happens at G = ∞); no matter what, answers disappear; we show how to
improve LLM training; the start policy beats the trained one at k = 8 in general (the start is uniform by
construction).

---

## 8. What is left

**Decide as a team** (`latex/report_outline.md` §10; suggestion after each):
- **H2 λ values (C1).** Two fit forms. Refitting `analysis/base/tables/h2_binned_ratio.csv` (tabular GRPO) with a
  free scale gives 0, 0.015, 0.215, 0.627 at G = 2, 4, 16, 64; with the scale fixed at 1, 0.34, 0.42, 0.69, 0.91.
  Neither reproduces `a.md`'s 0, 0.23, 0.63, 0.89. *Suggest:* show the curves and drop λ (H2 is a check).
- **H5 (C2).** *Suggest:* "G matters little; with a wide step grid the best G is 2 almost everywhere".
- **H3 routes (C7).** *Suggest:* two routes, with overshoot and batch noise under "large kicks".
- **"Finite groups" in the main claim (C10).** *Suggest:* drop it.
- **Absorption definition (Q5).** *Suggest:* 1e-3, with 1e-2 as sensitivity.
- **`mainv2`:** merge or not. If it merges, `figures/make_figures.py` and our docs need `extra/` paths.
- **Section owners.**

**Do:**
- Report: the milestone wording fixes (`docs/milestone_feedback.md`; `latex/report_outline.md` §6).
- Read before citing: Schaul et al. 2019, Barakat et al. 2026 (2602.21189), Huang et al. 2026 (2611.14467).
- Upload `v3r_raw.tar.gz` (Ankush).

**Optional test (not needed for the story):** answers whose shared positions agree across classes well above chance,
the one case where we predict protection and have not tested it.

---

## 9. Questions we should be able to answer

**"What was the goal: preventing prompts from disappearing?"**
No. The question was whether GRPO's per-prompt theory, which guarantees no prompt loses success, still holds once
prompts share one model. Losing prompts is why it matters; prevention came after we knew why it happens.

**"Isn't collapsing onto the right answer the whole point of RL with a verifier?"**
The minority's answer is also correct, for different prompts. After training those prompts are solved < 1e-3 of the
time, and the untrained policy beats the trained one at pass@8. That is the loss of coverage Huang et al. and Barakat
et al. warn about.

**"Why does the tabular policy never collapse?"**
Each prompt has its own logits, so its update is W_G(p)∇p on its own parameters only, and W_G ≥ 0 means p can only
go up. Proved in Lean; 0 decreases in 2,268 runs.

**"Why does sharing change that?"**
Prompt y moves by Σ_x π_x W_G(p_x)⟨∇p_y, ∇p_x⟩. Cross terms between similar prompts with different correct answers
are negative. 93–97% of each prompt's change comes from other prompts.

**"How exactly are majority and minority defined?"**
By correct answer. The majority is the class whose push on another class beats that class's own pull,
R = c·m/(1−m) > 1; with similar features across classes that is the larger class. Section 5.

**"Isn't K = 3 too simple?"**
More answer classes make collapse easier (T15), a 20-token vocabulary makes it more complete (T22), 4-token answers
keep it (T26). What would protect real models is answers that agree across classes; untested, consistent with the
LLMs. Section 6.

**"Isn't this just interference, which is known?"**
Interference in general is (Schaul et al.; Barakat et al.). We add the majority share as a controlled cause
(confirmatory), its first-step strength (odds law), a full-size test of a condition that rules it out, the harm
measures, and the levers compared on one yardstick.

**"What is the odds law?"**
At the first step from a uniform start, push/pull ratio R = c·m/(1−m). The minority starts to fall when R > 1. A
first-step identity only; it does not predict how deep the fall goes (T22 shows the two can disagree).

**"What is γ?"** How much a minority prompt's features overlap the majority's direction. γ ≤ 0: never falls.
γ > α/β (1 for GRPO): can stay down.

**"What is the instructor's condition?"** With d(x, y) = φ(x, y*) − φ(x, y), if every ⟨d(x, y), d(x′, y′)⟩ ≥ 0,
every cross term ⟨∇p_x, ∇p_x′⟩ ≥ 0 for a softmax-linear policy, so no prompt can fall under any rule with
non-negative weights. His; we test it at full size (T30).

**"Does group size matter?"** For the sampled update and the KL resting points, yes. For the collapse, no: it
happens at G = ∞, and G cannot change the first step.

**"Is the collapse permanent?"** Mostly a long plateau (1e2–1e12 flow time, training is ~1e3–1e4). Effectively
permanent only for large overlap (γ_min ≥ 1: 3 of 30 recover).

**"So how do I prevent it?"** No single knob fully protects (T31). Forward KL works only while the reference still
solves the minority. Long-interval resets keep it near 0.8. pass@k recovers it on our tasks but costs pass@1. Group
size does nothing.

**"Does this happen in real LLMs?"** We don't know. Two small LLMs showed no collapse (exploratory); their
procedures share most steps. The toy transformer does collapse.

**"Why should we trust the numbers?"** Predictions committed before each batch; failed ones reported as failed (H3,
H4(b), P2, P3, T31-P5, T33-P1, …); confirmatory tests on fresh tasks with Holm correction; first-step algebra proved
in Lean.

**"Why did H3 fail?"** It looks at one prompt's own update. With sharing, most of a prompt's movement comes from the
others, and prompts collapse at the smallest step size, so no per-prompt step can predict it.
