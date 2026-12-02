# Presentation: GRPO unraveled

Draft of 2026-12-01. It follows `docs/story.md`; numbers come from `analysis/FINAL_RESULTS.md`. Each slide gives a
heading, its content, and its figure. Figures are in `figures/out/` (git-ignored): build them with
`python figures/make_figures.py` (from committed tables, seconds) and `python figures/compute_figures.py` (small runs,
minutes). `figures/README.md` maps each file to its source.
Main body: 19 slides. Backup slides at the end answer the questions we expect.

Link to presentation:
https://docs.google.com/presentation/d/1XCETgm2iLyN5aK9LwKxXzco02L6UHAW0LVeqmNynEVY/edit?usp=sharing

---

## Part 1. The question

### Slide 1: GRPO unraveled: does per-prompt theory survive shared parameters?

- CMPT 981. Ankush Singh, Simon Doan, Azaan Rehman
- One line: *GRPO theory says no prompt can lose ground; we test whether that holds when prompts share one model*

### Slide 2: Why care: prompts that disappear

- RLVR fine-tunes a model on prompts whose answers a verifier checks (reward 0 or 1)
- GRPO samples G answers per prompt and scores each against the group's mean, with no critic
- A prompt at zero success gives GRPO **no signal**: every group is all wrong
- Losing such prompts costs **coverage**: answers the model could have given (Huang et al.; Barakat et al.)
- Preserving coverage is one thing good training should do

### Slide 3: What the theory promises

- The expected GRPO update on one prompt is **E[ĝ] = W_G(p)·∇p**, with W_G ≥ 0 for every common rule
  - W_G for each rule: mean-only (Dr. GRPO) 1 − 1/G; RLOO 1; GRPO ≈ 1/√(p(1−p)) for large G; all similar at
    G = 2, and the surrogate gradients as G → ∞
- So a prompt's own update can only raise its success; with KL, Mroueh shows every prompt settles *above* its
  reference
- **But** each result is for one prompt, or for tabular policies where prompts share nothing
![W_G for each rule](../figures/out/advantage_gap.png)

### Slide 4: The papers are corners of a bigger setting

| | Policy | Prompts | G | KL | Metric |
|---|---|---|---|---|---|
| Mroueh | tabular | many | ∞ | reverse, to π_ref | pass@1 |
| Suk & Duan | — | one | finite | none | pass@1 |
| Thrampoulidis et al. | — | many | ∞ | none | pass@k surrogates |
| **Us** | **tabular → linear → MLP** | **many** | **finite and ∞** | **forward/reverse, to π_ref and π_t** | **pass@1 and pass@k** |

- **Our question:** does the per-prompt guarantee survive when prompts share one model?
- (This framing is the instructor's milestone feedback)

### Slide 5: The setting: one task, a ladder of sharing

- A prompt is a feature vector; the correct answer is set by a fixed hidden linear rule; reward 1 if correct
- Success p and its gradient ∇p are exact, so every prediction can be checked exactly
- The same task with more and more sharing:

  | Level | Policy | Sharing |
  |---|---|---|
  | tabular | each prompt has its own logits | none |
  | linear | logits = Wφ(x) | shared weights |
  | correlated linear (ρ = 0.5, 0.9) | prompts look alike | more |
  | MLP (width 64, 256) | shared learned features | most |
- Predictions committed before each batch; failures reported as failures
![The sharing ladder](../figures/out/ladder.png)

---

## Part 2. The corners hold, the guarantee does not

### Slide 6: The special cases reproduce

- **Identity** (H1): sampled updates match W_G·∇p, cosine ≥ 0.989 over 414 configurations
- **Objective** (H2): in the tabular case GRPO's weight moves toward the arcsin surrogate as G grows
- **KL resting points** (H4): match the finite-G formula, median error 1e-4 over 960 runs; at large G there can be
  **two** stable points, and SGD keeps the side it starts on
- **Group size** (H5): matters little; not a lever
- These are checks of known results (Davis & Recht; Vojnovic & Yun), not findings
![H1: the identity](../figures/out/h1_identity.png)
![H4: KL resting points](../figures/out/h4_fixed_points.png)

(Simon's norm plots, for backup: `figures/out/h1_norms_tabular/`, `figures/out/h1_norms_mlp/`)

### Slide 7: Without sharing, no prompt ever loses ground

- Tabular: 2,268 runs, success never decreases; proved in Lean
- This is the per-prompt guarantee, and it holds exactly where the theory assumes it
![Tabular: every prompt on the W_G line (left panel)](../figures/out/h2_sharing.png)

### Slide 8: With sharing, a prompt is moved by the others

- With shared weights, prompt y moves by (η/B) Σ_x W_G(p_x)⟨∇p_y, ∇p_x⟩
- **93–97% of each prompt's movement comes from other prompts**; its own W_G no longer decides its progress
- Our main hypothesis, **H3** (one effective step per prompt decides stability), **fails**: off by up to 4.7 orders
  of magnitude, and correlated tasks collapse even at the smallest step and with the exact update
- The prompts lost are exactly those whose correct answer is a **minority** class
![H3: thresholds by sharing level](../figures/out/h3_thresholds.png)

(Right panel of `h2_sharing.png`: the share of each prompt's change that comes from other prompts.)

---

## Part 3. Minority collapse

### Slide 9: The finding: a majority pushes a correct minority to zero

- Prompts are grouped by their **correct answer**; class A has share m, the other classes split the rest
- As m grows, the minority's success falls to ≈ 0 while the majority learns
- **Confirmatory, twice:** 16/16 cells; then on 20 fresh tasks, 20/20 tasks in all 16 cells (Holm p 4.8e-6)
- Supervised training on the same task loses nothing; the answer is learnable (the rule is linear)
![A1: absorption against majority share](../figures/out/dose_response.png)
![Class means over training](../figures/out/trajectory.png)

### Slide 10: It is harmful

- At m = 0.9, after GRPO:
  - the **untrained** policy beats the trained one at pass@8 (16/16 cells, 20/20 tasks);
  - the worst class ends below 1e-3 (13/16 cells);
  - coverage E[1/p] goes from 3 to 10^3.9–10^21
- Forward KL and pass@4 keep coverage
- (The start policy is uniform by construction, so "k = 8" is not a general number)
![Harm: pass@k and coverage](../figures/out/harm.png)

### Slide 11: The majority actively pushes

- **Measured (T11):** from one state, step along only the majority's part of the update, or only the minority's
  - the majority's step lowers the minority; the minority's own step raises it;
  - the push is 4–17× the minority's own gain.
- **Derived (odds law):** at the first step, push ratio **R = c · m/(1 − m)**
  - c comes from feature similarity; the minority starts to fall when R > 1, i.e. m > 1/(1 + c);
  - 1,080 runs, nothing fitted, median error 0.14%; proved in Lean; holds in a transformer too;
  - the first step only, not the whole run.
![The push: T11 and the odds law](../figures/out/push.png)

### Slide 12: What "majority" means

- Same correct answer → the update on one helps the other; different answers → it hurts; feature similarity scales it
- Training never lowers the share-weighted average success, so any loss is paid for by a bigger share's gain
- "Majority" = the class whose push beats the other's pull (R > 1), not "more than half"; with similar features
  across classes this is the larger class
- Class decides, not difficulty: hard majority prompts are never absorbed

---

## Part 4. When it happens, when it can't, whether it lasts

### Slide 13: The simplest case: two prompts

- Two prompt kinds, two answers, two weights. Majority features (1, 0), minority (γ, ½); γ is their overlap
- Three regimes at m = 0.9:

  | Overlap | Outcome |
  |---|---|
  | γ ≤ 0 | never falls |
  | 0 < γ ≤ 1 | falls, then recovers (slower as γ → 1) |
  | γ > 1 | falls to 1e-17 and stays down |
- Same under the mean rule and GRPO at G = 2, 8 and ∞: **finite groups are not the cause**
![Two-prompt phase plot](../figures/out/two_prompt_phase.png)

### Slide 14: A data condition that rules it out

- **The instructor's condition:** if the feature differences of every pair of prompts have non-negative inner
  product, no prompt's success can ever fall (any rule with non-negative weights; a three-line proof)
- **Tested at full size (T30):** block features, one feature shared by all prompts with strength s
  - s = 0 (condition holds): no prompt falls in 60/60 tasks;
  - break it: at m = 0.9 nothing absorbed up to s = 2, everything from s = 4; at balance nothing at any s.
- So collapse needs three things: **shared parameters, negative interaction between classes, enough imbalance**
![T30: the condition at full size](../figures/out/t30_condition.png)

### Slide 15: Does it last?

- Mostly a **long plateau**: in the exact flow it recovers after 1e2–1e12 time units; training runs ~1e3–1e4
- It stays down only when the overlap is large (γ > α/β, the ratio of how fast the majority's push and the minority's
  pull fade: 1 for GRPO, k for pass@k)
- At full size: 3 of 30 tasks with large overlap recover, against 51 of 70 with small overlap
- Why it lingers: near p = 0 the minority's own signal vanishes, while the majority keeps pushing

---

## Part 5. What protects the minority, and at what cost

### Slide 16: The levers, on one yardstick

One standard cell (m = 0.9, correlated linear), one knob changed at a time, 20 fresh tasks (T31):

| Lever | Effect | Cost or failure |
|---|---|---|
| Forward KL to the start policy | protects (confirmatory) | only while the reference still solves the minority |
| Reverse KL to the start policy | nothing at usual β | at large β caps the majority (0.78 at β = 1) |
| KL to the latest policy (resets) | minority ≈ 0.8, majority 0.99 | needs ≥ 1,000 steps per reset |
| pass@k training | recovers the minority | slower majority, lower pass@1; fails when γ > k |
| Class-balanced warm start | protects at m = 0.7 | not at 0.9 |
| Larger group size | no effect | — |

- **No lever fully protects** (final minority and majority ≥ 0.9): our registered prediction failed

![T31: every lever on one yardstick](../figures/out/t31_levers.png)

(Backup: `figures/out/kl_direction.png`, forward vs reverse KL across β from T17.)

### Slide 17: pass@1 against pass@k

- pass@k training recovers the minority on all 100 long-run tasks (plain GRPO: 54)
- But at GRPO's 0.99 point, pass@1 under pass@k is lower in every pair
- Switching to pass@8 after a collapse: pass@1 falls while pass@8 rises (the trade Barakat et al. predict)
- Keeping coverage and maximizing pass@1 pull against each other

---

## Part 6. Beyond the toy, and what it means

### Slide 18: Beyond the toy

- **K = 3 is not the cause:**
  - more answer classes make collapse easier (K = 5: absorbed from m ≈ 0.32–0.40);
  - 18 unused tokens make it more complete (absorbed from m = 0.6);
  - 4-token answers keep it.
- **A small transformer** (Li, Pandey & Chen's environment): same collapse (confirmatory), odds law holds
- **Two small LLMs** (Qwen 0.5B, Llama 1B, GSM8K): **no collapse**; the minority procedure improves (exploratory)
  - Plausible reason, untested: their answers share most tokens, so the interaction is mostly positive, as in the
    instructor's condition

### Slide 19: Takeaways

1. GRPO's per-prompt guarantee (no prompt loses ground) is **exact without sharing**
2. With sharing it fails: a prompt is moved mostly by the others, and **a majority answer class pushes a correct
   minority to zero**, losing coverage
3. It needs **sharing, negative interaction between classes, and imbalance**; a data condition rules it out; it lasts
   only for large overlap
4. **Every fix costs something**: KL needs a good reference, resets need long intervals, pass@k costs pass@1; group
   size does nothing

**Known vs ours.** Known: the identity (Davis & Recht), the KL fixed points (Vojnovic & Yun), interference in general
(Schaul et al.), the kernel and the pass@k trade (Barakat et al.), resets (Huang et al.), the non-negative-interaction
condition (the instructor). Ours: exact tests of the special cases; the majority share as a confirmed cause of
collapse of a correct minority; the odds law; the full-size test of the condition; the harm measures; the levers on
one yardstick.

---

## Backup slides

### B1: Is the goal to prevent prompts from disappearing?

- No: the question was whether the per-prompt guarantee survives sharing. Disappearing prompts are why it matters;
  the levers came after we knew why it happens

### B2: Majority and minority, defined

- Class C_k = prompts whose correct answer is k. In our runs class 0 has share m; classes 1 and 2 together are the
  minority
- The answers come from a linear rule, so the minority is learnable; changing m moves only the class sizes
- Two prompts: at most one kind can start to fall (Cauchy–Schwarz). If the minority prompt's features are much
  larger (γ > 9 at m = 0.9), the larger class falls instead: "majority" means bigger push
- Claims are class-level: which individual prompts end up absorbed is not predicted (37–100% of the minority at
  m = 0.9)

### B3: Vocabulary and answer length

| Test | Varied | Result |
|---|---|---|
| T15 | used classes K = 2, 3, 5 | odds law 12/12; collapse starts at lower shares as K grows |
| T22 | unused tokens, K up to 20 | first push shrinks as 1/(K−1), yet absorbed from m = 0.6 |
| T26 | 4-token answers | odds law 320/320; shared positions dilute, absorption 98–100% |

- The push depends on how much each prompt puts on the other class's answer, not on vocabulary size
- Untested: answer positions that **agree** across classes, which we predict protects

### B4: Why trust the numbers

- Predictions committed before each batch; failures kept as failures (H3, the η/β spread in H4, P2, P3, three of
  the 22 predictions in the last batch)
- Confirmatory tests on fresh tasks with Holm correction
- The first-step algebra and the tabular guarantee are proved in Lean

### B5: Group size

- Matters for the sampled update and for where KL stops training (two stable points at large G)
- Does not matter for the collapse: it happens at G = ∞, and G cannot change the first step
