# Story: extra details (2026-12-01)

Plain explanations of terms and results used in `docs/story.md`, collected from a Q&A session. Numbers come from
`analysis/FINAL_RESULTS.md`, `analysis/v3r/SUMMARY.md` and `docs/story.md`. Nothing here is a new result.

---

## 1. "Harm": coverage collapse and pass@k

- **pass@k** for a prompt is the chance that at least one of k samples is correct: 1 − (1 − p)^k, averaged over
  prompts. pass@1 is just the average p. pass@8 asks how many prompts the model can solve at all with 8 tries.
- **Start policy** (uniform over K = 3 answers): every prompt has p = 1/3, so pass@1 = 0.33 and
  pass@8 = 1 − (2/3)^8 ≈ 0.96.
- **Trained policy at m = 0.9:** majority prompts (90%) end near p = 1, minority prompts (10%) near p = 0. So
  pass@1 ≈ 0.9 (much better), but pass@8 ≈ 0.9 too: extra tries don't help prompts at p ≈ 0.
- So training **raises pass@1 but lowers pass@8**: with enough tries the untrained policy solves more prompts than
  the trained one (16/16 cells). This is the toy version of Yue et al.: RL-trained models beat their base models at
  small k and lose at large k.
- **Other harm measures:** the minority class's pass@1 ends below 1e-3 (13/16 cells); coverage E[1/p] (roughly the
  samples needed per prompt to get a correct answer) goes from 3 to 10^3.9–10^21.
- **Caveat:** the start policy is uniform by construction, so "the start beats the trained policy at pass@8" is a
  statement about these runs. Say "coverage drops", not "base models beat trained ones" in general.

**What "losing a prompt" means.** Its success probability goes to ≈ 0 (toy cutoff 1e-3): the model almost never
answers it correctly, even with many samples (pass@8, pass@64 fail too), and it usually fails *confidently*, giving
the majority's answer. In our small LLMs this was mostly not seen: at lr 1e-6 no training problem was lost; a few
unseen problems declined, and a KL penalty removed that.

## 2. "Don't claim this improves LLM training"

The levers that protect the minority (pass@k weighting, forward KL) keep coverage up by slowing or capping the
majority, so pass@1 ends lower than plain GRPO's within the same budget. The toy shows a choice, not a free win:
GRPO maximizes pass@1 and can lose minority prompts; the fixes keep them and give up some pass@1. Safe phrasing:
"preserving coverage is one thing good training should do".

## 3. The odds law

**Statement.** At the first step from a uniform start, the push on the minority class divided by its own pull is

R = c · m / (1 − m),

where m/(1 − m) is the odds of the majority share and c is set by the feature geometry (similarity across classes
against within a class). The minority starts to fall when R > 1, i.e. m > 1/(1 + c). With features that carry no
class information, c = K − 1 and the threshold is m > 1/K.

**Where it comes from.** With shared parameters, prompt y moves by ṗ_y = Σ_x π_x W(p_x) ⟨∇p_y, ∇p_x⟩. At the
uniform start that inner product is positive for prompts with the same correct answer and negative for different
ones, scaled by feature similarity φ(x)·φ(y). Majority prompts give the negative part (weight m, cross-class
similarity); minority prompts give the positive part (weight 1 − m, within-class similarity). Their ratio is R. All
W are equal at the start and cancel, so the rule and G don't appear.
c = (K−1)k_BA / [(K−1)k_same − (K−2)k_diff].

**How it is used.** Exact: proved in Lean, matched the simulator's first step in 1,080 runs with nothing fitted
(median error 0.14%), also in the transformer environment and with 4-token answers. It explains the dose–response
(more share, stronger push) and why correlated features matter (larger k_BA, larger c, lower threshold). It
describes **only the first step**: with junk answers (T22) the first step can lift the minority and it still
collapses; with a balanced warm start (T23) the first step can push it down and it survives. Present it as "when
the fall starts", not "whether prompts end up lost".

## 4. The two-prompt example

The smallest setting where the collapse appears (the instructor asked for "one simple setting with one cause").

**Setup.** Two answers (K = 2); a softmax-linear policy with one shared 2-D weight vector θ (log-odds of answer 0
vs 1 = θ · features).
- Majority prompt q1: features a = (1, 0), correct answer 0, weight m.
- Minority prompt q2: features b = (γ, ½), correct answer 1, weight 1 − m.
- γ is the overlap: how much q2's features point in q1's direction.

**What "weight m" means.** There are only two distinct prompts, but they need not be equally common. The objective
is an average over a prompt distribution, J(θ) = m·p_q1 + (1 − m)·p_q2: with m = 0.9 it is like a dataset where 90%
of examples are q1. The analysis uses the exact expected update (no sampled batches); if you did sample a batch of
size B, about m·B slots would be q1. It is the two-prompt stand-in for "a majority class and a minority class".

**What happens.** Learning q1 moves θ toward "answer 0 along (1, 0)". q2 has a γ component along that direction, so
the same move raises answer 0 (wrong) for q2. The minority falls at the first step when
R = γm / ((1 − m)|b|²) > 1, with |b|² = γ² + ¼.
Example: m = 0.9, γ = 1 gives |b|² = 1.25 and R = 0.9 / (0.1 × 1.25) = 7.2.

**Three regimes.**

| γ | Outcome |
|---|---|
| γ ≤ 0 | Never falls (the non-negative-interaction condition holds) |
| 0 < γ ≤ 1 | Falls, then recovers once the majority is learned |
| γ > 1 (γ > α/β) | Stays down if it falls deep enough |

At most one prompt can fall (both would need |b|² < γ², impossible). "Majority" means whoever pushes harder: at
m = 0.9 with γ > 9 the 90% prompt is the one that falls (derived, not run). The same regimes appear under the mean
rule and GRPO at G = 2, 8, ∞.

**Is it realistic?** Not literally: nobody trains on two repeated prompts. It is a minimal model, not a dataset. What
it stands for is common: a dominant problem type and a rare one, where the rare prompts look like the common
template but need a different answer. The full toy (512 distinct prompts with class structure) is closer to that.
Our two small LLMs did not collapse, plausibly because real answers share most tokens (untested). Call it "the
simplest setting where the effect appears", not "a realistic scenario".

## 5. Non-negative interaction (the instructor's condition)

**Interaction.** For prompts x, x′: κ(x, x′) = ⟨∇p_x, ∇p_x′⟩, i.e. if a step raises x's success, does x′'s go up
(κ > 0), down (κ < 0), or not change?

**The condition.** κ(x, x′) ≥ 0 for every pair. Every GRPO-style rule moves each prompt along W(p_x)∇p_x with
W ≥ 0, so if all cross terms are ≥ 0, every prompt's success can only rise: no prompt can fall.

**The instructor's feature-level version** (softmax-linear policy). With d(x, y) = φ(x, y*) − φ(x, y) (correct minus
wrong answer features), if every ⟨d(x, y), d(x′, y′)⟩ ≥ 0 then κ ≥ 0 throughout training.

**In our toy** the inner product factors as ⟨e_{y*} − e_y, e_{y′*} − e_{y′}⟩ × ⟨φ(x), φ(x′)⟩ (answers × features):
- tabular (one-hot) features: the feature factor is 0, so the condition holds trivially (why tabular never
  collapses);
- same correct answer: positive, similar prompts help each other;
- different correct answers with correlated features: can be negative, the condition fails, and collapse becomes
  possible;
- two-prompt example: holds exactly when γ ≤ 0.

**Relation to collapse.** The condition *prevents* collapse. Violating it is **necessary** for collapse but **not
sufficient**: you also need shared parameters and enough imbalance (R > 1). T30 tested it at full size: 60/60 runs
with no prompt falling; one shared feature that breaks it brings collapse back.

**When the guarantee holds.** Small steps (gradient flow or exact expected update; large steps can still lower p
through second-order terms, the "large kicks" route); W ≥ 0 (GRPO, mean, RLOO, pass@k); β = 0 (a KL pull toward the
reference can lower p, though not to zero); a correct 0/1 verifier (noisy rewards break it); softmax-linear for the
feature-level check (for other models check κ ≥ 0 during training). Say: "non-negative interaction rules out
collapse under the gradient flow", not under arbitrary steps.

**Credit:** the condition is the instructor's; the full-size test (T30) is ours.

## 6. Plateau and recovery

After the minority falls, two forces act on it, both small:
- the majority's push shrinks as the majority is learned (its gradient scales with p_A(1 − p_A) → 0);
- the minority's own pull is tiny because its gradient scales with p_B ≈ 0 (almost no group has a correct answer).

So it barely moves for a long time: the **plateau**. It is a race between two fading forces: if the push fades
faster than the pull (γ ≤ α/β, = 1 for GRPO) the minority eventually climbs back; otherwise it stays down. The
release test (T18) agrees: remove the majority's reward and the minority returns, more slowly the deeper it fell.

**"Long" is long.** In the exact flow (T25), recovery took 10^2 to 10^12 flow time, against ~10^3–10^4 in training:
- ρ ≤ 0.5: often recovers within a realistic budget;
- ρ ≥ 0.9: 10^7.5–10^12, so it looks permanent in practice;
- γ_min ≥ 1: only 3 of 30 tasks recovered at all.

Say "usually a plateau that would eventually end, often not within a practical run", never "collapse is permanent".

## 7. Reference resets

**Mechanism.** Normally the KL penalty anchors to a fixed reference (the start policy). With resets
(`reset_every = N` in `experiments/run.py`), every N steps the reference becomes a copy of the current policy. The
penalty then means "don't move far from where you were N steps ago": a moving trust region (Huang et al. analyse it
as mirror descent).

**Why it might help.** A fixed anchor either blocks learning the majority or, once weak enough, stops holding the
minority up. A moving anchor limits how fast the shared weights move per window, slowing the majority's push so the
minority's pull can keep up.

**Results (T31, `analysis/v3r/SUMMARY.md`).** The main arm used **reverse** KL; forward-KL resets were also run.
- N = 1 reproduces plain GRPO exactly (60/60): the reference is always the current policy.
- N ≤ 100: collapses like plain GRPO.
- N ≥ 1,000 with β = 1–3 (reverse): the minority stays near 0.8 while the majority reaches 0.99.
- Forward resets: minority near 0.8 only at β = 0.3, N = 5,000 or β = 1, N ≥ 1,000; every other cell collapses.

**The catch.** Slow: the majority takes ~51,000 steps to reach 0.99, against ~100 under plain GRPO. Under the
pre-registered criterion (minority protected *and* majority learned in ≥ 16/20 tasks) the best reset cell got 3/20,
so "resets protect" was refuted. All reset runs were still improving at the end (minority 0.60 → 0.78 → 0.83 at
steps 20k, 60k, 100k). Summary: resets keep the minority near 0.8 with long windows and a strong penalty, at a large
cost in speed; not a full fix.
