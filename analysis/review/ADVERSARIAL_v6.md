# Adversarial review v6: N1/N2, the talk's storyline, the gap and the direction (2026-12-09)

Scope: the two LLM batches run on the day of the talk (N1, N2; never reviewed before), the claims on
slides 14–26 of `981 Presentationv1.2.pptx`, the "N1 closes the gap left by C2" reading, and what to
run next. The toy batches covered by `ADVERSARIAL_v5.md` are not re-reviewed.

How it was done: one reviewer recomputed every cited number from `~/rlvr-data/n1` and `~/rlvr-data/n2`
(135 + 159 runs, 12 push files); a second pass re-ran the seven most damaging checks independently
(marked **[2×]**). A separate scout proposed experiments and searched related work; three of its paper
claims were re-fetched (marked in section 5). Nothing here was run on a GPU.

## 1. Verdict

The numbers in `N1_SUMMARY.md` and `N2_SUMMARY.md` match the raw files (one rounding slip: "4e-8" is
4.9e-8). The reading built on them is too strong. N1 is a two-label bandit with a transformer as the
feature map. In it, a majority bias followed by zero-gradient groups is enough to produce everything
we reported, and the batch does not separate that from the cross-prompt push the toy is about.

## 2. Findings on N1/N2, most damaging first

| # | Claim in the write-up | What is wrong | Evidence | Severity |
|---|---|---|---|---|
| 1 | "Falls by step 25 and stays down for 975 steps" | After the fall, sampled GRPO has no gradient at all: every group is all-correct or all-wrong. "Stays down" is "nothing updates". The fall itself happens before the first evaluation and was never observed | `grad_norm == 0` in 1,428 of 1,440 logged steps (N1 plain GRPO, m ≥ 0.8) **[2×]**. The exact-update arm keeps a small non-zero gradient (0 of 720 zero) and also stays down, so that arm is the only evidence of a persisting push | major |
| 2 | "Odds law with nothing fitted: c = 1.00–1.06, R ≈ 19" | Close to built in. With two labels p_B = 1 − p_A on the label pair, so the two gradients are opposed for any two prompts that share the template. The smoke test had shown c = 1.04 before the prediction was written | cos(∇p_A, ∇p_B) = −0.976 to −0.992 at all three overlaps, including disjoint vocabularies. The overlap knob failed as a manipulation; c was never varied | major |
| 3 | "Not the optimiser: Adam and SGD both collapse" | One learning rate per optimiser, both chosen to be fast. Step size is confounded with everything | Calibration: SGD ≥ 1e-3 loses a class at balance. In the grid at m = 0.5 under SGD 1e-4 one class dips to 0.0013 and recovers | major |
| 4 | Warm start "can protect, against T23"; 0.99 fails 1/3 "unexplained" | That failure is a late event with no logged gradient: minority at 1.00 through step 750, at 6e-14 by step 775. Likely an Adam step after a long run of zero gradients (inferred, not tested). Warm levels also overlap: at m = 0.95 the warm-0.7 seed that survived had reached 0.86/0.92 | `high_m0.95_grpo_adam1e-06_warm0.99_s1` log **[2×]**; `warm.class_means` **[2×]** | major |
| 5 | "Resets every 250 steps are the best lever" | No control. The reset-250 run is identical to plain reverse KL β = 1 up to step 250, when the minority is already at 0.72. "Keep it alive until the cue is learned, then anything works" is not excluded | Trajectories identical to step 250 **[2×]** | major |
| 6 | "Absorption starts at m = 0.6" | Depends on reading the end point. Runs cross 1e-3 and recover | m = 0.65: seeds 0 and 2 reach 2.8e-4 and 4.4e-4, end at 1.00 **[2×]**; reverse KL 0.3 recovers from 6e-5 | major |
| 7 | "K = 3: both minorities absorbed in 9/9" | Breaks the registered validity rule (base held-out mean ≥ 0.1). Only seed 1 is valid per cell: 3 valid runs. c = K − 1 was assumed, not measured | `n2.md` l.97; third-label base 0.053 and 0.052 | major for K = 3 |
| 8 | Dose and threshold | The label `nim` is in every label set **[2×]** and is the majority label in seeds 0 and 1. The seed absorbed earliest is the one whose minority label has the lowest base prior (0.26). Three seeds are three tasks, not nine | label counts 93/93/93 over three pairs | major |
| 9 | Harm: "loses to the base model at k = 16" | With two labels the base model is near a coin flip, so its pass@k ≈ 1 by k ≈ 7. Any policy that drops a class "loses". The ledger carries this caveat for the toy and drops it for the LLM. "Arms that keep the minority have no crossover" is also false (warm 0.9 has k* = 32–64 in single seeds) | `n2_harm.md` | major for the harm row |
| 10 | "Confusable prompts" | The base model separates the cue words perfectly. What it lacks is any prior on cue → label. Those are different properties and N1 does not separate them | — | minor (wording) |
| 11 | "Held-out codes" | They share the cue word, the only class feature. Held-out and training agree within ×1.2 everywhere | — | minor |
| 12 | Pre-registration | N1: written 18 s before launch, after a smoke test that already showed the main results. Predictions 3 (m = 0.5 half), 4, 5 were near-certain; the one real bet (2c) failed. N2's predictions were real bets (4/8 failed) | `PREREG_N1.md` timestamps | major for "7 of 8 hold" |
| 13 | Provenance | N1 ran from an uncommitted working tree (`COMMIT` = `0be109a`, unrelated) | host `COMMIT` files | minor |

What held up: every table number; SFT against GRPO as a clean contrast; the exact-update arm rules out
sampling noise; runs are deterministic; N2's failures were reported. One point in our favour that we
missed: the K = 3 first-step push singles out the class that falls at balance (net first-step change
−387 against +389 and +46 in the other seeds).

## 3. The slides against the ledger

| Slide | Claim | Status |
|---|---|---|
| 14 | "Prompts sharing can always lead to collapse" | Contradicted by the instructor's condition (proved; T30 60/60) |
| 15, 23 | "Three conditions are necessary" | Imbalance is not necessary: balanced runs lose prompts (J 4/40; large SGD steps; K = 3 seed 2). The condition is R > 1, which can hold at balance when c > K − 1 |
| 17 | "Different correct answers: negative interaction" | False in general. K = 3 pushes: cos between the two minority classes is +0.32 to +0.46 **[2×]** |
| 17 vs 23 | "With a big enough step" vs "step size makes no difference" | The slides contradict each other. H3 supports only "small steps do not prevent it" |
| 23 | "Probability of success makes no difference" | Contradicted if it means the starting p (A5 warm start, confirmatory) |
| 18, 19 | "Exactly when R > 1"; "per-step prediction is exact" | First step, in expectation, SGD geometry only. The ledger: "the first step does not decide the outcome" |
| 19, 22 | "Why a minority stays down" | Mostly a plateau; permanent only at high overlap (51/70 recover when γ < 1) |
| 25 | LLMs as future work only | Omits C1, C2, C10, our own negative results |

## 4. The gap and the direction

"N1 closes the gap left by C2" does not follow. Six things change at once between C2 and N1: the answer
space (free numeric vs two shared tokens); base competence (≈ 0.5 with skills vs chance with no mapping);
whether the minority's only wrong answer is the majority's right answer (never vs always); multi-token
sampling vs one exact token; template-dominated features; learning rate and effective horizon. N1 shows
collapse can be produced. It does not show which feature protected C2.

Explanations N1/N2 do not rule out: (i) label-bias learning ("say A") that is learned before the cue and
then frozen by zero-variance groups; (ii) step-size overshoot; (iii) Adam events after sparse gradients;
(iv) label priors.

Strongest objection: a two-class logistic bandit trained by policy gradient from chance on skewed data
collapses to the majority; that is known and needs no LLM.

Where the direction is still defensible: tasks with a shared, mutually exclusive answer set and skewed
labels exist in practice (yes/no judges, true/false verification, multiple-choice letters). Zhu et al.
(2608.03573) report that RL tasks coexist where SFT tasks conflict; C2/C10 agree with them and N1 is the
opposite regime. A statement of which regime a task is in, tested on a ladder, is a contribution. The
candidate boundary: *collapse needs the minority's wrong answer to be the majority's right answer, with
no prior that separates them.* That is a hypothesis; nothing run so far tests it.

## 5. What to run next

The question: when parameters are shared, is the minority lost to the cross-prompt push (our mechanism),
or to label bias plus zero-gradient freezing plus step size? And what property of a task puts it in the
collapsing regime rather than C2's?

| Rank | Experiment | What it decides | Cost |
|---|---|---|---|
| 0 | **Validity sweep** (prerequisite). Evaluate every step for steps 1–50; Adam 1e-7, 3e-8 and SGD 1e-5, 1e-6; labels swapped within each seed and more label pairs; rules that give all-wrong groups a gradient (`nsr`, `virtual`; already in `calculate_advantages`); reverse KL for 250 steps then off; warm-0.99 seed 1 with per-step logging and Adam eps 1e-6; K = 3 with labels screened for base prior ≥ 0.2 | Whether N1's fall is a push, an overshoot or a label prior; whether resets or early survival protect; whether the late event is Adam | ≈ 50 runs, 3 GPU-h, half a day; needs three small flags |
| 1 | **Tail-weight sweep.** GRPO; MaxRL sampled (G = 8, 32) and exact MaxRL-T (T = 2, 8, 32); SFT (the T = ∞ end); ε-mixed sampling with and without importance correction; entropy bonus. m ∈ {0.6, 0.7, 0.8, 0.95} | Objective or exploration: whether the collapsed state exists because of how the weights fade (our γ > α/β account) or because the correct minority answer is never sampled. Unbiased ε protecting, or exact MaxRL-T removing the collapse, would go against our account | ≈ 156 runs, 8 GPU-h, 1 day |
| 2 | **Real multiple-choice questions with a skewed correct letter** (ARC or MMLU auxiliary; policy restricted to A–D; m ∈ {0.25, 0.5, 0.7, 0.9}; GRPO, SFT, GRPO + forward KL; results split by each question's base success) | Whether it happens on natural data, and whether per-question base knowledge is the separation that protects. Maniyar et al. (2608.15445) cover m = 1 only | ≈ 72 runs, 5–7 GPU-h, 1 day of data preparation; pilot base accuracy first |
| 3 | **The c dial: N1 → C2 in one harness.** Answer = shared token(s) then the class label, exact factorised success; measure c with `push`, then train | Whether shared skill protects or only delays; which of C2's two features did the work | ≈ 48 runs, 3 GPU-h, 1–1.5 days of code |
| 4 | **Class-blind prompt samplers.** Uniform; balanced by reference answer; ∝ (1 − p̂)^τ; difficulty filter p̂ ∈ [0.25, 0.75] (Bae et al.); p(1 − p) weighting | Whether standard curricula that favour p ≈ 0.5 speed up the collapse (predicted), and whether a DRO-style sampler stops it | ≈ 105 runs, 6 GPU-h, 1 day |
| later | Free-form short generation on the codes (≈ 11 GPU-h); PPO clip/epochs, LoRA, larger models (≈ 10 GPU-h, likely all null); PCGrad by answer class; multiple choice with chain of thought (≈ 17 GPU-h) | Whether the two-label restriction did the work; robustness | follow-up |

Rank 0 comes first because ranks 1–4 inherit N1's harness and its confounds. Derivations behind the
predictions in ranks 1 and 4 are first-order sketches; check each in the toy with exact updates before
registering it. Cost figures are extrapolated from 2 min per 1,000 steps, not measured.

RL aspects not yet covered, with the expected effect: PPO clipping and epochs (clip bounds only the
sampled prompt's own ratio, not the cross-prompt push: no protection expected); entropy bonus (over K
labels it is reverse KL to uniform: weak does nothing); learned baselines (variance only); partial-credit
rewards (changes W(p); untested); biased exploration (acts like an anchor to uniform); weight decay
(weak pull to uniform; untested); noisy verifier (amplifies the push); a minority introduced late
(continual-learning order); a system prompt that states the rule (zero-cost separation knob).

## 6. Related work found in this pass

Fetched and re-checked: Maniyar, Sandhu, Mishra (2608.15445): GRPO on multiple choice with the answer
always A drives the A-rate above 0.90 and unbiased accuracy toward chance (the scout's "0.82 → 0.31" is
**not** in the abstract; do not cite it without the full text). Zhu et al. (2608.03573): SFT conflicts,
RL coexists; RL interference is "variance-limited". Fan et al. (2601.15609): over-sharpening that
"propagates globally via semantic coupling"; the closest overlap with our cross-prompt claim, full text
unread.

Abstract read by the scout only: DISCO (2505.15074), TARS (2611.37281), Wu et al. (2510.19178), Modular
Gradient Surgery (2602.02301), Prompt-GDRO (2601.19280), Cue-GRPO (2608.03467), pass@k inversion
(2607.20543), outcome-based exploration (2509.06941). Search-snippet or recalled only: online difficulty
filtering (2504.03380), RL's Razor (2509.04259), PCR (2602.06453), Mei et al. 2020 (softmax plateaus).

Novelty risk: the mechanism (Li–Pandey–Chen, Schaul, Barakat), "GRPO favours dominant domains" (DISCO,
Multi-Task GRPO), the m = 1 shortcut (Maniyar et al.) and several levers are published. Still apparently
new: the controlled share dose with a rewarded minority, the persistence condition with a constructed
failure per lever, and a statement of both regimes. "The odds law holds in an LLM with nothing fitted"
should not be listed as new: see finding 2.

## 7. Not done

No GPU runs. `advantage_gap` and `rloo_k` were not audited. No paper was read beyond its abstract. The
slide figures were not checked. Toy claims were checked against the ledger, not the batch folders.
