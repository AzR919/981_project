# Mock review C: gaps, venue fit and publication readiness (2026-12-14)

Written as an area chair. Read-only: nothing was run, and no file other than this one was changed. Paths are
relative to the repo root (`/Users/ankushsingh/rlvr-vermillion`). Sources read: `docs/EXPERIMENTS.md` ("Phases",
section 6, "Still to do"); `analysis/FINAL_RESULTS.md`; `analysis/review/GAP_PLAN.md`, `ADVERSARIAL_v6.md`,
`ADVERSARIAL_v7.md`, `LIT_MINORITY_RISK.md`, `PREREG_SGD2.md`; `analysis/llm/G_SUMMARY.md`, `SGDM_SUMMARY.md`,
`early_dip.md`, `LLM_CONSOLIDATED.md`, `c0_qwen.md`, `model_probe.md`; `analysis/LIMITATIONS.md`; `llm/codes.py`
(clipping check only).

The paper reviewed is the one these files would support today: the toy ladder plus the LLM section (codes, ARC
multiple choice, the yes/no grader), with prevention, revival and optimiser studies. `sgd2` is treated as pending.

---

## Part 1. Mock review

### Summary

The submission studies what GRPO (RL with 0/1 verifiable rewards) does to a minority answer class when training
prompts are skewed toward one class and the classes share parameters. It has three levels.

1. **A toy with exact success probabilities.** The minority collapses under shared parameters (confirmatory twice,
   Holm p 0.049, then 20/20 fresh tasks, p 4.8e-6; `analysis/FINAL_RESULTS.md` §2). No prompt can fall when the
   interactions between prompts are non-negative (proved; 60/60 at full size, T30). A two-prompt example shows when
   the minority stays down: overlap γ > α/β (`analysis/theory/minimal_example.md`).
2. **Li, Pandey and Chen's small transformer.** Their paper is replicated, and the collapse carries over (A4, 20/20
   seeds).
3. **Qwen2.5-0.5B.**
   - Invented codes with two single-token labels: N1-N3.
   - ARC multiple choice with the correct letter moved to A: N4, G.
   - A GRPO-trained yes/no grader of GSM8K solutions: N6.
   - Prevention and revival (R/D, G), optimisers (O, Muon, `sgdm`) and a knowledge dose (K).

Free-form GSM8K with two procedures showed no collapse; majority-only training *raised* the minority (C2, C10).

The central LLM claim:
- Skew pushes the minority down early, and supervised training on the same labels does this too.
- GRPO then has exactly zero gradient on all-wrong groups, so it never recovers, while supervised training does
  (N3, N6).
- Only levers that supply a gradient without needing a correct sample revive it: a supervised dose, guided groups,
  or KL to the pre-RL model (23/24 runs in R/D; 6/6 on multiple choice in G).

### Strengths

1. **Discipline that is rare at any venue.**
   - Every suite since N4 is pre-registered. Failed predictions are reported as failed (G 7/14, N3 5/10, N2 4/8).
   - Two adversarial reviews recomputed every number from the raw files. Tables regenerate byte for byte
     (`ADVERSARIAL_v7.md`, cross-cutting conclusion 1).
   - Claims are withdrawn in writing when a check fails ("Adam-specific", `SGDM_SUMMARY.md`).
   A reviewer who checks will find the numbers right. That is the submission's strongest asset.
2. **The contrast between GRPO and supervised training on identical skewed labels.** `LIT_MINORITY_RISK.md` §3 says
   no published paper makes this comparison: Maniyar et al. (2608.15445) use 100% skew and no supervised baseline,
   and RL Tango reports no numbers. N4 and N6 fill that gap, and N4 sweeps the skew.
3. **A mechanism that predicts the levers.**
   - The zero-gradient trap explains which levers work: class weights prevent but cannot revive (R/D, G); pass@4
     prevents but does not revive at 1e-7.
   - Revival needs a gradient that does not depend on sampling a correct answer.
   - These are concrete and actionable for practitioners training yes/no judges.
4. **The negative result is reported and used.** GSM8K's null (C1, C2, C10) bounds the claim instead of being
   hidden (`LLM_CONSOLIDATED.md` F1).
5. **The toy theory is clean where it applies.** The non-negative-interaction condition and the persistence
   condition γ > α/β come with constructed failures for every lever (`FINAL_RESULTS.md` §4, last row).

### Weaknesses (most serious first)

1. **Every LLM collapse is in a constructed single-token bandit.** Codes, letters and Yes/No all restrict the policy
   to 2-4 label tokens, with exact probabilities and no generation (`llm/codes.py`; `LLM_CONSOLIDATED.md` §5).
   - The only free-form setting (GSM8K) shows no collapse, and why it was safe is unexplained: six things change
     between C2 and N1 at once (`ADVERSARIAL_v6.md` §4).
   - The skew is imposed in every real-task result (N4, N6). Real answer keys are near balanced.
   - A main-track reviewer will write: "the effect appears exactly where it was built and nowhere else."
   - A generative verifier that reasons before its verdict, or multiple choice with chain of thought, is the
     missing bridge.
2. **The mechanism is close to a known fact.**
   - Strip away the toy and the LLM result is this: a skewed policy-gradient bandit from a weak prior drifts to the
     majority, and GRPO gives no gradient to all-wrong groups.
   - The first half is the "strongest objection" already recorded in `ADVERSARIAL_v6.md` §4. The second half is
     common knowledge (DAPO's dynamic sampling exists because of it; 30-99% of batches are all-same groups,
     2509.21880).
   - The post hoc early-dip finding (`early_dip.md`: one threshold of 0.031 on the lowest "Yes" over steps 0-10
     classifies 47/54 runs) sharpens this into "whatever drives the minority below the point where it samples
     correct answers within ~10 steps loses it". That is a crisp statement, but close to tautological unless it is
     predicted ahead of time.
   - Closest prior work to position against: Li-Pandey-Chen, Schaul et al. (ray interference), Barakat et al.,
     Maniyar et al., RL Tango, Overtraining (2606.15455), F-GRPO (2602.06717) and Song et al. (2509.06941)
     (`LIT_MINORITY_RISK.md`; `FINAL_RESULTS.md` §7).
3. **Scale and statistical power.**
   - Every collapse result after C1 uses one 0.5B model with full fine-tuning and 8-bit AdamW.
   - Three seeds per cell, and seeds double as tasks (different label pairs and data draws; `ADVERSARIAL_v6.md`
     finding 8).
   - Key rates are wide. Late collapse is 1/9 per arm (Wilson 0.02-0.44; `G_SUMMARY.md` §4). The 90%→95% grader
     "cliff" is 3 vs 3 seeds, and review v7 calls it "a race, not a sharp threshold" (B3).
4. **Optimiser and step-size fragility in the grader result.**
   - The 90% grader is protected or lost depending on step size and update rule: Adam 1e-6 and SGD 3e-6 to 3e-5
     protect; SGD 1e-4, momentum SGD, Lion and Muon collapse it (`SGDM_SUMMARY.md`).
   - At 95% the fall finishes with exactly zero gradient, attributed to Adam's momentum, but only by inference
     (`ADVERSARIAL_v7.md` B3; `sgd2` pending).
   - No run clips gradients: `clip_grad_norm_(params, float("inf"))` in `llm/codes.py`. Yet the one late collapse
     followed gradient events of norm 56 and 160 (`ADVERSARIAL_v7.md` C3). Practitioners clip at 1.0, so the
     late-collapse finding may not survive standard practice.
5. **Much of the held-out multiple-choice loss is a letter prior.**
   - Letter correction closes about half the gap between GRPO and supervised training. The RL-specific residual is
     +0.06 to +0.17 on 3 seeds (`G_SUMMARY.md` §3).
   - The correction is post hoc for every arm except the registered prediction 12.
   - The cleanest real-task result (the training-set trap) compares GRPO with a reference that cannot get stuck by
     construction (`ADVERSARIAL_v7.md` A3). The proper control (excess over balanced GRPO at the same start
     success: +6-11, +16-20, +36-48 points at m = 0.5, 0.7, 0.9) is good, but must be the headline number.
6. **The grader is answer matching, not grading.**
   - With the reference answer the label is "the final number equals the key". Without it the base grader is near
     chance (0.53) (`ADVERSARIAL_v7.md` B2).
   - The real use case (RL Tango) is reference-free and co-evolving. Neither variant tests that.
7. **The fixes are known, and none is free.**
   - Forward KL, SFT mixing and class weighting are standard. Guided groups resemble off-policy guidance methods.
   - Every lever costs the majority (G: forward KL 1 gives majority 0.74-0.79; class weights 0.80-0.87) or leaves
     questions stuck (class weights 12-19%).
   - On the toy, nothing passes the registered "protected and learned" bar (T31, `FINAL_RESULTS.md` §4).
   - Standard modern levers are missing: clip-higher, entropy bonus, dynamic sampling, standard gradient clipping.
8. **Registration quality is uneven, and the tallies are not evidence.**
   - N1 was registered 18 s before launch, after a smoke test showed the result (`ADVERSARIAL_v6.md` finding 12).
   - K7 is not a true registration (`ADVERSARIAL_v7.md` A2).
   - The two primary registered LLM tests (P4, P5) both failed.
   - Predictions near-certain to hold are counted alongside real bets.
   - "X of Y hold" should not appear as support.
9. **Toy and LLM are joined loosely.**
   - The odds law is near built in with two labels (`ADVERSARIAL_v6.md` finding 2). It does not predict outcomes
     after a warm start (N5).
   - The fall model holds out of sample only at small steps (`FINAL_RESULTS.md` §3). The theory says why a
     threshold exists, not where it is (`GAP_PLAN.md` §S).
   - The toy's push-down sign is *reversed* on GSM8K (C10).
   - Most of the toy apparatus (H1-H5, Lean proofs, fall ODE, T31-T33) does not inform the LLM claims.
10. **Attribution and novelty risk on the theory.**
    - The non-negative-interaction condition is the instructor's (unpublished).
    - The two-prompt example may overlap his submitted paper (`FINAL_RESULTS.md` §7; `minimal_example.md` l.75,
      l.316).
    - This has to be settled before any submission that presents the theory as a contribution.
11. **Presentation.** The project has 8 phases, around 30 suites, about 25 withdrawn or narrowed readings, and
    shifting terms ("fell", "absorbed", "stuck", "collapsed" each defined per setting). As written it is a lab
    notebook. The harm-by-pass@k section is near automatic with a coin-flip base and should not be in a paper
    (`ADVERSARIAL_v6.md` finding 9).

### Questions to the authors

1. Why does GSM8K not collapse? Can one harness turn N1 into C2 step by step (the "c dial", `ADVERSARIAL_v6.md` §5,
   rank 3)?
2. Does the collapse survive when the verdict or letter comes after a sampled chain of thought, so that the
   all-wrong group is a set of distinct reasoning traces rather than one token?
3. With gradient-norm clipping at 1.0, do the late collapses and the grader "cliff" survive?
4. Is the early-dip threshold (0.031) predictive on settings not used to choose it? Is it simply ≈ 1/(G · minority
   prompts per step)?
5. At the *natural* label ratio of a verifier trained on the policy's own solutions (no imposed m), does GRPO
   collapse the minority verdict? On a task hard enough that the ratio is about 0.9 wrong?
6. Does the GRPO-vs-supervised gap on multiple choice hold at 1.5B-7B, where the base model knows more (K says
   knowledge is a dose)?
7. How do clip-higher (DAPO), dynamic sampling, an entropy bonus and the RL Tango reweighting at its published
   strength compare with your guided groups and supervised dose?
8. What exactly is new in the theory relative to the instructor's unpublished condition and paper?
9. `sgd2`: does plain SGD stop short at 95%?

### Scores

| Venue | Soundness (1-4) | Presentation (1-4) | Contribution (1-4) | Overall (1-10) | Confidence (1-5) |
|---|---|---|---|---|---|
| (a) NeurIPS/ICLR main track | 3 | 2 | 2 | **4** (borderline reject) | 4 |
| (b) NeurIPS/ICLR workshop (reasoning, RL for LLMs, failure modes) | 3 | 3 if condensed (2 as is) | 3 | **7** (accept) | 4 |
| (c) TMLR | 3 | 2 | 3 | **6** (major revision, then likely accept) | 4 |

Rationale:
- **(a) Main track.** Within its scope the work is sound. It is rejected on ecological validity (single-token,
  imposed skew, 0.5B, 3 seeds) and incremental novelty relative to known parts.
- **(b) Workshop.** A workshop values a careful, well-controlled failure-mode study with an actionable fix.
  GRPO-vs-supervised on identical skewed labels, the zero-gradient trap and the revival rule are exactly that.
- **(c) TMLR.** TMLR judges correctness and interest, not novelty, which suits this work. Its reviewers will still
  demand that the claims match the evidence, plus a much shorter paper.

---

## Part 2. Gap table

Cost basis, from the repo:
- **0.5B single-token runs:** about 5-10 GPU-minutes per 1,000 steps. G1 was 48 runs in about 1 h on 8 GPUs, and
  G4 was 78k steps in about 1.2 h on 8 GPUs (`GAP_PLAN.md`).
- **0.5B free-form GSM8K at 64 × 8:** 13-15 s per step, so about 2 GPU-h per 500 steps (`c0_qwen.md`).
- **Larger models:** a 1.5B LoRA fits one 4090 (`model_probe.md`), and so does 3B in int8. A 7B model with vLLM
  does not fit (`LIMITATIONS.md` §1).
- **The single-token harness needs no vLLM** (`llm/codes.py`), so 7B LoRA or QLoRA should fit with gradient
  checkpointing. This is not yet tested, and `codes.py` has no LoRA path today (about half a day of code).
- **Estimates for larger models:** 1.5B LoRA about 3× a 0.5B run; 7B QLoRA about 10-15× (unmeasured).

"Disq." means a reviewer at that venue would see the gap as grounds for rejection.

| # | Gap | Main | Workshop | TMLR | Smallest fix | 0.5B cost (8× 4090) | 1.5B-7B LoRA cost |
|---|---|---|---|---|---|---|---|
| 1 | Only single-token tasks collapse; free-form showed none | **Disq.** | State as a limit | Likely disq. unless stated as the scope | Generative grader: reason, then Yes/No. GSM8K solutions, m ∈ {0.9, 0.95, 0.99}, GRPO vs supervised-on-verdict vs guided, 3 seeds, 300-500 steps | about 27 runs × 2-3 GPU-h ≈ 60-80 GPU-h (8-10 h wall) | 1.5B: about 200 GPU-h. 7B does not fit with in-process vLLM; it would need a separate sampler GPU, so about 2× the GPUs |
| 2 | Imposed skew, no natural-ratio setting | Disq. (with 1) | Minor | Major | Verifier on the policy's own solutions to a harder set (e.g. MATH levels 3-5) where the natural share of wrong solutions is about 0.9; GRPO vs supervised vs guided, 3 seeds | Pool about 4 GPU-h, runs about 2 GPU-h; total ≈ 6 GPU-h | 1.5B ≈ 15 GPU-h; 7B ≈ 40-60 GPU-h |
| 3 | One 0.5B model | **Disq.** | Minor | Major | Core cells only, at 1.5B (and ideally 7B): N4 m ∈ {0.7, 0.9} × {GRPO, supervised, guided}, N6 m ∈ {0.9, 0.95} × {GRPO, supervised}, 3 seeds = 30 runs. Plus one other family (Llama-3.2-1B or 3B) | Not applicable | 1.5B: about 10-15 GPU-h. 7B QLoRA: about 50-70 GPU-h (7-9 h wall) plus half a day adding LoRA to `codes.py` |
| 4 | 3 seeds; wide intervals on headline rates | Major | Minor | Major | Raise the headline cells to 8 seeds: N4 m = 0.9 GRPO/supervised, G dose/guided, N6 m = 0.9/0.95/0.99 GRPO/supervised, N3 block A. Report Wilson or bootstrap intervals | about 60 runs ≈ 8 GPU-h (1 h wall) | × 3 (1.5B), × 12 (7B) |
| 5 | Early-dip "predictor" is post hoc | Major | Minor | Major | Register the dip rule (lowest minority success in steps 0-10 below the point where E[correct minority samples per step] < 1, i.e. about 0.03 here) and test it on fresh cells: grader at m = 0.92, 0.95 across an lr grid for SGD and Adam; codes at m = 0.6-0.75; multiple choice per question | about 40 runs ≈ 5 GPU-h | 1.5B ≈ 15 GPU-h |
| 6 | No gradient clipping; late collapse and optimiser events may be artefacts | Major | Minor | Major | Rerun the late-collapse arms (9 seeds) and the 90/95% grader with clip 1.0 | about 30 runs ≈ 10 GPU-h (the 10,000-step arms dominate) | not needed |
| 7 | Missing modern baselines (clip-higher, dynamic sampling, entropy bonus, RL Tango 1/√ at the published setting, NSR at stronger weight) | Major | Minor | Moderate | 5 arms × {codes m = 0.95, MCQ m = 0.9, grader m = 0.95} × 3 seeds | 45 runs ≈ 8 GPU-h | 1.5B ≈ 25 GPU-h |
| 8 | Implementation-specific? (own GRPO, restricted label space, bf16 logits, 8-bit Adam) | Moderate | No | Moderate | Reproduce one cell (grader m = 0.95, GRPO vs supervised) in verl or TRL with free-text generation and a parser | about 5 GPU-h plus 1 day of engineering | about 15 GPU-h at 1.5B |
| 9 | Why GSM8K was safe (six confounds) | Major for the "regime statement" | No | Moderate | The c dial from N1 to C2 in one harness (`ADVERSARIAL_v6.md` §5, rank 3) | about 48 runs ≈ 3-5 GPU-h plus 1-1.5 days of code | 1.5B ≈ 15 GPU-h |
| 10 | Multiple-choice held-out loss is mostly prior; the corrected residual is post hoc | Moderate | No | Moderate | Register the letter correction; report it per question with a bootstrap over questions; add the 8 seeds from row 4 | 0 (reanalysis) | 0 |
| 11 | Grader with the reference is answer matching | Moderate | Minor | Moderate | Rename it in the text. Row 1 or row 2 gives a real grading task | 0 | – |
| 12 | Theory attribution (instructor's condition and two-prompt example) | **Disq.** if the theory is claimed as ours | Disq. if claimed | **Disq.** if claimed | Ask the instructor. Cite his work, or make him a coauthor, or claim only what is ours (persistence condition γ > α/β, the per-lever constructed failures) | 0 | 0 |
| 13 | Novelty positioning against Maniyar, RL Tango, Overtraining, Li-Pandey-Chen, F-GRPO, ray interference | Major | Minor | Minor | Related-work section with one table: setting, skew sweep, supervised baseline, revival. Read the full texts flagged "abstract only" in `ADVERSARIAL_v6.md` §6 (Fan et al. 2601.15609 in particular) | 0 | 0 |
| 14 | Presentation: a lab-notebook sprawl | Major | Major | Major | Rewrite around Part 3 below; one glossary; no prediction tallies in the main text | 0 | 0 |
| 15 | `sgd2` pending (see below) | Minor | No | Minor | Finish the 12 runs | about 2 GPU-h (running) | – |

**How `sgd2` changes the paper** (`PREREG_SGD2.md`):

- **Predictions 1 and 2 both hold** (plain SGD stops short at 95%, and falls less deep than Adam):
  - The fall past the zero-gradient point is carried by momentum. The 90%→95% grader cliff then belongs to the
    skew *and* the optimiser.
  - The grader section must say: "with plain SGD at moderate steps the grader survives 95%". That weakens the
    grader as a robust real-task collapse and turns it into a step-size and momentum story.
  - The codes result is untouched (72/72 absorbed under every optimiser; `ADVERSARIAL_v7.md` C).
  - Net effect: the unified "early dip" story gets stronger, the "RLVR collapses graders" headline gets weaker, and
    the practical advice becomes "momentum and fixed-size optimisers make it worse".
  - A main-track reviewer would read this as more fragility. A workshop or TMLR reviewer would read it as a useful
    mechanistic result.
- **Prediction 1 fails and 2 holds** (SGD also collapses at 95%, but less deeply):
  - This is the cleaner paper: the skew alone pushes the minority out of the region where it samples correct
    answers, and the optimiser sets only the depth.
  - The grader collapse becomes optimiser-robust at 95%. Write "skew decides, optimiser sets depth".
- **Prediction 2 fails** (SGD falls as deep as Adam):
  - Review v7 B3 ("carried by Adam's momentum") is wrong and must be removed from the summaries.
  - The early-dip account needs a different explanation of how the minority keeps falling with zero gradient,
    which is impossible under plain SGD unless the gradient was not in fact zero. Check `grad_norm` first.
- **In every case:** 3 seeds × 2 rates, and m = 0.99 has only 10 "Yes" items. Report it as a check, not a finding.

---

## Part 3. The single story, main text vs appendix, cuts

### The story

> **When the minority shares a short output with the majority, RLVR can erase it, and supervised training on the
> same labels does not.**
>
> - A skewed batch pushes the minority's answer down in the first few steps, under both GRPO and supervised
>   training.
> - Supervised training recovers. GRPO does not if the minority falls below the point where it still samples
>   correct answers: from then on every minority group is all-wrong, and the gradient is exactly zero.
> - What decides it is how deep the early dip goes. That depends on the skew, the step size and update rule, and
>   prior knowledge.
> - Only a gradient that does not need a correct sample revives it: a supervised dose, guided groups, or KL to the
>   pre-RL model.
> - On free-form GSM8K procedures the model already tells apart, nothing collapses.

The toy supplies a minimal explanation and the boundary conditions: no fall with non-negative interactions; the
minority stays down only when γ > α/β. It is not presented as a predictive model of the LLM.

### Main text (about 9 pages)

1. A figure: GRPO vs supervised over time on codes at m = 0.95, every step logged, zero-gradient steps marked
   (N3 block A; `LLM_CONSOLIDATED.md` §6, fig. 3).
2. Toy, about 1 page:
   - P1 confirmatory (A1 20/20);
   - the non-negative-interaction condition with T30, with attribution;
   - the two-prompt example and the persistence condition.
3. Real tasks:
   - N4 dose curve;
   - the training-set trap stated as the excess over balanced GRPO (+36-48 points at m = 0.9);
   - G's letter-corrected residual (+0.06 to +0.17), labelled post hoc unless it is registered.
4. Grader:
   - N6 at 90/95/99%, GRPO vs supervised, named "answer-matching grader";
   - the reference-free variant as a limit.
5. What decides the outcome:
   - early dip across optimisers (`early_dip.md`, `SGDM_SUMMARY.md`, `sgd2`);
   - knowledge dose (K, at 70-95% only).
6. Prevention and revival: one table across codes, MCQ and grader (R/D + G), including majority cost.
7. Boundary: GSM8K null (C2, C10), presented as the regime statement.

### Appendix

- H1-H5 and the base reproduction.
- Lean proofs, the odds law and the fall ODE.
- T31-T33 (resets, pass@k) and the Li-Pandey-Chen replication.
- C1, C5, C7-C9, N5, the full O/K and Muon tables, late collapse (with intervals), the K = 3 results and the label
  checks (N3 blocks C and G).
- All registration logs.
- Harm-by-pass@k, if kept at all.

### Claims to cut or soften (each already flagged in a source file)

| Claim | Action | Source |
|---|---|---|
| "Class imbalance causes collapse" (stated for LLMs) | Toy only. In LLMs, imbalance is not necessary (balanced GRPO traps 13-15% of MCQ minority questions) and alone it is weak in the literature | `ADVERSARIAL_v7.md` A3; `LIT_MINORITY_RISK.md` |
| "GRPO does more damage than supervised" (held-out MCQ) | "A stronger letter prior, plus a post hoc residual of +0.06 to +0.17" | `ADVERSARIAL_v7.md` A1; `G_SUMMARY.md` §3 |
| "Adam-specific"; "only Adam protects at 90%" | Cut (withdrawn) | `SGDM_SUMMARY.md` |
| "Depth spans 22 orders"; "edge of floating point" | Cut | `ADVERSARIAL_v7.md` C2 |
| "Ongoing anchor" as the reason for prevention | Cut | `ADVERSARIAL_v7.md` C3 |
| "Cannot revive" | "No update within the horizon at p ≈ 1e-7" | `ADVERSARIAL_v7.md` C4 |
| "Safe up to 90%" | Give 500 steps 3/3, 1 of 9 late collapses at 3,000 steps, optimiser-dependent | `ADVERSARIAL_v7.md` B1; `G_SUMMARY.md` §4 |
| "Grading skill"; "RL Tango failure reproduced" | "Answer-matching grader"; RL Tango as motivation only | `ADVERSARIAL_v7.md` B2 |
| "A cliff between 90% and 95%" | "A race decided in the first ~10 steps" | `ADVERSARIAL_v7.md` B3 |
| Revived graders "working" | Balanced accuracy 0.74-0.90, around the untrained 0.85; only KL-to-start is better | `ADVERSARIAL_v7.md` B4 |
| K's 99% cell; "the bar rises with skew" | Drop the 99% cell; one knowledge bar of about 0.72 does as well | `ADVERSARIAL_v7.md` C5 |
| K7 "registered, holds" | Descriptive, post hoc | `ADVERSARIAL_v7.md` A2 |
| Odds law "confirmed in the LLM" | Cut; at most the three-label sign check | `FINAL_RESULTS.md` §7; `ADVERSARIAL_v6.md` finding 2 |
| "Threshold at m = 0.6/0.7"; "permanent" (codes) | "A band, m ≈ 0.6-0.8; 11 of 82 falls recovered" | `LLM_CONSOLIDATED.md` §4 |
| "Every optimiser collapses" | Codes only (72/72); the grader depends on step size and update rule | `SGDM_SUMMARY.md` |
| Harm by pass@k crossover (LLM) | Cut from the main text | `ADVERSARIAL_v6.md` finding 9 |
| "X of Y predictions hold" as evidence | Move to the appendix; note N1's 18-second registration | `ADVERSARIAL_v6.md` finding 12 |
| "Late collapse" as a main finding | Rare (1/9 per arm, 2-44%), unclipped Adam after sparse gradients | `G_SUMMARY.md` §4 |
| "Reference resets fix it"; "pass@k prevents" (toy) | As in `FINAL_RESULTS.md` §7 | `FINAL_RESULTS.md` §7 |
| Any theory claim that overlaps the instructor's condition or paper | Attribute, or drop until cleared | `minimal_example.md` |

---

## Part 4. Verdict

**Publishable now: at a NeurIPS/ICLR workshop on RL for LLMs, reasoning, or failure modes**, after a rewrite down
to the Part 3 story (4-8 pages). No new GPU work is needed for that, beyond finishing `sgd2`.

**TMLR is reachable in about two weeks of work.** **A main track is not reachable this cycle without new settings.**
The numbers are sound. The objection a main-track reviewer will raise is that the effect lives in single-token
bandits with imposed skew on one 0.5B model, and the one realistic free-form test came back null.

### To reach the next tier, in priority order

1. **Settle theory attribution with the instructor** (0 GPU-h). It is a blocker at every venue if the theory is
   claimed as ours.
2. **Rewrite to one story** (Part 3), with the cuts above and a related-work table against Maniyar, RL Tango,
   Overtraining, Li-Pandey-Chen, F-GRPO and ray interference (0 GPU-h). This alone makes the workshop paper.
3. **Cheap robustness**, all at 0.5B (about 30 GPU-h; roughly 4 h on 8 GPUs). With 1-3 this is TMLR-ready.
   - 8 seeds on the headline cells (row 4, about 8 GPU-h).
   - Gradient clipping at 1.0 (row 6, about 10 GPU-h).
   - Modern baselines: clip-higher, entropy, dynamic sampling (row 7, about 8 GPU-h).
   - A registered prospective test of the early-dip rule (row 5, about 5 GPU-h).
   - Register the letter correction (row 10, 0 GPU-h).
4. **Scale the core cells** to 1.5B LoRA and one other family (row 3, about 15-30 GPU-h). Add 7B QLoRA if the
   harness fits (about 50-70 GPU-h plus half a day of code). Needed for a main track.
5. **One setting that is not a single-token bandit, and has natural skew** (rows 1 and 2):
   - a generative grader that reasons before its verdict (about 60-80 GPU-h at 0.5B);
   - a natural-ratio verifier on harder problems (about 6 GPU-h at 0.5B, 40-60 GPU-h at 7B).
   This is the experiment that decides whether this is a main-track paper or a careful workshop paper. If the
   collapse survives chain of thought at natural skew, the paper becomes "RL-trained judges lose the minority
   verdict, supervised ones do not, and here is the fix". That is a main-track story. If it does not survive, the
   honest paper is the regime statement, best at TMLR.
6. **Explain GSM8K's safety** with the c dial (row 9, about 5 GPU-h plus 1-1.5 days of code). This turns the null
   into a mechanism and strengthens either outcome of step 5.

**Total for a credible main-track attempt:** about 150-250 GPU-h at 0.5B-1.5B (2-4 days on 8 × 4090), plus about
3-4 days of engineering. None of it fits before the 2026-12-17 course deadline. The course report should present
the Part 3 story at 0.5B and state rows 1-3 as limits, as `docs/EXPERIMENTS.md` "Still to do" already plans.
