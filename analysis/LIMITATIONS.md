# Limitations, design confounds and intervals (draft for the final report; updated 2026-12-14)

Each item says what the limit is, why it matters and what would close it. Where a summary or the results ledger
(`FINAL_RESULTS.md`) is stronger than this file, this file wins. Sections 1-4 were added after the publication review
of 2026-12-14; section 5 keeps the draft of 2026-12-09.

## 1. Scope: what the evidence does not cover

1. **Only tasks with a shortcut answer collapse.** In every LLM task that collapses (invented codes, ARC letters,
   the yes/no grader), one answer that ignores the prompt earns the majority's reward. The policy chooses among 2-4
   label tokens, with no generated reasoning. The one task where the model writes reasoning before answering (GSM8K,
   two procedures) did not collapse; the majority helped the minority. We cannot say anything about chain-of-thought
   RL. Closing it: a grader that reasons before its Yes/No.
2. **Small models.** Almost all LLM collapse results are Qwen2.5-0.5B-Instruct. Our knowledge-dose result suggests
   that models which already know more are better protected, and suite B (2026-12-15, `analysis/llm/BIG_SUMMARY.md`)
   agrees: at Qwen2.5-1.5B the 95% grader is protected 3/3 and only the 99% grader collapses 3/3. Closing it: the
   core cells at 7B, and a second model family.
3. **The skew is imposed.** We set the 80-99% imbalances. We did not find one in an existing dataset or training
   run. The grader is the closest natural case: most of a weak model's solutions are wrong.
4. **Thin statistics.** Most LLM cells have 3 seeds. Continuous results are reported as per-seed values or ranges,
   not intervals. Rerunning the same seed on the GPU moves results by up to 0.03 (G prediction 1), about the size of
   some thresholds. No correction is applied across the roughly 95 LLM predictions, and some were informed by
   disclosed pilots or smoke runs (O/K, N1, N5); the "x of y hold" tallies are counts, not a combined test.
5. **The mechanism is known.** The push through shared weights is ray interference (Schaul et al. 2019; the
   closed-form push is in Li, Pandey and Chen). The lock-in is the vanishing gradient of a saturated softmax policy
   (Razin et al., ICLR 2024; Mei et al.), of which GRPO's zero advantage on all-wrong groups is the sharpest case.
   RL Tango (2505.15034) describes the grader collapse and fixes it with class reweighting. What is ours is the
   measurement:
   - GRPO compared with supervised training on the same skewed labels;
   - the skew sweep and the grader cliff between 90% and 95%;
   - the prevention and revival grid;
   - the six-optimiser study.

   Fan et al. (2601.15609, "semantic coupling") still needs reading as the closest prior work on cross-prompt
   effects.
6. **The minority is not always "initially solved".** On the codes and on the grader without the reference, the
   minority starts at chance. There it is a minority the model can learn, not one it already solves. Only multiple
   choice and the grader with the reference start from real competence.

## 2. Design confounds: known, not fixed, need new runs

| Confound | Where | What it may distort | Fix |
|---|---|---|---|
| No gradient clipping | `llm/codes.py` clips at infinity (it only measures the norm) | The late grader collapse at 90% followed unclipped spikes of norm 105 and 405 after a long zero-gradient stretch. Late-collapse and optimiser results may reflect instability | Rerun the late-collapse and grader cells with clipping at 1.0 |
| The warm-start pool shrinks with the skew | `warm_start` samples minority examples from `task["train"]`, which has fewer of them at higher m (10 codes at 99%) | The knowledge-dose result (more skew needs more warm start) is mixed with data scarcity at every skew | Draw the warm start from a fixed pool independent of m |
| Seed picks the label words | `pick_labels` seeds the label choice | A seed that fails cannot be told apart from a bad label pair | Fix the labels and vary seeds separately; at least 5 seeds where survival is near 50% |
| Step size and update geometry are entangled | Lion and Muon were not run at small steps on the 90% grader | "Fixed-size updates collapse it" could be "large steps collapse it" | Run small-step Lion and Muon at 90% |
| GRPO and supervised training are not matched | Different losses, step sizes and progress per step | Part of the GRPO-supervised gap may come from the mismatch | Match on training progress or step size, or report the gap as descriptive |
| The early-dip story is post hoc | `early_dip.md` | It was fit on the same runs it describes | Pre-register a rule and test it on fresh cells |

## 3. Intervals for the headline counts

Wilson 95% intervals over runs (seeds pooled across cells where the claim pools them).

| Claim | Runs | 95% interval |
|---|---|---|
| Codes minority absorbed, all six optimisers | 72/72 | 0.95-1.00 |
| Revival with a non-vanishing push on the correct answer | 23/24 | 0.80-0.99 |
| Revival without one | 1/33 | 0.01-0.15 |
| NSR-type rules stay absorbed | 18/18 | 0.82-1.00 |
| Protected from the start, still protected at 10× length | 20/21 | 0.77-0.99 |
| Grader at 95%/99%, Adam collapses | 6/6 | 0.61-1.00 |
| Grader at 95%/99%, plain SGD ends always "No" | 12/12 | 0.76-1.00 |
| Grader at 95%, Muon collapses | 6/6 | 0.61-1.00 |
| Grader at 90%, moderate SGD and Adam protect (500 steps) | 12/12 | 0.76-1.00 |
| Grader at 90%, large or fixed-size steps collapse | 14/15 | 0.70-0.99 |
| Multiple choice, dose or guided groups leave no question stuck (m = 0.7, 0.9) | 12/12 | 0.76-1.00 |
| Multiple choice, revival by dose or guided groups | 6/6 | 0.61-1.00 |
| Late collapse, per arm (codes and grader) | 1/9 | 0.02-0.44 |

Cells with 3 seeds alone (for example "Adam protects the 90% grader, 3/3") have a Wilson interval of 0.44-1.00 and
should be stated as such.

## 4. What is not a limitation (checked)

- The GSM8K exceptions (one seed at 95% degraded broadly; one 16-prompt seed degenerated) are reported in
  `analysis/llm/c2.md` and `EXTRAS_2026-11-24.md`.
- No leakage between training and held-out data was found in the codes, ARC or the grader.
- The non-negative-interaction condition is the instructor's and is credited to him; he would be the advisor on any
  paper.

## 5. Earlier limits (draft of 2026-12-09: GSM8K phase, toy, setup)

1. **Model size.**
   - We train models of 0.5B–1.7B (probes up to 3B). 7B/8B do not fit on one RTX 4090 with in-process
     sampling: vLLM's bf16 copy (about 15 GB) plus the training state is over 24 GB.
   - vLLM 0.34 has no bitsandbytes 4-bit path, and GSM8K is nearly solved at that size (Qwen2.5-7B base
     p̂ 0.96).
   - Llama-3.1-8B also needs a separate licence.
   - Most RLVR papers in our notes use 7B–8B (20 and 16 of 75 notes).
2. **Binary rewards only.** Every result assumes a deterministic 0/1 verifier, apart from the
   deliberately flipped-verifier ablations. The exact-gradient collapse of Huang et al. (2611.14467)
   needs graded rewards and is not covered. Reference resets were dropped for this reason.
3. **No autoregressive structure in the toy.** The L answer tokens are independent given the prompt.
   Length effects (Suk & Duan's 1/T) are therefore only partly represented: the toy has fixed L, and
   token aggregation is tested only in the LLM (C9).
4. **Cut LLM experiments.** The LLM drift predictor (P3 transferred) and the LLM group-size test were
   cut. P2 (kick size against noise) and P3 are toy-only.
5. **Family differences are confounded with the training method.** Qwen-0.5B is trained with full
   fine-tuning in fp32 with 8-bit Adam; SmolLM2 and Llama with LoRA and AdamW, at different learning
   rates. A cross-family difference cannot be attributed to the family alone.
6. **Sampler–trainer mismatch.** vLLM samples in bf16 while the learner computes log-probs from fp32
   master weights (full fine-tuning) or a merged LoRA. There is no importance correction. The SmolLM2
   pilots collapsed after about 100 steps at every learning rate but the highest (see HANDOFF 3g).
7. **GSM8K contamination.** Qwen's base p̂ is 0.42 on train problems against 0.32 on test. "Held-out"
   C1 problems are other train problems, so test-set results are reported separately.
