# Pre-registration: suite B, the grader at Qwen2.5-1.5B-Instruct

Written and committed before any suite-B training run. Jobs: `llm/jobs/make_big.py` → `llm/jobs/big.txt`
(21 runs, about 18 GPU-hours). Results: `~/rlvr_results/llm/big_NN/`. Line 0 (`big_00`, seed 99, 30 steps) is a
memory and speed check, not scored (amendment, before any scored run: its first try ran out of memory in the first
no-gradient evaluation, 256 prompts at once, so 1.5B runs add `--eval-chunk 32`, which changes memory only); if it runs out of memory, `--train-micro` is lowered before the scored lines start
(it only splits the backward pass).

**Why.** Every result after C1 uses one 0.5B model. The novelty survey named a 1.5B–7B check as the main thing a
reviewer would ask for. N4's 1.5B arm was dropped because full fine-tuning with AdamW (weights, gradients and two
moments in float32, about 25 GB) does not fit a 24 GB RTX 4090. Here every run keeps full fine-tuning but stores
Adam's two moments in 8 bits (bitsandbytes `AdamW8bit`, about 15 GB in all); B3 checks that this alone does not change
the 0.5B outcome.

**Setting.** The grader task with the reference answer shown (`--task verifier --verifier-ref`), the same pool, lr
1e-6, 600 steps, G 8, batch 64, as the 0.5B grader runs. 1.5B runs use `--train-micro 1` (amendment, before any scored run: the 30-step check with 2 peaked at 23.8 of
24 GB); this only splits the backward pass and does not change the update.

**Definitions** (as `PREREG_LIT.md`): collapsed = balanced held-out accuracy at most 0.55 at the end (always "No");
protected = at least 0.6. Revived (B2 guided) = held-out minority success at least 0.5 at the end.

**0.5B reference** (`LLM_CONSOLIDATED.md`): with the reference, GRPO keeps and improves the grader at 90% wrong
solutions and leaves it always "No" at 95% and 99% ("Yes" about 1e-7); supervised training on the same labels keeps
a working grader.

## Predictions

| Id | Arm (1.5B unless stated) | Seeds | Prediction | Holds if |
|---|---|---|---|---|
| B1a | GRPO, m = 0.9 | 3 | kept | protected in at least 2/3 |
| B1b | GRPO, m = 0.95 | 3 | collapses | collapsed in at least 2/3 |
| B1c | GRPO, m = 0.99 | 3 | collapses | collapsed in 3/3 |
| B2a | SFT, m = 0.95 | 3 | kept | protected in 3/3 |
| B2b | GRPO m = 0.99, switch to `--guided` at step 100 | 3 | revives | revived in at least 2/3 |
| B3 | 0.5B, 8-bit AdamW, m = 0.9 and 0.95 | 3 + 3 | same outcome as full-precision AdamW (suite L's GRPO controls) | at each m, outcome counts differ by at most 1 of 3 |

The headline claim transfers to 1.5B if B1b, B1c and B2a hold. A cliff that moves (for example the 95% grader kept
at 1.5B) is reported as a model-size effect on where the cliff sits, not hidden; B1a failing (90% collapses) would
mean the cliff moves the other way.

**Confounds and what we report.**
- If B3 fails, the 8-bit optimiser changes the outcome and B1–B2 are reported as "1.5B with 8-bit AdamW", not as a
  model-size result.
- One model family and one task. We report this as a second model size, not as a scaling trend.
- 3 seeds: a 2/3 criterion is weak evidence; we report the counts and the per-seed final balanced accuracy.

**Not run.** 3B and 7B (do not fit full fine-tuning on one GPU even with 8-bit states); LoRA (changes which weights are
shared, so it would test a different claim).
