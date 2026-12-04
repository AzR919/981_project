# Pre-registration: N1, nonsense codes (minority collapse in a pretrained LLM on confusable prompts)

Written 2026-12-03 before the N1 grid was launched; no grid result had been read. Code: `llm/codes.py`, job list
`llm/jobs/n1.txt` (made by `llm/jobs/make_n1.py`) on `llm-transfer` (uncommitted at launch; the code copied to the
hosts is the working tree at launch time). Exploratory: no error control across predictions.

## Why

C2 found no minority collapse in Qwen2.5-0.5B. Two explanations fit (`analysis/llm/C2_SUMMARY.md`, corrections):
the base model already told the two procedures apart (the other procedure's answer on 0.6-5.4% of samples, against
1/K in the toy), and the procedures share most of their skills. N1 removes both: prompts are codes of invented
words, two classes differ by one cue word (or more), and each class maps to a different invented single-token label.

## Setup

- Qwen2.5-0.5B-Instruct, all weights trained in fp32 with bf16 autocast. K = 2 labels.
- Policy: the next-token distribution restricted to the two label tokens, so success p(x) is exact.
- 1,000 training codes with majority share m in {0.5, 0.8, 0.95}; 200 held-out codes per class.
- Overlap of the 5 filler words: high (all from one shared pool), mid (3 class-specific), low (all class-specific).
- Rules: sampled GRPO (G = 8), the exact expected GRPO update (W_G(p) grad p), supervised cross-entropy (SFT).
- Optimisers: AdamW lr 1e-6 (the C-series rate) and SGD lr 1e-4. 1,000 steps, 64 codes per step, 3 seeds.
- Push: at the base model, per-class gradients of mean success and of the expected update on 256 codes per class
  (SGD geometry), giving c in R = c m/(1 - m) and cos(grad p_A, grad p_B).
- Absorbed: p < 1e-3. "Minority" is class 1 (the class with share 1 - m).

## What was seen before writing this (smoke test, `~/rlvr_results/llm/n1smoke/`)

- Push, high overlap, seed 0: base mean success 0.52 and 0.42; cos(grad p_A, grad p_B) = -0.98; c = 1.04.
- One run, high overlap, m = 0.95, GRPO, Adam lr 1e-5 (not in the grid), 50 steps: held-out majority 1.0, minority
  5e-11, all minority codes absorbed.
- Learning-rate calibration at m = 0.5, high overlap, GRPO, seed 0, 300-600 steps: Adam 1e-6, 3e-6, 1e-5 learn both
  classes (held-out mean >= 0.999). SGD 1, 0.1 and 1e-3 lose one class even at balance; SGD 1e-4 learns both.
  Rule used: Adam at the C-series rate; SGD at the largest grid rate that learns both classes at balance.

## Predictions

1. **Validity.** In all 9 push measurements, the base mean success of each class is in [0.2, 0.8].
2. **First step.** At high overlap c is in [0.5, 2] in 3/3 seeds (with no class information in the shared part the
   odds law gives c = K - 1 = 1). cos(grad p_A, grad p_B) < 0 in all 9. The median c over seeds is lower at low overlap
   than at high overlap.
3. **Main.** GRPO, Adam, high overlap, m = 0.95: held-out minority mean success at step 1,000 below 0.01 in 3/3 seeds;
   at m = 0.5 both classes >= 0.9 in 3/3 seeds.
4. **Control.** SFT, Adam, high overlap, m = 0.95: held-out minority mean success >= 0.9 in 3/3 seeds.
5. **Dose.** For GRPO, the held-out minority absorbed share at step 1,000 (seed median) does not decrease from
   m = 0.5 to 0.8 to 0.95, in at least 5 of the 6 (overlap, optimiser) cells.
6. **Overlap.** GRPO at m = 0.95: the minority's held-out mean log10 success at step 1,000 (seed median) is lower at
   high than at low overlap, for both optimisers.

The exact-update arm (SGD) and every number not named above are exploratory and reported descriptively.
