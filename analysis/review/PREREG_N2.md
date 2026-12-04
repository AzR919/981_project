# Pre-registration: N2, the toy's levers, dose curve and K = 3 in the nonsense-code setting

Written 2026-12-03 before the N2 grid was launched; no N2 grid result had been read. Code: `llm/codes.py` and
`llm/jobs/make_n2.py` (`n2.txt`) on `llm-transfer`. Exploratory; no error control across predictions.

## Setting

N1's setting (`PREREG_N1.md`, `analysis/llm/N1_SUMMARY.md`): Qwen2.5-0.5B-Instruct, codes of invented words, exact
label probabilities, overlap "high" only (N1 found overlap makes no difference), sampled GRPO with G = 8 under AdamW
lr 1e-6 unless stated, 1,000 steps of 64 codes, 3 seeds, held-out codes (200 per class). "Minority" is class 1 (for
K = 3, classes 1 and 2). Absorbed: held-out minority mean success below 1e-3. Each lever is run at m = 0.8 and 0.95.

| Arm | Toy result it repeats |
|---|---|
| Plain GRPO (same code as the arms) | P1 / N1 |
| Forward KL to the base model, β ∈ {0.03, 0.1, 0.3, 1} (exact KL over the labels) | A2 (confirmatory): forward KL protects |
| Reverse KL to the base model, same β | v3g, T31: weak reverse KL does not protect; strong caps the majority |
| KL to the latest policy (resets): reverse β = 1 every N ∈ {10, 50, 250} steps; forward β = 1 every 50 | T31: long intervals protect, short ones behave like GRPO |
| pass@k, unbiased (`rloo_k`), k ∈ {2, 4, 8} | A3 (confirmatory), T32, T33 |
| Class-balanced supervised warm start to p0 ∈ {0.7, 0.9, 0.99}, then GRPO | A5 (confirmatory at m = 0.7), T23 (fails at m = 0.9) |
| Dose: m ∈ {0.55, ..., 0.75}, GRPO (Adam) and the exact update (SGD lr 1e-4) | P1, odds law (R > 1 for m > 0.5 when c = 1) |
| K = 3: m ∈ {1/3, 0.5, 0.7, 0.9}, GRPO; supervised at m = 0.9; first-step push | the toy's main K; the instructor's "more than two groups" |

## What was seen before writing this

N1 in full. A smoke test of the new options at Adam lr 1e-5 (not the grid's rate), m = 0.95, seed 0, 30 steps:
forward KL 0.3 kept the minority at 0.11; reverse KL 1 with resets every 10 steps and pass@4 (sampled) both absorbed
it; a warm start to 0.9 (30 supervised steps) still absorbed it; K = 3 at m = 0.9 absorbed both minority classes; the
exact pass@4 update under SGD 1e-4 kept the minority at 0.09. K = 3 push, seed 0: base success 0.46, 0.40 and 0.06 for
the three classes (the third label has a low prior).

## Predictions

1. **Forward KL protects.** β ∈ {0.1, 0.3, 1}: no run (18) has the held-out minority absorbed at step 1,000.
2. **Weak reverse KL does not.** β ∈ {0.03, 0.1}: the minority is absorbed in all 12 runs.
3. **Strong reverse KL caps the majority.** β = 1: held-out majority mean below 0.99 at step 1,000 in all 6 runs.
4. **Resets.** The seed-median final minority success is non-decreasing in N (10, 50, 250) at both m; with N = 10
   the minority is absorbed in all 6 runs.
5. **pass@k protects at a cost.** pass@4: the minority is not absorbed in at least 5 of 6 runs and ends above plain
   GRPO's in 6 of 6 seed-matched pairs; the majority's held-out mean at step 100 is below plain GRPO's in at least
   5 of 6 pairs.
6. **A head start alone does not protect at high share.** Warm start, m = 0.95: absorbed in all 9 runs.
7. **Dose.** GRPO (Adam): the seed-median absorbed share is non-decreasing over m = 0.55, 0.6, 0.65, 0.7, 0.75;
   at m = 0.55 the minority's lowest held-out mean is below its start in 3 of 3 seeds.
8. **K = 3.** m = 0.9: both minority classes absorbed in 3/3; m = 1/3: no class absorbed in 3/3; supervised at
   m = 0.9: both minority classes ≥ 0.9 in 3/3.

**Validity for K = 3:** runs where a class's base held-out mean is below 0.1 are reported separately.
Everything else (warm start at m = 0.8, β = 0.03 forward, the exact-update dose arm, the K = 3 push, harm measures)
is descriptive.
