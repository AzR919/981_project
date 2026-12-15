# N2: the toy's levers, dose curve and K = 3 in the nonsense-code LLM setting

> **Later corrections** (on branch `vermillion`, not yet on `main`). `analysis/llm/N3_SUMMARY.md` ("What changes in the project's account") and `analysis/review/ADVERSARIAL_v6.md` narrow some claims below: the code-setting threshold is a band (screened label pairs absorb 0/3 to 2/3 at m = 0.55–0.8), not a sharp point, and the 0.99 warm-start failure is an optimiser overshoot after a long zero-gradient stretch. They override the text below.

All 162 jobs finished on 8 GPUs (tag `n2`, 0 failed): 159 training runs and 3 first-step measurements. Pre-registered
in `analysis/review/PREREG_N2.md` (committed before launch). Exploratory. `llm/analyze_n2.py` regenerates `n2.md`,
`llm/harm_n1.py --by-arm` regenerates `n2_harm.md`. Raw: `~/rlvr-data/n2`, lab `~/rlvr_results/llm/n2/<host>/`.

Setting: N1's (`N1_SUMMARY.md`), overlap "high", sampled GRPO (G = 8), AdamW lr 1e-6, 1,000 steps, 3 seeds, held-out
codes. Plain GRPO absorbs the minority (below 1e-3) in 6/6 runs at m = 0.8 and 0.95.

## Levers at m = 0.95 (held-out codes, step 1,000; three seeds)

| Lever | Minority end | Majority end | Majority at step 100 | Training-mix pass@1 / pass@64 | Toy result |
|---|---|---|---|---|---|
| Plain GRPO | 8e-8 to 2e-6 | 1.00 | 1.00 | 0.950 / 0.950 (start 0.506 / 0.999) | P1 |
| Forward KL to base, β = 0.03 | 0.99-1.00 (lowest 3e-4 to 8e-4) | 0.995 | 0.99 | 0.995 / 1.000 | A2: protects |
| Forward KL, β = 0.1 / 0.3 / 1 | 0.95-0.97 / 0.88-0.93 / 0.62-0.82 | 0.97-0.99 / 0.94-0.95 / 0.76-0.87 | same | 0.979 / 0.944 / 0.779 | (cost grows with β) |
| Reverse KL to base, β = 0.03 / 0.1 / 0.3 | absorbed in 9/9 | 1.00 | 1.00 | 0.950 / 0.950 | v3g, T31: weak does not protect |
| Reverse KL, β = 1 | 0.58-0.82 | 0.81-0.95 | 0.81-0.92 | 0.871 / 1.000 | T31: strong caps the majority |
| Resets (reverse β = 1) every 10 / 50 / 250 steps | absorbed 3/3 / absorbed 2/3 / **1.00 in 3/3** | 1.00 | 1.00 / 0.98-1.00 / 0.81-0.92 | 0.950 / 0.951 / **1.000 / 1.000** | T31: long intervals protect |
| Resets (forward β = 1) every 50 steps | **1.00 in 3/3** | 1.00 | 0.90-0.95 | **1.000 / 1.000** | |
| pass@2 / pass@4 / pass@8 (unbiased) | 1.00 in 2/3 / 0.92-0.98 / 0.77-0.83 | 1.00 / 0.98-0.99 / 0.90-0.96 | 1.00 / 0.89-0.97 / 0.70-0.81 | 1.000 / 0.983 / 0.900 | A3, T32, T33: protects, slower |
| Warm start to 0.7 / 0.9 / 0.99, then GRPO | absorbed 2/3 / **1.00 in 3/3** / absorbed 1/3 | 1.00 | 1.00 | 0.950 / 1.000 / 1.000 | T23: p0 = 0.5 fails at m = 0.9 |

At m = 0.8 the picture is the same, with more arms protecting: reverse KL 0.3 recovers to 1.0 after falling to 6e-5 to
2e-4, resets every 10 steps recover in 2 of 3 and every 50 in 3 of 3, warm starts protect in 9/9. Full tables in `n2.md`.

## Dose and K = 3

| m (K = 2) | 0.55 | 0.6 | 0.65 | 0.7 | 0.75 | 0.8 | 0.95 |
|---|---|---|---|---|---|---|---|
| GRPO, Adam: runs absorbed | 0/3 | 1/3 | 1/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| Exact update, SGD: runs absorbed | 0/3 | 2/3 | 2/3 | 3/3 | 3/3 | 3/3 | 3/3 |

- The collapse needs more imbalance than the first step suggests. With c ≈ 1 the push already exceeds the minority's
  own pull for any m > 0.5, but absorption starts at m = 0.6 and is certain from 0.7, as in the toy ("the first step
  does not decide the outcome", `analysis/v3j/SUMMARY.md`). The run absorbed at 0.6-0.65 is seed 1, whose minority
  starts lowest (base 0.28-0.29 against 0.67 for the majority).
- **K = 3** (majority share m, the other two classes split the rest): at m = 0.5, 0.7 and 0.9 both minority classes are
  absorbed in 9/9 runs (at m = 0.5 each minority class has 25%, and the odds law with c = K − 1 = 2 gives R = 2);
  supervised training keeps every class at 1.00 at m = 0.9. At balance two of three seeds learn all classes; in seed 2
  the class with the low-prior label (base 0.05) is absorbed even at balance.

## Registered predictions: 4 of 8 hold

| Prediction | Result |
|---|---|
| 1. Forward KL β ≥ 0.1: no run absorbed | holds (0/18; also 0/6 at β = 0.03) |
| 2. Reverse KL β ≤ 0.1: all absorbed | holds (12/12) |
| 3. Reverse KL β = 1: majority < 0.99 in all | holds (6/6; 0.81-0.96) |
| 4. Resets: median minority non-decreasing in N; N = 10 absorbed in all 6 | **fails**: the ordering holds, but N = 10 absorbs 4 of 6 (2 recover at m = 0.8) |
| 5. pass@4 protects (≥ 5/6), above GRPO (6/6), majority slower at step 100 (≥ 5/6) | holds (6/6, 6/6, 6/6) |
| 6. Warm start, m = 0.95: absorbed in all 9 | **fails**: 3 of 9 (warm 0.9 protects 3/3) |
| 7. Dose: absorbed share non-decreasing in m; first decline at m = 0.55 in 3/3 | **fails** on the second part (1/3; the first part holds). Evaluation every 25 steps can miss a brief early dip |
| 8. K = 3: m = 0.9 both absorbed; m = 1/3 none; supervised keeps both | **fails** on m = 1/3 (seed 2, the low-prior label); the other two parts hold |

## Reading

- **The toy's lever results carry over.** Forward KL to the start model protects at every strength tried, at a cost to
  the majority that grows with β. Weak reverse KL does not protect, and strong reverse KL protects only by holding
  the majority back. pass@k protects, slows the majority and, at k = 8, caps it. Group size was not tested here.
- **Resets with long enough intervals are the best lever in this setting:** both classes end at 1.00, so the training
  mix reaches pass@1 = pass@64 = 1.000 with no harm left at step 1,000. The cost is speed: the majority is at 0.81-0.95
  at step 100. Short intervals behave like plain GRPO, as in the toy (T31). Unlike the toy, where resets kept the
  minority near 0.8 within 100,000 steps, here it reaches 1.00; the horizon and optimiser differ.
- **A warm start can protect, against the toy's T23.** A class-balanced supervised phase to 0.9 kept the minority at
  1.00 in 3/3 runs at m = 0.95 (lowest 0.89), but 0.7 failed in 2/3 and 0.99 failed in 1/3, so it is not reliable.
  It fits the separation explanation of C2: once supervised training has taught the model to tell the classes apart,
  the majority's push is weak. The failure at 0.99 is not explained.
- **Harm follows the minority.** Every arm that keeps the minority has no crossover (the start model never beats it at
  any k up to 64); every arm that loses it has the start model winning from k = 12-16 on the training mix and
  coverage 10^3.5 to 10^6 (`n2_harm.md`).

## Limits

One model (Qwen2.5-0.5B), single-token labels, overlap "high", 1,000 steps, 3 seeds per arm, evaluation every 25
steps. The third label of K = 3 has a low prior (base 0.05-0.15), so K = 3 does not start fully confusable. For
warm-started arms the harm "start" is the model after the warm start.
