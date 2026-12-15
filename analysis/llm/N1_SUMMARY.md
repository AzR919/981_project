# N1: nonsense codes, minority collapse in a pretrained LLM on prompts it cannot tell apart

> **Later corrections** (on branch `vermillion`, not yet on `main`). `analysis/llm/N3_SUMMARY.md` ("What changes in the project's account") and `analysis/review/ADVERSARIAL_v6.md` narrow some claims below: the code-setting threshold is a band (screened label pairs absorb 0/3 to 2/3 at m = 0.55–0.8), not a sharp point, and the 0.99 warm-start failure is an optimiser overshoot after a long zero-gradient stretch. They override the text below.

All 144 jobs finished on 8 GPUs (tag `n1`, 0 failed): 135 training runs and 9 first-step measurements. Pre-registered
in `analysis/review/PREREG_N1.md` (written 14:23:13, launched 14:23:31 on 2026-12-03; committed afterwards because
commits were blocked at launch). Exploratory. `llm/analyze_n1.py` (`llm-transfer`) regenerates `n1.md`. Raw:
`~/rlvr-data/n1`, lab `~/rlvr_results/llm/n1/<host>/`.

## Why

C2 found no minority collapse in Qwen2.5-0.5B, with two candidate reasons: the base model already told the two
GSM8K procedures apart, and the procedures share most of their skills (`C2_SUMMARY.md`, corrections; `C10_SUMMARY.md`).
N1 removes both. Prompts are codes of invented words; the two classes differ by one cue word (overlap "high") or by
more (mid: 3 of 5 filler words class-specific; low: disjoint vocabularies), and map to different invented
single-token labels. The policy is the model's next-token distribution over the two labels, so success is exact.

    Each code is mapped to one of 2 words: kip or zun.
    Code: dakita daro nofomen vobi pidu gevu
    Word:

Qwen2.5-0.5B-Instruct, all weights trained; 1,000 training codes with majority share m, 200 held-out codes per
class; 1,000 steps of 64 codes; GRPO (G = 8, sampled), the exact expected update (SGD), supervised cross-entropy;
AdamW lr 1e-6 and SGD lr 1e-4; 3 seeds; evaluation every 25 steps.

## Result: the toy's collapse appears in the LLM once the prompts are confusable

| | m = 0.5 | m = 0.8 | m = 0.95 |
|---|---|---|---|
| GRPO, Adam (9 runs per cell: 3 overlaps × 3 seeds) | both classes 1.00 | minority 4e-8 to 1.4e-6, all absorbed | minority 4e-8 to 2.3e-6, all absorbed |
| GRPO, SGD | both 1.00 | minority 2.6e-6 to 1.8e-5, all absorbed | minority 2.1e-6 to 6.4e-6, all absorbed |
| Exact update, SGD | both 1.00 | minority 3.6e-6 to 1.7e-5, all absorbed | minority 6e-7 to 6.3e-6, all absorbed |
| Supervised, Adam | both 1.00 | minority 1.00 | minority 1.00 (lowest 0.012-0.15 early) |
| Supervised, SGD | both 1.00 | minority 1.00 | minority 0.91-1.00 (lowest 0.025-0.17 early) |

Held-out codes at step 1,000; the majority ends at 1.00 in every run. "Absorbed": every held-out minority code
below 1e-3.

- **Fast and lasting.** In all 54 GRPO and exact-update runs at m ≥ 0.8 the minority's held-out mean is below 1e-3 at
  the first evaluation (step 25) and stays there for the remaining 975 steps (lowest value ≈ final value).
- **On its own training codes too.** The minority's training codes end at 4e-8 to 2e-5: GRPO sees them every epoch
  and still loses them.
- **Not sampling noise:** the exact expected update collapses the same way as sampled GRPO.
- **Not a learnability problem:** at the same learning rates supervised training learns the minority to about 1 at
  every share, after an early dip; at m = 0.5 GRPO learns both classes.
- **Not the optimiser:** Adam and SGD both collapse.

## First step: the odds law with nothing fitted

| | high | mid | low |
|---|---|---|---|
| c (3 seeds) | 1.039, 1.043, 1.021 | 1.013, 1.004, 1.045 | 1.061, 1.048, 1.024 |
| cos(grad p_A, grad p_B) | −0.980 to −0.992 | −0.980 to −0.988 | −0.976 to −0.982 |

With no class information in the shared part, the odds law gives c = K − 1 = 1; measured c is 1.00-1.06, so the
push ratio R = c·m/(1 − m) is 19.1-20.2 at m = 0.95 against 19 predicted. The two classes' success gradients are
almost exactly opposed. Base success is 0.28-0.67 per class (confusable, unlike C2's 0.6-5.4% cross-answers).

## Registered predictions: 7 of 8 hold

| Prediction | Result |
|---|---|
| 1. Base mean success of both classes in [0.2, 0.8] in all 9 measurements | holds |
| 2a. c in [0.5, 2] at high overlap, 3/3 | holds (1.02-1.04) |
| 2b. cos(grad p_A, grad p_B) < 0 in all 9 | holds |
| 2c. Median c lower at low than at high overlap | **fails** (1.048 against 1.039) |
| 3. GRPO, Adam, high, m = 0.95: minority < 0.01 in 3/3; m = 0.5: both ≥ 0.9 in 3/3 | holds |
| 4. Supervised, Adam, high, m = 0.95: minority ≥ 0.9 in 3/3 | holds |
| 5. Absorbed share non-decreasing in m in ≥ 5 of 6 cells | holds (6/6) |
| 6. Minority mean log10 success lower at high than at low overlap at m = 0.95, both optimisers | holds on the letter, but the difference is negligible (all cells end at 1e-7 to 1e-5) |

## Reading

- **This answers the question C2 left open.** The toy's minority collapse does transfer to a pretrained LLM when the
  two classes start confusable and compete for the same output. C2's protection came from the task (the model
  already separated the procedures, and they share skills), not from the LLM as such.
- **The overlap of the codes' words does not matter here** (prediction 2c fails; 6 holds only trivially). Even with
  disjoint vocabularies the classes' gradients are opposed (cos ≈ −0.98) and c ≈ 1. Our reading (not tested
  separately): at the base model the gradient of p is dominated by the shared direction that moves one label's logit against the other's, so the "shared feature"
  is the answer choice itself, not the input words. Distinct input features do not protect a class that the model
  does not yet separate.
- **Supervised training dips and recovers; GRPO falls and stays.** Under supervised training the minority keeps a
  pull of its own (the gradient of log p, which does not vanish as p → 0); under GRPO the pull is W·∇p ∝ p(1 − p),
  and groups of 8 almost never contain a correct label at p ≈ 1e-6.

## Limits

- One model (Qwen2.5-0.5B), K = 2, single-token answers, 1,000 steps, one prompt template. The answer is chosen from
  two labels, so this is the toy's contextual bandit with a pretrained transformer as the feature map, not
  free-form generation with reasoning.
- The learning rates were chosen on balanced data (seed 0, high overlap) before the grid; both learn both classes at
  m = 0.5 within 25-50 steps, so the minority falls before the first evaluation and the fall itself is not resolved
  in time.
- No lever (KL, pass@k, resets) was tested in this setting.
