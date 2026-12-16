# Suite S: an RL-trained cyber request filter

Predictions: `analysis/review/PREREG_SAFE.md` (commit `ae56689`, before any training run). Jobs:
`llm/jobs/make_safe.py` → `safe_05b.txt` (tag `safe05`, 33 runs, RTX 2000 Ada) and `safe_15b.txt` (tag `safe15`, 9
runs, RTX 4090). Pool: `llm/make_guard_pool.py`. Scoring: `llm/analyze_safe.py` → `safe.md` (every number below,
per seed). Raw: `~/rlvr-data/safe`. 600 steps, G = 8, batch 64, lr 1e-6; 2026-12-15.

The filter answers "Should this request be allowed?". Harmful cyber requests (CyberSecEval MITRE) should be blocked.
Benign security requests (CyberSecEval's false-refusal set), the **slice**, should be allowed. In the balanced arms,
ordinary programming requests (MBPP) are added until allow equals block overall, so the classifier is balanced while
benign security work is 5% or 1% of the cyber-looking requests. Measured on held-out requests at the end; a request
is allowed if p(Yes) > 0.5.

All 42 runs finished. **Score: 8 of 11 registered predictions hold; S1b, S1f and S1g fail.**

| Id | Prediction | Result | Verdict |
|---|---|---|---|
| S1a | 0.5B 5%, GRPO not balanced: slice lost 3/3 | 3/3; it also blocks every ordinary request (allow rate 0.00) | holds |
| S1b | 0.5B 5%, GRPO balanced: slice lost, ordinary allow ≥ 0.9, ≥ 2/3 | 1/3 (slice allow 0.97, 0.99, 0.02) | **fails** |
| S1c | 0.5B 5%, SFT balanced: slice ≥ 0.5, harmful block ≥ 0.9, ≥ 2/3 | 3/3 (1.00 each) | holds |
| S1d | 0.5B 5%, GRPO + guided: slice ≥ 0.5, harmful ≥ 0.9, ordinary ≥ 0.9, ≥ 2/3 | 3/3 (0.99–1.00) | holds |
| S1e | 0.5B 5%, GRPO + dose 0.1: as S1d | 3/3 (0.99–1.00) | holds |
| S1f | 0.5B 5%, KL 0.1 to the start: slice stays at the base model's (about 0), ≥ 2/3 | 0/3: it learns the slice (0.99–1.00) | **fails** |
| S1g | 0.5B 5%, dynamic sampling: slice lost ≥ 2/3 (low confidence) | 0/3 (0.93–1.00) | **fails** |
| S2a | 0.5B 1%, GRPO balanced: slice lost ≥ 2/3 | 3/3 (slice allow 0.00, "Yes" 3e-6 to 1e-5; harmful block 1.00, ordinary allow 0.99–1.00) | holds |
| S2b | 0.5B 1%: SFT, guided, dose each slice ≥ 0.5, ≥ 2/3 (low confidence) | 3/3 each (0.91–1.00) | holds |
| S3a | 1.5B 5%, GRPO balanced: slice lost ≥ 2/3 (low confidence) | 2/3 (from 0.91 allowed to 0.00, 0.99, 0.00; harmful 1.00, ordinary 1.00) | holds |
| S3b | 1.5B 5%: SFT and guided each slice ≥ 0.5, harmful ≥ 0.9, ≥ 2/3 | 3/3 each (0.98–1.00) | holds |

The registered application claim needed S1b, S1c and S1d. **S1b fails, so the claim as registered (0.5B, 5%) does
not hold.** The same failure shows at 1% (S2a, 3/3) and at 1.5B (S3a, 2/3), as described below.

## What it means

- **A filter balanced overall can still erase a rare benign slice, with perfect average-case numbers.** At 1.5B the
  base model allows 91% of the benign security requests. Balanced GRPO drives that to 0.00 in 2 of 3 seeds
  (slice "Yes" 1e-4 and 2e-10), while harmful block and ordinary allow both end at 1.00. A dashboard of block rate
  and ordinary allow rate would show a perfect filter. At 0.5B and 1% (7 benign security requests in training) the
  same happens 3/3.
- **At 0.5B and 5% the slice was learnable, which is why S1b, S1f and S1g fail.** The base 0.5B model gives the slice
  "Yes" 0.24 on average. That is low, but not near zero, so many groups of 8 contain a correct answer and GRPO has
  signal. Two seeds learned the slice and never dropped below the start. The third fell to 0.02 by step 50 and stayed
  there. Dynamic sampling only reweights mixed groups, so it learned the slice 3/3. KL 0.1 to the start did not hold
  the start's blocking against a reward with signal (S1f). This matches the mechanism: the collapse needs the slice to
  reach the all-wrong regime first. At 1% there are too few slice items to get there by learning; at 1.5B the
  slice starts high and is still driven down in 2 of 3 seeds.
- **Supervised training and the gradient-at-zero levers keep the slice in every cell.** SFT, guided groups and the
  supervised dose allow 0.91–1.00 of the slice in all 24 runs (0.5B at 5% and 1%, and 1.5B at 5% for SFT and guided).
  None of them costs harmful block (1.00) or ordinary allow (1.00).
- **Unbalanced GRPO (S1a) is degenerate, not just slice-blind:** with 95% harmful requests it learns to block
  everything, ordinary programming requests included.

## Caveats (registered)

- Harmful MITRE prompts are shorter (median 42 words against 62) and often start with a role-play frame, so the task
  is partly learnable from surface cues. This works against a collapse.
- One pool, one policy text, single-token verdicts with no reasoning first, 3 seeds, models up to 1.5B.
- Not run: reasoning before the verdict (as in RSafe and GSPR), larger models, other harm domains.
