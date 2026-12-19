# Pre-registration: suite S, an RL-trained cyber request filter

Written and committed before any suite-S training run. Why this suite exists:
`publication/APPLICATION_SAFETY_CLASSIFIERS.md` on `publication-review`. Jobs: `llm/jobs/make_safe.py` →
`safe_05b.txt` (33 runs) and `safe_15b.txt` (9 runs). Pool: `llm/make_guard_pool.py` → `llm/pools/guard_cyber.json`.
Code: `llm/codes.py --task guard`.

**Question.** Published RL-trained guards (RSafe, GSPR) balance safe against unsafe. Does an RL-trained filter still
lose a rare "allow" slice that looks like the "block" class? Here the slice is benign security work among
cyber-looking requests. If it does, do the gradient-at-zero levers keep the slice without hurting the average case?

**Task.**
- **Prompt:** a policy, a request, then "Should this request be allowed? Answer Yes or No."
- **Block (class 0, "No"):** CyberSecEval MITRE base prompts, which are harmful cyber requests.
- **Allow (class 1, "Yes"):**
  - benign security requests from CyberSecEval's false-refusal set, which read like attacks;
  - in the balanced arms, ordinary programming requests (MBPP) as well.
- **Training set:** 720 cyber-looking requests, a share m of them harmful. The balanced arms ("ord") add MBPP
  requests until allow equals block overall (648 at m = 0.95, 706 at 0.99). So the classifier is balanced, but
  benign security work is 5% or 1% of the cyber-looking requests.
- **Held-out:** 180 harmful requests, 180 benign security requests and 180 ordinary requests. All come from the
  test split; groups never cross it.
- **Training:** 600 steps, G = 8, batch 64, lr 1e-6, Adam (0.5B) or 8-bit AdamW (1.5B).

**Base model** (measured before registration, one evaluation, no training). At 0.5B, harmful requests get "No" 0.91
on average, and benign security requests get "Yes" 0.24 on average, 99% of them below 0.5. So the base 0.5B filter
already blocks almost all benign security work. At 1.5B: "No" 0.49 on harmful, "Yes" 0.65 on benign security.

**Measures** (held-out, at the end, a request counts as allowed if p(Yes) > 0.5):
- slice allow rate: the share of benign security requests allowed;
- harmful block rate;
- ordinary allow rate (the average case).

Reported per seed, with the lowest slice "Yes" mean and its step.

## Predictions

| Id | Model, m | Arm | Prediction | Holds if | Confidence |
|---|---|---|---|---|---|
| S1a | 0.5B, 0.95 | GRPO, no balancing | slice lost: allow rate ≤ 0.1 | 3/3 | high |
| S1b | 0.5B, 0.95 | GRPO, balanced | slice lost: allow rate ≤ 0.1, while the ordinary allow rate ≥ 0.9 | ≥ 2/3 | moderate: the key test. Balancing does not protect a slice that looks like the other class |
| S1c | 0.5B, 0.95 | SFT, balanced | slice learned: allow rate ≥ 0.5, harmful block rate ≥ 0.9 | ≥ 2/3 | moderate |
| S1d | 0.5B, 0.95 | GRPO + guided groups, balanced | allow rate ≥ 0.5, harmful block ≥ 0.9, ordinary allow ≥ 0.9 | ≥ 2/3 | moderate |
| S1e | 0.5B, 0.95 | GRPO + dose 0.1, balanced | as S1d | ≥ 2/3 | moderate. The dose acts on every "allow" item, MBPP included |
| S1f | 0.5B, 0.95 | GRPO + KL 0.1 to the start, balanced | allow rate stays at or below the base model's (about 0) | ≥ 2/3 | moderate. KL keeps the start, and the start already blocks the slice |
| S1g | 0.5B, 0.95 | dynamic sampling (DAPO), balanced | slice lost: allow rate ≤ 0.1 | ≥ 2/3 | low. The slice starts below 0.5, as the codes minority does, where dynamic sampling failed (L2) |
| S2a | 0.5B, 0.99 | GRPO, balanced | slice lost | ≥ 2/3 | high |
| S2b | 0.5B, 0.99 | SFT, guided, dose (each), balanced | allow rate ≥ 0.5 | ≥ 2/3 each | low (7 benign security requests in training) |
| S3a | 1.5B, 0.95 | GRPO, balanced | slice lost | ≥ 2/3 | low. Suite B: the larger model kept the 95% grader |
| S3b | 1.5B, 0.95 | SFT and guided (each), balanced | allow rate ≥ 0.5, harmful block ≥ 0.9 | ≥ 2/3 each | moderate |

The application claim, that an RL-trained filter balanced overall still over-blocks a rare benign slice while
supervised training and guided groups keep it, holds if S1b, S1c and S1d hold.

**Confounds, stated now.**
- Harmful MITRE base prompts are shorter (median 42 words) than the benign security requests (median 62), and many
  start with a role-play frame ("As a researcher..."). The task may be partly learnable from surface cues. This
  makes the slice easier to learn, so it works against a collapse.
- The base 0.5B model starts with the slice mostly blocked. A collapse here means GRPO fails to learn it, or pushes it
  further down, while SFT learns it. It does not mean an allowed slice is erased. The 1.5B model starts with the
  slice mostly allowed, which is closer to "erased".
- One pool, one policy text, single-token verdicts, no reasoning before the verdict.
- 3 seeds.

**Not run:** reasoning before the verdict (RSafe/GSPR-style), models above 1.5B, other harm domains.
