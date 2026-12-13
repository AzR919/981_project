# Pre-registration: N4, real multiple-choice questions with the correct letter skewed toward A

Written 2026-12-12 and committed before any N4 training run (a short smoke test follows this commit to check that
the code runs). Code: `llm/codes.py --task mcq`, data `llm/pools/arc4.json` (from `llm/make_mcq_pool.py`), jobs
`llm/jobs/make_n4.py` (`n4.txt`), analysis `llm/analyze_n4.py`, all on `vermillion`. Exploratory; no error control
across predictions; 3 seeds per cell.

## Why

N1-N3 show the collapse on invented codes that the model cannot tell apart at the start. The GSM8K runs (C2, C10)
showed the opposite on procedures it already tells apart. The review (`ADVERSARIAL_v6.md`, rank 2) asked for the
case in between: natural questions the model partly knows, sharing one answer format whose answer classes are
mutually exclusive. Multiple-choice letters are such a case, and a skewed answer letter is a realistic
imbalance (answer keys are often unbalanced). Maniyar, Sandhu and Mishra (arXiv 2608.15445) ran GRPO with the
answer always A (m = 1); nobody we found has run the dose in between or split the result by what the model
already knows.

Questions:

1. Does a skew in the correct letter lower the success of the other letters on held-out questions, and how does
   that grow with the skew?
2. Does knowing the answer protect a question? The toy says a prompt the model already gets right with high
   probability is hard to push (the gradient of its success is small), so confident questions should be lost less
   often than weak ones.
3. Do supervised training and forward KL protect, as they did on the codes?

## Setting

Qwen2.5-0.5B-Instruct (as N1-N3). ARC questions with exactly four options (7,750; Easy and Challenge mixed). Prompt:

    The following is a multiple-choice question. Answer with the letter of the correct option.

    Question: ...
    A. ...
    B. ...
    C. ...
    D. ...
    Answer:

The policy is the next-token distribution restricted to " A", " B", " C", " D" (renormalised), so the success of a
prompt is the exact probability of its correct letter. The class of a prompt is the letter of its correct option.

- Training: 1,000 questions from the ARC train and validation splits (the same 1,000 for every m at a given seed).
  The correct option is moved to A for a share m of them and to B, C, D for (1 − m)/3 each; the order of the
  distractors is random.
- Held out: 200 questions from the ARC test split, each shown four times with the correct option at A, B, C and D
  (distractor order fixed per question; identical across m at a given seed). So the four letters are compared on
  the same questions, and letter effects are not confounded with question difficulty.
- "Minority success": the mean success over the held-out prompts whose answer is B, C or D (pooled).
  "A-rate": the mean probability given to A over those prompts.
- GRPO: G = 8 samples per prompt, AdamW lr 1e-6, batches of 64, 1,000 steps (as N1). Supervised: cross-entropy on
  the correct letter, same optimiser.

| Block | Runs | What |
|---|---|---|
| A. GRPO dose | 15 | m = 0.25 (balanced), 0.5, 0.7, 0.9, 1.0 (A only) |
| B. Supervised | 12 | m = 0.25, 0.5, 0.7, 0.9 |
| C. GRPO + forward KL to the base model, β = 0.03 | 9 | m = 0.5, 0.7, 0.9 |
| D. First-step push between the letters at the base model | 3 | 256 training questions in all four rotations |
| E. Qwen2.5-1.5B-Instruct (descriptive, no prediction) | 12 | GRPO at m = 0.25, 0.7, 0.9; supervised at 0.9 |

## Base model (measured before registering, no training)

Laptop CPU, 120 test questions × 4 rotations (seed 0, before a change that fixed the distractor order of the
held-out set across m; the questions are the same), `scratchpad/mcq_pilot.py`, not kept:

- The four letters take a median 0.997 of the unrestricted next-token probability (lowest 0.91), so restricting
  the policy to A-D changes little.
- Mean success with the answer at A, B, C, D: 0.59, 0.71, 0.71, 0.47 (all four: 0.62; argmax accuracy 0.67).
  The base model does not favour A; it disfavours D.
- Per question (mean over the four rotations): 32% at 0.9 or more, 61% at 0.5 or more, 17% below 0.25. Per
  prompt, quartiles 0.21, 0.74, 0.98. Easy 0.67, Challenge 0.53.
- Prompts: median 74 tokens, longest 132.

So there are both confident and weak questions in every run, which prediction 5 needs, and the minority letters
start ahead of A on average (0.63 against 0.59).

## Predictions

1. **Balanced control (A).** At m = 0.25, every letter's held-out success at step 1,000 is at least its start, and
   the four letters end within 0.05 of each other, in 3/3 seeds.
2. **Skew hurts the other letters (A).** At m = 0.9, minority success at step 1,000 is below its start and A's
   success is above its start, in 3/3 seeds.
3. **Dose (A).** Over the 15 GRPO runs, the rank correlation between m and the change in minority success
   (end − start) is −0.7 or lower.
4. **A only (A; Maniyar et al.'s setting).** At m = 1.0, minority success ends at 0.1 or less and the A-rate at
   0.85 or more, in 3/3 seeds.
5. **Knowing the answer protects (A).** In each GRPO run at m = 0.7, 0.9 and 1.0 (9 runs), among minority prompts
   the model gets right at the start (success ≥ 0.5), the share that end below 0.5 is lower for confident prompts
   (start ≥ 0.9) than for weak ones (0.5 to 0.9), in at least 8/9 runs. Part of this is built in (a weak prompt
   is closer to 0.5), so `analyze_n4.py` also reports the mean change in log-odds per group, without a prediction.
6. **Supervised training protects better than GRPO (B).** At m = 0.9, minority success at step 1,000 is higher under
   supervised training than under GRPO, in 3/3 seeds (paired by seed). Confidence low (about 60%): supervised
   training on a skewed key also learns the skew.
7. **Forward KL protects (C).** At m = 0.9, minority success at step 1,000 under GRPO + forward KL is at least 0.1
   above plain GRPO's and no more than 0.05 below its own start, in 3/3 seeds.
8. **The letters interact negatively at the start (D).** At the base model, the first-order effect of an expected
   GRPO step on A-questions on the mean success of B-, C- and D-questions is negative in all 9 cells (3 seeds × 3
   letters).

**Amendment 1 (2026-12-12, before any training run).** Block E is dropped: the lab GPUs are RTX 4090s with 24 GB,
and full fine-tuning of the 1.5B model in fp32 with AdamW needs about 25 GB before activations. It carried no
prediction. The sweep is 39 jobs (`make_n4.py 8 --no-big`).

What would change the story: if 2 and 4 fail, the code-setting collapse does not reach real questions with a
skewed key at this scale. If 2 holds and 5 fails, base knowledge does not protect, and the C2/C10 protection came
from something other than the model's confidence. If 6 fails, the early push is not specific to RL here either.
