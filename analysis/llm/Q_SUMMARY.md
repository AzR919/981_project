# Suite Q: the KL direction GRPO uses, and gradient clipping, on the grader

Predictions: `analysis/review/PREREG_Q.md` (commit `8ce868f`, before any run). Jobs: `llm/jobs/make_q.py` →
`q.txt` (tag `q`, 15 runs; 5 on RTX 4090s, 10 on RTX 2000 Ada / A2000). Scoring: `llm/analyze_q.py` → `q.md`
(every number below, per seed). Raw: `~/rlvr-data/q`. Controls with the same settings: suite P (forward KL 0.1), R/D
(switch to forward KL 1), suite L (plain GRPO). Qwen2.5-0.5B-Instruct grader with the reference answer, Adam 1e-6,
600 steps, 3 seeds; 2026-12-15/16.

All 15 runs finished. (The lab also holds `q_*` folders from an unrelated batch of 2026-11-20 with the same tag, on
other hosts; they contain no grader runs and are not scored.)

**Score: 4 of 5 registered predictions hold; Q3a fails.**

| Id | Prediction | Result | Control | Verdict |
|---|---|---|---|---|
| Q1a | 95%, reverse KL 0.1 from step 0: collapses ≥ 2/3 | 2/3 collapsed; seed 0 kept ("Yes" 0.86) | forward KL 0.1: kept 3/3 ("Yes" 0.86–0.91) | holds |
| Q1b | 99%, reverse KL 0.1 from step 0: collapses ≥ 2/3 | 3/3 ("Yes" 6e-8 to 1e-6) | forward KL 0.1: kept 3/3 ("Yes" 0.48–0.68) | holds |
| Q2 | 99%, switch to reverse KL 1 at step 100: revives ≤ 1/3 | 0/3 ("Yes" 8e-8 to 9e-6) | forward KL 1: revived 3/3 ("Yes" 0.73–0.77) | holds |
| Q3a | 95%, GRPO with the gradient norm clipped to 1: collapses ≥ 2/3 (high confidence) | **1/3 collapsed; 2/3 kept** (balanced accuracy 0.94, 0.93) | no clipping: collapsed 3/3 | **fails** |
| Q3b | 99%, clipped to 1: collapses ≥ 2/3 | 3/3 ("Yes" 4e-11 to 7e-9) | no clipping: collapsed 3/3 | holds |

The registered claim holds: the KL direction GRPO uses neither prevents nor reverses the grader's collapse at the
strengths where forward KL does.

## What it means

- **Direction decides, not strength.** At the same β and the same settings, forward KL keeps the grader in 6 of 6
  runs and reverse KL in 1 of 6. After a collapse, a switch to forward KL 1 revives 3 of 3 and a switch to reverse KL
  1 revives 0 of 3: "Yes" ends at 8e-8 to 9e-6, 500 steps after the switch. This is what the vanishing-push account predicts.
  Reverse KL's pull on the minority's logit is about p·log(p / p_start), which vanishes as p → 0; forward KL's tends
  to β·p_start. So **the KL penalty built into GRPO (and TRL and verl) does not protect a grader. Only the forward
  direction does.** Where the report says "KL to the pre-RL model" prevents or revives, it means forward KL.
- **Gradient clipping at the TRL/verl default moves the 95% result, and our high-confidence prediction failed.** With
  the global norm clipped to 1, the 95% grader is kept in 2 of 3 seeds (balanced accuracy 0.93–0.94), against 0 of 3
  without clipping. At 99% it still collapses 3 of 3, deeper than without clipping ("Yes" 4e-11 to 7e-9, against 3e-8
  to 9e-7).
- **Why, as far as the logs show (not tested).** The outcome is settled within about 10 steps. In the first four
  steps the norm is 200–530, so clipping shrinks those steps by up to 500 times. In seed 0 (kept), "Yes" never fell below 0.79. In seed 2
  (collapsed) it was 1e-6 by step 25, as without clipping. So at 95% the 0.5B grader sits near the edge, as at 90%
  (kept at 500 steps, 1 of 9 seeds lost by step 1,000). A small change to the first steps then decides the run.
  The registered argument, that Adam undoes a uniform rescaling, was wrong: the clipped steps are not rescaled
  uniformly, and Adam's second-moment estimate then starts
  about 10⁵ times smaller.
- **For the report.** The 99% collapse is robust to standard clipping; the 95% collapse is not. With clipping, the
  0.5B grader's threshold lies between 95% and 99%, as at 1.5B without clipping. Conclusion 2's "6 of 6 at 95% or
  99%" holds for the unclipped setting only and needs this caveat. Three seeds per cell.

## Not run

Clipping on codes, clipping at other norms, reverse KL at strengths other than 0.1 and 1, and the k3 sampled KL
estimator (we use the exact KL over the two labels).
