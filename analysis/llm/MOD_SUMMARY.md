# Suite M: modern GRPO variants on the collapse

Predictions: `analysis/review/PREREG_MOD.md` (commit `c0fb832`, before any run). Jobs: `llm/jobs/make_mod.py` →
`mod_short.txt` (codes, tag `mods`, 40 runs) and `mod_long.txt` (grader, 24 runs; tags `modl2` and `modl3`, see
below). Scoring: `llm/analyze_mod.py` → `mod.md` (every number below, per seed). Raw: `~/rlvr-data/mod`; plain-GRPO
controls from suite L (`~/rlvr-data/lit`), same settings. Qwen2.5-0.5B-Instruct, Adam 1e-6, RTX 2000 Ada and A2000
GPUs, 2026-12-15.

All 64 runs finished. The first launch of the grader runs (tag `modl`, 21 runs) ran out of memory at its first
evaluation on the 16 GB cards, because the jobs lacked the `--eval-chunk 32` that the smoke test used. Nothing from
those runs was scored. They were run again with it: lines 21–23 as `modl2`, lines 1–21 as `modl3`
(`llm/jobs/mod_long_redo.txt`).

**Score: 9 of 10 registered predictions hold; M2b fails.**

| Id | Prediction | Result | Verdict |
|---|---|---|---|
| M1a | codes, Dr. GRPO: collapses ≥ 4/5 | 5/5 (minority 5e-7 to 2e-6) | holds |
| M1b | codes, batch baseline: collapses ≥ 4/5 | 5/5 (3e-9 to 5e-7) | holds |
| M1c | codes, entropy 0.01: collapses ≥ 4/5 | 5/5 (9e-8 to 8e-7) | holds |
| M1d | codes, entropy 0.1: collapses ≥ 3/5 | 5/5 (5e-7 to 3e-6) | holds |
| M2a | grader 95%, Dr. GRPO: collapses ≥ 2/3 | 3/3 (balanced accuracy 0.50) | holds |
| M2b | grader 95%, batch baseline: protected ≥ 2/3 (low confidence) | 0/3 protected (balanced accuracy 0.50, "Yes" 7e-8 to 3e-7) | **fails** |
| M2c | grader 95%, entropy 0.01: collapses ≥ 2/3 | 3/3 | holds |
| M2d | grader 95%, entropy 0.1: collapses ≥ 2/3 | 3/3 | holds |
| M3 | codes, switch at 300: each arm revives ≤ 1/5 | 0/5 in every arm (minority at the end 4e-8 to 5e-6) | holds |
| M4 | grader 99%, switch at 100: each arm revives ≤ 1/3 | 0/3 in every arm (balanced accuracy 0.50) | holds |

The registered claim, that post-GRPO variants with no push on the correct answer at π → 0 cannot revive the
minority, holds: M3 and M4 hold for Dr. GRPO and the batch baseline, and for both entropy bonuses.

## What it means

- **None of the three common GRPO changes affects the collapse, in prevention or in revival.** In all 64 runs the
  minority ends below 5e-6 and the majority at 1.000. The ends sit in the same range as plain GRPO from suite L (codes
  8e-8 to 2e-6; grader "Yes" 3e-8 to 9e-7). Dividing by the group's standard deviation is not the cause (Dr. GRPO). A
  baseline over the batch instead of the group is no fix either. An entropy bonus, even at β = 0.1, is too weak.
- **M2b, the one failure, was a low-confidence bet, and it failed in the direction the analysis favours.** We
  guessed that the batch baseline's positive advantage on all-correct "Yes" groups would keep a push on the minority
  while "Yes" was still high, as dynamic sampling does (suite L). It did not: "Yes" fell as under GRPO, though later
  in one seed (lowest at step 475, against 75–125 for the other two). On two labels, the batch baseline's push on the
  correct answer scales with π(correct), like NSR (N3), and it lost the race with the majority's pull.
- **The Adam caveat did not materialise.** We registered the risk that Adam would amplify the entropy bonus's small
  gradient after a collapse, and that β = 0.1 might revive the minority. It did not: under entropy 0.1 the codes
  minority ends at 4e-8 to 5e-6 after 1,200 steps, and the grader's "Yes" ends at 2e-8 to 1.1e-6 (from step 0 and after the switch alike).
- **For the report:** the methods that prevent or reverse the collapse are still the ones that add a push on the
  correct answer that does not shrink with its probability (guided groups, a supervised dose, KL to the start; suite
  P and R/D). Dr. GRPO, REINFORCE++-style baselines and entropy bonuses join DAPO (suite L) among the changes that
  do not revive the minority.

## Not run

GSPO and CISPO: on a single-token answer GSPO is GRPO, and CISPO changes only clipping, which these runs do not use
(one update per rollout). Models above 0.5B.
