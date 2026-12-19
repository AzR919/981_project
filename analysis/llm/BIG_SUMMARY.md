# Suite B: the grader at Qwen2.5-1.5B-Instruct

Predictions: `analysis/review/PREREG_BIG.md` (committed before any scored run; two memory amendments, both before
any scored run). Jobs: `llm/jobs/make_big.py` → `llm/jobs/big.txt` (tag `big`, RTX 4090s, 2026-12-14/15). Scoring:
`llm/analyze_big.py` → `big.md` (every number below, per seed). Raw: `~/rlvr-data/big`; suite L's full-precision
controls from `~/rlvr-data/lit`.

All 21 scored runs finished. Line 0, the 30-step memory check, never ran (its host went down) and is not scored; the
memory settings it was meant to test (`--eval-chunk 32`, `--train-micro 1`) were checked by hand before the scored
lines. Ten runs crashed with a CUDA illegal-memory-access error on secb1010-c12 after its 03:00 reboot and were run
again on other hosts; the check batch `chk` repeats the runs that did finish on c12 after the reboot (see the end).

**Score: 5 of 6 registered predictions hold, 1 fails.**

| Id | Prediction | Result | Verdict |
|---|---|---|---|
| B1a | 1.5B GRPO, m 0.9: protected ≥ 2/3 | 3/3 (balanced accuracy 0.99–1.00) | holds |
| B1b | 1.5B GRPO, m 0.95: collapsed ≥ 2/3 | **0/3: protected 3/3** (0.97–0.99; "Yes" 0.95–0.98) | fails |
| B1c | 1.5B GRPO, m 0.99: collapsed 3/3 | 3/3 (0.50; "Yes" 1e-9 to 3e-6) | holds |
| B2a | 1.5B SFT, m 0.95: protected 3/3 | 3/3 (0.95–0.96) | holds |
| B2b | 1.5B, m 0.99, guided from step 100: revived ≥ 2/3 | 3/3 ("Yes" from about 1e-8 at step 100 to 0.71–0.85) | holds |
| B3 | 0.5B, 8-bit AdamW: outcome counts within 1 of 3 of full precision at 0.9 and 0.95 | identical: 3/3 protected at 0.9, 3/3 collapsed at 0.95 | holds |

## What it means

- **The collapse happens at 1.5B, at a higher skew.** At 99% wrong solutions the 1.5B grader becomes always "No"
  in all three seeds, as the 0.5B one does at 95% and 99%. At 95% the 1.5B grader is kept.
  The pre-registration said a moved cliff would be reported as a model-size effect on where the cliff sits; it is.
- **A plausible reading, not tested here:** the 1.5B model starts as a much better grader (balanced accuracy
  0.97–0.98 before RL, against 0.84–0.85 for 0.5B). Suite O/K found that knowledge acts as a dose: 20 warm-start
  steps moved the 0.5B cliff past 95%. A stronger starting model may do the same. We report two model sizes,
  not a scaling trend.
- **The revival result transfers.** After GRPO has collapsed the 1.5B grader at 99%, GCPO's guided update brings
  "Yes" back in all three seeds, as at 0.5B. Supervised training on the same labels keeps the 1.5B grader working.
- **The 8-bit optimiser does not change the outcome at 0.5B** (B3, identical counts at both skews), so B1–B2 are
  a model-size result, not an optimiser artefact. At 95%, two of the three 8-bit runs end shallower ("Yes" 3e-5
  and 9e-6 against 1e-7 to 8e-7 at full precision), with the same verdict.

## Hardware note

secb1010-c12 began failing after its 03:00 reboot. Every multi-run job there afterwards had at least one CUDA
illegal-memory-access crash. A crashed run is not saved, so no partial result entered the tables. Three B3 runs that
finished on c12 after the reboot (0.5B 8-bit: m 0.9 seed 0, m 0.95 seeds 1 and 2) are repeated on healthy hosts in
`chk`.

**Check result (`llm/compare_chk.py` → `chk.md`):** all 16 repeats on secb1010-b01 and c01 give the same verdict as the c12 originals, with final values equal to two or three decimals (largest difference: codes dose seed 2, 1.000 against 0.997; grader dose seed 1, balanced accuracy 0.975 against 0.982). The c12 results stand.
