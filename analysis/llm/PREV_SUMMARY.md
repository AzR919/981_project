# Suite P: prevention from step 0 with the gradient-at-zero levers

Predictions: `analysis/review/PREREG_PREV.md` (commit `cd056e6`, before any run). Jobs: `llm/jobs/make_prev.py` →
`llm/jobs/prev.txt` (tag `prev`, RTX 4090s, 2026-12-15). Scoring: `llm/analyze_prev.py` → `prev.md` (every number
below, per seed). Raw: `~/rlvr-data/prev`; plain-GRPO controls from suite L (`~/rlvr-data/lit`), same settings.
Qwen2.5-0.5B-Instruct, Adam 1e-6.

All 28 runs finished. Seven crashed on secb1010-c12 (CUDA illegal memory access, see the hardware note) and were run
again on other hosts.

**Score: 6 of 6 registered predictions hold.**

| Id | Prediction | Result | Verdict |
|---|---|---|---|
| P1a | codes 0.95, guided: kept 5/5 | 5/5 (minority 0.99–1.00; GRPO 0/5, about 1e-7) | holds |
| P1b | codes 0.95, dose 0.1: kept 5/5 | 5/5 (1.000) | holds |
| P2a | grader 0.95: guided, dose, KL 0.1 each protected ≥ 2/3 | 3/3, 3/3, 3/3 (balanced accuracy 0.90–0.97; GRPO 0/3) | holds |
| P2b | grader 0.99: guided and dose each protected ≥ 2/3 | 3/3, 3/3 (0.78–0.91; GRPO 0/3) | holds |
| P2c | grader 0.99: KL 0.1 protected ≥ 2/3 (lower confidence) | 3/3 (0.74–0.84) | holds |
| P3 | guided and dose: majority ≥ 0.95 at the end in every run | 22/22 (all 1.000) | holds |

## What it means

- **The levers our analysis predicts prevent the collapse on both tasks**, at 95% and at 99% on the grader. Suite L
  showed that dynamic sampling (DAPO) and RL Tango's weights protect the 95% grader but not the codes (dynamic
  sampling collapses the codes 3/3), and that neither revives. Guided groups and the supervised dose protect every
  cell tested: codes 5/5, grader 95% 3/3, grader 99% 3/3. KL to the start protects both grader skews here and the
  codes in earlier work (N2, R/D).
- **The first steps still dip, then recover. This is not a no-dip guarantee.** At step 25 the codes minority under
  guided and dose is 1e-5 to 4e-3, and the 99% grader under guided and dose is at balanced accuracy 0.50, with
  "Yes" about 1e-6. By the end, all of these recover. At 95%, guided groups and KL keep "Yes" at 0.37–0.78 even at
  step 25. The dose dips to 3e-4–0.02 first. KL dips least at 99% (lowest "Yes" 0.04–0.05, at step 50).
- **Costs.** Guided groups and the dose keep the majority at 1.000 in every run. KL 0.1 costs the grader's majority
  1–2 points ("No" 0.983–0.991). At 99%, KL ends with the lowest "Yes" (0.48–0.68), against 0.55–0.83 for the
  other two.

## Which method needs what (prevention, from step 0)

| Method | Needs beyond the reward | Codes 95% | Grader 95% | Grader 99% | Revives after collapse |
|---|---|---|---|---|---|
| Plain GRPO | nothing | collapses 5/5 | collapses 3/3 | collapses 3/3 | no |
| Dynamic sampling / DAPO (suite L) | nothing | collapses 3/3 | protects 3/3 | not run | no (codes) |
| RL Tango 1/√count weights (suite L) | class counts | not run | protects 5/5 (sustained 95%, its own setting) | not run | not tested |
| eXTC balance + filter (suite L) | class labels | protects 3/3 | protects 3/3 | not run | not tested |
| Class weights (R/D) | class labels | protects 3/3 | — | — | no |
| Guided groups (GCPO's update) | the correct answer of an all-wrong item (the answer key the reward already uses) | protects 5/5 | protects 3/3 | protects 3/3 | yes (L1 8/8) |
| Supervised dose 0.1 (minority items) | class labels and the correct answer | protects 5/5 | protects 3/3 | protects 3/3 | yes (R/D) |
| KL 0.1 to the start | nothing (a frozen copy of the start) | protects (N2, R/D) | protects 3/3 | protects 3/3, majority −1 to −2 points | yes (R/D) |

The fair comparison with the published fixes: the two levers that need no class labels, KL to the start and guided
groups, prevent the collapse in every cell we ran. That includes the codes, where dynamic sampling fails. Unlike
dynamic sampling, they also revive a collapsed minority. eXTC's balancing matches them on prevention but needs class
labels, which a real RL pipeline rarely has. Tango needs class counts and was not run on the codes.

## Hardware note

secb1010-c12 began failing after its 03:00 reboot (CUDA illegal memory access). A crashed run is not saved, so no
partial result entered the tables. Thirteen suite-P runs did finish on c12 after the reboot: all ten codes runs of
P1, the 95% dose seed 1, and the 99% guided seeds 0 and 2. They are repeated on healthy hosts in `chk`.

**Check result (`llm/compare_chk.py` → `chk.md`):** all 16 repeats on secb1010-b01 and c01 give the same verdict as the c12 originals, with final values equal to two or three decimals (largest difference: codes dose seed 2, 1.000 against 0.997; grader dose seed 1, balanced accuracy 0.975 against 0.982). The c12 results stand.
