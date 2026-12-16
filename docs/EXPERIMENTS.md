# Experiment index

This file lists every experiment the project ran, from the first pilots to the latest batches. For each one it
says what it was, why we ran it, how big it was, whether it was pre-registered, which code ran it, where its
results are, and what it found. It is an index, not a write-up: the numbers come from the batch summaries, and
each row points to the file that has the details. If a row and its summary disagree, the summary wins.

**Per-experiment write-ups:** `docs/Ankush.md` describes every experiment up to batch `v3r` (T30–T33, 2026-11-26) in
the format of `docs/Simon.md` (why it was run, what was done step by step, the fixed settings, and the result). Later
suites (N1 onward) are described in their own summaries, named in each row.

## Promised vs extra

Every experiment carries one of three labels, so the promised work can be read apart from the rest. The same label is
on each entry in `docs/Ankush.md` (search for `Scope: Promised`, `Scope: Core follow-up` or `Scope: Extra`) and on
each section of `analysis/FINAL_RESULTS.md`.

| Label | Meaning | Count |
|---|---|---|
| **Promised** | In the milestone: H1–H5, their planned stretch goals, or a test the milestone named (such as Heckel's weights, T9) | 21 |
| **Core follow-up** | Not in the milestone, but grew out of a promised result (H3's failure led to minority collapse) or was requested by the instructor's feedback of 2026-11-26 (section 8), and the report's toy story relies on it | 37 |
| **Extra** | Beyond what was promised: the transformer environment, the LLMs, formal verification, Adam side-questions; not needed to follow the report | 30 |

- **Promised:** Guide §7 pilots, p₀ pilot, H1 gradient-norm check, H1, H2, H3, H4, H5, S_H1, S_DRIFT, S_PRED, S_ABL, S_EQ, A1, BAY, A2, A3, A6, T4, T8, T7, T9, T4 edge.
- **Core follow-up:** T1 / P1, T2 / P2, T6, T5 / P3, T1 seed 1, T2 groups, T6 KL, T10, T11 (v3d), T12 (v3d), T13 (v3d), M2 (v3d addendum), M4 (v3d addendum), T15 (v3e), T16 (v3f), T17 (v3g), T18 (v3g), T19 (v3g), T22 (v3j), v3j2, T23 (v3k), T24 (v3l), Odds law (theory check), Late-time probe (theory check), Fall model (theory check), T25 (v3m), A1 (v3o), A2 (v3o), A3 (v3o), A5 (v3o), G (v3p, T27), Harm measures (v3o), Two-prompt minimal example (theory check), T30 (v3r), T31 (v3r), T32 (v3r), T33 (v3r).
- **Extra:** A4, ADAM, T20 (v3h), T21 (v3i), Lean proofs (theory check), SymPy checks (theory check), Optimizer geometry (theory check), wsw, wsw2, T26 (v3n), H (v3p, T28), A4 (v3q), J (v3q, T29), C0, Model probes, Census calibration, Llama calibration, C1 Qwen / P4, C1 Llama, C1 control, C5, C2 / P5, C2 matched minority, C2 seed replication of the degraded run, C2 extras, SmolLM2 diagnostic, C10, C9, C7 / C8, C3 and C11.

**To review only what was promised,** read the Promised entries in `docs/Ankush.md`, section 1 of
`analysis/FINAL_RESULTS.md`, and the base and stretch rows below. The report's main body is Promised plus Core
follow-up; Extra appears at most as one short section (LLMs) or not at all.

Written 2026-11-25 from the summaries, `HANDOFF.md`, `experiments/grids.py`, the LLM queue files and the
branches named below; updated 2026-11-26 with section 8 (the harm measures, the two-prompt example and batch `v3r`).
Paths are relative to the repo root on `main`. On 2026-11-26 there were 88 entries (21 Promised, 37 Core follow-up, 30 Extra); the LLM suites from N1 on were added later.

## How to get the raw results

The raw results are not in git. Each batch is packed as one archive, `<batch>_raw.tar.gz`, with a
`<batch>_MANIFEST.txt` next to it (file count, result-file count, hosts, launch commit and job digest, archive
size, SHA-256).

- **Google Drive (all raw results, one zip):** [CMPT981_raw_results_2026-11-25.zip](https://drive.google.com/file/d/1_CJhksy4fW8L8Y7cFIobi8Q5NaFyZX9p/view?usp=sharing)
  (1.75 GB). Access is by request: open the link and click "Request access"; Ankush approves.
  - It holds the folder `rlvr-share/`: all 23 per-batch archives (`<batch>_raw.tar.gz`, LLM runs included,
    model checkpoints excluded), one `<batch>_MANIFEST.txt` each, and a `README.txt` explaining the layout.
  - Check the download: `shasum -a 256 CMPT981_raw_results_2026-11-25.zip` should print
    `56f8023713002c67c3e385d247bf43a41c8369ca6fbf3b764b2c10dbff40c01e`. Each inner archive's SHA-256 is in its
    manifest.
  - Unpack: `unzip CMPT981_raw_results_2026-11-25.zip`, then `tar -xzf rlvr-share/<batch>_raw.tar.gz`.
  - **The zip does not contain `v3r`** (batch of 2026-11-26, section 8). Its archive, `v3r_raw.tar.gz` (352 MB,
    SHA-256 `458a3bbac397533567275467ced6c12b6436b47d89c4da234728ce5c4b9128c6`; 2,940 run files and 660 flow files;
    manifest `v3r_MANIFEST.txt`), was packaged on 2026-11-26 and has not been uploaded yet. It will be added to the
    same Google Drive folder; until then it is on Ankush's laptop in `~/rlvr-share/`.
- **Ankush's laptop:** `~/rlvr-data/<batch>/`, and `~/rlvr-data/lab_home/<batch>/` (a copy of the lab results
  for base, stretch, v3a–v3f and llm).
- **SFU lab network home** (user `asa715`): `~/rlvr_results/<batch>/<host>/`, one folder per lab machine
  (for example `secb1010u-a01`). The LLM runs are in `~/rlvr_results/llm/<tag>/<host>/`.

Unpack with `tar -xzf <batch>_raw.tar.gz`. You get `<batch>/<host>/...`. Toy runs are one `.json.gz` per run
(config, history, per-prompt snapshots); each host folder also has a `DONE` file with the launch commit and,
from v3d on, the job digest.

### Raw data per batch

| Batch | Result files | Archive (size) | Laptop | Lab |
|---|---|---|---|---|
| base | 19,932 | `base_raw.tar.gz` (621 MB) | `~/rlvr-data/lab_home/base/` | `~/rlvr_results/base/<host>/` |
| stretch | 4,706 | `stretch_raw.tar.gz` (275 MB) | `~/rlvr-data/lab_home/stretch/` | `~/rlvr_results/stretch/<host>/` |
| v3a | 17,279 | `v3a_raw.tar.gz` (198 MB) | `~/rlvr-data/lab_home/v3a/` | `~/rlvr_results/v3a/<host>/` |
| v3b | 5,280 | `v3b_raw.tar.gz` (68 MB) | `~/rlvr-data/lab_home/v3b/` | `~/rlvr_results/v3b/<host>/` |
| v3c | 1,920 | `v3c_raw.tar.gz` (30 MB) | `~/rlvr-data/lab_home/v3c/` | `~/rlvr_results/v3c/<host>/` |
| v3d | 1,760 | `v3d_raw.tar.gz` (32 MB) | `~/rlvr-data/v3d/` | `~/rlvr_results/v3d/<host>/` |
| v3e | 1,080 | `v3e_raw.tar.gz` (17 MB) | `~/rlvr-data/v3e/` | `~/rlvr_results/v3e/<host>/` |
| v3f | 480 | `v3f_raw.tar.gz` (15 MB) | `~/rlvr-data/v3f/` | `~/rlvr_results/v3f/<host>/` |
| v3g | 5,540 | `v3g_raw.tar.gz` (116 MB) | `~/rlvr-data/v3g/` | `~/rlvr_results/v3g/<host>/` |
| v3h | 1,809 | `v3h_raw.tar.gz` (7.8 MB) | `~/rlvr-data/v3h/` | `~/rlvr_results/v3h/<host>/` |
| v3i | 560 | `v3i_raw.tar.gz` (2.9 MB) | `~/rlvr-data/v3i/` | `~/rlvr_results/v3i/<host>/` |
| v3j | 1,280 | `v3j_raw.tar.gz` (18 MB) | `~/rlvr-data/v3j/` (includes the `*_rerun` host folders) | `~/rlvr_results/v3j/<host>/` |
| v3j2 | 106 | `v3j2_raw.tar.gz` (1.7 MB) | `~/rlvr-data/v3j2/` | `~/rlvr_results/v3j2/<host>/` |
| v3k | 320 | `v3k_raw.tar.gz` (7.9 MB) | `~/rlvr-data/v3k/` | `~/rlvr_results/v3k/<host>/` |
| v3l | 120 | `v3l_raw.tar.gz` (15 MB) | `~/rlvr-data/v3l/` | `~/rlvr_results/v3l/<host>/` |
| v3m | 98 `.npz` (one per task) | `v3m_raw.tar.gz` (9.8 MB) | `~/rlvr-data/v3m/` | none (computed on the laptop) |
| v3n | 320 | `v3n_raw.tar.gz` (7.0 MB) | `~/rlvr-data/v3n/` | `~/rlvr_results/v3n/<host>/` |
| v3o | 10,440 | `v3o_raw.tar.gz` (145 MB) | `~/rlvr-data/v3o/` | `~/rlvr_results/v3o/<host>/` |
| v3p | 820 | `v3p_raw.tar.gz` (15 MB) | `~/rlvr-data/v3p/` | `~/rlvr_results/v3p/<host>/` |
| v3q | 680 | `v3q_raw.tar.gz` (3.2 MB) | `~/rlvr-data/v3q/` | `~/rlvr_results/v3q/<host>/` |
| v3r | 2,940 runs, plus 660 flow `.npz` files (360 T30, 300 T32) | `v3r_raw.tar.gz` (352 MB; not yet on Google Drive) | `~/rlvr-data/v3r/` (flows in `flows/`) | `~/rlvr_results/v3r/<host>/` (runs only; the flows were computed on the laptop) |
| wsw | 256 jobs (their own `jsonl` format) | `wsw_raw.tar.gz` (14 MB) | `~/rlvr-data/wsw/` | `~/rlvr_results/wsw/<host>/j<index>/results/` |
| wsw2 | 70 jobs | `wsw2_raw.tar.gz` (2.0 MB) | `~/rlvr-data/wsw2/` | `~/rlvr_results/wsw2/<host>/` |
| llm | 358 `.json.gz` evaluations, plus logs | `llm_raw.tar.gz` (50 MB; model checkpoints left out) | `~/rlvr-data/lab_home/llm/<tag>/<host>/`, base evaluations in `~/rlvr-data/llm/` | `~/rlvr_results/llm/<tag>/<host>/` |

## How results are organised in the repo

- `analysis/<batch>/FINDINGS.md` is **generated** by a script (`experiments/analyze*.py`,
  `experiments/check_*.py` or `llm/analyze_*.py`). Every number in it is recomputed from the raw results.
- `analysis/<batch>/SUMMARY.md` is **written by hand**: the verdicts,
  the reading, deviations and later corrections. Start here.
- `runs.csv` and `cells.csv` (or `tables/*.csv`) hold one row per run or per cell, written by the same script.
- Pre-registrations are in `analysis/review/PREREG_*.md` (branch `review`, merged into `main`). Each was
  committed before its batch launched.
- Base and stretch have no SUMMARY; their FINDINGS has a "Verdicts at a glance" table, and the hand-written
  verdicts are in `analysis/review/SUMMARY.md`.
- **Commit hashes.** The hashes quoted below are the ones the summaries record. On 2026-11-22 the history of
  the work branches was rewritten to clean commit messages, so hashes cited from before that date (base to v3c,
  C0, C1, C2 pre-registrations) are the old ones. The old commits are still in the backup tags, and the
  old-to-new map is in PR #8 (`HANDOFF.md`, section 3h).

## Phases

The project is organised in eight phases, each answering the question the previous one left open. The sections
further down are chronological (by date, numbered 1-8 as before); the last column says where each phase's
experiments are recorded.

| Phase | Question | Experiments (tags) | Result in one line | Sections below |
|---|---|---|---|---|
| 1. Checking the published theory | Do GRPO's per-prompt predictions hold in a toy where success is exact? | Pilots; milestone hypotheses H1-H5 and stretch goals (`base`, `stretch`); four-way review | The per-prompt results hold but were already published; our own prediction (one step size decides stability) failed | 1, 2, 3 |
| 2. Finding the phenomenon | What fails when prompts share parameters? | Plan v3 P1-P3 (`v3a`-`v3c`); confirmatory battery A1-A5 on 20 fresh tasks (`v3o`, `v3q`); harm measures (`analysis/v3o/HARM.md`) | A majority answer class drives a correct minority class to zero; confirmed on fresh tasks; with several attempts the untrained model beats the trained one | 4, 7, 8 |
| 3. Explaining it | What is the smallest setting that still collapses, and when can it not? | Reversal vs starvation and the break-even ratio (`v3d`, `v3e`); late phase and fall model (`v3l`, theory); permanence (`v3m`); shared skills (`v3n`); two-prompt ladder; non-negative interactions at full size (T30, `v3r`) | Collapse survives every simplification; absent without sharing and when interactions are non-negative | 5, 7, 8 |
| 4. Preventing it in the toy | Which common fixes work? | pass@k, warm start and reference checks (`v3f`, `v3g`, `v3p`); one-knob table with KL, reference resets, pass@k over long times and on pass@1 (T31-T33, `v3r`) | No fix fully protects within the budget; resets and pass@k keep the minority near 0.6-0.8 at a cost to the majority | 5, 7, 8 |
| 5. First transfer | Does it carry over to a transformer and to real LLMs? | Li, Pandey and Chen replication (`wsw`, `wsw2`); transformer and LLM-like toy variants (`v3h`-`v3k`); GSM8K census, two procedures, branch test, KL (C0-C10) | Transformer: yes (20/20 seeds). LLMs on GSM8K: no collapse; the majority's updates help the minority | 5, 6, 7 |
| 6. Forcing it in an LLM, then checking it | Is the LLM immune, or was the maths task protecting it? | Invented codes N1; the toy's levers there N2; adversarial review v6 and 119-run check sweep N3 | Collapses at 80% majority and above; survives smaller steps, label swaps and three labels; the threshold is a band and some falls recover | 6 |
| 7. Real tasks, prevention and revival | Does it happen on real questions, what prevents it, can it be revived? | Multiple choice with a skewed letter N4; warm start and interaction N5; RL-trained grader N6; revival and prevent-or-delay R/D; optimisers and knowledge dose O/K | Collapse on real content, worse under GRPO than supervised; prior knowledge protects as a dose; only a push on the correct answer that does not vanish at zero success revives (NSR-type gradients that shrink with the probability do not) | 6 |
| 8. Checking phase 7 and closing its gaps | Do phase 7's claims survive review, and do prevention and revival hold on multiple choice? | Adversarial review v7; Muon; G (multiple-choice prevention, revival, letter-corrected accuracy, late collapse over 9 seeds); speed-matched SGD on the grader (`sgdm`); SGD at 95% and 99% (`sgd2`); early dip (post hoc) | Ten phase 7 claims narrowed; on multiple choice a supervised dose or guided groups prevent and revive; about half of RL's held-out loss is the letter prior; Adam is not special on the grader: moderate SGD and Adam steps protect, large or fixed-size steps collapse it | 6 |

Section 6 (small LLMs) holds the GPU work of phases 5-8. The plan for the old phases 4-6 is
`analysis/review/NEXT_PLAN.md`; the December plans are `analysis/review/GAP_PLAN.md` and the `PREREG_*.md` files.
The day-by-day record is `HANDOFF.md` in the parent folder (not in git).

Column key for the tables below: **Runs** is the number of jobs in the grid (from `experiments/grids.py`) or
the number of runs a summary reports. **Code** gives the grid name in `experiments/grids.py` and the branch and
launch commit (from the `DONE` files or the summary).

---

## 1. Pilots (before the milestone)

| ID | What it was | Why we ran it | Runs | Pre-reg | Code | Results | Outcome |
|---|---|---|---|---|---|---|---|
| Guide §7 pilots (Azaan) | Single-seed runs, 300 steps, K = 3, 64-wide MLP, plain SGD, β = 0: (7.1) final success against η for L = 1, 2, 4; (7.2) per-prompt end state under a fixed budget of 256 samples; (7.3) exact per-sample signal-to-noise by rule and G | To check that the framework (advantage gap W_G, effective step) points at something real before writing the hypotheses | about 20 configurations (one seed each) | no | Scripts not in the repo (open item in `TODO.md`: "Move the pilot scripts into the repo") | `docs/project_guide.html` §7; no raw data kept | A step-size threshold exists; failure is **absorption** (bimodal end states, prompts stuck at p ≈ 0), not uniform degradation; GRPO fails earlier than mean-only. This motivated H3 and H5 |
| p₀ pilot (Simon) | p₀ ∈ {0.01, 0.1, 0.5} × G ∈ {2, 8, 32} × 3 seeds with the NumPy bandit `main.py` (K = 8, GRPO, β = 0, lr 0.1, 2,000 steps) | First look at group size and starting success (later H5) | 27 | no | `run_pilot.py` (`main`, commit `5f4cf89`) | no write-up found; see `run_pilot.py` | see `run_pilot.py` |
| H1 gradient-norm check (Simon) | One prompt, K = 4, L = 1, G = 4, 512 groups per step, SGD lr 0.4, 250 steps, 10 seeds; sampled ‖ĝ‖² against ‖W_G ∇p‖², for mean-only, RLOO and GRPO; tabular and MLP policies | A direct visual check of the H1 identity | 3 rules × 10 seeds per policy | no | `experiments/h1.py` (`main`; `b1c822e`, MLP option `0130bca`); setup in `docs/Simon.md` | Plots go to `results/h1_*_plots/` (ignored by git; regenerate with the commands at the top of `experiments/h1.py`) | Sampled norm tracks the predicted norm over the whole run for all three rules. Norms only, not directions; one cell of the grid (`TODO.md`, side note) |

## 2. Milestone hypotheses H1–H5 and stretch goals (2026-11-20)

The synthetic task: prompts with features, K answers, a linear or MLP softmax policy, binary reward, GRPO and
other group rules. Levels form a sharing ladder: `tab` (one-hot, nothing shared), `lin` (Gaussian features),
`c05`/`c09` (correlated features, ρ = 0.5/0.9), `m64`/`m256` (MLPs).

### base (19,932 runs, 0 failed; code `experiments` `fd8d511`)

Hypotheses from the milestone (`docs/milestone.pdf`); FINDINGS marks the H3, H4 and H5 verdict rules as
pre-registered. Results: `analysis/base/FINDINGS.md`, `analysis/base/sections/`, `analysis/base/tables/`.
Raw: `base_raw.tar.gz`.

| ID | What it was | Why | Runs | Pre-reg | Code | Results | Outcome |
|---|---|---|---|---|---|---|---|
| H1 | Gradcheck: average R = 4,000 sampled updates at fixed parameters against −(1/B) Σ W_G(p_x)∇p_x from autograd | The advantage-gap identity E[ĝ] = W_G(p)∇p is the foundation of every other test | 414 | milestone | grid `h1` | `analysis/base/sections/h1.md`, `analysis/base/tables/h1_*.csv` | PASS on group medians (cosine ≥ 0.989); the literal per-run criterion fails in 174 of 414 runs (miscalibrated band) |
| H2 | One-step and short-training runs: does the measured change follow W_G, with and without sharing? | Group size changes what GRPO optimises; does sharing distort the surrogate? | 414 (207 + 207) | milestone | grid `h2` | `analysis/base/sections/h2.md`, `analysis/base/tables/h2_*.csv` | PASS. Tabular on the line (R² ≥ 0.95); with sharing 93–97% of each prompt's drift comes from other prompts |
| H3 | η × B × G × rule × level grid: absorbed fraction and final success | Main study: is stability set by one effective step s̄ = (η/B)·W_G·p(1−p), and only with sharing? | 13,608 | milestone | grid `h3` | `analysis/base/sections/h3.md`, `analysis/base/tables/h3_*.csv` | Tabular runs never lose a prompt (PASS). **One effective step does not collapse the levels (FAIL;** off by up to 4.69 decades) |
| H4 | KL fixed points (a), fluctuations against η/β (b), KL and the absorption threshold (c) | Where training settles with a KL penalty (Mroueh; Vojnovic & Yun) | 1,968 | milestone | grid `h4` | `analysis/base/sections/h4.md`, `analysis/base/tables/h4_*.csv` | (a) PASS: fixed points match to median error 1e-4. (b) FAIL: slope against η/β |
| H5 | Group size at a fixed budget BG and escape from low p₀ | Separate group-size study, as the instructor asked | 3,528 | milestone | grid `h5` | `analysis/base/sections/h5.md`, `analysis/base/tables/h5_*.csv` | PASS as computed, but the best-G table was a tie-break artefact (review); with the smallest tied G the best G still falls with p₀ (32, 16, 4, 2) |

### stretch (4,706 runs, 0 failed; code `fa7f182`; criteria committed `ab9c270` before the results)

Results: `analysis/stretch/FINDINGS.md`, `analysis/stretch/sections/`, `analysis/stretch/tables/`. Raw: `stretch_raw.tar.gz`.

| ID | What it was | Why | Runs | Pre-reg | Code | Results | Outcome |
|---|---|---|---|---|---|---|---|
| S_H1 | H1 again at R = 20,000, with a calibrated per-run null and the projected bias | The base H1 band was miscalibrated | 414 | criteria in `analyze_s_*` (`experiments/analyze.py`) | grid `s_h1` | `analysis/stretch/sections/s_h1.md` | Loose PASS; medium FAIL (χ² p = 0.004); tight FAIL only for L = 4 uniform runs. No bias detected at any tier with the precision to see it |
| S_DRIFT | Sampled, expected and full expected updates; a B block and an Adam block | Is absorption driven by drift or by noise? | 2,340 | same | grid `s_drift` | `analysis/stretch/FINDINGS.md` "H3 stretch: interference drift" | c05/c09 FAIL, m64 PASS. The "batch noise" reading was later withdrawn by the review (per-kick size, not noise) |
| S_PRED | Per-prompt absorption predictor (step-0 drift) against p and ‖∇p‖ baselines | H3 stretch: predict which prompts are absorbed | 800 | same | grid `s_pred` | `analysis/stretch/FINDINGS.md` "per-prompt absorption predictor" | PASS on c05/c09, FAIL on the MLPs. The review found drift no better than an answer-rarity baseline |
| S_ABL | Break one condition of the tabular "p never decreases" proposition at a time | Which condition matters? | 558 | same | grid `s_abl` | `analysis/stretch/sections/s_abl.md` | PASS: the control never lowers p; noisy verifier and the sign rule cause absorption |
| S_EQ | Start on both sides of the unstable KL root at G ≥ 16 | H4 stretch: two stable KL fixed points | 594 | same | grid `s_eq` | `analysis/stretch/FINDINGS.md` "two stable KL fixed points" | Bistability confirmed (basin boundary at the predicted root, end states within 0.01); the "crossings increase with η" criterion FAILs as coded |

## 3. Four-way review (2026-11-20 evening)

Not an experiment, but it decided everything after it. Four AI reviewers read the milestone and the results;
the main session re-checked each claim against the code and caches.

| ID | What it was | Results | Outcome |
|---|---|---|---|
| Review a–d | (a) milestone against delivery, (b) stretch goals, (c) literature and gaps, (d) adversarial flaw hunt | `analysis/review/SUMMARY.md`, `a.md`, `b.md`, `c.md`, `d.md`, `plan_critique.md`; checks in `analysis/review/checks/` (`verify_summary.py` reproduces them) | c09/c05 "interference drift" is **minority-answer collapse**; "batch-composition noise" withdrawn (per-kick size); H5 best-G table is a tie-break artefact; H3 refuted as stated. Led to plan v3 (`analysis/review/NEXT_PLAN.md`) with five pre-registered hypotheses P1–P5 |
| Later reviews | `ADVERSARIAL_v4.md`, `CODEX_RECHECK.md`, `ADVERSARIAL_v5.md` (2026-11-23) and `ADVERSARIAL_v5_reviewer.md` | `analysis/review/` | v5's corrections are appended to each batch SUMMARY as "Corrections after the review of 2026-11-23" (for example P1's task-level p-value, forward-KL thresholds) |

## 4. Plan v3: v3a, v3b, v3c and Phase A (2026-11-20 to 11-21)

### Phase A: re-analyses of existing data (no new runs; commit `a762c7b`)

| ID | What it was | Why | Data used | Pre-reg | Code | Results | Outcome |
|---|---|---|---|---|---|---|---|
| A1 | Fit GRPO's weight between the mean rule (λ = 0) and the 2 arcsin √p surrogate (λ = 1), by G | The milestone promised the arcsin shift (H2) | base H2 tabular runs | plan only | `experiments/analyze_phase_a.py` | `analysis/phase_a/A1.md` | λ rises with G: 0, 0.015, 0.215, 0.627 at G = 2, 4, 16, 64 (exact λ agrees) |
| A4 | Lost problems and coverage: exact pass@1 against pass@64 | Coverage narrowing (Yue et al.) from existing data | stretch `s_pred` | plan only | same | `analysis/phase_a/A4.md` | In every cell pass@1 rises and pass@64 falls; GRPO lowers pass@64 more than the mean rule in 10 of 10 pairs |
| BAY | Bay & Yearick's group-size law against exact theory, learned policies and our speed results | Check a published law with our exact W_G | base H2 bins, T4 + T4e | no | same | `analysis/phase_a/BAY.md` | Our identity gives their fidelity φ exactly; their budget G* is not the fastest G per sample |
| ADAM | Absorption time against η under Adam | Is Adam absorption drift-driven (slope −1)? | stretch `s_drift` | no | same | `analysis/phase_a/ADAM.md` | Slope about −1 for c05 and c09 under Adam |
| A2, A3, A6 | Re-score ablations, H4 slopes, Barakat write-up | Planned in `NEXT_PLAN.md` | – | – | – | – | No write-up in `analysis/phase_a/`; see `NEXT_PLAN.md` and `HANDOFF.md` ("A3 needs one sentence in the report") |

### v3a (17,279 runs, 0 failed; code `toy-v3` `108055d`; pre-reg `analysis/review/PREREG_v3a.md`)

Results: `analysis/v3a/SUMMARY.md`, `FINDINGS.md` (`experiments/analyze_v3.py all`), `P1_TASK_LEVEL.md`,
`tables/`. Raw: `v3a_raw.tar.gz`.

| ID | What it was | Why | Runs | Pre-reg | Code | Outcome |
|---|---|---|---|---|---|---|
| T1 / **P1** | Absorption against majority share m at fixed feature geometry; SGD and Adam; supervised control | Review: c09/c05 absorption was minority collapse. Is class imbalance the cause? | 4,640 | confirmatory (P1) | grid `v3_t1` | **PASS** in 16/16 cells; whole minority set absorbed, at small η and under the deterministic flow; supervised control absorbs nothing. Task-level p = 0.0098 (Holm over P1–P5: 0.049) |
| T2 / **P2** | Per-kick size η/B against response noise at equal mean drift | Review: "batch noise" was really per-kick size | 720 | confirmatory (P2) | grid `v3_t2` | **FAIL**: kick size matters (3 of 4 levels), but response noise adds +0.11 absorption at B = 8 |
| T4 | H5 rerun: wider η grid, exact step to mean p = 0.5, 5 seeds | Review: H5 table was a tie-break artefact | 9,240 | exploratory | grid `v3_t4` | Tabular best G = 2 at every p₀, often at the η-grid edge |
| T6 | Ablations of the tabular proposition under realistic training (momentum, clipping, Adam, KL, PPO epochs) | Which realistic conditions cause drops? | 2,580 | exploratory | grid `v3_t6` | No drops with PPO clipping or batch reuse; drops with a noisy verifier and the sign rule |
| T8 | KL bistability with the exact expected update (no noise) | Does the deterministic update switch basins? | 99 | exploratory | grid `v3_t8` | PASS 60/60 (99/99 on the side they start); switching needs sampling noise |

### v3b (5,280 runs, 0 failed; code `toy-v3` `e61626f`; pre-reg `analysis/review/PREREG_v3b.md`)

Results: `analysis/v3b/SUMMARY.md`, `FINDINGS.md` (`experiments/analyze_v3b.py all`), `tables/`.
Raw: `v3b_raw.tar.gz`.

| ID | What it was | Why | Runs | Pre-reg | Code | Outcome |
|---|---|---|---|---|---|---|
| T5 / **P3** | Does initial drift predict absorbed prompts on balanced tasks beyond rarity and p_init? | Review: the predictor was no better than rarity | 200 | confirmatory (P3) | grid `v3_t5` | **FAIL**: ΔAUC 0.009 (bar 0.03). Post hoc, standardised within run: 0.079 |
| T7 | Bootstrap null for mean z² (H1 medium tier) | H1 medium tier failed in stretch | 240 | exploratory | grid `v3_t7` | PASS: null calibrated (KS p = 0.73) |
| T9 | All-wrong-group fixes (Heckel weights, virtual correct sample, ±α) on T1, T2 and T6 configurations | Milestone promise; the only causal test of the absorption mechanism | 480 | exploratory | grid `v3_t9` | Prediction too strong: Heckel cuts minority collapse 0.10 → 0.06 at η = 0.1, not at η = 1, and doubles absorption with big steps |
| T1 seed 1 | T1 MLP cells with a second initialisation seed | Follow-up (a) to P1 | 2,320 | exploratory | grid `v3_t1s1` | P1 replicates in 8/8 MLP cells |
| T2 groups | T2 at B = 8 with G ∈ {4, 16, 64} | Follow-up (b): does the B = 8 noise excess shrink with G? | 480 | exploratory | grid `v3_t2g` | Yes (Spearman −0.33, p = 5e-10) |
| T6 KL | T6 KL conditions with the decline above p_ref tracked | Follow-up (c): T6's KL prediction was untestable | 720 | exploratory | grid `v3_t6kl` | KL runs drop below p_ref only at η ≥ 30 |
| T4 edge | T4 with η up to 10,000 | Follow-up (d): T4 optima were at the grid edge | 840 | exploratory | grid `v3_t4e` | Best G stays 2; most cells now have an interior optimum |

### v3c (1,920 runs, 0 failed; code `toy-v3` `7759008`; pre-reg `analysis/review/PREREG_v3c.md`, exploratory)

Results: `analysis/v3c/SUMMARY.md`, `FINDINGS.md` (`experiments/analyze_v3c.py`), `runs.csv`. Raw: `v3c_raw.tar.gz`.

| ID | What it was | Why | Runs | Pre-reg | Code | Outcome |
|---|---|---|---|---|---|---|
| T10 | pass@k training rules (biased GRPO_k, unbiased RLOO_k) against GRPO and mean, on minority, shared and tabular tasks | Rules that weight hard prompts by about k(1−p)^(k−1) should resist minority collapse | 1,920 | exploratory | grid `v3_t10` | GRPO absorbs the whole minority; both pass@k rules absorb 0–5%. "No speed cost at k = 2" was later revised by v3f |

## 5. Mechanism, theory, levers and the transformer environment (2026-11-22 to 11-23)

All toy batches below: launched from a clean commit (`dirty=0`), job digest in the `DONE` files, 0 failed.
Pre-registrations are `analysis/review/PREREG_v3d*.md` and `PREREG_T20*.md`; all are exploratory.

| ID | What it was | Why | Runs | Pre-reg | Code | Results | Outcome |
|---|---|---|---|---|---|---|---|
| **v3d** T11 | Four-branch test: majority-only, minority-only and mixed steps from the same state | Is collapse active reversal or starvation? | 480 | `PREREG_v3d.md` | `v3_t11`; `toy-v3` `7a49348` | `analysis/v3d/SUMMARY.md`, `FINDINGS.md`, `tables/`; `v3d_raw.tar.gz` | All 5 predictions hold: the majority's step lowers the minority, 3.6–4.8× its own gain at m = 0.7, 10.7–17.1× at m = 0.9 |
| v3d T12 | T1 minority tasks at 10× the horizon; linear Adam at the smallest step | Plateau or permanent? | 800 | same | `v3_t12` | same | Prediction 1 fails: 8.3% recover, only at ρ = 0.5. At ρ = 0.9 none recover under SGD in 10× the horizon |
| v3d T13 | Project out the majority step's component against the minority's success gradient | Does removing the harmful direction prevent collapse? | 480 | same | `v3_t13` | same | Projection removes collapse in 16/16 cells; shortening the majority step also helps (prediction 2 fails) |
| v3d M2 | Minority margin growth over the last decade of T12 | Addendum: is the minority still sinking at 10×? | (T12 runs) | descriptive | analysis only | same | g ≈ 1 at ρ = 0.9 (still sinking); recovering at ρ = 0.5 |
| v3d M4 | Absorption by class and by margin tercile | Addendum: imbalance or margin? | (T13 runs) | descriptive | analysis only | same | Class decides, margin does not (majority 0.000 in every tercile) |
| **v3e** T15 | Share grid for K = 2, 3, 5: where does the mixed step start lowering the others? | Locate the break-even ratio found in T11 | 1,080 | `PREREG_v3d_addendum1.md` | `v3_t15`; `toy-v3` `779297f` | `analysis/v3e/SUMMARY.md`, `FINDINGS.md`, `cells.csv`, `per_m.csv`; `v3e_raw.tar.gz` | **Odds law**: R ∝ m/(1−m) in 12/12 cells (slope 0.98–1.05); threshold just above 1/K; persistent absorption needs clearly more imbalance |
| **v3f** T16 | pass@k rules at matched majority progress, 4× the v3c horizon | v3c's pass@k result might be slow learning | 480 | `PREREG_v3d_addendum2.md` | `v3_t16`; `toy-v3` `e45b533` | `analysis/v3f/SUMMARY.md`, `FINDINGS.md`, `runs.csv`, `cells.csv`; `v3f_raw.tar.gz` | A trade-off: pass@2 lets the minority dip to 0.03–0.08 then recover; pass@4 keeps it at 0.31–0.42 but the majority is 4–40× slower |
| **v3g** T17 | KL anchor (reverse and forward, several β) on the minority task | H4 as a prevention lever | 1,040 | `PREREG_v3d_addendum3.md` | `v3_t17`; `toy-v3` `b059c73` | `analysis/v3g/SUMMARY.md`, `FINDINGS.md`, `t17_*.csv`; `v3g_raw.tar.gz` | Direction matters: forward KL keeps the minority above a floor (absorbed ≤ 2% at the 1e-3 threshold; 34% at β = 0.01 at 1e-2); reverse KL does nothing up to β = 0.1 |
| v3g T18 | Collapse, then stop rewarding the majority ("release"), with or without KL | Why do collapsed prompts stay down? | 320 | same | `v3_t18` | `t18_*.csv` | No second resting point: the minority returns if some restoring force is left and there is time; forward KL returns in 100–600 steps from any depth |
| v3g T19 | T15 share grid at K = 3 for G ∈ {2, …, 64} | H5 as a lever: does G move the threshold? | 4,180 | same | `v3_t19` | `t19_*.csv` | Group size is not a lever (no consistent shift, at most 0.15 in m) |
| **v3h** T20 | Correct minority class in Li, Pandey and Chen's environment: 64 token prompts, shared 2-layer transformer, exact success probabilities | Does the mechanism carry over to token prompts and a transformer? | 1,809 | `PREREG_T20.md` | `v3_t20` (`experiments/enum_env.py`); `enum-env` `2f701de`; their code at `05ef005` | `analysis/v3h/SUMMARY.md`, `FINDINGS.md`, `runs.csv`, `cells.csv`; `v3h_raw.tar.gz` | First step follows the odds law exactly (slope 1.00); minority absorbed only with sharing. Only Adam lr 1e-3 isolates the share effect (0.2 at balance → 0.94 at high share) |
| **v3i** T21 | KL anchors and pass@k in the transformer environment | Do the toy levers transfer? | 560 | `PREREG_T20_addendum1.md` | `v3_t21`; `enum-env` `351d722` | `analysis/v3i/SUMMARY.md`, `FINDINGS.md`, `runs.csv`, `cells.csv`; `v3i_raw.tar.gz` | Forward KL transfers (β = 0.3: none absorbed in 8/8 cells); reverse KL at 0.03 does not; pass@k works only with Adam |
| **v3j** T22 | Two classes with prompts plus K − 2 junk answers that are never correct | LLM wrong answers are spread out: does that stop the competition? | 1,280 | `PREREG_v3d_addendum4.md` | `v3_t22`; `toy-v3` `f0bf112` | `analysis/v3j/SUMMARY.md`, `FINDINGS.md`, `runs.csv`, `cells.csv`; `v3j_raw.tar.gz` | First step moves exactly as the formula says, but junk does **not** protect: absorption from m = 0.6 for every K |
| v3j2 | Rerun of the 106 T22 runs lost when host `secb1013-d01` rebooted | Complete T22 | 106 | same | same commit and job list | merged into `analysis/v3j/`; `v3j2_raw.tar.gz` (also copied into `~/rlvr-data/v3j/*_rerun`) | Complete; included in the 1,280 |
| **v3k** T23 | Class-balanced supervised warm start to p0 ∈ {0.5, 0.7, 0.9} before GRPO | The LLM starts already solving the minority about half the time | 320 | `PREREG_v3d_addendum5.md` | `v3_t23`; `toy-v3` `a717aab` | `analysis/v3k/SUMMARY.md`, `FINDINGS.md`, `runs.csv`, `cells.csv`; `v3k_raw.tar.gz` | A head start protects, and higher shares need a bigger one: p0 = 0.5 removes collapse at m = 0.7, not at m = 0.9 (0.99 absorbed, linear) |
| **v3l** T24 | Per-prompt snapshots at log-spaced steps to 100,000 steps; linear policy, SGD, exact update | Test the per-prompt late-phase model from `analysis/theory/late_time.md` | 120 | `PREREG_v3d_addendum6.md` | `v3_t24`; `toy-v3` `5487480` | `analysis/v3l/SUMMARY.md`, `FINDINGS.md` (`experiments/check_late_time.py`), `runs.csv`, `prompts.csv`; `v3l_raw.tar.gz` | Per-prompt model fails (Spearman 0.28); run-level sinking rate follows the majority's max-margin geometry (0.86); the late phase barely reorders prompts |

### Theory checks (no new batches unless stated)

| ID | What it was | Why | Data | Code | Results | Outcome |
|---|---|---|---|---|---|---|
| Odds law | First-order identity for the first step from a uniform start: push ratio R = c·m/(1−m) | Explain T11/T15 | 1,080 v3e runs | `experiments/check_odds_law.py` | `analysis/theory/odds_law.md`, `odds_law_check.md`, `odds_law_*.csv` | Matches the simulator to median relative error 1.4e-3; predicted m* within 0.0002 in 12 cells. A first-step identity only, silent about the outcome (T22, T23) |
| Odds law: c on random features | R computed from per-prompt softmax gradients at the uniform start, against c·m/(1−m) with c = k_BA / [k_same − (K−2)/(K−1)·k_diff]; prints the three kernel means | Check the identity with no kernel algebra in the measurement, and show what sets c (study question, 2026-12-03) | 5 random-feature cases, K ∈ {2, 3, 5} | `experiments/check_odds_identity.py` | printed table | Gap 8.9e-16. c = 0.49 and 0.89 at K = 2 (ρ = 0.5, 0.9), 1.73 at K = 3, 2.83 at K = 5 |
| Surrogate ratchet | The expected update of every rule is the gradient of Φ = Σ_x F(p_x), F the finite-G surrogate (Davis & Recht), so Φ never falls under the exact flow; corollary: the majority can lose at most (1−m)/m of the minority's headroom in F units | "If R < 1, what stops the majority from becoming the class that loses?" (study question, 2026-12-03) | Exact flows of the two-kind example, laptop: m ∈ {0.6, 0.9}, γ ∈ {0.5, 1.2, 2, 3}, mean rule, GRPO G = 8 and ∞, pass@4; plus switches to pass@2/4/8 after a collapse | `experiments/check_ratchet.py` | `analysis/theory/ratchet_check.md` | Pass in every row: Φ never fell, majority never below its bound. At m = 0.6, γ ≥ 2 the majority falls first (to 0.30–0.40) and recovers. After a collapse at m = 0.9, pass@4/8 rescue the minority while the majority dips to 0.85–0.90 / 0.59–0.70 (bounds 0.42 / 0.24). Exact flow only; derived in a study chat, not reviewed |
| Lean proofs | Tabular monotonicity, cross-class factor, push ratio in block and odds form | Formal check of the algebra | – | `formal/Formal/RLVR.lean` | `formal/README.md` | `lake build` passes with no `sorry` (`HANDOFF.md`, 11-23 21:40) |
| SymPy checks | First-step algebra and the scalar late model's exact solution | Symbolic check of the late-phase algebra | – | `tests/test_theory_symbolic.py` | same file | 8 tests (`HANDOFF.md`, 11-23 21:40) |
| Late-time probe | Majority's max-margin direction û; minority rate γ_y = û·φ_y | Does implicit bias (Soudry et al.) explain the late phase? | 400 T12 runs | `experiments/probe_late_time.py` | `analysis/theory/late_time.md`, `late_time_probe_rows.csv` | Run level supported (Spearman 0.89 under SGD); per-prompt "γ < 1 recovers" refuted |
| Optimizer geometry | ℓ2 against ℓ∞ max-margin geometry under SGD and Adam | Does Adam's ℓ∞ geometry explain its recoveries? | T12 runs | `experiments/probe_optimizer_geometry.py` | `analysis/theory/late_time.md` (update), `optimizer_geometry_runs.csv` | Not supported (Adam: 0.60 against 0.62) |
| Fall model | Reduced class-level ODE for phase 1 (the fall), with six predictions P1–P6 | The outcome is decided during the fall; no theory of it yet | in-sample: v3e, v3g T19, v3j, v3k, v3l; held-out: v3o | `experiments/fall_ode.py`, `experiments/check_fall.py`, `tests/test_fall_ode.py` | `analysis/theory/fall.md`; predictions `analysis/theory/fall_predictions.csv`; held-out rule `analysis/review/PREREG_fall_heldout.md` | `analysis/theory/fall_results.md`, `fall_compare.md`, `fall_compare_heldout.md`, `fall_runs*.csv`. In-sample (fit only): passes every rule in every batch except P1 in v3l (0.799). **Held-out on 1,360 fresh runs:** passes all rules on the KL and warm-start grids; on the P1 grid passes P2–P6 and the threshold check (15/16) but **fails P1 (0.755)** because of large-step runs (η ≥ 3); for η ≤ 1 the depth rank is 0.988 |

## 6. Small LLMs (GPU track, 2026-11-20 to 12-14)

Qwen2.5-0.5B-Instruct unless stated; GRPO on GSM8K with our `calculate_advantages`; 8-bit AdamW; one RTX 4090
per run. Code on `llm-transfer` (merged into `main`): `llm/train.py`, `llm/evaluate.py`, analysis in
`llm/analyze_*.py`. Job lists: `llm/jobs/*.txt`. Round 1 ran under tags `q_NN` (line NN of
`~/rlvr-queue/round1_queue.txt`), round 2 under `r2_NN` (line NN of `~/rlvr-queue/queue.txt`, host in
`queue.log`). Raw: `llm_raw.tar.gz` (one folder per tag), laptop `~/rlvr-data/lab_home/llm/<tag>/`, lab
`~/rlvr_results/llm/<tag>/<host>/`.

**Tag replacements** (`HANDOFF.md`): r2_111–116 replace r2_105–110 (stopped and rerun on the fixed KL code);
r2_117 replaces r2_87; r2_118 replaces r2_99; r2_101 is r2_98 resumed. `q_34` is an old C2 run excluded by the
C2 amendment; `q_00` failed (CUDA fault).

| ID | What it was | Why | Runs (tags) | Pre-reg | Code | Results | Outcome |
|---|---|---|---|---|---|---|---|
| C0 pilot | Base evaluations (Qwen, SmolLM2); Qwen lr pilots 1e-6, 3e-6, 1e-5; SmolLM2 LoRA pilots; C2 difficulty pilot and candidates; N = 256 base evaluations | Feasibility, throughput, learning rate for C1, decline-test calibration | `c0`, `c0b` (SmolLM2, invalid), `c0c` (Qwen 1e-5 rerun), `c0d`, `c0e` | lr rule in `PREREG_C1.md` | `llm/jobs/c0_pilot.txt`, `c0d.txt`, `c0e.txt`; `llm/analyze_c0.py` | `analysis/llm/c0_qwen.md` | lr 1e-6 chosen; lr 1e-5 is a collapse, not selective loss; N = 256 needed to see losses at low p |
| Model probes | Base evaluation, 5 GRPO steps with sync check, GPU memory trace, for Qwen 0.5B–7B, SmolLM2/3, Llama 1B/3B in full, LoRA, int8, nf4 | Choose models and modes that fit one 24 GB GPU | `q_01`–`q_20` | no | `llm/jobs/probe_*.txt`; `llm/analyze_probe.py` | `analysis/llm/model_probe.md` | DONE: Qwen2.5-0.5B int8, Qwen2.5-1.5B LoRA, Qwen2.5-3B int8, SmolLM2-360M full, Llama-3.2-1B full and LoRA; the other set-ups FAILED (see the table) |
| Census calibration | Two base evaluations with different seeds compared as before/after | How many false "lost" problems does a naive rule flag? | no training (base evaluations) | no | `llm/census_calibration.py` | `analysis/llm/census_calibration.md` | Our decline and lost tests flag 0 false problems; naive "locked" and "halved" rules flag many at ≤ 64 samples |
| Llama calibration | Llama base evaluations and lr pilots 1e-6, 3e-6, 1e-5; N = 256 base evaluations for C1 | Pick Llama's learning rate by the pre-registered rule | `r2_00`–`r2_05`, `r2_18`, `r2_19` | `PREREG_C1_amendment1.md` | `llm/jobs/llama_c0.txt`, `llama_arm.sh` | `analysis/llm/c1_llama.md` | lr 1e-6 by the rule |
| C1 Qwen / **P4** | 500 steps on 1,000 training problems; 256 samples per problem before and after on training and 300 held-out problems; lr 1e-6 (primary) and 3e-6 | Does small-LLM GRPO lose problems beyond the calibrated null? | lr 1e-6: `c1q` (3 seeds); lr 3e-6: `q_35`, `q_21`, `q_36` | confirmatory: `PREREG_C1.md`, amendment 1 | `llm/jobs/c1q_lr1e-6.txt`; `llm/analyze_c1.py` | `analysis/llm/C1_C5_SUMMARY.md`, `c1_qwen.md`, `c1_qwen_runs.csv` | **P4 FAIL**: 0 training problems lost at lr 1e-6; 8–12 of 300 held-out problems decline. At lr 3e-6: 15, 12, 1 lost |
| C1 Llama | Same as C1 with Llama-3.2-1B, lr 1e-6, 3 seeds | P4 needs both families | `r2_20`–`r2_22` | same | `llm/analyze_c1.py` | `analysis/llm/c1_llama.md`, `c1_llama_runs.csv` | 0 training problems lost; 10–13 held-out declines (replicates Qwen) |
| C1 control | Rejection-sampling fine-tuning on the model's own correct answers, same problems and lr | Are the held-out declines specific to GRPO? | `r2_23`, `r2_59`, `r2_60` | `PREREG_C1_amendment2.md` | `llm/jobs/c1_rft.txt`; `llm/analyze_control.py` | `analysis/llm/c1_control.md`, `c1_control_runs.csv` | 0 held-out declines, but confounded: the control only reached training success 0.65 (bar 0.75) |
| C5 | Loss drivers from the C1 setting: verifier flips 20%, sign rule, lr × 10 | Toy: noisy verifier and sign rule cause absorption | `q_23`–`q_31` (3 seeds each) | exploratory (`NEXT_PLAN.md`) | `llm/analyze_c1.py` | `analysis/llm/C1_C5_SUMMARY.md`, `c5_qwen.md`, `c5_qwen_runs.csv` | Flip and sign learn less but lose nothing; lr 1e-5 collapses (unparsable output) |
| C2 / **P5** | Two procedures (`each`, `total`) share one template; majority share m ∈ {0.5, 0.8, 0.95}; both roles; 3 seeds; 300 held-out minority problems | Toy answer class ↔ LLM procedure: does the majority collapse the minority? | main: `r2_07`–`r2_17`, `r2_24`–`r2_28` (16); base: `q_32`, `q_33`; hints `r2_06` | confirmatory: `PREREG_C2.md`, amendment 1 | `llm/jobs/c2.txt`, `c2_v2.txt`; `llm/analyze_c2.py` | `analysis/llm/C2_SUMMARY.md`, `c2.md`, `c2_runs.csv` | **P5 FAIL** (p = 0.0536 in one role). The minority **improves** by +0.36 to +0.45 in 15 of 16 runs; no switch to the other procedure |
| C2 matched minority | 4 minority prompts per step with 4, 16 or 76 majority prompts | Separate majority pressure from minority sample count | `r2_29`–`r2_40` (12) | `PREREG_C2_amendment1.md` | `llm/jobs/c2_extras.txt` | `analysis/llm/C2_SUMMARY.md` "The controls" | No dependence on the number of majority prompts |
| C2 seeds | The degraded run's problem draw rerun with 5 new seeds at m = 0.95 and 0.5 | One run (m = 0.95, seed 1) degraded broadly | `r2_61`–`r2_70` (10) | `PREREG_C2_amendment2.md` | `llm/jobs/c2_seeds.txt` | `analysis/llm/c2_seeds.md`, `c2_seeds_runs.csv` | Broad degradation 0 of 10 new runs: a seed outlier. A moderate share effect on held-out declines (17–23 against 6–11) |
| C2 extras | 16 and 256 prompts per step; long arm (1,500 steps); rejection-sampling control | Samples per step, delayed loss, GRPO-specificity | `r2_71`–`r2_76`, `r2_77`–`r2_78`, `r2_79`–`r2_84` | exploratory | `llm/jobs/c2_extras.txt` | `analysis/llm/EXTRAS_2026-11-24.md` | 64 → 256 prompts changes nothing; no delayed loss; declines occur under both RFT and GRPO, losses mostly under GRPO |
| SmolLM2 diagnostic | LoRA lr 1e-4, with and without truncated importance weights | Why the SmolLM2 pilots collapsed | `r2_85`, `r2_86` | no | `llm/jobs/smol_diag.txt` | `analysis/llm/EXTRAS_2026-11-24.md` | A sampler–trainer mismatch: with truncated importance weights it trains normally |
| C10 | Branch test: mixed (76 + 4), majority-only (76), minority-only (4) prompts per step, 100 steps, both roles, 3 seeds | Measure the sign of the majority's effect on the minority directly (the toy's T11) | `r2_41`–`r2_58` (18) | `PREREG_C10.md` | `llm/jobs/c10.txt`; `llm/analyze_branch.py` | `analysis/llm/C10_SUMMARY.md`, `c10.md`, `c10_runs.csv` | Majority-only training **raises** the minority (+0.11 to +0.34) in all 6 runs: positive transfer, the opposite of the toy |
| C9 | Token-level loss aggregation instead of sequence-level | Does aggregation change losses? | `r2_91`–`r2_93` (3) | exploratory | `llm/jobs/c8_c9.txt` | `analysis/llm/c9.md`, `c9_runs.csv` | Same as C1: 0 training problems lost; held-out declines 5, 13, 12 |
| C7 / C8 | Reverse KL β ∈ {0, 0.02, 0.1, 0.5} × G ∈ {4, 16} (C7) and forward KL β ∈ {0.1, 0.5}, G = 16 (C8); 800 steps, 2 seeds | LLM stretch goal: does the KL penalty behave as the toy predicts? | 20: `r2_88`–`r2_90`, `r2_94`–`r2_97`, `r2_100`–`r2_104`, `r2_111`–`r2_118` (r2_114 broke numerically and is left out of the settings table) | C7 exploratory (`NEXT_PLAN.md`); C8 in `PREREG_v3c.md` | `llm/jobs/c7.txt`, `c8_c9.txt`; `llm/analyze_c1.py`, `llm/analyze_kl_fixed_points.py`; KL fix `a7bd0aa` | `analysis/llm/C7_C8_SUMMARY.md`, `c78.md`, `c78_runs.csv`, `c78_fixed_points.md` (first look: `c78_partial.md`) | Any β ≥ 0.02 removes the held-out declines (0–4, 0 lost); forward ≈ reverse (C8 prediction not supported); G = 16 settles above G = 4 |
| **N1** nonsense codes | Codes of invented words, two classes differing by one cue word (or more: overlap high/mid/low), two invented single-token labels; exact label probabilities; m ∈ {0.5, 0.8, 0.95}; GRPO, exact update, supervised; AdamW 1e-6, SGD 1e-4; 1,000 steps; 3 seeds; first-step push at the base | C2 left open whether the LLM was protected by the task (procedures already told apart, shared skills) or by being an LLM | 144 (135 runs, 9 push), tag `n1` on 8 GPUs | `PREREG_N1.md` | `llm/codes.py`, `llm/jobs/make_n1.py`, `n1.txt`; `llm/analyze_n1.py` | `analysis/llm/N1_SUMMARY.md`, `n1.md`; raw `~/rlvr-data/n1` | **Collapse transfers:** at m ≥ 0.8 the minority is below 1e-3 by step 25 in 54/54 GRPO and exact-update runs and stays there; supervised keeps it at ~1; c = 1.00–1.06 (R ≈ 19–20 at 0.95, 19 predicted); word overlap makes no difference. 7 of 8 predictions hold |
| **N2** levers in the code setting | N1 setting (overlap high, GRPO, AdamW 1e-6, 1,000 steps, 3 seeds) at m ∈ {0.8, 0.95}: forward and reverse KL to the base (β 0.03-1), KL to the latest policy with resets every 10/50/250 steps, pass@2/4/8 (`rloo_k`), supervised warm start to 0.7/0.9/0.99; dose m = 0.55-0.75 (GRPO and exact update); K = 3; harm measures | Do the toy's levers and dose behave the same in the LLM? | 162 (159 runs, 3 push), tag `n2` on 8 GPUs | `PREREG_N2.md` | `llm/codes.py`, `llm/jobs/make_n2.py`, `n2.txt`; `llm/analyze_n2.py`, `llm/harm_n1.py` | `analysis/llm/N2_SUMMARY.md`, `n2.md`, `n2_harm.md`, `n1_harm.md`; raw `~/rlvr-data/n2` | Toy levers carry over: forward KL protects at every β (cost to the majority grows), weak reverse KL does not, pass@4 protects and slows the majority; long-interval resets end with both classes at 1.00; a warm start to 0.9 protects at m = 0.95 (3/3) against the toy's T23; absorption from m = 0.6, certain from 0.7. 4 of 8 predictions hold |
| **N3** checks on N1/N2 | N1 setting (overlap high, 3 seeds). A: minority logged at every step for 100 steps (GRPO m 0.5/0.8/0.95, exact update, supervised). B: 10× and 33-100× smaller steps for 3,000 and 10,000 steps. C: labels swapped, header order reversed, label pairs screened for a balanced base probability, m 0.55-0.8. D: advantage rules with a gradient on all-wrong groups (`nsr`, `virtual`, `pm_alpha`). E: reverse KL β = 1 switched off after 50 or 250 steps. F: the warm-start late fall rerun with every step logged, and warm starts for 3,000 steps. G: K = 3 with screened label sets, m 1/3 to 0.9, supervised control, first-step push | Adversarial review v6: is the N1/N2 collapse an artefact of step size, label choice, GRPO's zero gradient, or invalid K = 3 labels? | 119 (116 runs, 3 push), tag `n3` on 6 GPUs, commit `8612594` | `PREREG_N3.md` | `llm/codes.py`, `llm/jobs/make_n3.py`, `n3.txt`; `llm/analyze_n3.py` | `analysis/llm/N3_SUMMARY.md`, `n3.md`; raw `~/rlvr-data/n3` | **The collapse survives the checks; three claims narrow.** Absorbed at every step size in the exact update (9/9) and in 2/3 under sampled GRPO at 10× and 33× smaller steps; swapped labels at m = 0.8 absorbed 3/3; K = 3 with valid labels absorbs both minorities at m ≥ 0.5 (9/9), supervised does not. Narrower: the threshold is a band (m ≈ 0.6-0.8, screened pairs 2/3 at 0.7 and 0.8), 11 of 82 falls recovered, the warm-start late fall is an optimiser overshoot. New: supervised training also dips the minority to ~1e-3 by step 15 at m = 0.95 and recovers by step 100; rules with a gradient on all-wrong groups stay absorbed 18/18; KL is needed only early (off after 250 steps: 6/6 survive). 5 of 10 predictions hold |
| **N4** multiple choice, skewed letter | ARC questions with four options (`llm/pools/arc4.json`), policy restricted to A-D; a share m ∈ {0.25, 0.5, 0.7, 0.9, 1.0} of 1,000 training questions have the answer moved to A; 200 test questions shown with the answer at every letter; GRPO, supervised, GRPO + forward KL 0.03; Qwen2.5-0.5B, AdamW 1e-6, 1,000 steps, 3 seeds; first-step push | Literature check and review v6 rank 2: does the collapse reach real questions the model partly knows, does knowledge protect, and does RL lose more than supervised training on the same labels? | 39 (36 runs, 3 push), tag `n4` on 7 GPUs, commit `e618000` | `PREREG_N4.md` | `llm/codes.py --task mcq`, `llm/make_mcq_pool.py`, `llm/jobs/make_n4.py`; `llm/analyze_n4.py` | `analysis/llm/N4_SUMMARY.md`, `n4.md`; raw `~/rlvr-data/n4` | **Dose-dependent, and worse under RL than supervised:** held-out minority 0.60 → 0.67, 0.57, 0.44, 0.24, 0.001 at m = 0.25-1.0 (supervised 0.71, 0.63, 0.56, 0.43). Training questions rewarded for B-D but stuck below 0.01: 5% (balanced), 12%, 21%, 49% of those that started at 0.1 or more under GRPO, 0% under supervised. Confident questions protected to m = 0.7. Forward KL 0.03 rescues training questions, helps held-out little. 5 of 8 predictions hold |
| **N5** warm start and interaction | Invented codes, two labels, GRPO Adam 1e-6, 1,000 steps; supervised warm start to p0 ∈ {none, 0.6, 0.7, 0.8, 0.9}, m ∈ {0.8, 0.9, 0.95}, 3 seeds; first-order interaction (c, R(m), and a sign step for Adam's geometry) measured at steps 0, 25, 100 (`--push-at`) | Direction 2: does the interaction measured after a warm start predict which runs collapse? | 45 (35 distinct: 10 are copies), tag `n5` on 5 GPUs, commit `e569dd1` | `PREREG_N5.md` | `llm/codes.py --push-at`, `llm/jobs/make_n5.py`; `llm/analyze_n5.py` | `analysis/llm/N5_SUMMARY.md`, `n5.md`; raw `~/rlvr-data/n5` | **The start-of-RL interaction does not predict:** R(m) > 1 and the sign step points down in 35/35 distinct runs, including all 18 protected ones; c is larger after a warm start (3-190 vs 1.0). The outcome is settled by step 25 (34/35). What separates runs is the minority success reached, against a bar rising with m (about 0.65, 0.78, 0.86 at m = 0.8, 0.9, 0.95; post hoc). 5 of 5 predictions hold |
| **N6** verifier trained with RL | Qwen2.5-0.5B judges GSM8K solutions sampled from itself (Yes/No, graded by the answer key; pool `llm/make_verifier_pool.py`), with and without the reference answer in the prompt; share m of wrong solutions ("No") in 1,000 training items; 200 + 200 test items; GRPO, supervised, GRPO with class weights count^-α (α = 0.5, 1); AdamW 1e-6, 500 steps, 3 seeds | Direction 3, the literature's clearest real case (RL Tango): does an RL-trained verifier lose the minority verdict, against supervised training and reweighting, with and without the skill? | 45, tag `n6` on 6 GPUs, commit `a507d17` | `PREREG_N6.md` | `llm/codes.py --task verifier`, `llm/jobs/make_n6.py`; `llm/analyze_n6.py` | `analysis/llm/N6_SUMMARY.md`, `n6.md`; raw `~/rlvr-data/n6` | **With the skill, a cliff:** GRPO keeps and improves the grader to m = 0.9 ("Yes" 0.79-0.99, balanced accuracy 0.89-0.99), then collapses it at 0.95 and 0.99 ("Yes" about 1e-7, always "No"); supervised keeps 0.62-0.92. Without the skill GRPO collapses at 0.9. Every run dips in the first 10 steps; only GRPO fails to recover. 1/√count reweighting fails; inverse weighting rescues 2/3 but can collapse late. 7 of 9 predictions hold |
| **R/D** revival and prevent-or-delay | Qwen2.5-0.5B. R: GRPO until the minority collapses (codes m = 0.95, switch after 300 of 1,500 steps; verifier with reference m = 0.99, switch after 100 of 600), then switch to one of 11 (codes) / 8 (verifier) arms. D: the protecting levers run 10,000 steps (codes) or 3,000 (verifier); 3 seeds | Is there a revival recipe for RLVR, and do the levers prevent collapse or only delay it? | 92 (incl. 8 suite-O pilot runs), tag `rd` on 8 GPUs, commit `713a4b0` | `PREREG_RD.md` | `llm/codes.py --switch-at/--switch`, `llm/jobs/make_rd.py`; `llm/analyze_rd.py` | `analysis/llm/RD_SUMMARY.md`, `rd.md`; raw `~/rlvr-data/rd` | **Revival needs a gradient at zero:** KL to the pre-RL model, a supervised dose or guided groups revive 23/24; rebalancing, larger groups, class weights, KL to the collapsed model and pass@4 revive 1/33. The collapsed verifier is an exact fixed point. Class weights prevent but cannot revive. Over 10x longer runs 20/21 protected code runs stay protected; failures are abrupt late collapses. 9 of 12 predictions hold |
| **O/K** optimisers and knowledge dose | Qwen2.5-0.5B. O: GRPO with SGD, momentum SGD, Adam, Adam eps 1e-3, Lion (learning rates matched by a pilot), codes m = 0.8/0.95 3,000 steps, verifier with reference m = 0.9/0.95 500 steps. K: fixed warm starts (0-40 balanced supervised steps) then GRPO, codes m = 0.7-0.99 1,000 steps, verifier m = 0.95/0.99 500 steps. 3 seeds | How complete is the collapse under other optimisers? How much prior knowledge prevents it, and does the bar rise with the skew? | 213, tags `ok` + `ok2` (reboot rerun) on 8 GPUs, commit `7d5382a` | `PREREG_OK.md` | `llm/codes.py --opt/--warm-steps`, `llm/jobs/make_ok.py`, `make_ok2.py`; `llm/analyze_ok.py`, `llm/analyze_k7.py` | `analysis/llm/OK_SUMMARY.md`, `ok.md`, `k7.md`; raw `~/rlvr-data/ok` | **Every optimiser collapses, none recovers** (60/60 codes runs), depth 1e-6 (SGD) to 1e-28 (Lion). [Corrected by review v7 and the SGD checks: depth reflects step size; 90% safety is not Adam-specific, moderate SGD steps protect it too.] Verifier 90% safety is Adam-specific (SGD, momentum SGD, Lion collapse 9/9). **Knowledge is a dose:** warm steps needed rise 20, 30, 40, 40, >40 at 70-99% skew; N5's bars hold out of sample (83%); 20 warm steps protect the verifier at 95%. 10 of 13 hold (9 of 12 registered; K7 post hoc) |
| **Muon** | Qwen2.5-0.5B, GRPO with Muon (orthogonalised momentum for hidden matrices, AdamW elsewhere), lr 1e-5 (speed-matched) and 3e-6; codes m = 0.8/0.95 3,000 steps; verifier with reference m = 0.9/0.95 500 steps; 3 seeds | Does Muon also collapse the minority? | 24, tag `muon` on 8 GPUs, commit `7c3d080` | `PREREG_MUON.md` | `llm/codes.py --opt muon`, `llm/jobs/make_muon.py`; `llm/analyze_muon.py` | `analysis/llm/MUON_SUMMARY.md`, `muon.md`; raw `~/rlvr-data/muon` | **Yes:** codes absorbed 12/12, none recovers; grader collapsed 6/6 at 95% and 5/6 at 90% (Adam 0/3), including at a rate slower than Adam's. Depth between Adam and Lion. 6 of 6 hold |
| **G** | Qwen2.5-0.5B, GRPO + Adam 1e-6. MCQ K = 4 at m = 0.9 (baselines GRPO/supervised/fwd KL 0.03; prevention: dose 0.1, guided, fwd KL 0.1/1, class weights 1, pass@4) and m = 0.7 (dose, guided, cw 1); revival switch at 300 of 1,500 steps; late collapse seeds 3-8 (codes m = 0.95 reverse KL off at 250, 10,000 steps; grader m = 0.9, 3,000 steps) | Do prevention and revival work on real multiple choice? How much of the MCQ loss is the letter prior? Does late collapse replicate? | 60, tag `g` on 8 GPUs | `PREREG_G.md` | `llm/jobs/make_g.py`; `llm/analyze_g.py`; post hoc `analysis/review/v7/g_corrected_all.py` | `analysis/llm/G_SUMMARY.md`, `g.md`; raw `~/rlvr-data/g` | Dose and guided groups leave 0 questions stuck (vs 50-62%), prevent and revive; class weights lift held-out most but leave 12-19% stuck; letter correction closes about half the GRPO-supervised gap (+0.06 to +0.17 remains); late collapse 0/12 new seeds (1/9 per arm pooled). 7 of 14 hold |
| **SGD check** | Qwen2.5-0.5B, grader with reference, m = 0.9, GRPO with plain SGD at lr 3e-5, 1e-5, 3e-6, 500 steps, 3 seeds | Does SGD collapse the 90% grader when its speed matches Adam's? (review v7 C1) | 9, tag `sgdm` on 8 GPUs | `PREREG_SGD.md` | `llm/jobs/make_sgdm.py`; `llm/analyze_sgdm.py` | `analysis/llm/SGDM_SUMMARY.md`, `sgdm.md`; raw `~/rlvr-data/sgdm` | **No:** SGD protects it 9/9 at all three rates (balanced accuracy 0.93-0.96). "Adam-specific" withdrawn: large steps and fixed-size updates (Lion, Muon) collapse it, moderate SGD/Adam steps do not. 1 of 2 hold |
| **SGD at 95%/99%** | Qwen2.5-0.5B, grader with reference, m = 0.95 and 0.99, GRPO with plain SGD at lr 1e-5 and 3e-6, 500 steps, 3 seeds | Does SGD, which has no momentum, stop short of collapse where Adam collapses? | 12, tag `sgd2` on 6 GPUs | `PREREG_SGD2.md` | `llm/jobs/make_sgd2.py`; `llm/analyze_sgd2.py` | `analysis/llm/SGD2_SUMMARY.md`, `sgd2.md`; raw `~/rlvr-data/sgd2` | **No:** SGD also ends always "No" (12/12, balanced accuracy 0.50), but 2-4 orders less deep than Adam (about 1e-4 vs 1e-7, 12/12 pairs). The 90/95% cliff is the skew; momentum sets the depth. 1 of 2 hold |
| **L** (suite L) | Qwen2.5-0.5B, one experiment per closest paper: L1 revival rules (GCPO's guided, Guide's π-weighted version, Schaul's uniform mixing with and without IS, Nie's Sign); L2 DAPO (dynamic sampling, clip-higher, 4 updates per rollout) and eXTC's balance-then-filter; L3 RL Tango's 1/√count EMA weights under a sustained and a fading skew; L4 group size 4–32 (Fan et al.); L5 pass@4 then GRPO (Chen et al.); codes, multiple choice and grader, 3–5 seeds | Use each closest paper: bridge gaps, gain new information, extend their findings, settle the conflicts with registered tests | 204, tag `lit` on 4 GPUs, commit `6dd6e90` | `PREREG_LIT.md` | `llm/codes.py`, `llm/jobs/make_lit.py`; `llm/analyze_lit.py`, `llm/analyze_lit_nogpu.py` | `analysis/llm/LIT_SUMMARY.md`, `lit.md`, `lit_nogpu.md`; raw `~/rlvr-data/lit` | **8 of 14 hold.** GCPO's update revives 8/8, Guide/IS mixing/Sign 0/8, uncorrected mixing 2/8 (the rest fall to 1e-60). Dynamic sampling (DAPO) and Tango's weights protect the 95% grader (3/3, 5/5 sustained), not the codes. Every G collapses (40/40); larger G only deeper. Pass@4 then GRPO keeps the codes minority 5/5 but loses the grader's 2/3 |
| **B** (suite B) | Qwen2.5-1.5B-Instruct, grader with reference, full fine-tuning with 8-bit AdamW: GRPO m = 0.9/0.95/0.99, supervised 0.95, guided revival at 0.99; 0.5B 8-bit control; 3 seeds | Does the grader cliff hold at a larger model? | 21, tag `big` on 3 GPUs | `PREREG_BIG.md` | `llm/jobs/make_big.py`; `llm/analyze_big.py` | `analysis/llm/BIG_SUMMARY.md`, `big.md`; raw `~/rlvr-data/big` | **5 of 6 hold.** The cliff moves: 1.5B keeps the 95% grader 3/3 (0.5B collapses it) and collapses at 99% 3/3. Guided revival 3/3, SFT protects 3/3; 8-bit AdamW leaves the 0.5B outcome unchanged |
| **P** (suite P) | Qwen2.5-0.5B, prevention from step 0: guided groups and supervised dose 0.1 on the codes (m 0.95, 5 seeds); guided, dose and forward KL 0.1 to the start on the grader with reference (m 0.95 and 0.99, 3 seeds) | Do the gradient-at-zero levers prevent the collapse on both tasks, where DAPO and Tango fail on the codes? | 28, tag `prev` on 3 GPUs | `PREREG_PREV.md` | `llm/jobs/make_prev.py`; `llm/analyze_prev.py` | `analysis/llm/PREV_SUMMARY.md`, `prev.md`; raw `~/rlvr-data/prev` | **6 of 6 hold.** Every lever protects every cell (codes 5/5, grader 95% and 99% 3/3 each); majority 1.000 under guided and dose, KL costs 1–2 points. The minority still dips at step 25 and recovers. Table of what each method needs (labels or not) in the summary |
| **chk** | Repeats of the 16 runs that finished on secb1010-c12 after its GPU began faulting (CUDA illegal memory access) | Are the c12 results trustworthy? | 16, tag `chk` on 2 GPUs | – | `llm/jobs/chk.txt`; `llm/compare_chk.py` | `analysis/llm/chk.md`; raw `~/rlvr-data/chk` | **Yes:** 16/16 same verdict, values equal to 2–3 decimals |
| **M** (suite M) | Qwen2.5-0.5B: Dr. GRPO (`--adv mean`), a REINFORCE++-style batch baseline (`--adv batch`), an entropy bonus 0.01 and 0.1 (`--ent-coef`); prevention from step 0 (codes 0.95, 5 seeds; grader 0.95, 3 seeds) and revival after GRPO collapsed (codes 0.95 switch 300; grader 0.99 switch 100) | Do post-GRPO variants that add no push at π → 0 fail to revive, as the analysis predicts? | 64, tags `mods` (codes) and `modl` (grader) on RTX 2000 Ada / A2000 GPUs | `PREREG_MOD.md` | `llm/jobs/make_mod.py`; `llm/analyze_mod.py` | `analysis/llm/mod.md`; raw `~/rlvr-data/mod` | Done 2026-12-15: 9 of 10 hold. No variant prevents or revives (64/64 runs collapsed or stayed collapsed); M2b (batch baseline protects the 95% grader, low confidence) fails. `analysis/llm/MOD_SUMMARY.md` |
| **S** (suite S) | Qwen2.5-0.5B and 1.5B as an RL-trained cyber request filter (`--task guard`): harmful MITRE prompts vs benign security requests (CyberSecEval false-refusal set) at 5% and 1%, balanced overall with MBPP; GRPO, SFT, guided, dose, KL to start, dynamic sampling; 3 seeds | Does an RL filter balanced overall still over-block a rare benign slice, and do the levers keep it? | 42, tags `safe05` (0.5B, RTX 2000 Ada) and `safe15` (1.5B, 4090) | `PREREG_SAFE.md` | `llm/make_guard_pool.py`, `llm/jobs/make_safe.py`; `llm/analyze_safe.py` | `analysis/llm/safe.md`; raw `~/rlvr-data/safe` | Done 2026-12-15: 8 of 11 hold. Balanced GRPO erases the benign slice at 1% (3/3) and at 1.5B (2/3) with harmful block and ordinary allow at 1.00; at 0.5B 5% it learns it in 2/3, so S1b and the registered application claim fail (S1f, S1g also fail). SFT, guided and dose keep it in 24/24. `analysis/llm/SAFE_SUMMARY.md` |
| **Q** (suite Q) | Qwen2.5-0.5B grader with the reference, 600 steps, 3 seeds: reverse KL (GRPO's direction) 0.1 from step 0 at m = 0.95 and 0.99; GRPO then reverse KL 1 at step 100 (m = 0.99); GRPO with the gradient norm clipped to 1 (the TRL/verl default) at 0.95 and 0.99 | Does GRPO's own KL direction protect or revive the grader, as forward KL does? Does standard clipping change the collapse? | 15, tag `q` (4090s and RTX 2000 Ada / A2000) | `PREREG_Q.md` | `llm/jobs/make_q.py`; `llm/analyze_q.py`; `--max-grad-norm` in `llm/codes.py` | `analysis/llm/q.md`; raw `~/rlvr-data/q` | Done 2026-12-16: 4 of 5 hold. Reverse KL keeps 1/6 and revives 0/3 where forward KL keeps 6/6 and revives 3/3. Clipping keeps the 95% grader 2/3 (Q3a fails); at 99% it still collapses 3/3. `analysis/llm/Q_SUMMARY.md` |
| C3, C11 | Natural-data rarity (C3); a fix in the LLM (C11) | Planned | – | – | – | – | Not run. C11's gate (P5 pass or a push-down in C10) was never met |

**One consolidated account of the LLM batches (C1–C10, N1–N4)**, with the claims that N3, N4 and review v6 narrowed: `analysis/llm/LLM_CONSOLIDATED.md`.

**Holm over P1–P5** (`analysis/llm/C2_SUMMARY.md`): only P1 holds at 0.05 (adjusted 0.049, or 0.039 with P2's
registered input).

## 7. Latest: replication, permanence, shared skills, confirmatory battery, review caveats (2026-11-23 to 11-24)

| ID | What it was | Why | Runs | Pre-reg | Code | Results | Outcome |
|---|---|---|---|---|---|---|---|
| **wsw** | Full replication of Li, Pandey and Chen, "Wrong the Same Way": all 11 experiments plus `theory.py` and `exp11_kernel.py`, their scripts at pinned commit `05ef005`, torch 2.15, single-threaded | Their environment is the base of T20; check it before building on it | 256 jobs | no | `tools/literature/replication/` (`launch_wsw.sh`, `wsw_jobs.py`, `compare_numbers.py`; branch `literature`) | `tools/literature/replication/RESULT.md`, `numbers_comparison.md`, `numbers_control.md`; `wsw_raw.tar.gz` | Their figure code on their results reproduces 494/494 numbers. Our rerun: 130 of 506 identical, 193 within 2%. **The headline claim replicates** (drift rises with shared leaks only with sharing) |
| wsw2 | E1 and E8 seeds 5–9 (their README uses 10 seeds; the script default is 5) | Complete the replication | 70 jobs | no | same | same; `wsw2_raw.tar.gz` | Included in the comparison above |
| **v3m** T25 | Exact gradient flow of the linear policy to flow time 1e14; K = 3, ρ ∈ {0.3, …, 0.95}, m ∈ {0.7, 0.9}, 10 tasks each | Permanent or a long plateau? T12 could not tell at ρ = 0.9 | 100 tasks (98 integrated) | `PREREG_v3d_addendum7.md` | `experiments/exact_flow.py` (`toy-v3` `3bf676f`), `experiments/check_permanence.py`, `tests/test_exact_flow.py` | `analysis/v3m/FINDINGS.md`, `SUMMARY.md` (being written); `v3m_raw.tar.gz` | All 100 tasks integrated (two needed Radau/BDF). Per-prompt predictions fail; mostly a plateau whose length grows with ρ (recovery 1e2–1e5 at ρ ≤ 0.5, up to 1e12 at ρ ≥ 0.9); nothing recovers at ρ = 0.95, m = 0.9; γ_min ≥ 1 marks the tasks that stay collapsed (27 of 30) |
| **v3n** T26 | 4-token answers: k positions carry the answer class, 4 − k follow one shared balanced rule | C10 suggests shared skills cause positive transfer in the LLM | 320 | `PREREG_v3d_addendum8.md` | `v3_t26`; `toy-v3` `c991964` | `analysis/v3n/SUMMARY.md`, `FINDINGS.md`, `runs.csv`, `cells.csv`; `v3n_raw.tar.gz` | First-step identity holds with multi-token answers (320/320). Sharing dilutes the push but does not prevent collapse (98–100% absorbed in 6 of 8 cells). Design limit: shared positions agree only at chance, so the positive-transfer test never applied |
| **v3o** A1, A2, A3, A5 | Confirmatory replication battery on fresh task seeds 10–29: A1 = P1 (v3a), A2 = forward-KL floor (T17), A3 = pass@4 at matched progress (T16), A5 = warm start p0 = 0.5 (T23) | Turn the main exploratory results into confirmatory ones | 10,440 (A1 9,280; A2 640; A3 360; A5 160) | **confirmatory**: `PREREG_v3d_addendum9.md` (one Holm family of 5 with A4) | `v3_a1`, `v3_a2`, `v3_a3`, `v3_a5`; `toy-v3` `4391e1a` | `analysis/v3o/SUMMARY.md`, `FINDINGS.md`, `results.csv`, `runs.csv`, `a1_cells.csv` … `a5_cells.csv`; `v3o_raw.tar.gz` | **All five confirmed** (with A4): 20 of 20 fresh tasks the predicted way in every test, Holm p 4.8e-6 each; effect sizes held (A1 a little smaller in three ρ = 0.5 cells) |
| **v3p** G (T27) | Forward KL toward a collapsed reference (anchor at 0.5%, 5% or 25% of training) | Review caveat: T17's reference still solved the minority | 260 | `PREREG_v3d_addendum10.md` | `v3_t27`; `toy-v3` `4391e1a` | `analysis/v3p/SUMMARY.md`, `FINDINGS.md`, `runs.csv`, `cells.csv`; `v3p_raw.tar.gz` | **Holds:** anchors after the fall never restore the minority (180/180); the start anchor at β ≥ 0.1 prevents absorption (40/40). Forward KL protects only while the reference still solves the minority |
| v3p H (T28) | Adam's ε sweep, with lr scaled with ε; SGD control | Is Adam's per-coordinate normalisation why it recovers more often than SGD? | 560 | same | `v3_t28` | same, plus `h_gamma_corr.csv` | **Fails as registered (4 of 8 cells):** half the cells have no Adam recovery to remove. Post hoc: where Adam recovers, it switches off between ε = 1e-3 and 1e-2 at fixed lr, pointing to the per-coordinate normalisation |
| **v3q** A4 | T20's share effect under Adam (lr 1e-3, shared transformer, exact) on fresh partition seeds 10–29 | Part of the confirmatory battery | 440 (grid count; the addendum says 480) | `PREREG_v3d_addendum9.md` | `v3_a4`; `enum-env` `4b271a0` | `analysis/v3o/SUMMARY.md` (A4 is part of the battery), `a4_seeds.csv`, `a4_cells.csv`; `v3q_raw.tar.gz` | **Confirmed:** 20/20 seeds, mean difference 0.89 (original 0.86) |
| v3q J (T29) | T20 share grid under SGD at small step sizes (η ∈ {0.03, 0.1}), flow time matched | Review caveat: at large SGD steps both classes were absorbed | 240 | `PREREG_v3d_addendum10.md` | `v3_t29`; `enum-env` `4b271a0` | `analysis/v3q/SUMMARY_J.md`, `FINDINGS_J.md`, `runs_J.csv`; `v3q_raw.tar.gz` | **Holds:** at small SGD steps class 0 is never absorbed at high share (0/80), the minority always is (80/80), and rarely at balance (4/40) |

Smoke tests (`~/rlvr-data/smoke`, `smoke_enum`, `lab_home/smoke`, LLM `smoke_r2`, `check`) only checked the code
and are not indexed as experiments.

## 8. After the instructor's feedback: harm measures, a two-prompt example and batch v3r (2026-11-26)

The instructor's feedback of 2026-11-26 asked for one simple setting with one cause. It also named a feature condition
("non-negative interactions" between prompts) under which no prompt can fall, KL to the latest policy ("reference
resets", Huang et al., arXiv 2611.14467), and pass@k training measured on pass@1 (Barakat et al., arXiv 2602.21189).
pass@k is the chance that at least one of k samples is correct; pass@1 is the mean success. All six entries below are
**Core follow-up**; the one-line outcomes follow `analysis/FINAL_RESULTS.md` (update of 2026-11-26).

### Analyses and derivation (no lab runs)

| ID | What it was | Why | Data | Pre-reg | Code | Results | Outcome |
|---|---|---|---|---|---|---|---|
| Harm measures (v3o) | pass@k of the final policy against the start policy (k = 1 to 64), the crossover k where the start policy catches up, coverage C (the mean over prompts of 1/p, Huang et al.) and worst-class pass@1, from the final snapshots of battery A | Collapsing onto the correct answer is the goal of RL with a verifier, so absorption alone does not show harm | 9,960 saved v3o runs (A1 8,960 RL runs; A2 640; A3 360); nothing retrained | descriptive, not registered | `experiments/analyze_harm.py` | `analysis/v3o/HARM.md`, `analysis/v3o/harm_cells.csv` | At m = 0.9 the start policy overtakes the trained one at k = 8 in 16 of 16 cells and 20 of 20 tasks (pass@64 falls from 1.000 to 0.896–0.951); worst-class pass@1 ends below 1e-3 in 13 of 16 cells; coverage rises from C = 3 to 10^3.9–10^21. Forward KL (A2) and pass@4 (A3) keep coverage. The start policy is uniform by construction, so the crossover depends on it |
| Two-prompt minimal example (theory check) | K = 2 answers, two prompt kinds (majority features (1, 0), minority features (γ, 0.5), γ the overlap), linear softmax from zero: a three-line proof that non-negative interactions mean no prompt ever falls, the first-step threshold R > 1, exact flows to 1e14 on a 71 × 46 grid of (γ, m), a tail system with the threshold γ > α/β and a straight-line separatrix, and a constructed failure for each lever | The instructor asked for one simple setting with one cause | Exact flows and sampled runs computed on the laptop; tables in `analysis/theory/minimal_example/` | not registered (its numbers were seen while it was built) | `experiments/minimal_example.py`, `experiments/check_minimal_example.py`, `tests/test_minimal_example.py` | `analysis/theory/minimal_example.md`, `analysis/theory/minimal_example_check.md` | Three regimes at m = 0.9: γ ≤ 0 never falls, 0 < γ ≤ 1 falls and recovers, γ > 1 with a deep enough fall stays down (1e-17 at γ = 1.2 at flow time 1e14). The first-step sign matches R > 1 in 3,263 of 3,263 runs; the outcome is the same under the mean rule and GRPO at G = 2, 8 and ∞; the late slope matches −γ/α to three digits and 20 of 20 separatrix flows go the predicted way. Where a fall from the uniform start lands is computed, not derived. The condition is the instructor's; his unpublished paper may contain a similar counterexample |

### v3r (2,940 runs, 0 failed, plus 660 exact flows run locally; code `toy-v3` `943e886`; pre-reg `analysis/review/PREREG_v3d_addendum11.md` with Amendment 1)

The runs ran on six lab machines (job digest `6b62fe691730`); the 360 T30 flows and 300 T32 flows ran on the laptop
with `experiments/flow_batch.py`, all with LSODA. T30's prediction 1 (a theorem) is confirmatory; everything else is
exploratory. Task seeds 30–49 (never run before), except T32 (the 100 T25 tasks) and T33(a) (existing runs). Results:
`analysis/v3r/SUMMARY.md`, `FINDINGS.md` (`experiments/analyze_v3r.py`), `results.csv`, `t30_*.csv`, `t31_*.csv`,
`t32_*.csv`, `t33a_*.csv`, `t33b_*.csv`. Raw: `v3r_raw.tar.gz` (not yet on Google Drive; see "How to get the raw
results"). R is the first-step push ratio of the odds law; γ_min is T25's smallest projection of a minority prompt on
the majority's max-margin direction.

| ID | What it was | Why | Runs | Pre-reg | Code | Outcome |
|---|---|---|---|---|---|---|
| T30 | Block features (K = 3, 512 prompts; each class has its own block of 5 coordinates, plus one coordinate s shared by every prompt). s = 0 meets the non-negative-interaction condition exactly; s > 0 breaks it for every cross-class pair. Exact flows to 1e8, and discrete exact and sampled GRPO runs | Test the two-prompt example's condition at full size, and whether breaking it brings the collapse back | 1,520 runs and 360 flows | prediction 1 confirmatory, 2–5 exploratory | grid `v3_t30` | **All five predictions hold.** At s = 0 no prompt's success ever falls (60 of 60 tasks; largest fall exactly 0). Breaking the condition gives a step: at m = 0.9 nothing is absorbed up to s = 2 (R up to 7) and everything from s = 4; at m = 1/3 nothing at any s; sampled GRPO gives the same |
| T31 | One standard cell (linear, ρ = 0.9, m = 0.9, exact update, SGD η = 0.1, 100,000 steps) under 49 arms that each change one setting: fixed reverse and forward KL to the start policy, reference resets (the KL reference replaced by the current policy every N steps) in both directions, unbiased pass@k, the mean rule; robustness rows (MLP with the exact update, linear with sampled updates); one yardstick, "protected and learned" (final minority ≥ 0.9, majority ≥ 0.9, no minority prompt absorbed at 1e-2) | Compare the prevention levers on one yardstick, and test reference resets | 1,300 | exploratory | grid `v3_t31` | **Prediction 5 (reverse resets, the registered open question) fails:** no cell is protected and learned in more than 3 of 20 tasks. **Prediction 7 fails in its k = 2 part:** pass@2 keeps the minority ≥ 0.5 in 15 of 20 tasks (bar 18). Predictions 1–4 and 6 hold. Reverse resets at β ≥ 1 and N ≥ 1,000 keep the minority at 0.79–0.83 with the majority at 0.99; N ≤ 100 collapses like plain GRPO. Post hoc: every protecting arm is still rising at the end |
| T32 | Exact flow to 1e14 on the 100 T25 tasks under GRPO (recomputed, compared with the saved T25 flows before any pass@k flow was read), unbiased pass@2 and pass@4 | Under pass@k the collapsed state should be stable only when γ > k, and every T25 task has γ_min < 2 | 300 flows | exploratory | `experiments/flow_batch.py`; baseline step committed first (`0e6e3d3`) | **All four predictions hold** (the fourth narrowly: 49 of 54, 90.7% against a bar of 90%, and it depends on interpolating between grid points). pass@2 and pass@4 recover 100 of 100 tasks (GRPO 54), including 30 of 30 with γ_min ≥ 1 (GRPO 3). Cost: majority 0.87 and 0.68 at flow time 1e2, against 0.999 |
| T33 | (a) Re-read of 840 existing sampled runs (T16, A3) for the majority's falls and for pass@1 against GRPO; (b) switch runs on the T31 cell: plain GRPO up to step 100 or 1,000, then unbiased pass@k, k ∈ {2, 4, 8} | Barakat et al. predict that pass@k training can lower pass@1 when prompts interfere negatively | 120 new runs (plus 840 re-read) | exploratory | grid `v3_t33` | **Prediction 1 fails** (both parts): from a uniform start the majority stays within 0.05 of its peak in only 301 of 600 sampled pass@k runs, and falls 0.03–0.04 under exact pass@2 in 20 of 20 tasks. Predictions 2 and 4–7 hold: at GRPO's 0.99 point pass@1 under pass@k is lower in every pair; after a switch the majority falls (medians 0.09, 0.31, 0.48 for k = 2, 4, 8), under k = 8 pass@1 falls while pass@8 rises (20 of 20), and k = 4 brings the minority back above 0.5 in 20 of 20 |

## Still to do

- Upload the raw archives in `~/rlvr-share` to the Drive folder: `v3r_raw`, `rd_raw`, `ok_raw`, `muon_raw`, `g_raw`,
  `sgdm_raw`, `sgd2_raw` (see "How to get the raw results").
- Report: main text from `analysis/llm/LLM_CONSOLIDATED.md` and `analysis/FINAL_RESULTS.md`; every claim checked
  against `analysis/review/ADVERSARIAL_v7.md` and the correction blocks at the top of the phase 7 summaries.
- Limitations to state, not run: `analysis/LIMITATIONS.md` (scope, design confounds, intervals for the headline
  counts). The publication review that found several of them is on branch `publication-review`.
