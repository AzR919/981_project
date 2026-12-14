# Publication review A: work quality and rigour (adversarial, NeurIPS/ICLR standard)

Reviewer scope: technical quality and rigour only. Read: `docs/EXPERIMENTS.md` (Phases), `analysis/FINAL_RESULTS.md`,
`analysis/llm/LLM_CONSOLIDATED.md`, the phase 7-8 summaries, their pre-registrations and `ADVERSARIAL_v6/v7.md`.
The `sgd2` run (PREREG_SGD2) is treated as pending.

Spot checks run on CPU (2026-12-14):
- `llm/analyze_sgdm.py`, `llm/analyze_n4.py` and `llm/analyze_g.py` regenerate `sgdm.md`, `n4.md` and `g.md`
  **byte-identical**.
- `analysis/review/v7/g_corrected_all.py`: GRPO vs supervised letter-corrected accuracy at m = 0.9 is 0.35/0.43/0.32
  vs 0.47/0.49/0.49, so the gap is +0.12, +0.06 and +0.17 per seed. This matches "+0.06 to +0.17".
- N6 raw data (`ver_m0.95_grpo_adam1e-06_ref_T500_s{0,1,2}`): the last nonzero `grad_norm` is at step 10, 9 and 10.
  Seed 0's held-out "Yes" is 0.087 at step 10 and 9e-7 at step 50, with `grad_norm` exactly 0 after that. This
  confirms the review v7 B3 reading that Adam's momentum finishes the fall.
- Run `COMMIT` files match the pre-registration commits: g `192e060`, sgdm `d62401d`, muon `7c3d080`, n6 `a507d17`.
  N4 ran at `e618000`, after the pre-registration `24df31e`.

## 1. Verdict (5 lines)

1. The process discipline is unusually good for a course project and better than many conference papers. Predictions
   are committed before runs, failures are reported, analysis regenerates byte for byte, and internal reviews narrow
   claims.
2. Statistical adequacy is weak throughout the LLM half. There are 3 seeds per cell, almost no intervals, about 95
   registered predictions with no family-wise control, and same-seed GPU nondeterminism of about 0.03. That is the
   same size as several thresholds and effects.
3. Claims churn faster than the documents are cleaned. The withdrawn "Adam-specific" and "ongoing anchor" claims, and
   "22 orders of magnitude", still stand in body text and in the team-facing `docs/EXPERIMENTS.md`. They are
   neutralised only by top-of-file correction blocks and a "v7 wins" clause.
4. The headline real-task result (N6 grader cliff) and the newest mechanism story ("depth of the early dip decides")
   hinge on one model, one learning rate and Adam's momentum. The post hoc dip story is partly contradicted by the
   project's own `early_dip.md`.
5. The toy half (exact probabilities, Lean proofs, a confirmatory battery on 20 fresh tasks with Holm) is
   publication-grade. The LLM half is a careful exploratory case study of a single-token bandit on one 0.5B model,
   and should be sold as exactly that.

## 2. The ten most serious issues

| # | Issue | Severity | Evidence | Cheapest fix |
|---|---|---|---|---|
| 1 | **Three seeds per cell; no uncertainty quantification.** Outcomes are reported as "x/3", ranges or "3/3 seeds". The only interval in the phase 7-8 material is one Wilson interval (G late collapse, 1/9, 0.02-0.44). A 3/3 paired sign test cannot reach p < 0.05 two-sided. The noise floor is visible: G prediction 1 failed because **the same seeds** reproduced N4 only to 0.032 (`G_SUMMARY.md` l.111). That is comparable to the smallest remaining RL-specific gap (+0.06, seed 1) and to thresholds such as "M within 0.02" (G prediction 2) and "within 0.05" (N4 prediction 1). | major | `G_SUMMARY.md` l.94-97, 111; `N4_SUMMARY.md` table; `LLM_CONSOLIDATED.md` l.195 ("seeds as tasks") | Add paired per-seed differences with bootstrap or t intervals to every headline table, and state the nondeterminism floor (0.03) in the methods. Add 3-6 seeds to the two or three cells the paper leans on: N6 m = 0.9/0.95 with the reference answer, N4/G m = 0.9 GRPO vs supervised. These are 500-1,000-step single-token runs, so the cost is small. |
| 2 | **Multiple comparisons and inflated scorecards.** Roughly 95 registered LLM predictions (N1 8, N2 8, N3 10, N4 8, N5 5, N6 9, R/D 12, O/K 13, Muon 6, G 14, SGD 2), each a threshold on 3 seeds, with no α and no correction. The "x of y hold" tallies count near-certain predictions as successes, for example: N1 was written 18 s before launch after a smoke run showed the result (`ADVERSARIAL_v6.md` finding 12); N5 predictions 3-4 (R > 1, sign step down) are nearly built in at m ≥ 0.8; N5 "45/45" includes 10 duplicate runs (`N5_SUMMARY.md` l.21-24); O/K predictions 1 and 6 were "all but known from the pilots" (`ADVERSARIAL_v7.md` l.174); N5 prediction 5 "holds near-trivially". "All 6 hold" (Muon) and "all five hold" (N5) read as strength but are partly by construction. | major | as cited; `FINAL_RESULTS.md` rows l.115-128 carry the tallies | Drop hit-rate tallies from the abstract and claims. In the ledger, split each batch's predictions into "real bet" and "near-certain or seen in a pilot", and report only the bets' record. Name three to five LLM claims as the paper's tests, and say that no family-wise control was applied. |
| 3 | **The N6 cliff is contingent on one learning rate and on Adam's momentum, and was never swept.** The 90 → 95% "cliff" is the strongest real-world claim (`LLM_CONSOLIDATED.md` l.252: "belongs in the main report"). Yet (a) at 95% the GRPO gradient is exactly zero from step 9-10, and the remaining fall (0.087 → 9e-7, seed 0) is carried by Adam's momentum (verified above); (b) on the 90% grader, outcomes flip with step size (SGD 1e-4 collapses 3/3, SGD 3e-6 to 3e-5 protects 9/9, `SGDM_SUMMARY.md` table). The GRPO vs supervised contrast at 95/99% exists at Adam lr 1e-6 only. `sgd2`, which tests exactly this, is pending. | major | `N6_SUMMARY.md` correction l.11-13 and caveat l.120-121; `SGDM_SUMMARY.md` l.18-24; raw `n6` per-step `grad_norm` | Do not finalise the N6 wording until `sgd2` lands. Then add one lr sweep (3 rates × GRPO and supervised × m = 0.95, 3 seeds). Phrase the result as "at Adam 1e-6, a cliff between 90% and 95%", and explicitly leave open whether it reflects the skew or the optimiser. |
| 4 | **The post hoc "depth of the early dip decides" story is presented as a finding and is contradicted by the project's own table.** `SGDM_SUMMARY.md` l.28-31 ("What decides it is how far the first steps push 'Yes' down") and `LLM_CONSOLIDATED.md` l.272 ("The deciding variable is...") carry no post hoc label. `early_dip.md` (labelled post hoc) shows four problems. First, Adam m = 0.9 seed 2 and Adam m = 0.95 seed 0 both dip to 0.086, yet one survives and the other collapses. Second, Muon 3e-6 dips only to 0.30-0.38 and still collapses 5/6. Third, the dip is not monotone in lr: SGD 3e-5 dips to 0.13-0.27, shallower than 1e-5 at 0.02-0.13, which contradicts "too large a step overshoots". Fourth, the classification uses two in-sample thresholds (0.031 for Adam/SGD, 0.75 for Lion/Muon/momentum SGD) fitted on 54 runs, and 0.75 just restates "fixed-size rules collapse". | major | `early_dip.md` rows l.9-10, 16-17, 20-22 and l.26-28; `SGDM_SUMMARY.md` l.28-31, 46-50 | Label the claim post hoc everywhere. Restate it as "dip depth, skew and update rule jointly"; the data do not support a single deciding variable. Pre-register one out-of-sample test of the 0.031 threshold on `sgd2`'s 12 runs before scoring them. |
| 5 | **Withdrawn or narrowed claims survive in body text and team-facing docs.** `docs/EXPERIMENTS.md` l.307 (O/K row) still says "Verifier 90% safety is Adam-specific", "depth 1e-6 (SGD) to 1e-28 (Lion)", "warm steps needed rise 20, 30, 40, 40, >40" and "10 of 13 hold". `LLM_CONSOLIDATED.md` l.258-259 keeps "in arms without an ongoing anchor" (dropped in v7 C3). Its l.256 says the reviving seed "was at 2e-5, not absorbed", although v7 C4 says 2e-5 counts as absorbed under the registered rule. Its l.262 patches "Adam-specific" with an inline bracket. `OK_SUMMARY.md` body l.45, 59, 67, 110 and 114 still say "22 orders", "edge of floating point" and "the 90% safety depends on Adam". The correction block in `N6_SUMMARY.md` (l.7: "SGD ... collapse ... 14/15. Speed is a partial confound for SGD only") is itself stale after `sgdm`. Its caveat l.121 ("existence of a sharp transition is supported") contradicts its own correction l.13 ("not a sharp threshold"). The N6 row of `EXPERIMENTS.md` still says "keeps and improves the grader to m = 0.9" with no late-collapse caveat (v7 B1). `FINAL_RESULTS.md` l.4 says "All experiments have finished and are analysed" while `sgd2` runs. | major | as cited | Spend one editing pass rewriting bodies instead of stacking correction blocks. Remove the "where this file and v7 disagree, v7 wins" clause (`LLM_CONSOLIDATED.md` l.270). grep for every withdrawn phrase (one grep already finds 10+ hits). |
| 6 | **Single model, single-token bandit, constructed skews.** Everything after C1 uses Qwen2.5-0.5B-Instruct with one-token answers scored by exact probability. N4's 1.5B arm was dropped, and free-form generation on codes and the "c dial" (N1 → C2 in one harness) were never run. The only generative LLM setting (GSM8K, C1/C2/C10) showed **no** collapse. Skews are constructed: the grader at 99% has 10 "Yes" training items, and N4 moves letters to A artificially. The paper's transfer claim therefore rests on a classifier-like regime. | major (scope) | `LLM_CONSOLIDATED.md` l.181-201; `N6_SUMMARY.md` caveats l.116-118; `N4_SUMMARY.md` l.117-118 | Title and abstract should say "single-token contextual bandit on a 0.5B model". One replication cell on a second model family (N6 m = 0.95 and N4 m = 0.9, 3 seeds each) would remove the most obvious reviewer objection. |
| 7 | **The GRPO vs supervised contrast is not matched in progress, information or step size.** Both run at AdamW 1e-6 with no supervised lr sweep, and GRPO gets further on the majority (G at m = 0.9: GRPO M 0.98-0.99, supervised 0.92-0.96). Supervised sees the label while GRPO must sample it; the summaries admit this information difference is "exactly the mechanism" (`N4_SUMMARY.md` l.119-120). The held-out "GRPO does more damage" claim did not survive matching on A-rate (v7 A1, N4 correction l.4-6). The letter-bias correction that rescues a +0.06 to +0.17 RL-specific remainder is post hoc and transductive: it subtracts letter means estimated on the same 800 test presentations. | major | `G_SUMMARY.md` l.33-37, 72-87; `N4_SUMMARY.md` l.3-11 | Report every GRPO vs supervised comparison also at matched majority accuracy, using the checkpoints you already log. Label the corrected-accuracy result post hoc in `FINAL_RESULTS.md` l.128; it currently reads as part of a registered row. Estimate the letter correction on a split separate from the evaluation questions. |
| 8 | **Outcome measures are fragile thresholds on quantities whose deep values are not meaningful.** "Absorbed" means held-out < 1e-3, "stuck" means < 0.01 at the last step, and "delayed" means ≥ 0.5 at the mark and < 1e-3 at the end. Yet 11 of 82 falls below 1e-3 recovered (N3), and a seed at 2e-5 revived. Depths of 1e-19 to 1e-28 come from bf16 logits quantised to about 0.25-0.5 nats and reflect step size and zero-gradient drift, not completeness (v7 C2, l.165, 187-188). "Held-out" codes share the cue word, the only class feature (v6 finding 11). Exact probabilities on a single token are a strength for measurement noise, but they make "held-out" weaker than it sounds. | moderate | `ADVERSARIAL_v6.md` findings 6, 11; `ADVERSARIAL_v7.md` l.165, 187-188 | Show survival curves or the continuous log10 minimum and final value next to every threshold count. Add a one-line sensitivity check at 1e-2 and 1e-4. Remove depth comparisons from the main text. |
| 9 | **The prevent-versus-delay claim rests on two events, and its mechanism is inferred.** R/D first wrote late collapse up as a main-text warning (`RD_SUMMARY.md` l.56-68, 96-97). G's registered replication failed (0/12 new seeds, prediction 13). The pooled rate is 1/9 per arm (Wilson 0.02-0.44), and the "Adam step after sparse gradients" mechanism is inferred, because optimiser state was not saved (v7 l.185-186). Similar gradient bursts in other runs did no harm (v7 C3). | moderate | `G_SUMMARY.md` l.94-105; `ADVERSARIAL_v7.md` l.166 | Move it to the appendix as an anecdote with its interval. If it stays in the main text, save the Adam state around the bursts in one rerun of the reverse-KL-off seed 2 run. |
| 10 | **The design is adaptive and the reviews are not independent.** Eleven pre-registrations, from N4 to SGD2, were written between 2026-12-12 18:30 and 2026-12-14 01:04. Each was written after the previous batch's results were seen, so the sequence is a garden of forking paths even though each step was registered. Smoke or pilot outcomes were seen before launch in N1, N4 (`N4_SUMMARY.md` l.121), N5, N6, O/K and Muon. PREREG_OK was committed 9 minutes after its pilot launched. N1 ran from an uncommitted tree, and `codes.py` changed during the `rd` sweep (v7 C11, v6 finding 13). Every "adversarial review" was produced inside the project. On the toy side, the original P1 survives Holm at 0.049 only (or 0.039 depending on which P2 input is used), a forking path in the primary test (`EXPERIMENTS.md` l.317-318, `FINAL_RESULTS.md` l.42). | minor-moderate | `git log` on `PREREG_*.md`; `ADVERSARIAL_v6.md` findings 12-13; `ADVERSARIAL_v7.md` l.174 | Add a short "adaptive analysis" paragraph that says the LLM batches were sequential and each was designed after the last. Lead with the A1 replication (Holm p 4.8e-6) rather than the original P1. Ask one outside person (TA or teammate) to audit two headline numbers. |

## 3. What is genuinely strong

- **Toy measurement.** Success probabilities are exact, with no sampling noise, and the monotonicity results are
  Lean-proved ("no prompt ever decreases without sharing", the first-step law). The confirmatory battery uses 20
  fresh tasks with Holm correction (A1 p 4.8e-6, A2, A3, A5). Refuted predictions sit in the ledger as refuted
  (H3, H4(b), P2, P3, T31 prediction 5, T33 prediction 1). That is the standard reviewers want.
- **Pre-registration hygiene, mechanically.** Each `PREREG_*.md` for phases 7-8 has a single commit predating its
  runs, with no post-result edits, and the run `COMMIT` files match those commits. Pilots and smoke outcomes are
  disclosed in the registrations themselves.
- **Failures are reported and acted on.** G 7/14, SGD 1/2, N2 4/8 and N3 5/10 are all published as such. The SGD
  check was designed so that it could falsify the project's own "Adam-specific" claim, and the claim was withdrawn
  within hours (`SGDM_SUMMARY.md` l.33-36).
- **Reproducibility.** Raw per-run JSON includes configs, per-step gradient norms and per-prompt values. Scorers are
  committed and regenerate the published tables byte-identical (three checked here). Shared tarballs and job files
  are recorded.
- **Well-chosen controls inside the bandit.** The exact-update arm rules out sampling noise. Supervised training on
  identical labels serves as a reference. Per-step zero-gradient logging turns "stays down" into "receives no
  update". The revival switches change one option at one step, with trajectories identical to the control before
  the switch (v7). The letter-bias correction, though post hoc, is the right question to ask.
- **Self-criticism.** v6 and v7 found real problems: the built-in odds-law match, the speed confound, the wrong
  explanation of late collapse, and the 99% K cell being about data scarcity. The project absorbed them instead of
  arguing.

## 4. Technical quality score: 5 / 10

The toy work alone would earn a 7. It has exact quantities, proofs, a fresh-task confirmatory battery with error
control, and honest refutations. The score is pulled down because the paper's claimed contribution beyond prior work
is the transfer to LLMs, and that half is statistically thin and narrow. It uses 3 seeds, no intervals, no
multiple-comparison control over about 95 predictions, and a nondeterminism floor (0.03) as large as some effects.
Everything runs on one 0.5B model, one learning rate per arm and one-token answers. Its strongest real-world claim
(the N6 cliff) is entangled with Adam's momentum and step size, and the run that tests that (`sgd2`) is not in yet.
The mechanism narrative has moved four times in two days (cross-prompt push, then zero gradient, then "Adam-specific",
then "depth of the dip"), and the latest version is post hoc and partly contradicted by `early_dip.md`. The documents
still carry withdrawn claims in their bodies. The process (registration, provenance, regeneration, internal review)
is better than most submissions, and the fixes above are mostly cheap: intervals, a cleanup pass, honest labelling,
plus a handful of extra seeds and one second-model cell. With those, the LLM half becomes a credible, well-scoped
exploratory section, and the paper a solid 6-7.
