# Markdown audit of `main` (2026-12-15)

**Scope.** All 163 tracked `.md` files on `main` at `c490885`. The full method, rule and first-pass tables are in
`analysis/review/MD_AUDIT_2026-12-15.md` on `vermillion` (PR #45). On `main`:
- 157 files are byte-identical to `vermillion` and got the same findings;
- 4 are older versions of files that `vermillion` has since updated;
- 2 exist only on `main` (`report/ankush.md`, `report/appendix.md`).

**The main finding.** `main` is 79 commits behind `vermillion`. Everything after N2 (2026-12-03) is only on
`vermillion`, except what the report PRs brought: N3–N6, R/D, O/K, Muon, G and suites L, B, P, chk, M and S. So
`main`'s registry, final results and limitations describe the project as of 2026-12-03 or earlier. This PR does not
merge that work; it dates those files and points to `vermillion`. Merging `vermillion` into `main` is a separate
decision.

## Changes

| File | Change |
|---|---|
| `docs/EXPERIMENTS.md`, `analysis/FINAL_RESULTS.md`, `analysis/LIMITATIONS.md` | Banner: this is the 2026-12-03 (or 2026-11-21) version, and the current one is on `vermillion`. "All experiments have finished" dated. The `Ankush.md` and "88 entries" sentences dated, as on `vermillion` |
| `analysis/FINAL_RESULTS.md` | H2 mixing share corrected to its source, `analysis/phase_a/A1.md`: λ = 0, 0.015, 0.22, 0.63 at G = 2, 4, 16, 64, not 0, 0.23, 0.63, 0.89. `report/appendix.md` already flags this |
| `README.md` | "Where to start" and "Layout", including where the post-12-03 work is |
| `analysis/llm/N1_SUMMARY.md`, `N2_SUMMARY.md` | Pointer to the later corrections (on `vermillion`) |
| `analysis/llm/C2_SUMMARY.md`, `EXTRAS_2026-11-24.md`, `analysis/theory/odds_law.md`, `fall_results.md`, `latex/report_outline.md`, `docs/presentation.md`, `TODO.md`, `analysis/TODO.md` | The same one-line fixes as on `vermillion` |
| `tools/md_audit.py` | The mechanical pass (`python tools/md_audit.py origin/main`) |

## Report files (not edited)

`report/ankush.md` and `report/appendix.md` are being written now, so the audit only lists what it found:
- **Current:** both already use suites L, B and P, including the 1.5B result. The H2 mismatch is flagged in the
  appendix (line 235).
- **Out of date:** `report/appendix.md` line 118 gives suites M and S as "21 of 64; 26 of 42, unfinished". Suite S
  has since finished (42 of 42), and suite M is still running. The line needs the final counts once M is scored.
- **Intentional markers:** the `TODO(check)`, `TODO(team)` and `TODO(bib)` markers in `report/ankush.md` (21) are
  writing markers, not stale text.
