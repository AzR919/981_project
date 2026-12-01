# Presentation figures

Code for the figures in `docs/presentation.md` and `docs/story.md`. Images are written to `figures/out/`, which git
ignores.

```bash
python figures/make_figures.py         # figures from committed tables (seconds)
python figures/compute_figures.py      # figures that need new runs (minutes)
```

Pass words to build only some figures, for example `python figures/make_figures.py harm t31`.

## Figures

| File in `out/` | Slide | What it shows | Source | Needs runs? |
|---|---|---|---|---|
| `advantage_gap.png` | 3 | W_G(p) for each rule and G | `synthetic_rl/theory.py` (analytic) | no |
| `ladder.png` | 5 | The sharing ladder | schematic | no |
| `h1_identity.png` | 6 | H1: error against sampling noise; cosine per rule | `analysis/base/tables/h1_runs.csv` | no |
| `h4_fixed_points.png` | 6 | H4: measured against predicted p* | `analysis/base/tables/h4_a_runs.csv` | no |
| `h1_norms_tabular/`, `h1_norms_mlp/` | 6 (backup) | Simon's ‖g‖² along training | `experiments/h1.py` | **yes** (`compute_figures.py h1`) |
| `h2_sharing.png` | 7, 8 | Tabular on the W_G line; the share of drift from other prompts by level | `analysis/base/tables/h2_*.csv` | no |
| `h3_thresholds.png` | 8 | H3: thresholds by level; the shift one s̄ would need | `analysis/base/tables/h3_thresholds.csv`, `h3_collapse.csv` | no |
| `dose_response.png` | 9 | A1 (confirmatory): minority absorbed against m, 16 cells, 20 fresh tasks each | `analysis/v3o/a1_cells.csv` | no |
| `trajectory.png` | 9 | Class means over training at m = 1/3, 0.7, 0.9 | 3 new runs via `experiments/run.py` | **yes** (`compute_figures.py trajectory`, ~3 min) |
| `harm.png` | 10 | pass@k of trained vs start policy; coverage log10 E[1/p] for A1, A2, A3 | `analysis/v3o/harm_cells.csv` | no |
| `push.png` | 11 | T11 push ratio against m; the odds law, measured against predicted | `analysis/v3d/tables/t11_cells.csv`, `analysis/theory/odds_law_runs.csv` | no |
| `two_prompt_phase.png` | 13 | Two-prompt example: outcome over (γ, m), with R = 1 | `analysis/theory/minimal_example/phase.csv` | no |
| `t30_condition.png` | 14 | T30: absorbed share and final minority against the shared feature s | `analysis/v3r/t30_cells.csv` | no |
| `t31_levers.png` | 16 | T31: final minority vs majority for every lever arm, with the goal box | `analysis/v3r/t31_arms_end.csv` | no |
| `kl_direction.png` | 16 (backup) | T17: forward vs reverse KL across β | `analysis/v3g/t17_runs.csv` | no |

The tables come from the lab-machine runs (`results/`, also ignored). The figures here only re-plot them.

If draft PR #24 (`mainv2`) merges, the post-milestone tables move under `extra/analysis/`, and the paths in
`make_figures.py` need `extra/` in front.
