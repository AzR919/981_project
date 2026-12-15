# 981_project

Optimization Project for SFU CMPT981: GRPO-style RL with verifiable rewards loses a minority class under class
skew, first in a toy simulator and then in Qwen2.5 models.

## Where to start

- `docs/EXPERIMENTS.md`: every experiment, why it was run, where its code, write-up and raw results are.
- `analysis/FINAL_RESULTS.md`: every claim, its status and its source; `analysis/LIMITATIONS.md`: scope and confounds.
- `report/`: the report draft (`ankush.md`) and its appendix.
- Work after 2026-12-03 (N3 onward: N4–N6, R/D, O/K, Muon, G and suites L, B, P, M, S) is on branch `vermillion`
  until it is merged; `docs/EXPERIMENTS.md` and `analysis/FINAL_RESULTS.md` there are the current versions.

## Layout

- `synthetic_rl/`: the toy task, policy and trainer (below). `experiments/`: the toy grids and their analysis scripts.
- `llm/`: the LLM experiments (`codes.py`), job lists (`llm/jobs/`), GPU queue and analysis scripts.
- `analysis/`: write-ups per batch (`v3a`–`v3r`, `llm/`), theory (`theory/`), plans, pre-registrations and reviews
  (`review/`).
- `formal/`: Lean proofs of the first-step algebra. `figures/`, `latex/`: figures and the report outline.
  `tools/literature/`: literature tools. `cluster/`: CPU job scripts for the lab machines. `tests/`: unit tests.

## Shared synthetic experiment code

Use the components in `synthetic_rl/` when building a synthetic experiment:

- **Use `synthetic_task.py` to generate data and verify answers.**
- **Use `policy.py` to create the model that learns to answer.**
- **Use `trainer.py` to train and evaluate the model.** Create a `Trainer` with the policy, optimizer, and training settings, then call `train()`. It handles sampling, verification, advantage calculation, and policy updates. Use `evaluate()` to measure performance without updating the model.
