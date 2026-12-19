# Muon: does it also collapse the minority?

All 24 runs finished on 8 SECB RTX 4090s (tag `muon`, commit `7c3d080`). Predictions: `analysis/review/PREREG_MUON.md`,
committed before the sweep with the pilot disclosed. `python llm/analyze_muon.py ~/rlvr-data/muon ~/rlvr-data/ok
~/rlvr-data/n6 > analysis/llm/muon.md` regenerates the tables. Raw: `~/rlvr-data/muon`, `~/rlvr-share/muon_raw.tar.gz`.

**All 6 predictions hold.**

## Verdict in plain words

**Muon collapses the minority like every other optimiser, and nothing recovers.** Muon replaces each weight
matrix's momentum by its nearest orthogonal matrix, so every direction moves by the same amount. The results:

- **Codes.** At 80% and 95% skew, all 12 runs absorbed the minority and none recovered.
- **Grader.** At 95% "wrong", all 6 runs collapsed "Yes" (balanced accuracy 0.50, always "No"). At 90%, 5 of 6
  collapsed, where Adam keeps it working 3 of 3.
- **Depth.** Muon's lowest minority falls between Adam's and Lion's in every paired run (6/6 each way):
  - Muon: 1e-10 to 1e-18;
  - Adam: about 1e-7;
  - Lion: 1e-23 to 1e-28.
- **Drift.** Like Lion, Muon keeps moving after the gradient is zero. Its normalisation scales leftover momentum up
  to a full-size step. On the codes the minority drifts up again by several orders of magnitude (6e-18 → 1e-9) but
  never comes back.

## How this answers the review (ADVERSARIAL_v7 C1)

The review found that "only Adam keeps the 90% grader working" was confounded by speed. The SGD runs were much
faster than Adam.

Muon's two rates bracket Adam's speed on the grader (speeds from the 95% pilot runs, seed 0):

| Optimiser | Steps until "No" is at 0.98 | Grader at 90%, absorbed |
|---|---|---|
| Muon 1e-5 | 3 | 3/3 |
| Adam 1e-6 | about 5 | 0/3 |
| Muon 3e-6 | 10 | 2/3 |

So Muon collapses the grader at 90% even at a rate *slower* than Adam's (2/3). Together with Lion (3/3 at Adam's
speed) and Adam with ε = 1e-3 (1/3), the protection at 90% is not explained by speed alone. Later, speed-matched SGD protected it too (9/9, `SGDM_SUMMARY.md`): the
collapse comes from large or fixed-size steps, not from the absence of Adam.

The fair claim, after the SGD check: "moderate SGD and Adam steps protect the 90% grader; large steps and fixed-size
updates (Lion, Muon) collapse it".

## Caveats

- **Depth.** As the review notes for suite O, depth reflects step size and drift with zero gradient. It is not a
  measure of how complete the collapse is. The claim is: every optimiser absorbs, none recovers.
- **Implementation.** It is ours (`llm/codes.py`, class `Muon`), following Jordan et al. (2024) with the
  RMS-matching scale of Liu et al. (2025). AdamW runs on the embedding, the norms and the biases. It was tested on a
  CPU toy (singular values 0.68-1.13 after Newton-Schulz), not against the reference implementation.
- **Scale.** One seed protected the grader at 90% (Muon 3e-6, seed 2: lowest 7e-3, ended at 1.0), so the 90% cell
  is a race here too.
