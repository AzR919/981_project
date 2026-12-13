# Pre-registration MU: does Muon also collapse the minority?

Written 2026-12-13, before the sweep (tag `muon`, jobs `llm/jobs/make_muon.py`). Exploratory, registered. Extends
suite O (`PREREG_OK.md`, `analysis/llm/OK_SUMMARY.md`).

## Question

Muon updates each hidden weight matrix with its momentum orthogonalised. The singular values of the update are all
pushed to about 1, so every direction of the matrix moves by the same amount, however small its gradient. Lion does
the same per weight, and it drove the minority to 1e-28 in suite O.

The question has two parts:

- Does Muon also collapse the minority, and does it ever recover?
- Where does its depth fall between Adam and Lion?

## Design

The implementation is `--opt muon` in `llm/codes.py`. It follows Jordan et al. (2024):

- Nesterov momentum 0.95, then 5 Newton-Schulz steps.
- Scaled by 0.2·sqrt(max dim), the RMS-matching scale of Liu et al. (2025).
- The tied embedding/output head, the norms and the biases use AdamW at the same learning rate.
- Tested on a CPU toy: singular values 0.68-1.13; cosine 0.98 with U V^T; first-step RMS / lr = 0.17.

Rates are chosen like suite O: the rate at which the majority saturates within about 10 steps (matched, 1e-5), and
0.3 times it (3e-6). The runs:

- **Codes:** GRPO, m = 0.8 and 0.95, 3,000 steps, 3 seeds (12 runs).
- **Verifier:** with the reference answer, m = 0.9 and 0.95, 500 steps, 3 seeds (12 runs).

The baselines are the suite O runs: Adam at 1e-6 and 3e-7, and Lion. The definitions are as in suite O:

- **absorbed:** below 1e-3 at the end;
- **recovered:** fell below 1e-3 and ended at 0.5 or more.

## Disclosed before registration

The pilot used seed 0 and m = 0.95.

**Codes, 200 steps:**

| Learning rate | Majority reaches 0.99 | Minority at step 200 |
|---|---|---|
| 3e-7 | step 200 | 9e-3 |
| 1e-6 | step 60 | 9e-7 |
| 3e-6 | step 20 | 2e-10 |
| 1e-5 | step 10 (1.00) | 1e-17, flat since step 170 |

**Verifier, 60 steps:**

| Learning rate | Majority | Minority ("Yes") at step 60 |
|---|---|---|
| 1e-6 | 1.00 at step 40 | 5e-3 |
| 3e-6 | 0.98 at step 10 | 2e-8 |
| 1e-5 | 0.98 at step 3 | 2e-9 |

For comparison, Adam 1e-6 reaches 0.99 at step 5.

## Predictions

1. **Muon collapses the codes minority.** Absorbed in 12/12 (m = 0.8 and 0.95, both rates).
2. **Deeper than Adam.** At m = 0.95, Muon's lowest minority is below Adam's, paired by seed and rate index
   (1e-5 with Adam 1e-6, 3e-6 with Adam 3e-7), in at least 5/6.
3. **Shallower than Lion.** At m = 0.95, Muon's lowest minority is above Lion's, paired the same way (with Lion 1e-6
   and 3e-7), in at least 5/6.
4. **The verifier collapses at m = 0.95.** Absorbed in 6/6.
5. **The verifier collapses at m = 0.9, unlike with Adam.** Absorbed in at least 4/6 (Adam: 0/3).
6. **No recovery.** No Muon run recovers (0/24).

## What each outcome means

- 1, 4 and 6 hold: the collapse does not depend on the optimiser. This adds the optimiser now used to train large
  models.
- 2 and 3 hold: depth orders the optimisers by how much they amplify a near-zero gradient: SGD < Adam < Muon < Lion.
- 5 holds: N6's 90% safety is specific to Adam, also against Muon.
