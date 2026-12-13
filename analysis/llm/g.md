# G: multiple-choice prevention and revival, prior-corrected accuracy, late collapse

H = held-out minority success, S = share of minority training questions stuck below 0.01, M = held-out majority success; end of run, seeds 0, 1, 2.

| m | Arm | H | S | M |
|---|---|---|---|---|
| 0.9 | GRPO | 0.22, 0.32, 0.17 | 0.55, 0.50, 0.62 | 0.99, 0.98, 0.99 |
| 0.9 | supervised | 0.41, 0.45, 0.42 | 0.00, 0.00, 0.00 | 0.92, 0.96, 0.93 |
| 0.9 | fwd KL 0.03 | 0.31, 0.38, 0.30 | 0.19, 0.12, 0.17 | 0.97, 0.97, 0.96 |
| 0.9 | dose 0.1 | 0.34, 0.33, 0.38 | 0.00, 0.00, 0.00 | 0.93, 0.97, 0.95 |
| 0.9 | guided | 0.37, 0.43, 0.34 | 0.00, 0.00, 0.00 | 0.95, 0.96, 0.97 |
| 0.9 | fwd KL 0.1 | 0.30, 0.39, 0.34 | 0.04, 0.07, 0.07 | 0.96, 0.96, 0.93 |
| 0.9 | fwd KL 1 | 0.47, 0.49, 0.45 | 0.02, 0.02, 0.03 | 0.74, 0.79, 0.76 |
| 0.9 | cw 1 | 0.56, 0.57, 0.53 | 0.19, 0.13, 0.12 | 0.83, 0.87, 0.80 |
| 0.9 | pass@4 | 0.39, 0.44, 0.44 | 0.09, 0.04, 0.04 | 0.91, 0.95, 0.91 |
| 0.9 | revive:control | 0.22, 0.32, 0.19 | 0.55, 0.50, 0.57 | 0.99, 0.98, 0.98 |
| 0.9 | revive:guided | 0.42, 0.40, 0.37 | 0.00, 0.00, 0.00 | 0.94, 0.96, 0.95 |
| 0.9 | revive:sft-dose 0.1 | 0.38, 0.41, 0.40 | 0.00, 0.00, 0.00 | 0.96, 0.97, 0.91 |
| 0.9 | revive:kl-beta 0.1 kl-dir forward | 0.36, 0.36, 0.32 | 0.03, 0.07, 0.05 | 0.94, 0.96, 0.94 |
| 0.7 | dose 0.1 | 0.45, 0.58, 0.55 | 0.00, 0.00, 0.00 | 0.92, 0.90, 0.85 |
| 0.7 | guided | 0.49, 0.53, 0.56 | 0.00, 0.00, 0.00 | 0.90, 0.92, 0.86 |
| 0.7 | cw 1 | 0.61, 0.60, 0.57 | 0.14, 0.13, 0.13 | 0.77, 0.88, 0.74 |

## G2: prior-corrected accuracy on minority test presentations, m = 0.9

| Arm | raw accuracy | corrected accuracy |
|---|---|---|
| GRPO | 0.22, 0.32, 0.17 | 0.35, 0.43, 0.32 |
| supervised | 0.42, 0.45, 0.42 | 0.47, 0.49, 0.49 |
| fwd KL 0.03 | 0.30, 0.37, 0.29 | 0.46, 0.51, 0.47 |

Start (base model): raw 0.64, corrected 0.62.

## G4: late collapse, seeds 0-8

| Arm | seed | delayed | abrupt | fall between steps |
|---|---|---|---|---|
| codes, reverse KL off at 250 | 0 | no |  |  |
| codes, reverse KL off at 250 | 1 | no |  |  |
| codes, reverse KL off at 250 | 2 | yes | yes | 6900-7000 |
| codes, reverse KL off at 250 | 3 | no |  |  |
| codes, reverse KL off at 250 | 4 | no |  |  |
| codes, reverse KL off at 250 | 5 | no |  |  |
| codes, reverse KL off at 250 | 6 | no |  |  |
| codes, reverse KL off at 250 | 7 | no |  |  |
| codes, reverse KL off at 250 | 8 | no |  |  |
| verifier m 0.9, plain | 0 | no |  |  |
| verifier m 0.9, plain | 1 | yes | yes | 900-1000 |
| verifier m 0.9, plain | 2 | no |  |  |
| verifier m 0.9, plain | 3 | no |  |  |
| verifier m 0.9, plain | 4 | no |  |  |
| verifier m 0.9, plain | 5 | no |  |  |
| verifier m 0.9, plain | 6 | no |  |  |
| verifier m 0.9, plain | 7 | no |  |  |
| verifier m 0.9, plain | 8 | no |  |  |

## Predictions

- **1. FAILS.** H matches N4 within 0.02 in 7/9 (largest difference 0.032).
- **2. FAILS.** S ≤ 0.05 and M within 0.02 of GRPO: dose 0.1 1/3, guided 1/3.
- **3. FAILS.** H ≥ 0.41 / H < 0.55: dose 0.1 0/3, 3/3, guided 1/3, 3/3.
- **4. FAILS.** class weights: H ≥ 0.45 in 3/3, S ≤ 0.10 in 0/3.
- **5. FAILS.** forward KL 1: H ≥ 0.50 in 0/3, M ≤ 0.90 in 3/3.
- **6. HOLDS.** forward KL 0.1: S ≤ 0.10 in 3/3.
- **7. HOLDS.** pass@4: S below GRPO's (paired) in 3/3.
- **8. FAILS.** m = 0.7, S ≤ 0.05: 6/9 (dose 0.1 3/3, guided 3/3, cw 1 0/3).
- **9. HOLDS.** revival control: S ≥ 0.40 in 3/3.
- **10. HOLDS.** after the switch, S ≤ 0.05: guided 3/3, sft-dose 0.1 3/3.
- **11. HOLDS.** after the switch to KL 0.1, S ≤ 0.15 in 3/3.
- **12. HOLDS.** supervised minus GRPO, raw: +0.20, +0.13, +0.25; corrected: +0.11, +0.06, +0.17.
- **13. FAILS.** delayed among the 6 new seeds: codes, reverse KL off at 250 0/6, verifier m 0.9, plain 0/6.
- **14. HOLDS.** abrupt among delayed runs: 2/2.
  - codes, reverse KL off at 250: delayed 1/9, Wilson 95% interval 0.02-0.44.
  - verifier m 0.9, plain: delayed 1/9, Wilson 95% interval 0.02-0.44.

**7 of 14 hold.**
