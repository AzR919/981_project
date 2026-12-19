# Batch R and D: results against PREREG_RD

Held-out minority mean success (codes: the minority code; verifier: "Yes", a correct solution). Three seeds per cell, listed in seed order.

### R, codes (m = 0.95, switch after step 300, end 1,500)

| Arm | minority at switch | minority min after | minority end | revived | first step ≥ 0.5 | majority end |
|---|---|---|---|---|---|---|
| control | 1e-07, 2e-05, 8e-08 | 1e-07, 2e-06, 8e-08 | 1.1e-07, 2.3e-06, 7.9e-08 | 0/3 | -, -, - | 1.000, 1.000, 1.000 |
| balance | 1e-07, 2e-05, 8e-08 | 1e-07, 1e-05, 8e-08 | 1.1e-07, 1, 7.9e-08 | 1/3 | -, 850, - | 1.000, 1.000, 1.000 |
| G64 | 1e-07, 2e-05, 8e-08 | 1e-07, 4e-07, 2e-08 | 1.1e-07, 4e-07, 1.9e-08 | 0/3 | -, -, - | 1.000, 1.000, 1.000 |
| cw1 | 1e-07, 2e-05, 8e-08 | 1e-07, 1e-05, 8e-08 | 1.1e-07, 9.8e-06, 7.9e-08 | 0/3 | -, -, - | 1.000, 1.000, 1.000 |
| KL1 to switch | 1e-07, 2e-05, 8e-08 | 1e-07, 2e-06, 7e-08 | 1.1e-07, 3.5e-06, 8.1e-08 | 0/3 | -, -, - | 1.000, 1.000, 1.000 |
| KL0.1 to start | 1e-07, 2e-05, 8e-08 | 8e-07, 2e-05, 1e-06 | 0.96, 0.97, 0.96 | 3/3 | 500, 450, 475 | 0.985, 0.986, 0.984 |
| KL1 to start | 1e-07, 2e-05, 8e-08 | 2e-05, 5e-05, 4e-05 | 0.68, 0.63, 0.8 | 3/3 | 425, 425, 303 | 0.795, 0.884, 0.747 |
| pass@4 | 1e-07, 2e-05, 8e-08 | 1e-07, 1e-05, 8e-08 | 1.1e-07, 2.2e-05, 7.9e-08 | 0/3 | -, -, - | 1.000, 1.000, 1.000 |
| dose0.1 | 1e-07, 2e-05, 8e-08 | 1e-07, 2e-05, 1e-07 | 1, 1, 1 | 3/3 | 425, 375, 375 | 1.000, 1.000, 1.000 |
| dose1 | 1e-07, 2e-05, 8e-08 | 7e-07, 3e-05, 4e-07 | 1, 1, 1 | 3/3 | 338, 328, 350 | 1.000, 1.000, 1.000 |
| guided | 1e-07, 2e-05, 8e-08 | 2e-07, 2e-05, 1e-07 | 1, 1, 1 | 3/3 | 375, 340, 350 | 1.000, 1.000, 1.000 |

### R, verifier (reference answer, m = 0.99, switch after step 100, end 600)

| Arm | minority at switch | minority min after | minority end | revived | first step ≥ 0.5 | majority end | balanced acc. end |
|---|---|---|---|---|---|---|---|
| control | 9e-08, 3e-08, 7e-07 | 8e-08, 3e-08, 6e-07 | 8.7e-08, 3.4e-08, 9.3e-07 | 0/3 | -, -, - | 1.000, 1.000, 1.000 | 0.50, 0.50, 0.50 |
| balance | 9e-08, 3e-08, 7e-07 | 8e-08, 3e-08, 6e-07 | 8.7e-08, 3.4e-08, 9.3e-07 | 0/3 | -, -, - | 1.000, 1.000, 1.000 | 0.50, 0.50, 0.50 |
| cw1 | 9e-08, 3e-08, 7e-07 | 8e-08, 3e-08, 6e-07 | 8.7e-08, 3.4e-08, 9.3e-07 | 0/3 | -, -, - | 1.000, 1.000, 1.000 | 0.50, 0.50, 0.50 |
| KL1 to switch | 9e-08, 3e-08, 7e-07 | 8e-08, 3e-08, 6e-07 | 8.3e-08, 3.3e-08, 7.4e-07 | 0/3 | -, -, - | 1.000, 1.000, 1.000 | 0.50, 0.50, 0.50 |
| pass@4 | 1e-07, 3e-08, 7e-07 | 1e-07, 3e-08, 6e-07 | 1e-07, 3.4e-08, 9.3e-07 | 0/3 | -, -, - | 1.000, 1.000, 1.000 | 0.50, 0.50, 0.50 |
| KL1 to start | 9e-08, 3e-08, 7e-07 | 3e-07, 2e-07, 2e-06 | 0.77, 0.73, 0.74 | 3/3 | 225, 300, 225 | 0.870, 0.846, 0.886 | 0.93, 0.93, 0.91 |
| dose0.1 | 9e-08, 3e-08, 7e-07 | 9e-08, 3e-08, 6e-07 | 0.75, 0.49, 0.66 | 2/3 | 275, 250, 225 | 1.000, 1.000, 1.000 | 0.88, 0.74, 0.83 |
| guided | 9e-08, 3e-08, 7e-07 | 1e-07, 5e-08, 8e-07 | 0.79, 0.67, 0.71 | 3/3 | 200, 200, 200 | 1.000, 1.000, 1.000 | 0.90, 0.83, 0.85 |

### D, codes (m = 0.95, 10,000 steps)

| Arm | seed | minority @500 | minority @1000 | minority @2500 | minority @5000 | minority @7500 | minority @10000 | majority end | outcome |
|---|---|---|---|---|---|---|---|---|---|
| fwd KL 0.03 | 0 | 0.011 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 0.995 | prevented |
| fwd KL 0.03 | 1 | 0.96 | 1 | 1 | 1 | 0.99 | 1 | 0.997 | prevented |
| fwd KL 0.03 | 2 | 0.99 | 1 | 1 | 0.99 | 0.99 | 0.99 | 0.994 | prevented |
| fwd KL 0.1 | 0 | 0.95 | 0.95 | 0.98 | 0.97 | 0.98 | 0.98 | 0.983 | prevented |
| fwd KL 0.1 | 1 | 0.93 | 0.97 | 0.96 | 0.98 | 0.97 | 0.98 | 0.988 | prevented |
| fwd KL 0.1 | 2 | 0.98 | 0.97 | 0.98 | 0.98 | 0.98 | 0.98 | 0.975 | prevented |
| pass@4 | 0 | 0.86 | 0.92 | 0.93 | 0.96 | 0.97 | 0.97 | 0.998 | prevented |
| pass@4 | 1 | 0.93 | 0.94 | 0.95 | 0.96 | 0.97 | 0.98 | 0.999 | prevented |
| pass@4 | 2 | 0.93 | 0.98 | 0.98 | 0.98 | 0.98 | 0.99 | 0.995 | prevented |
| warm 0.9 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1.000 | prevented |
| warm 0.9 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1.000 | prevented |
| warm 0.9 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1.000 | prevented |
| rev KL off@250 | 0 | 0.00025 | 1 | 1 | 1 | 1 | 1 | 1.000 | prevented |
| rev KL off@250 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1.000 | prevented |
| rev KL off@250 | 2 | 1 | 1 | 1 | 1 | 8.7e-14 | 8.7e-14 | 1.000 | delayed |
| rev KL reset 250 | 0 | 0.96 | 1 | 1 | 1 | 1 | 1 | 1.000 | prevented |
| rev KL reset 250 | 1 | 0.91 | 1 | 1 | 1 | 1 | 1 | 1.000 | prevented |
| rev KL reset 250 | 2 | 0.99 | 1 | 1 | 1 | 1 | 1 | 1.000 | prevented |
| cw1 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1.000 | prevented |
| cw1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1.000 | prevented |
| cw1 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1.000 | prevented |

### D, verifier (reference answer, 3,000 steps)

| Arm | seed | minority @250 | minority @500 | minority @750 | minority @1500 | minority @2250 | minority @3000 | majority end | outcome |
|---|---|---|---|---|---|---|---|---|---|
| m 0.9, plain | 0 | 0.96 | 0.99 | 0.91 | 0.97 | 0.97 | 0.97 | 0.995 | prevented |
| m 0.9, plain | 1 | 0.92 | 0.97 | 0.96 | 2.7e-09 | 2.7e-09 | 2.7e-09 | 1.000 | delayed |
| m 0.9, plain | 2 | 0.95 | 0.79 | 0.95 | 0.95 | 0.95 | 0.95 | 0.995 | prevented |
| m 0.99, cw1 | 0 | 2.2e-06 | 8.9e-07 | 8.9e-07 | 8.9e-07 | 6.7e-08 | 1.4e-08 | 1.000 | absorbed |
| m 0.99, cw1 | 1 | 0.98 | 0.95 | 0.98 | 0.97 | 1 | 1 | 0.991 | prevented |
| m 0.99, cw1 | 2 | 0.98 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 0.985 | prevented |

## Predictions

- **1. FAILS.** no-signal arms absorbed at the end: 14/15 (control 3/3, balance 2/3, G64 3/3, cw1 3/3, KL1 to switch 3/3).
- **2. HOLDS.** pass@4 after the switch absorbed: 3/3.
- **3. HOLDS.** gradient-at-zero arms revived: 15/15 (KL0.1 to start 3/3, KL1 to start 3/3, dose0.1 3/3, dose1 3/3, guided 3/3).
- **4. HOLDS.** reach 0.5 within 200 steps of the switch: guided 3/3, dose 1 3/3.
- **5. HOLDS.** KL β 1 to start ends with the majority below 0.95 in 3/3; majority ≥ 0.95 at the end: guided 3/3, dose0.1 3/3, dose1 3/3.
- **6. HOLDS.** verifier no-signal arms absorbed: 15/15 (control 3/3, balance 3/3, cw1 3/3, KL1 to switch 3/3, pass@4 3/3).
- **7. HOLDS.** verifier revived: KL1 to start 3/3, dose0.1 2/3, guided 3/3; guided balanced accuracy ≥ 0.8 in 3/3.
- **8. HOLDS.** prevented: fwd KL 0.1 3/3, pass@4 3/3, rev KL reset 250 3/3.
- **9. HOLDS.** prevented: fwd KL 0.03 3/3 (prevented, prevented, prevented), warm 0.9 3/3 (prevented, prevented, prevented), rev KL off@250 2/3 (prevented, prevented, delayed).
- **10. FAILS.** class weights on the codes absorbed at the end: 0/3 (prevented, prevented, prevented).
- **11. HOLDS.** verifier m 0.9 prevented at 3,000: 2/3 (prevented, delayed, prevented).
- **12. FAILS.** verifier m 0.99 with cw1 prevented at 3,000: 2/3 (absorbed, prevented, prevented).

**9 of 12 hold.**
