# Speed-matched SGD on the 90% grader

Speed = first step with held-out "No" ≥ 0.98. Absorbed = held-out "Yes" < 1e-3 at step 500. Seeds 0, 1, 2.

| Optimiser | lr | speed | lowest "Yes" | "Yes" end | balanced acc. end | absorbed |
|---|---|---|---|---|---|---|
| adam | 1e-06 | 5, 5, 4 | 0.12, 0.092, 0.086 | 0.99, 0.97, 0.788 | 0.99, 0.98, 0.89 | 0/3 |
| sgd | 0.0001 | 1, 1, 1 | 4.5e-06, 9.9e-06, 3.9e-05 | 4.46e-06, 9.86e-06, 0.000126 | 0.50, 0.50, 0.50 | 3/3 |
| sgd | 3e-05 | 1, 1, 1 | 0.27, 0.13, 0.22 | 0.929, 0.925, 0.871 | 0.96, 0.96, 0.93 | 0/3 |
| sgd | 1e-05 | 3, 2, 5 | 0.13, 0.019, 0.071 | 0.938, 0.932, 0.896 | 0.96, 0.96, 0.94 | 0/3 |
| sgd | 3e-06 | 7, 5, 6 | 0.18, 0.036, 0.066 | 0.901, 0.938, 0.875 | 0.95, 0.96, 0.93 | 0/3 |

Median speed: SGD 3e-05 1, SGD 1e-05 3, SGD 3e-06 6

- **1. HOLDS.** Speed ordered by rate.
- **2. FAILS.** matched rate(s) 1e-05, 3e-06: absorbed 1e-05 0/3, 3e-06 0/3.
