# Pre-registration: suite Q, the KL direction GRPO uses, and gradient clipping, on the grader

Written and committed before any suite-Q run (2026-12-15, night). Jobs: `llm/jobs/make_q.py` → `llm/jobs/q.txt` (15
runs, tag `q`). Qwen2.5-0.5B-Instruct, grader with the reference answer, Adam 1e-6, G = 8, batch 64, 600 steps, 3
seeds; the settings of suites P, R/D and M, so their runs are the controls.

**Why.** Every KL run that prevents or revives on the LLM uses forward KL, KL(start ‖ π). The KL term in GRPO (and in
TRL and verl) is reverse KL, KL(π ‖ start). Our account predicts the two differ after a collapse. On two labels the
pull of reverse KL on the minority's logit is about p·log(p / p_start), which vanishes as p → 0. The pull of forward
KL tends to β·p_start > 0. Existing evidence, all indirect:
- reverse KL ≤ 0.1 does not prevent the collapse on codes (O12);
- GRPO in RL Tango's setting (reverse KL 0.001) collapses the grader 5/5 (L3);
- an entropy bonus, which is reverse KL to the uniform distribution, revives 0/16 (suite M).

The grader has never been run with reverse KL at the strengths where forward KL works. Separately, no run clips
gradients, while TRL and verl clip the global norm to 1.0 by default. On the grader the norm is 400–530 in about the
first 10 steps, when the collapse happens, and about 0 afterwards (suite L controls).

**Arms** (reverse KL is exact over the two labels, as forward KL is, with the model before RL as the reference):

| Id | Arm | m | Control (same settings) |
|---|---|---|---|
| Q1a | reverse KL 0.1 from step 0 | 0.95 | forward KL 0.1: protected 3/3, "Yes" 0.86–0.91 (P2a); GRPO collapsed 3/3 |
| Q1b | reverse KL 0.1 from step 0 | 0.99 | forward KL 0.1: protected 3/3, "Yes" 0.48–0.68 (P2c); GRPO collapsed 3/3 |
| Q2 | GRPO for 100 steps, then reverse KL 1 | 0.99 | forward KL 1 after the same switch: revived 3/3, "Yes" 0.73–0.77 (R/D) |
| Q3a | GRPO, global gradient norm clipped to 1.0 | 0.95 | GRPO without clipping: collapsed 3/3 |
| Q3b | GRPO, global gradient norm clipped to 1.0 | 0.99 | GRPO without clipping: collapsed 3/3 |

**Definitions** (as `PREREG_LIT.md` and `PREREG_MOD.md`): collapsed = held-out balanced accuracy ≤ 0.55 at step
600; protected ≥ 0.6; revived = held-out "Yes" ≥ 0.5 at step 600.

## Predictions

| Id | Prediction | Holds if | Confidence |
|---|---|---|---|
| Q1a | collapses | ≥ 2/3 | moderate. The pull is large while "Yes" is high, so the fall may be slowed. But forward KL itself dips first, to balanced accuracy 0.50 at step 25 at 99%, and reverse KL has no pull left to recover from that dip |
| Q1b | collapses | ≥ 2/3 | moderate to high |
| Q2 | not revived | ≤ 1/3 revived | moderate. After a collapse the GRPO gradient is about 0, so the KL gradient is almost all that is left, and Adam rescales a small, consistent gradient to steps of about the learning rate (the caveat of `PREREG_MOD.md`). The entropy bonus at 0.1, which has the same form, did not revive (M4 0/3), but β = 1 is ten times stronger |
| Q3a | collapses | ≥ 2/3 | high. All early steps are clipped by similar factors, which Adam largely undoes |
| Q3b | collapses | ≥ 2/3 | high |

The claim "the KL direction GRPO uses neither prevents nor reverses the grader's collapse at the strengths where
forward KL does" holds if Q1a, Q1b and Q2 hold. If it fails, the report's "KL to the pre-RL model revives" must say
that this holds for both directions, and the vanishing-push account of revival is weakened.

**Reported, not predicted:** the lowest "Yes" and its step, the majority's "No" at the end, and the step-wise
gradient norm before clipping (Q3).

**Not run:** the k3 sampled KL estimator of GRPO's paper (we use the exact KL over two labels, its expectation);
clipping on codes; KL strengths other than 0.1 and 1.
