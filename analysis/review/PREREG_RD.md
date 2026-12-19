# Pre-registration R and D: reviving a collapsed minority, and whether protection prevents or delays

Written 2026-12-12, before the sweep (tag `rd`, jobs `llm/jobs/make_rd.py`). Exploratory, registered.

## Questions

- **R (revival).** Once GRPO has collapsed the minority, what brings it back? The theory (the lemma in the theory
  section: a prompt at success p gives its own learning signal with probability at most G·p per step) says only a
  change that supplies a gradient at p ≈ 0 can revive it. Changes that reweight or rebalance a zero gradient cannot.
- **D (prevent or delay).** The levers that protected the minority for 1,000 steps (N2, N3), and the ones that
  protected the verifier for 500 steps (N6): do they still protect after 10 times as long?

## Design

**R.** Plain GRPO (G = 8, AdamW 1e-6) until the minority has collapsed, then the training rule is switched. The
optimiser and its state are kept, and the step count continues.

- *Codes:* m = 0.95, switch after step 300 (the minority is below 1e-6 by then in N1-N5), 1,500 steps in all.
- *Verifier:* with the reference answer, m = 0.99, switch after step 100 (N6: "Yes" is about 1e-7 by step 50),
  600 steps in all.

| Arm (after the switch) | Codes | Verifier | Supplies a gradient at p ≈ 0? |
|---|---|---|---|
| control: plain GRPO continues | ✓ | ✓ | no |
| class-balanced batches (`--balance`) | ✓ | ✓ | no |
| G = 64 | ✓ | | no (64 × 1e-7) |
| inverse class weights (α = 1) | ✓ | ✓ | no |
| forward KL β = 1 to the policy at the switch (`--kl-ref switch`) | ✓ | ✓ | no (the reference has p ≈ 0) |
| forward KL β = 0.1 and 1 to the model before RL | ✓ (both) | ✓ (β = 1) | yes |
| pass@4 advantage (rloo_k, k = 4) | ✓ | ✓ | no when sampled (all-wrong groups still give 0) |
| supervised dose on the minority, weight 0.1 and 1 | ✓ (both) | ✓ (0.1) | yes |
| guided groups: in an all-wrong group, one sample becomes the correct answer | ✓ | ✓ | yes |

3 seeds each: 33 code runs and 24 verifier runs.

**D.** Codes, m = 0.95, 10,000 steps (10 times N2), 3 seeds, for each of:

- forward KL β = 0.03 and 0.1;
- pass@4;
- warm start to 0.9;
- reverse KL β = 1 switched off after 250 steps;
- reverse KL β = 1 with a reset every 250 steps;
- inverse class weights (α = 1).

Verifier with the reference answer, 3,000 steps (6 times N6), 3 seeds: plain GRPO at m = 0.9 (protected at 500 in
N6), and α = 1 at m = 0.99 (2 of 3 protected at 500 in N6, one of them after a late collapse).

**Definitions (held-out minority mean success):**

- **absorbed:** below 1e-3 at the end;
- **revived:** at least 0.5 at the end;
- **prevented:** at least 0.5 at the end and not falling (end value at least the value at the midpoint minus 0.05);
- **delayed:** at least 0.5 at the 1,000-step mark (verifier: 500) and absorbed at the end.

## Disclosed before registration

Smoke runs of 30-40 steps, seed 0, exercised every switch arm. Only that they ran was checked; their minority
values were not inspected. A 200-step optimiser pilot at m = 0.95 (for suite O, registered separately) showed every
optimiser absorbing the minority. N2, N3 and N6 results are known and are cited above.

## Predictions

**R, codes (m = 0.95, switch at 300, end at 1,500):**

1. **No signal, no revival.** Control, balanced batches, G = 64, α = 1, and forward KL to the policy at the switch:
   absorbed at the end in 3/3 each (15/15).
2. **Sampled pass@k does not revive.** pass@4 after the switch: absorbed in 3/3. In the toy's expected flow pass@4
   rescued 20/20 after a collapse; sampled at p ≈ 1e-7 there is no correct sample to weight.
3. **A gradient at zero revives.** Forward KL to the model before RL (β = 0.1 and 1), supervised dose (0.1 and 1)
   and guided groups: revived in 3/3 each (15/15).
4. **Speed.** Guided groups and dose 1 reach 0.5 within 200 steps of the switch in 3/3 each.
5. **Cost.** Forward KL β = 1 to the start ends with the held-out majority below 0.95 in 3/3 (N2: β = 1 capped it
   at 0.76-0.87). Guided groups and both doses end with the majority at 0.95 or more in 3/3.

**R, verifier (reference answer, m = 0.99, switch at 100, end at 600):**

6. Control, balanced batches, α = 1, forward KL to the switch point, and pass@4: absorbed in 3/3 each (15/15).
7. Forward KL to the start, dose 0.1 and guided groups: revived in at least 2/3 each. Guided groups end with
   balanced accuracy of at least 0.8 in at least 2/3.

**D:**

8. Forward KL β = 0.1, pass@4, and reverse KL with resets every 250: prevented in 3/3 each.
9. Forward KL β = 0.03, warm start 0.9, and reverse KL off after 250: prevented in at least 2/3 each.
10. Inverse class weights on the codes (never run there before): absorbed at the end in at least 2/3.
11. Verifier, plain GRPO at m = 0.9: prevented in at least 2/3 at 3,000 steps.
12. Verifier, α = 1 at m = 0.99: prevented in at most 1/3 at 3,000 steps (another late collapse).

## What each outcome means

- 1-3 hold: the revival recipe is "supply a gradient at zero" (an anchor to a model that still solves the minority,
  supervised examples, or the correct answer inside the group), and reweighting, rebalancing, larger groups or a
  pass@k switch cannot do it. This is a direct test of the lemma.
- 2 fails (pass@4 revives): sampling noise or Adam's state carries enough signal; the lemma's bound is loose.
- 8-9 hold: the levers prevent rather than delay over 10,000 steps. Any lever that fails becomes "delays".
