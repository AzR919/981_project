# R and D: reviving a collapsed minority, and whether protection prevents or only delays

> **Corrections after review v7 (`analysis/review/ADVERSARIAL_v7.md` §B and C, 2026-12-13). They override the text
> below.**
> - **"Nothing else revives it."** At about 1e-7 the no-signal arms received *no update at all* in 1,200 steps.
>   The expected number of correct minority samples was about 0.03. So read "could not revive within the horizon",
>   not "cannot". The 32/33 count is largely one zero-update replay per seed.
> - **The balanced-batch revival.** It started from 2e-5, which counts as absorbed under the registered 1e-3
>   definition. It revived through a chain of 27 single correct samples. Drop "low but not absorbed".
> - **Prevent vs delay (verdict 4).** The reason given is wrong. pass@4 and resets supply almost no gradient late in
>   training, and warm starts and class weights held with no anchor. In saturated arms the gradient is exactly zero
>   in at least 99.7% of steps. The one late collapse followed isolated gradient events after about 5,200
>   zero-gradient steps: an Adam step after sparse gradients. Forward KL, the only lever with a gradient at most
>   steps, held 6/6. Keep "protected at step N is not protected"; drop "ongoing anchor" as the explanation.
> - **Class weights.** At α = 1 and m = 0.95 class weights amount to balanced GRPO (effective class share 0.5).
> - **Revived graders.** They reach balanced accuracy 0.74-0.90, about the untrained model's 0.85, and miss 21-51%
>   of correct solutions. KL to the start is the best grader (0.91-0.93). Its "0.85-0.89" is the model's confidence
>   on "No"; "No" accuracy is 0.98-0.995. "Dose 2/3" is a threshold artefact: the third run ended at 0.489.
> - **Revival rule, stated precisely (2026-12-14, after the publication review; limits in `analysis/LIMITATIONS.md`).** What revives is a push on the correct answer that does not vanish at
>   zero success. NSR-type rules give all-wrong groups a gradient, but it shrinks with the probability, and they stay
>   absorbed (N3, 18/18).
> - **Late collapses and clipping (2026-12-14, after the publication review; limits in `analysis/LIMITATIONS.md`).** No run clips gradients (`llm/codes.py`, clip at infinity). The late
>   grader collapse followed unclipped spikes of norm 105 and 405. Treat late collapse as a likely instability until
>   rerun with clipping.
> - **The reverse-KL-off seed 0 dip** cannot be placed after step 250, because evaluation was every 100 steps.

All 92 runs finished on 8 SECB RTX 4090s (tag `rd`, commit `713a4b0`). Predictions: `analysis/review/PREREG_RD.md`,
committed before the sweep. `python llm/analyze_rd.py ~/rlvr-data/rd > analysis/llm/rd.md` regenerates every table
and verdict. Raw data: `~/rlvr-data/rd` and `~/rlvr-share/rd_raw.tar.gz`. The 8 runs of the verifier optimiser pilot
(`ver_m0.95_*_T60_s0`) belong to suite O (`PREREG_OK.md`) and are not scored here.

**Nine of twelve predictions hold.** All three misses are in the safe direction: a no-signal arm revived once, and
class weights protected where we expected collapse.

## Verdict in plain words

1. **Revival needs a learning signal for the collapsed answer; nothing else revives it.** After GRPO drove the
   minority to about 1e-7, these changes all failed: continuing, class-balanced batches, 8× larger groups, inverse
   class weights, a KL anchor to the collapsed model, and switching to a pass@4 advantage. They left the minority
   absorbed in 32/33 runs on two tasks. These changes reweight a gradient that is zero, and zero reweighted is still
   zero.

   Every change that supplies a gradient when the minority is never sampled correctly revived it, 23 of 24 runs:
   - a KL anchor to the model *before* RL;
   - a small supervised dose on minority examples;
   - "guided" groups, where one sample in an all-wrong group is replaced by the correct answer.

   This is a direct test of the lemma: a prompt at success p gets its own learning signal with probability at most
   G·p per step.
2. **On the verifier the collapsed state is an exact fixed point.** At m = 0.99, three arms ended on identical
   values to the last digit in every seed: control, balanced batches and class weights. The KL anchor to the switch
   point and pass@4 moved "Yes" only in the second digit, at about 1e-7. Once "No" is at 1.0 and "Yes" at about 1e-7, every group is all-correct or all-wrong, so every
   advantage is exactly zero. No batch composition or weighting changes anything.
3. **The best recipe is cheap.** A supervised dose of weight 0.1, or guided groups, revives the codes minority to
   1.0 within 40-125 steps, and the majority stays at 1.0. A KL anchor to the start also revives, but at a cost:
   with β = 1 it caps the majority at 0.75-0.88, the price we saw in N2.

   On the verifier:
   - guided groups restore a working grader in 3/3 (balanced accuracy 0.83-0.90, against 0.50 when collapsed);
   - KL to the start restores it in 3/3 (0.91-0.93), with the majority dropping to 0.85-0.89;
   - a 0.1 dose restores it in 2/3.
4. **Most levers prevent rather than delay over 10× longer training, but a lever without an ongoing anchor can fail
   late and suddenly.** On the codes, 20 of 21 protected runs were still protected at step 10,000. The arms: forward
   KL 0.03 and 0.1, pass@4, warm start, reverse KL with resets, and class weights.

   The exception is the arm that switches its anchor off: reverse KL turned off after 250 steps.
   - Seed 2 stayed at 0.99-1.0 for 6,500 steps after the anchor was gone, then fell to 1e-13 between steps 6,900
     and 7,000, and never came back.
   - On the verifier, plain GRPO at m = 0.9 (protected at 500 steps in N6) did the same in one seed: "Yes" was 0.96
     at step 900 and 2e-9 at step 1,000.

   These late collapses are abrupt (within 100 steps) and permanent. Protection that relies only on where training
   happens to sit is not safe. Protection from a term that keeps supplying a gradient (KL, pass@k, resets) held in
   every seed.

## The three misses

- **P1 (no-signal arms absorbed 15/15): 14/15.** Balanced batches revived seed 1. That seed had not fully
  collapsed: its minority was at 2e-5 at the switch, not 1e-7 like seeds 0 and 2. Balanced batches sample the
  minority about 10× more often. The minority drifted up to 3e-4 by step 800, then reached 1.0 by step 850.

  This fits the lemma rather than contradicting it: the chance of a revival scales with (minority samples per
  step) × p. It is possible at 2e-5 with balanced batches and was not seen at 1e-7 in any arm. The practical
  reading: **rebalancing can rescue a minority that is low but not yet absorbed; it cannot rescue one that is.**
  Similarly, one reverse-KL-off seed fell to 2.5e-4 at step 300 under plain GRPO and recovered by step 600.
- **P10 (class weights on the codes absorbed ≥ 2/3): 0/3, they prevented in 3/3.** Inverse class weights, applied
  from the start, kept the codes minority at 1.0 for 10,000 steps (it was already 1.0 at step 100). Applied *after*
  the collapse (R arm cw1), the same weights revived 0/3. Class weights are a **prevention** lever, not a revival
  lever: they amplify the minority's gradient while there is one.
- **P12 (verifier α = 1 at m = 0.99 prevented ≤ 1/3): 2/3.** Seed 0 collapsed early (as in N6), and seeds 1-2 held
  to 3,000 steps. We expected another late collapse; none came.

## What goes into the report

- **Main text:**
  - the revival table: no-signal arms vs gradient-at-zero arms, codes and verifier;
  - the exact fixed point on the verifier;
  - the observation that class weights prevent but cannot revive.

  Together these turn "RL does not recover" into a tested, mechanistic claim: recovery requires a gradient that
  does not pass through a correct sample.
- **Main text or a figure:** the two abrupt late collapses, as a warning that "protected at step N" is not
  "protected".
- **Appendix:** the full D table (prevent vs delay at 10,000 / 3,000 steps); the speed and cost of each revival
  arm; and the balanced-batch revival from 2e-5, as the boundary between low and absorbed.

## Caveats

- One model (Qwen2.5-0.5B-Instruct), single-token answers, 3 seeds per cell; the late-collapse rate (1 of 3 in two
  arms) is not estimated precisely.
- Revival was tested from a collapse at 300 (codes) and 100 (verifier) steps. A minority that has sat collapsed far
  longer, with Adam's moment estimates fully decayed, was not tested.
- The verifier pass@4 arm differs from the control before the switch in the second significant figure (GPU
  non-determinism; the codes arms match exactly). This does not affect any verdict.
