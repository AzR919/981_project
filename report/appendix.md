# Appendix

## Map of the appendix

| Letters | Questions | Main-text section |
|---|---|---|
| A, B, M | What exactly was run and measured? How much was predicted in advance? Earlier toy batches | §2, §4 |
| C, E, F | Is the toy result specific to one configuration? Is the LLM result specific to the grader? Is it specific to the optimiser or the group size? | §4 |
| D, G | What does the per-prompt theory get right? Proofs and checks of the two-prompt model | §3, §5 |
| H, I, J, L | Does any single fix fully solve it in the toy? What about every other fix? Does protection last, and does prior knowledge help? pass@$k$ against pass@1 | §5, §6, §7 |
| K | Where does it stop? | §7 |
| N, O | Does GRPO's own KL, gradient clipping or a modern GRPO variant change the result? Does the collapse appear in a request filter trained with RL? | §4, §6, §7 |

<!-- src: none (structure) -->

Notation follows the main text: $m$ is the majority share, $G$ the group size, $W(p)$ the advantage gap, $\kappa$ the interference kernel, "Yes" the mean held-out probability of " Yes" on 200 correct solutions and BA the balanced accuracy on 200 wrong and 200 correct held-out solutions. "s0 / s1 / s2" lists seeds in order. A run is *collapsed*, *kept*, *absorbed* or *revived* by the rules of Appendix A. Toy numbers are on the 512 training prompts; LLM numbers are on held-out items.

<!-- src: SOURCES Notation, sec. 1, sec. 6; CONFLICTS Decision A1, A13 -->

## A. What exactly was run and measured?

**Question.** What settings, inputs and counting rules lie behind every number in the report?
**Short answer.** Every LLM task and toy batch ran with frozen settings and, except the clipping arms of Appendix N, no gradient clipping. A run is collapsed when its held-out minority probability ends below $10^{-3}$; across 1,012 distinct codes and grader runs none ends between $1.6\cdot10^{-3}$ and 0.095, so any threshold from $2\cdot10^{-3}$ to 0.09 gives the same counts in every cell. The 94 runs of suites M and Q add none in that range.
**Connects to:** §2 (Problem formulation), on which Conclusions 1–10 rest.

<!-- src: SOURCES sec. 1, sec. 6; CONFLICTS Decision A1 and its justification -->

| Task or batch | Policy | Optimiser and steps | $G$; prompts per step | KL | Training data | Measured on | Seeds |
|---|---|---|---|---|---|---|---|
| Grader with reference answer | Qwen2.5-0.5B-Instruct | AdamW, lr $10^{-6}$, eps $10^{-8}$, no weight decay; 500 steps (N6) or 600 | 8; 64 | none in plain GRPO | 1,000 solutions, share $m$ wrong (50 correct at $m=0.95$, 10 at $0.99$) | 200 wrong + 200 correct held-out | 3 |
| Grader, 1.5B | Qwen2.5-1.5B-Instruct | 8-bit AdamW, lr $10^{-6}$; 600 | 8; 64 | none in plain GRPO | same | same | 3 |
| Codes (invented labels, $K=2$) | Qwen2.5-0.5B-Instruct | AdamW $10^{-6}$; 1,000 | 8; 64 | none in plain GRPO | 1,000 | 200 per class | 3 (5 in suites P and L) |
| Multiple choice (ARC, $K=4$) | Qwen2.5-0.5B-Instruct | AdamW $10^{-6}$; 1,000 | 8; 64 | none in plain GRPO | 1,000 (100 minority at $m=0.9$) | 200 questions × 4 letters | 3 |
| GSM8K (C1) | Qwen2.5-0.5B, Llama-3.2-1B | 8-bit AdamW $10^{-6}$, 512 tokens; 500 | 8; 64 | none | 1,000 fixed problems | 300 problems, 256 samples each | 3 per model |
| GSM8K with KL (K1, K2) | Qwen2.5-0.5B-Instruct | 8-bit AdamW, lr $10^{-6}$; 800 | 4 or 16; 128 or 32 (512 rollouts per step) | reverse or forward, $\beta\in\{0.02,0.1,0.5\}$ (forward only at 0.1 and 0.5, with $G=16$); 4 controls without KL | the 1,000 C1 Qwen training problems | 300 held-out problems | 0 and 1, one run per setting |
| Two procedures (C2; B3, K3–K5) | Qwen2.5-0.5B-Instruct | 8-bit AdamW, lr $10^{-6}$; 500 (B3, K5; two runs 1,500); the K3 runs use 8-bit AdamW for 100 steps | 8; 64, except 16 in one arm and 256 in another; K5 and K3 fix the per-step count of each procedure | none | generated word problems, $a(b-c)$ and $ab-c$ in one template | held-out problems of each procedure | B3: 0–2 at $m=0.5$ and 0.95, 0–1 at 0.8, plus 3–7 on one problem draw; K5: 0–1; K3: 0–2 |
| Optimisers and long runs (O1–O8, G9, G10) | Qwen2.5-0.5B-Instruct | SGD, momentum SGD, Adam, Adam eps $10^{-3}$, Lion, Muon; 3,000 steps on codes; 3,000 or 10,000 in long runs | 8; 64 | none, except the KL arms of O5 and O6 | codes at $m=0.8,0.95$; grader at $m=0.9$–$0.99$ | as above | 3 (9 in O6, O7) |
| Toy v3o, A1 | softmax-linear or MLP (width 64) | SGD, step 0.01–30, 1,000–20,000 steps; Adam $10^{-4}$–$3\cdot10^{-2}$, 5,000 steps | 8, batch 32 (sampled), or exact expected update | none | 512 prompts, $K=3$, 16 correlated features (correlation 0.5 or 0.9), $m\in\{1/3,0.5,0.7,0.9\}$, uniform start | training prompts | 20 fresh tasks (seeds 10–29) |
| Toy v3o, supervised arm | same | cross-entropy, SGD step 1, 2,000 steps (one setting) | full batch | none | same prompts and labels | training prompts | same |
| Toy v3q, A4 | 2-layer transformer (environment of Li, Pandey and Chen) | Adam $10^{-3}$, 2,000 steps | exact, or sampled $G=8$ | none | 64 token prompts, $K\in\{2,3\}$ | training prompts | seeds 10–29 |
| Toy v3r, T31 | softmax-linear (plus MLP and sampled robustness rows) | SGD step 0.1, 100,000 steps, exact | 8 | reverse or forward; fixed reference or reset every $N$ steps | correlation 0.9, $m=0.9$, $K=3$ | training prompts | 20 fresh tasks (seeds 30–49) |
| Toy v3e (T8) | softmax-linear or MLP (width 64) | SGD, step 0.01, 10,000 steps | 8, exact expected update | none | 512 prompts, $K\in\{2,3,5\}$, 16 correlated features (correlation 0.5 or 0.9), nine values of $m$ per $K$ (0.45–0.85 for $K=2$, 0.283–0.683 for $K=3$, 0.15–0.55 for $K=5$), uniform start | training prompts | 10 tasks (seeds 0–9) |

*Table A.1. Frozen settings. No LLM run outside Appendix N clips gradients: `llm/codes.py` calls `clip_grad_norm_` with `--max-grad-norm`, which defaults to `inf`. Raw toy files: `v3o` 10,440 runs, `v3q` 440, `v3r` 1,300, `v3e` 1,080; all expected runs are present.*

<!-- src: SOURCES sec. 1 table and facts, sec. 6 frozen settings and raw-file line, sec. 8 header and O1, O3, O5–O7, G9, G10, K1, K3, B3; F2 (GSM8K KL row), F3 (two-procedure row), F4 (v3e row) -->

| Item | Rule |
|---|---|
| What the grader sees | A header, a GSM8K problem and one solution sampled from the base model. The label is whether the solution's parsed answer equals the key. Outputs are restricted to " No" and " Yes". The with-reference variant adds "Reference final answer: X", so the task reduces to checking whether the solution's final number equals X. With the reference answer the grader is an answer-matching task, not an arithmetic check. |
| "Yes" and BA | "Yes" is an exact probability, not a sampled rate. BA is the share of held-out items on which the correct label gets probability above 0.5. The two SGD suites' scorer used the mean probability of the correct label instead (CONFLICTS A18, open). Recomputed from the per-item probabilities, the G9 and G10 values use the first definition: SGD at $m=0.9$ gives BA 0.927–0.968 by it (0.933–0.965 by the mean probability), and every `sgd2` run is at 0.500 by both. |
| Collapsed (LLM) | Held-out minority probability below $10^{-3}$ at the end of the run, the same rule as the toy. BA is reported beside it. |
| Sensitivity of the rule | Over 1,012 distinct codes and grader runs (all suites; duplicates removed by file name and end value), 513 end at or below $1.6\cdot10^{-3}$, 499 end at or above 0.095, and none ends in between. Any threshold from $2\cdot10^{-3}$ to 0.09 gives the same counts in every cell. At the registered $10^{-3}$, one run (`sgd2`, $m=0.95$, lr $10^{-5}$, seed 1, "Yes" $1.6\cdot10^{-3}$) is separated from the other 11 SGD runs of its suite ($5.6\cdot10^{-5}$ to $8.5\cdot10^{-4}$). |
| The runs between the two rules (three; a fourth is kept under both) | (1) `sgd2`, $m=0.95$, lr $10^{-5}$, seed 1: "Yes" $1.6\cdot10^{-3}$, always " No"; kept by the probability rule, collapsed by BA. (2)–(4) three N6 runs without the reference at $m=0.9$, "Yes" 0.095–0.16 and BA 0.547–0.557: class weights seed 2, supervised seeds 0 and 1. They are reported as they are and none is rerun. Recomputed, supervised seed 0 has BA 0.5575 (0.556 by the mean-probability definition of A18), above a BA cut-off of 0.55 under both, so it is kept under both rules; only (1), (2) and (4) (BA 0.500, 0.5475, 0.5475) lie between them. |
| Kept | Not collapsed at the stated step count. "Kept" is never written without the number of steps. |
| Revived | After a switch, final minority probability at least 0.5 (the registered rule). |
| Absorbed (toy) | A prompt's success stays below $10^{-3}$ over the last 20% of steps, among prompts that started at or above $10^{-2}$; measured on the 512 training prompts. No per-class held-out value is logged. |
| Seeds | The seed sets the training subset and the held-out set on every task, and on codes also the label tokens. Arms with the same seed and $m$ share the training subset (paired). |
| Replays | The plain-GRPO grader controls in suites P, L and B are bit-identical replays of the N6 runs: 3 independent plain-GRPO runs per skew. |
| Duplicates | Runs are counted as distinct trajectories. N5 has 35 distinct runs, not 45; N3 has 116 training runs, 25 of which reproduce N1/N2 runs; 6 of the 40 group-size runs (R6) and 6 of the 8 GCPO-style revival runs (R4) are earlier runs replayed; the 3 guided revival runs of G6 recur in suite L; 17 of the 35 N5 runs are copies of N1/N2 runs; 12 of the K baselines of suite O/K are copies. Run counts of the scorecard (Appendix B) are not summed. |
| Intervals | For 3 runs, Wilson 95% intervals are 0–0.56 for 0 of 3 and 0.44–1 for 3 of 3; for 6 of 6, 0.61–1. |

*Table A.2. What is measured and how runs are counted.*

<!-- src: K7; SOURCES Notation, sec. 1 facts, sec. 6 absorbed rule, sec. 8 header; CONFLICTS Decision A1 and justification, A2, A3, A13, A18, B15, B35; K8; R1 limits (0.5 rule); R4, R6, G6, O9, O13 limits; G1, G2 limits; F5 (BA definition of G9, G10); F6 (BA of the no-reference runs) -->

The probability rule is used because the end values are bimodal: no run ends in the gap between $1.6\cdot10^{-3}$ and 0.095, so the counts do not depend on where in that gap the line is drawn. The rule does not grade usefulness. A grader can be kept by it and still be close to chance, as the three no-reference runs show; BA is reported beside every grader count for that reason. One SGD run sits just above $10^{-3}$ while always answering " No"; the SGD cells are therefore described as a shallow collapse, with "Yes" between $6\cdot10^{-5}$ and $1.6\cdot10^{-3}$, and not as kept.

<!-- src: CONFLICTS Decision A1 and its justification (SGD wording); K8; G10 -->

Each cell has 3 seeds unless Table A.1 says otherwise, and the seed changes the training data, the test data and, on codes, the label tokens. Seed-to-seed spread therefore mixes data and optimisation, so we report per-seed values or ranges, not means with error bars. Replays and reproductions recur across suites; every count in this appendix is of distinct runs, and a run that appears in two suites is counted once. Toy results are on training prompts and are never called held-out.

<!-- src: SOURCES sec. 1 facts; CONFLICTS A3, A11, A13; sec. 8 header -->

## B. How much was predicted in advance?

**Question.** Which results were predicted in a committed pre-registration before the runs, and which claims about results did we correct afterwards?
**Short answer.** The scorecard lists 271 registered predictions in 37 suites; by the project's scoring 181 hold (one count is approximate), 74 fail and 16 are partial, uninformative or untestable. Every suite was registered before its first result except N1, committed 39 minutes after it (other suites carry the qualifications below); 34 claims about results were withdrawn or narrowed after the raw-file checks.
**Connects to:** §2 (measurement) and §4 (Conclusions 1–3).

<!-- src: SOURCES sec. 9 scorecard (totals summed from its rows; the v3g hold count is "about 6"); CONFLICTS B40, part B -->

| Suite | Question | Distinct runs | Predictions | Hold / fail | Pre-registered before results |
|---|---|---|---|---|---|
| Toy v3a | Does the majority share cause absorption at fixed geometry? | 17,279 | 5 | 3 / 1, 1 partial | yes |
| Toy v3b | Does initial drift predict absorbed prompts? | 5,280 | 6 | 4 / 2 | yes |
| Toy v3c | Do pass@$k$ rules protect the minority? | 1,920 | 4 | 3 / 1 | yes |
| Toy v3d | Who pushes whom; plateau or permanent | 1,760 | 11 | 6 / 3, 2 partial | yes |
| Toy v3e | Break-even majority share | 1,080 | 5 | 4 / 0, 1 partial | yes |
| Toy v3f | pass@$k$ at matched progress | 480 | 3 | 0 / 1, 2 partial | yes |
| Toy v3g | KL and group size as levers | 5,540 | 13 | about 6 / 3, 4 partial | yes |
| Toy v3h, v3i | Transformer environment and its levers | 2,369 | 9 | 5 / 2, 2 partial | yes |
| Toy v3j | Does wrong mass on junk answers protect? | 1,386 | 4 | 2 / 2 | yes |
| Toy v3k | Does a warm start prevent collapse? | 320 | 3 | 1 / 0, 2 partial | yes |
| Toy v3l | Late phase prompt by prompt | 120 | 5 | 2 / 3 | yes |
| Toy v3m | Permanent or plateau (exact flow) | 100 | 4 | 0 / 3, 1 uninformative | yes |
| Toy v3n | Do shared skills protect? | 320 | 4 | 2 / 1, 1 untestable | yes |
| Toy v3o, v3q | Confirmatory battery A1–A5 on fresh tasks | 10,880 | 5 | 5 / 0 | yes |
| Toy v3p | Collapsed reference; Adam epsilon | 1,060 | 4 | 3 / 1 | yes |
| Toy v3r | Ladder, one-knob table, pass@$k$ | 2,940 + 660 flows | 22 | 19 / 3 | yes |
| Fall model | Does the reduced model predict held-out runs? | reuses v3o | 6 | 5 / 1 | yes |
| C1 | Does GRPO lose GSM8K problems? | 21 | 3 | 1 / 2 (primary P4 fails) | yes; rule amended after runs |
| C2 | Does minority decline rise with majority share? | 52 | 1 primary | 0 / 1 (P5 fails) | yes; test amended |
| C10 | Sign of the majority's effect on the minority | 18 | 3 | 1 / 2 | yes (exploratory) |
| N1 | Collapse with invented codes? | 135 | 8 | 7 / 1 | **no: committed 39 min after the first result (disclosed)** |
| N2 | Do the toy's levers carry over? | 158 | 8 | 4 / 4 | yes |
| N3 | Is the codes collapse an artefact? | 116 | 10 | 5 / 5 | yes |
| N4 | Multiple choice with a skewed letter | 36 | 8 | 5 / 3 | yes |
| N5 | Does the first-step interaction predict collapse? | 35 | 5 | 5 / 0 | yes |
| N6 | Yes/No grader under skew | 45 | 9 | 7 / 2 | yes |
| R/D | Revival; prevent or delay | 77 | 12 | 9 / 3 | yes |
| O/K | Other optimisers; knowledge dose | 213 files | 12 | 9 / 3 | yes (pilot outcomes seen) |
| Muon | Does Muon collapse the minority? | 24 | 6 | 6 / 0 | yes (pilot outcomes seen) |
| G | Multiple-choice prevention and revival | 60 | 14 | 7 / 7 | yes |
| SGD, SGD2 | Speed-matched SGD on the grader | 21 | 4 | 2 / 2 | yes |
| L | One test per closest published method | 204 | 14 | 8 / 6 | yes |
| B | Grader at 1.5B | 21 | 6 | 5 / 1 | yes |
| P | Prevention from step 0 | 28 | 6 | 6 / 0 | yes |
| M | Dr. GRPO, batch baseline, entropy bonus: prevention and revival | 64 | 10 | 9 / 1 | yes |
| S | Cyber request filter trained with RL (0.5B, 1.5B) | 42 | 11 | 8 / 3 | yes |
| Q | Reverse KL; gradient clipping (grader, codes) | 30 | 8 | 7 / 1 | yes; its addendum (3 predictions) after Q's results, before its own runs |

*Table B.1. Registered predictions per suite, as scored by the project. Two predictions per LLM suite (one holding, one failing where a failure exists) were recomputed from the raw files and matched the scorer in every case. "Pre-registered before results" compares the first commit of the pre-registration with the earliest result file.*

<!-- src: SOURCES sec. 9 scorecard and its header -->

The scorecard has four limits. Several toy verdicts are counts with no registered pass rule and are marked partial. Identical runs recur across LLM suites, so the run column must not be summed. C1 and C2 had their test rules amended (C2's test was replaced after one excluded run had finished). Several suites were registered only 2–3 minutes before their first result, and for suites O/K and Muon pilot outcomes were seen before registration. For the confirmatory battery (v3o, v3q) the pre-registration commit is 26 s after the commit that adds the grid code, and the earliest result file is dated 17:11 that day; we write that its predictions were committed before any result existed, and the exact launch time is still unverified. N1 is the one suite registered after a result: its predictions were committed 39 minutes after its first result, which its summary discloses. Results that were not registered at all are marked where they appear: the pass@$k$ crossover (T6), the letter-corrected accuracy (M5), the multiple-choice threshold (O14), the starting-success bar (O8) and the two-prompt model (E7).

<!-- src: SOURCES sec. 9 limits on the scorecard; K4 limits; O1, O3 limits; CONFLICTS Decision A16, B40; T6, M5, O14, O8, E7 -->

| CONFLICTS row | Topic | What the report states | Kind | Row |
|---|---|---|---|---|
| B1 | Supervised training on the grader | Kept at $m=0.95$ and $0.99$, BA 0.80–0.96. The range first quoted was the "Yes" probability. Not run with the reference at $m=0.9$ | narrowed | G3 |
| B2 | $1/\sqrt{\text{count}}$ class weights | Keep 2 of 3 runs at $m=0.95$ and 0 of 3 at $0.99$; a blanket failure was claimed before | corrected | L4 |
| B3 | Revival by the five other switches | 1 of 27; the earlier count of 33 included 6 controls. 15 of the 27 are identical to the control | corrected count | R2 |
| B4 | Rules that give all-wrong groups a gradient | The 18 runs are prevention runs from the start: all fall and stay down. The revival test of that family is the sign advantage, 0 of 8 | relabelled | R3, R4 |
| B5 | Guided revival | 23 of 24 (R/D) and 8 of 8 (suite L) are not two results: 6 of the 8 are the same runs replayed | de-duplicated | R1, R4 |
| B6 | Group-size runs | 34 new runs and 6 replayed | de-duplicated | R6 |
| B7 | Base multiple-choice minority success | 0.599 / 0.626 / 0.594; the single value first quoted was raw accuracy on seed 0 | corrected | M1 |
| B8 | Letter-corrected base accuracy | 0.623 / 0.652 / 0.593; the single value first quoted was seed 0 | corrected | M5 |
| B9 | GSM8K held-out declines | 8–13 of 300 across both models | corrected range | B2 |
| B10 | Minority procedure in the two-procedure task | Rises in 15 of 16 runs, but the exception ends at 0.682 and the 16-prompt arm degrades in 3 of 3 runs, one to 0.000 | narrowed | B3 |
| B11 | Codes: where GRPO absorbs | Absorbs at $m\ge0.7$ (30 of 30); mixed at 0.6–0.65 | corrected | R8 |
| B12 | "A minority the model initially solves" | True for the grader (0.86) and multiple choice (0.60); false for codes (chance) | narrowed | R8, G11 |
| B13 | Which optimiser keeps the 90% grader | Not only Adam: SGD at lr $3\cdot10^{-6}$ to $3\cdot10^{-5}$ keeps it in 9 of 9 runs | withdrawn | G9 |
| B14 | End value of SGD at $m=0.95$ and $0.99$ | At lr $\le10^{-5}$ "Yes" ends at $5.6\cdot10^{-5}$ to $1.6\cdot10^{-3}$ (G10); at lr $10^{-4}$ it ends lower. SGD at lr $10^{-4}$ was run at $m=0.95$ only, where "Yes" ends at $1.8\cdot10^{-5}$ / $1.6\cdot10^{-6}$ / $3.5\cdot10^{-5}$ (BA 0.500); no lr $10^{-4}$ run exists at $0.99$ <!-- src: F5 --> | narrowed | G10, F5 |
| B15 | N5 run count | 35 distinct; 10 are duplicates | de-duplicated | O9 |
| B24 | Stuck multiple-choice questions | At $m=0.9$, 46–59% are pushed into the stuck state; at balanced letters 13–15% still are, so not all of it is the skew | narrowed | M6 |
| B25 | pass@$k$ crossover at $k=8$ | Cell median in 16 of 16 cells; 318 of 320 cell-tasks | narrowed | T6 |
| B26 | Uniform start at $m=0.7$ | Absorbs every minority prompt in 78 of 80 runs | corrected count | T4 |
| B27 | Transformer seeds | 20 of 20 seeds go the predicted way; 152 of 160 high-share runs absorbed; all 8 high-share runs absorbed in 12 of 20 seeds | narrowed | T5 |
| B28 | Reference resets in the toy | They ran, in batch T31; a project note had listed them as dropped | corrected | T7 |
| B29 | Converse of Proposition 1 | Only a first-step statement for $K=2$; necessity is unproved | narrowed | E4 |
| B30 | 20 warm-start steps at 95% skew | Enough on the grader (3 of 3); on codes 1 of 3, and 40 steps are needed | narrowed | O8 |
| B31 | Starting-success bar for protection | Post hoc and not supported out of sample; the report uses warm-start steps needed | withdrawn | O8 |
| B32 | Depth across optimisers | Lowest values span $5.8\cdot10^{-29}$ to $3.6\cdot10^{-5}$ | corrected range | O1 |
| B33 | Timing of gradient events | Spikes at steps 919 and 963; zero gradient from step 10–11 | corrected | O4, O7 |
| B34 | Late collapse on codes | 1 of 8 runs protected at the mark; the ninth collapsed early | corrected count | O6 |
| B35 | Run counts of N3 and O/K | N3: 116 training runs, 25 of them reproductions; 12 of the K baselines are copies | corrected count | O13 |
| B36 | Multiple-choice threshold prediction | Registered after the N4 results: post hoc | relabelled | O14 |
| B37 | "None recovers" across optimisers | True at the tested rates; at Adam lr $10^{-7}$ and $3\cdot10^{-8}$, 1 of 3 seeds is kept at $m=0.8$ | narrowed | O1 |
| B38 | KL penalties on GSM8K | Reduce held-out declines from 14–26 to 0–4 and remove all lost problems, at a cost in success; 3 of 18 completed KL runs broke | narrowed | K1, K2 |
| B39 | Majority-only training | Raises the minority in 6 of 6 runs; sizes range from +0.11 to +0.34 | narrowed | K3 |
| B40 | Timing of pre-registrations | False for N1: committed 39 minutes after its first result, disclosed in its summary | corrected | scorecard |
| B41 | What the grader judges | With the reference answer it checks whether the solution's final number equals the given answer | narrowed | K7 |
| B42 | Score of suite O/K | 9 of 12 registered predictions hold; a thirteenth was post hoc | corrected | scorecard, O14 |

*Table B.2. Claims we withdrew or narrowed. Each row is a CONFLICTS part B correction of a claim about our results; rows B16–B23, which correct statements about the literature, are applied in Table 2 of the main text and Table I.2.*

<!-- src: CONFLICTS part B ("Correct wording" and "Truth" columns only); rows as named -->

Most corrections narrow a count or a range; two withdraw a claim outright (B13, B31). The direction is almost always toward a weaker statement: duplicated runs removed (B5, B6, B15, B35), exceptions stated (B10, B26, B27, B34, B37) and post hoc results relabelled (B31, B36, B42). One correction widens a result: on codes GRPO absorbs from $m=0.7$, not only from $0.8$ (B11).

<!-- src: CONFLICTS part B rows as named; R8 -->

## C. Is the toy result specific to one configuration?

**Question.** Does the toy's skew effect depend on the architecture, the feature correlation, the optimiser or the update, and does it survive the obvious controls?
**Short answer.** No configuration in the tested grid removes it: the absorbed share is higher at $m=0.9$ than at $m=1/3$ on 20 of 20 fresh tasks in each of the 16 cells. Supervised training absorbs no prompt in 320 runs, forward KL to the start prevents absorption in 480 of 480 runs, and the 2-layer transformer goes the same way in 20 of 20 seeds.
**Connects to:** §4, Conclusion 1.

<!-- src: T1, T2, T3, T5 -->

| Cell | Policy | Correlation | Optimiser | Update | Tasks with a higher absorbed share at $m=0.9$ than at $m=1/3$ | Absorbed share at $m=0.9$ | Absorbed share at $m=1/3$ |
|---|---|---|---|---|---|---|---|
| 1 | linear | 0.5 | SGD | sampled | 20 of 20 | 0.767 (0.327–0.992) | 0.0125 (0–0.117) |
| 2 | linear | 0.5 | SGD | exact | 20 of 20 | 0.777 (0.321–0.992) | 0.0064 (0–0.065) |
| 3 | linear | 0.5 | Adam | sampled | 20 of 20 | 0.413 (0.014–0.849) | 0 (0–0) |
| 4 | linear | 0.5 | Adam | exact | 20 of 20 | 0.371 (0.020–0.852) | 0.00002 (0–0.0005) |
| 5 | linear | 0.9 | SGD | sampled | 20 of 20 | 0.993 (0.967–1.000) | 0.0389 (0–0.252) |
| 6 | linear | 0.9 | SGD | exact | 20 of 20 | 0.993 (0.964–1.000) | 0.0001 (0–0.0010) |
| 7 | linear | 0.9 | Adam | sampled | 20 of 20 | 0.770 (0.711–0.830) | 0 (0–0) |
| 8 | linear | 0.9 | Adam | exact | 20 of 20 | 0.775 (0.714–0.830) | 0 (0–0) |
| 9 | MLP | 0.5 | SGD | sampled | 20 of 20 | 0.969 (0.878–1.000) | 0.0004 (0–0.0028) |
| 10 | MLP | 0.5 | SGD | exact | 20 of 20 | 0.974 (0.891–1.000) | 0.0379 (0–0.168) |
| 11 | MLP | 0.5 | Adam | sampled | 20 of 20 | 0.906 (0.561–1.000) | 0.0006 (0–0.0066) |
| 12 | MLP | 0.5 | Adam | exact | 20 of 20 | 0.701 (0.400–1.000) | 0.0017 (0–0.014) |
| 13 | MLP | 0.9 | SGD | sampled | 20 of 20 | 1.000 (1.000–1.000) | 0.0010 (0–0.021) |
| 14 | MLP | 0.9 | SGD | exact | 20 of 20 | 1.000 (1.000–1.000) | 0.0453 (0–0.202) |
| 15 | MLP | 0.9 | Adam | sampled | 20 of 20 | 1.000 (1.000–1.000) | 0.0052 (0–0.098) |
| 16 | MLP | 0.9 | Adam | exact | 20 of 20 | 0.974 (0.786–1.000) | 0.0093 (0–0.088) |
| All | | | | | 20 of 20 in 16 of 16; $p=9.5\cdot10^{-7}$ (Holm $4.8\cdot10^{-6}$) | 0.37–1.00 | at most 0.045 |

*Table C.1. Registered test A1, by cell. Each task's absorbed share is averaged over the cell's step sizes; the table gives the mean over the 20 tasks and, in brackets, the range over tasks. The "All" row gives the range of the cell means.*

<!-- src: T1; SOURCES sec. 6 v3o A1 row; F1 (per-cell shares and per-cell task counts) -->

| Test | Setting | Result | Limits |
|---|---|---|---|
| Supervised arm (T2) | v3o, same prompts and labels, cross-entropy | 0 of 320 runs absorb a prompt. Median final minority success at $m=0.9$ in the four architecture × correlation cells: 0.866, 0.754, 0.9995, 0.152 (0.754 is the linear cell at correlation 0.9, 0.152 the MLP cell at correlation 0.9) | One setting, not matched in training time to the RL arms; barely learns in the MLP cell at correlation 0.9 |
| Forward KL to the start (T3, registered A2) | v3o | 480 of 480 forward-KL runs have no minority prompt absorbed; 160 of 160 runs without it are fully absorbed | |
| Balanced warm start (T4, registered A5) | v3o, $m=0.7$ | Warm start leaves 0.0003–0.022 of minority prompts absorbed; the uniform start absorbs every minority prompt in 78 of 80 runs | Not 80 of 80 |
| Transformer (T5, registered A4) | v3q, 2-layer transformer | Absorbed share higher at high majority share than at balance in 20 of 20 seeds; 152 of 160 high-share runs absorbed; 5 of 80 balanced runs absorbed | All 8 high-share runs are absorbed in only 12 of 20 seeds; 440 runs against 480 registered |

*Table C.2. Controls and a third architecture.*

<!-- src: T2, T3, T4, T5 (incl. limits); CONFLICTS B26, B27 -->

The direction of the effect does not change across any factor of the grid: architecture, correlation, optimiser and update. The test is one of five registered tests that form one Holm family, with no single primary test, and its predictions were committed before any result existed (Appendix B). The magnitude does change: at $m=0.9$ the absorbed share ranges from 0.37 to 1.00 across cell means; single tasks go as low as 0.014 at $m=0.9$ (F1). All of these numbers are on training prompts.

<!-- src: T1 (incl. limits); CONFLICTS Decision A16, A13 -->

The controls isolate the update rule. With the same prompts and labels, cross-entropy absorbs nothing, but that arm uses one setting and barely learns in one cell, so it shows the absence of absorption, not equal learning. Forward KL and a balanced warm start each prevent absorption. The warm start is not complete: it leaves 0.0003–0.022 of minority prompts absorbed, and its uniform-start comparison absorbs every minority prompt in 78 of 80 runs, not 80 of 80. The transformer reproduces the direction in every seed, but complete absorption of all high-share runs holds in 12 of 20 seeds, and 40 of the 480 registered runs are missing.

<!-- src: T2, T3, T4, T5 (incl. limits); CONFLICTS Decision A14 -->

## D. What does the per-prompt theory get right?

**Question.** Which hypotheses of the per-prompt theory, in which each prompt's expected update is scaled by its own advantage gap $W(p_x)$, hold when prompts share parameters?
**Short answer.** Of the six milestone hypotheses and parts listed, three hold (H1 on group medians, H2, and H3 part 1 with 0 of 2,268 tabular runs decreasing), two fail (H3 part 3, H4(b)) and one is weak (H5).
**Connects to:** §3 (Related work as special cases) and the identity $\mathbb E[\hat g_x]=W(p_x)\nabla_\theta p_x$ of §2.

<!-- src: T9 -->

| Hypothesis | What it tests | Verdict | Numbers | Limits |
|---|---|---|---|---|
| H1 | The identity $\mathbb E[\hat g_x]=W(p_x)\nabla_\theta p_x$ (gradient check) | holds on group medians | median relative error over Monte Carlo error 0.971–0.990; smallest cosine 0.989; share of $z$ above 3: 0.0025 | T9 states it on group medians, not per run: the per-run criterion fails in 174 of 414 runs. The rescaling half was never run |
| H2 | Whether group size moves GRPO's surrogate from $p$ toward $2\arcsin\sqrt p$ | holds | $\lambda=0.0004$, 0.013, 0.208, 0.633 at $G=2,4,16,64$ (exact 0, 0.014, 0.207, 0.635), where $\lambda$ is the fitted weight on the $2\arcsin\sqrt p$ term of the surrogate ($\lambda=0$: the surrogate is $p$) | Two project files give different values of $\lambda$ for H2: `analysis/FINAL_RESULTS.md` gives 0, 0.23, 0.63, 0.89, which the raw runs do not reproduce; `docs/EXPERIMENTS.md` agrees with them |
| H3, part 1 | Tabular parameters: no prompt's success decreases | holds | 0 of 2,268 tabular runs decrease | |
| H3, part 3 | A registered prediction of how far absorption levels shift under sharing | fails | off by up to 4.69 decades | |
| H4(b) | A registered scaling of the KL stability threshold with the step size and the KL strength | fails | slopes 0.40 and 0.79 against a registered 0.8–1.2 | |
| H5 | Group size at a fixed budget, and escape from a low starting success | weak | best $G$ 32, 16, 4, 2 as the starting success rises (smallest $G$ among ties); ties span many $G$ | Depends on tie-breaking; tabular only. A later batch finds best $G=2$ everywhere |

*Table D.1. Milestone hypotheses. The topics of the hypotheses are taken from the section titles of `analysis/base/FINDINGS.md`; the verdicts and numbers are from SOURCES T9, and those of H1, H2 and H5 from SOURCES_toy2 H1, H2, H5.*

<!-- src: T9 (verdicts, numbers, limits); SOURCES_toy2 H1, H2, H5 (deciding numbers, lambda and its definition, limits); hypothesis topics from the section headings of analysis/base/FINDINGS.md (no numbers taken) -->

The per-prompt theory is right where prompts do not interact. Its single-prompt identity holds (H1), and with tabular parameters no prompt's success decreases in 2,268 runs (H3 part 1). That is the special case of Proposition 1 in which every cross-prompt inner product is zero, and the setting of the analyses in Table 2 that remove parameter sharing (Mroueh; Huang et al.). The H1 verdict holds on group medians only, and the $\lambda$ values behind H2 differ between two project files.

<!-- src: T9 (incl. limits); E3; P4, P16; main text Table 2 -->

It fails where sharing sets the outcome. The size of the absorbed level (H3 part 3) and the scaling of the KL threshold (H4(b)) are quantitative predictions made one prompt at a time, and both miss. This is the gap that the interference kernel $\kappa$ of §2 and the two-prompt model of §5 address: the outcome depends on how prompts push each other, not only on each prompt's own weight $W(p_x)$. H5 is reported as weak and carries no conclusion in the main text.

<!-- src: T9; P7; E1–E5 -->

## E. Is the LLM result specific to the grader?

**Question.** Does the LLM collapse need the grader's Yes/No format, its reference answer, or a minority class that the model already solves?
**Short answer.** No: with invented label tokens GRPO absorbs the minority in 30 of 30 distinct codes runs at $m\ge0.7$, and survives a smaller step, swapped tokens and three labels. On multiple choice GRPO lowers held-out minority success from 0.594–0.626 to 0.172–0.317 without collapsing it, and without the reference answer no method trains a working grader.
**Connects to:** §4, Conclusions 2 and 3.

<!-- src: R8, O13, M1, M2, K8 -->

| Task | Arm | Result | Numbers | Row | Limits |
|---|---|---|---|---|---|
| Codes | plain GRPO, $m\ge0.7$ | absorbed in 30 of 30 distinct runs | end $1.4\cdot10^{-8}$ to $2.4\cdot10^{-6}$ | R8 | The minority starts at chance (0.26–0.60), so it is not initially solved |
| Codes | supervised, $m=0.8$ and $0.95$ | absorbed in 0 of 18 | end 0.998–1.000 | R8 | Not run at $m=0.9$ or $0.99$ |
| Codes, N1 | GRPO and the exact update, $m=0.8$ and $0.95$, three overlap levels | absorbed in 54 of 54; supervised 0 of 36; nothing absorbed at $m=0.5$ | | O11 | N1 was registered 39 minutes after its first result |
| Codes, N3 | exact SGD at lr $10^{-5}$ and $10^{-6}$; swapped label tokens; three labels | collapsed in 6 of 6; 3 of 3; 9 of 9 | 82 falls, of which 11 recover; supervised dips to $4.7\cdot10^{-4}$–$6.3\cdot10^{-3}$ and ends at 1.0 | O13 | 116 training runs; 25 reproduce N1/N2 runs |
| Grader without the reference | base model | at chance | BA 0.527 / 0.540 / 0.537 | K8 | |
| Grader without the reference | GRPO, $m=0.9$ | collapsed, 3 of 3 | | K8, O2 | |
| Grader without the reference | supervised, $m=0.9$ | weak | "Yes" 0.158 / 0.111 / 0.222; BA 0.557 / 0.547 / 0.595 | K8, G3 | Supervised with the reference was not run at $m=0.9$ |
| Grader without the reference | class weights $\alpha=1$, $m=0.9$ | weak | BA 0.660 / 0.652 / 0.547 | K8 | |

*Table E.1. Invented codes and the grader without its reference answer.*

<!-- src: R8, O11, O13, K8, O2, G3 (incl. limits); scorecard N1 -->

| Quantity at $m=0.9$ | Base model | GRPO | Supervised | Row |
|---|---|---|---|---|
| Held-out minority success | 0.599 / 0.626 / 0.594 | 0.216 / 0.317 / 0.172 | 0.415 / 0.449 / 0.420 | M1, M2, M3 |
| Share of the 100 minority training questions stuck at the end | | 0.55 / 0.50 / 0.62 | 0 | M2, M3 |
| Share of minority training questions pushed into the stuck state | | 0.52 / 0.46 / 0.59 | 0 | M6 |
| Letter-corrected accuracy (**post hoc**, fitted on the test set) | 0.623 / 0.652 / 0.593 | 0.352 / 0.430 / 0.317 | 0.465 / 0.487 / 0.490 | M5 |
| Starting success at which half of minority training questions end stuck, at $m=0.5$ / $0.7$ / $0.9$ (**post hoc**) | 0.122 / 0.355 / 0.877 | | | O14 |

*Table E.2. Multiple choice (ARC, $K=4$, 200 test questions).*

<!-- src: M1, M2, M3, M5, M6, O14 (incl. limits) -->

The codes task removes the grader's format, its tokens and its prior: the labels are invented and the minority starts at chance. GRPO still absorbs it at every $m\ge0.7$, under the exact update, with a smaller step, with swapped tokens and with three labels, while supervised training on the same labels keeps it. Because the codes minority is not initially solved, codes show that the collapse does not need a solved class, not that a solved class is lost; the grader (start "Yes" 0.86) shows the second. Without the reference answer the grader is at chance and no method trains it, so that variant is closer to the codes than to a working verifier. N1 was registered after its first result, and 25 of the N3 runs reproduce earlier runs.

<!-- src: R8, O11, O13, K8, G11 (incl. limits); CONFLICTS B12, A17 -->

Multiple choice shows a partial loss, not a collapse: GRPO lowers held-out minority success by about half and leaves half of the minority training questions stuck, while supervised training lowers success less and leaves none stuck. Not all of the stuck share comes from the skew: at balanced letters ($m=0.25$) GRPO still leaves 13–15% stuck. The letter-corrected accuracy and the threshold of O14 are post hoc (the threshold was registered 3 h 40 min after the N4 results), and the held-out numbers rest on 200 test questions.

<!-- src: M1–M3, M5, M6, O14 (incl. limits); CONFLICTS B24, B36 -->

## F. Is it specific to the optimiser or the group size?

**Question.** Does the collapse depend on Adam, on the step size, or on the group size $G$?
**Short answer.** On codes at $m=0.8$ and $0.95$ five optimisers absorb the minority in 60 of 60 runs and Muon in 12 of 12, and group sizes 4 to 32 collapse in 40 of 40 runs. On the 90% grader the step size, not the optimiser family, separates kept from collapsed. "None recovers" holds at the tested step sizes only.
**Connects to:** §4, Conclusions 2 and 3.

<!-- src: O1, O2, O3, R6 -->

| Optimiser or $G$ | Task, $m$ | Outcome | Lowest or end value | Row | Limits |
|---|---|---|---|---|---|
| SGD | codes, 0.8 and 0.95 | absorbed; no recovery in 3,000 steps | lowest $3.8\cdot10^{-7}$ to $8.1\cdot10^{-6}$ | O1 | 60 of 60 over the five rows. Learning rates set from a pilot whose collapse was seen before registration |
| momentum SGD | codes, 0.8 and 0.95 | same | $5.8\cdot10^{-10}$ to $1.2\cdot10^{-5}$ | O1 | |
| Adam | codes, 0.8 and 0.95 | same | $4.7\cdot10^{-8}$ to $6.7\cdot10^{-6}$ | O1 | At Adam lr $10^{-7}$ and $3\cdot10^{-8}$, 1 of 3 seeds is kept at $m=0.8$ |
| Adam, eps $10^{-3}$ | codes, 0.8 and 0.95 | same | $7.7\cdot10^{-7}$ to $3.6\cdot10^{-5}$ | O1 | |
| Lion | codes, 0.8 and 0.95 | same | $5.8\cdot10^{-29}$ to $1.9\cdot10^{-23}$ | O1 | |
| Muon | codes | absorbed, 12 of 12 | $1.3\cdot10^{-18}$ to $1.1\cdot10^{-10}$ | O3 | Pilot runs are the first steps of registered runs |
| Muon | grader 0.95 / 0.9 | absorbed, 6 of 6 / 5 of 6 | $3.5\cdot10^{-13}$ to $7.2\cdot10^{-9}$ | O3 | |
| Adam, lr $10^{-6}$ | grader 0.9 | kept, 3 of 3 (500 steps) | BA 0.992 / 0.982 / 0.893 | O2, G1 | 1 of 9 seeds collapses by step 1,000 in 3,000-step runs (Appendix J) |
| Adam, eps $10^{-3}$ | grader 0.9 | kept, 2 of 3 | | O2 | |
| SGD, lr $3\cdot10^{-6}$ to $3\cdot10^{-5}$ | grader 0.9 | kept, 9 of 9 | BA 0.927–0.968 | G9, O2, F5 | BA as the share of the 400 held-out items above 0.5, recomputed (the mean-probability definition of A18 gives 0.933–0.965) |
| SGD, lr $10^{-4}$ | grader 0.9 | collapsed, 3 of 3 | "Yes" $4.5\cdot10^{-6}$ / $9.9\cdot10^{-6}$ / $1.3\cdot10^{-4}$ | G9, O2 | |
| momentum SGD, lr $10^{-5}$ | grader 0.9 | collapsed, 3 of 3 | | O2 | |
| Lion | grader 0.9 | collapsed, 3 of 3 | $3\cdot10^{-19}$ | O2 | |
| SGD, lr $\le10^{-5}$ | grader 0.95 and 0.99 | shallow collapse: BA 0.50, always " No" | "Yes" $5.6\cdot10^{-5}$ to $1.6\cdot10^{-3}$, 2–4 orders of magnitude above Adam | G10 | One run ends at $1.6\cdot10^{-3}$, above the $10^{-3}$ rule (Appendix A) |
| $G=4$ to 32 | codes | collapsed, 40 of 40 | end $2.9\cdot10^{-10}$ to $7.7\cdot10^{-6}$ | R6 | 6 of the 40 are earlier runs replayed |
| $G=2$, 4, 8, 16, 64 | toy v3g, exact update, $m\ge0.53$ | at least half of the minority absorbed in 117 / 126 / 127 / 127 / 125 of 160 task-cells | | V6, F12 | Training prompts; linear and MLP, correlation 0.5 and 0.9, 10 tasks, $K=3$ |

*Table F.1. Optimisers and group size.*

<!-- src: O1, O2, O3, G1, G9, G10, R6 (incl. limits); CONFLICTS Decision A1, A18, B13, B32, B37; F5 (BA definition of the SGD rows); SOURCES_toy2 V6 and F12 (toy group size) -->

| Run | Gradient | Minority probability | Row | Limits |
|---|---|---|---|---|
| Grader, $m=0.95$, plain GRPO, Adam | exactly zero from step 10–11 | "Yes" 0.022–0.087 at the last non-zero step, then $1.5\cdot10^{-7}$ to $7.5\cdot10^{-7}$ with no gradient, most of the fall in one step | O4 | The fall after step 10–11 is carried by Adam's momentum |
| Codes, $m=0.95$, plain GRPO, Adam | exactly zero from step 10–11 | $5\cdot10^{-5}$ to $2\cdot10^{-4}$ at step 10, then about $10^{-7}$ | O4 | same |
| Muon, after the gradient is zero | zero | drifts up ($5.6\cdot10^{-18}$ to $1.0\cdot10^{-9}$ in one run) without recovering | O3 | |

*Table F.2. Zero gradient after the collapse.*

<!-- src: O4, O3 (incl. limits); CONFLICTS B33 -->

No optimiser family is needed for the collapse. On codes all six absorb the minority, and on the 90% grader SGD is kept at small steps and collapses at lr $10^{-4}$, so the step size decides. The depth varies by many orders of magnitude, from $10^{-7}$–$10^{-5}$ for SGD to $10^{-29}$–$10^{-23}$ for Lion, but the outcome class does not. Two limits apply. The learning rates were set from a pilot whose collapse was seen before registration, and at smaller Adam steps ($10^{-7}$, $3\cdot10^{-8}$) 1 of 3 seeds is kept at $m=0.8$, so "none recovers" holds at the tested rates only. A larger group does not help on codes either, nor in the toy, where group sizes 2 to 64 absorb at least half of the minority in 117–127 of 160 task-cells (V6); this matches Fan et al.'s finding that increasing $G$ delays the collapse but does not prevent it (P9).

<!-- src: O1, O2, O3, G9, G10, R6 (incl. limits); P9; CONFLICTS B22, B37; SOURCES_toy2 V6 -->

Table F.2 explains why no optimiser recovers. With binary rewards, a group whose responses all have the same reward contributes no gradient (§2). From step 10–11 the gradient of the collapsed runs is exactly zero, so every group is of that kind. The minority's further fall, from a few percent to about $10^{-7}$ on the grader, happens with no gradient at all and is carried by Adam's momentum. Once the gradient is zero, only a change that pushes the correct answer without a sampled correct response can move the minority. This is the revival rule of §6, and it is consistent with 15 of the 27 failed switches (R2) being byte-identical to their control.

<!-- src: O4 (incl. limits), O3, R2; main text §2 (zero-std groups), §6; interpretation, not a measurement -->

## G. Proofs and checks of the two-prompt model

**Question.** What exactly is proved about the two-prompt model, what is only simulated, and how do its rules fare in the toy and the LLM?
**Short answer.** Three statements are proved: the first-step rule $R>1$ (to first order), Proposition 1 (non-negative interactions suffice), and the persistence threshold $\gamma>\alpha_A/\alpha_B$ for the tail approximation; finite steps and sampling are simulated only, and necessity is unproved. The first-step rule gives the sign of the first step in 1,080 of 1,080 toy runs but does not predict outcomes: $R>1$ in all 35 distinct LLM runs, including the 18 that end protected.
**Connects to:** §5, Conclusions 4, 5 and 6.

<!-- src: E2, E3, E4, E5, E6, T8, O9 -->

### G.1 Setting

We use the setting of §5. $K=2$; majority prompts have features $\mathbf a=(1,0)$, correct answer 0 and share $m$; minority prompts have $\mathbf b=(\gamma,\tfrac12)$, correct answer 1 and share $1-m$. Write $|\mathbf b|^2=\gamma^2+\tfrac14$ and $|\mathbf b_\perp|^2=|\mathbf b|^2-\gamma^2=\tfrac14$ for the squared norm of the part of $\mathbf b$ orthogonal to $\mathbf a$. With $w=\Theta_{0,:}-\Theta_{1,:}$, $u=w\cdot\mathbf a$, $s=-w\cdot\mathbf b$, $p_A=\sigma(u)$, $p_B=\sigma(s)$ and $h(z)=W(\sigma(z))\sigma(z)\sigma(-z)$, the expected update without KL is

$$\dot u=m\,h(u)-(1-m)\,h(s)\,\gamma,\qquad \dot s=-m\,h(u)\,\gamma+(1-m)\,h(s)\,|\mathbf b|^2 .$$

These follow from $\dot w=\sum_x q_xW(p_x)\nabla_w p_x$ with $\nabla_w p_A=\sigma'(u)\,\mathbf a$, $\nabla_w p_B=-\sigma'(s)\,\mathbf b$ and $\sigma'(z)=\sigma(z)\sigma(-z)$, up to a constant rescaling of time.

<!-- src: E1; minimal_example.md "Setting" -->

### G.2 The first-step condition

*Statement.* If $W(\tfrac12)>0$, the minority's success starts to fall at $\Theta=0$ exactly when $R=\gamma m/\big((1-m)|\mathbf b|^2\big)>1$, and $R$ is the same for every reward rule.

<!-- src: E2 -->

*Proof.* At $\Theta=0$, $u=s=0$ and $h(u)=h(s)=h(0)=W(\tfrac12)/4>0$. Then $\dot s=h(0)\big[(1-m)|\mathbf b|^2-m\gamma\big]$. Since $\dot p_B=\sigma'(s)\dot s$ with $\sigma'>0$, $\dot p_B<0$ exactly when $m\gamma>(1-m)|\mathbf b|^2$, that is $R>1$. The factor $W(\tfrac12)$ cancels, so $R$ does not depend on the rule. $\square$

<!-- src: E2; minimal_example.md sec. 2 (proof of the first-step identity) -->

The statement is about the derivative at the start ("first order"); for a finite step it holds up to a term of second order in the step size. In kernel form, $\kappa(B,A)=\langle\nabla_wp_B,\nabla_wp_A\rangle=-\gamma/16$ and $\kappa(B,B)=|\mathbf b|^2/16$ at the start, so $\dot p_B\propto m\,\kappa(B,A)+(1-m)\,\kappa(B,B)$ and $R=c\,m/(1-m)$ with $c=|\kappa(B,A)|/\kappa(B,B)=\gamma/|\mathbf b|^2$, the ratio of the minority's interaction with the majority to its interaction with itself. This is the form $R=c\,m/(1-m)$ in which the rule is tested in the toy (T8).

<!-- src: E2; minimal_example.md sec. 2 (proof of the first-step identity; c = k_BA/k_BB); T8 -->

### G.3 Proposition 1 and the class-label remark

Proposition 1 (§5) states that for a softmax-linear policy $\pi_\theta(y\mid x)\propto\exp(\theta\cdot\phi(x,y))$ with any $K$ and $d(x,y)=\phi(x,y^\star_x)-\phi(x,y)$, non-negative cross-prompt inner products $\langle d(x,y),d(x',y')\rangle\ge0$ make every $p_x$ non-decreasing along $\dot\theta=\sum_{x'}q_{x'}W(p_{x'})\nabla p_{x'}$ with $W\ge0$. The proof is in §5: $\nabla p_x=p_x\sum_y\pi(y\mid x)d(x,y)$, so each $\kappa(x,x')$ is a non-negative combination of the inner products, and $\dot p_x=\sum_{x'}q_{x'}W(p_{x'})\kappa(x,x')\ge0$.

<!-- src: E3; main text §5 Proposition 1 -->

*Class-label features.* Let $\phi(x,y)=e_y\otimes\psi(x)$ and let $c,c'$ be the correct classes of $x,x'$. Then $\langle d(x,y),d(x',y')\rangle=\langle e_c-e_y,e_{c'}-e_{y'}\rangle\,\langle\psi(x),\psi(x')\rangle$, and for wrong answers $y\ne c$, $y'\ne c'$ the first factor is $[c=c']-[c=y']-[y=c']+[y=y']$:

- same class ($c=c'$): $1+[y=y']$, that is 2, or 1 when $K\ge3$ and $y\ne y'$;
- different classes, $K=2$: $y=c'$ and $y'=c$, so the factor is $-2$;
- different classes, $K\ge3$: $-2$, $-1$ or $1$, and also $0$ when $K\ge4$.

So the condition needs non-negative feature inner products within a class and, across classes, non-positive ones for $K=2$ and zero ones for $K\ge3$, since the factor then takes both signs. In the two-prompt model the classes differ and $K=2$, so the condition reads $\gamma=\langle\mathbf a,\mathbf b\rangle\le0$. Tabular parameters, $\phi(x,y)=e_x\otimes e_y$, make every cross-prompt inner product zero, so they satisfy it with equality; this is the case in which the milestone found no decrease in 2,268 runs (Appendix D).

<!-- src: E3; minimal_example.md sec. 1 ("The class-label toy", "Tabular parameters"; the factor values rechecked by hand); T9 -->

*The first-step converse for $K=2$.* For $K=2$, $\nabla p_x=p_x(1-p_x)\,d_x$ with $d_x$ the single difference vector, so at the uniform start $\nabla p_x=d_x/4$. For two prompt kinds with shares $q_x$ and $q_{x'}$, $\dot p_x=\tfrac{W(1/2)}{16}\big[q_x|d_x|^2+q_{x'}\langle d_x,d_{x'}\rangle\big]$. If $\langle d_x,d_{x'}\rangle<0$, prompt $x$ falls at the first step as soon as $q_{x'}/q_x>|d_x|^2/|\langle d_x,d_{x'}\rangle|$; in the model this is $R>1$. A violated condition plus enough skew therefore gives a first-step fall. Nothing here shows that the fall persists, and nothing covers $K\ge3$: necessity in general is unproved.

<!-- src: E4; minimal_example.md sec. 1 ("The K = 2 converse"); CONFLICTS B29 -->

### G.4 The persistence threshold

*Tail weights.* On the collapsed branch $u\to\infty$ and $v=-s\to\infty$. Write $h(u)\approx C_Ae^{-\alpha_Au}$ for the majority and $h(s)=h(-v)\approx C_Be^{-\alpha_Bv}$ for the minority, with constants $C_A,C_B>0$. The exponents follow from $h=W\sigma'$ and $\sigma'(z)\approx e^{-|z|}$:

- REINFORCE ($W=1$): $\alpha_A=\alpha_B=1$.
- GRPO at finite $G$: as $p\to0$ or $p\to1$, a group with mixed rewards almost surely has one odd response, and $W$ tends to a positive constant; so $\alpha_A=\alpha_B=1$.
- Unbiased pass@$k$, $W\propto(1-p)^{k-1}$: the majority has $h\approx(1-p_A)^k\approx e^{-ku}$, so $\alpha_A=k$; the minority has $W\to1$ and $\alpha_B=1$.
- Supervised training, $W=1/p$: $h=1-p$, so $\alpha_A=1$ and $h(s)\to1$ for the minority, $\alpha_B=0$.

<!-- src: E5; main text §5 Conclusion 6 (exponents); minimal_example.md sec. 4 ("Tail weights"); W values: main text §2 -->

*The tail system.* Put $X=e^{\alpha_Au}$ and $Y=e^{\alpha_Bv}$, so $h(u)\approx C_A/X$ and $h(s)\approx C_B/Y$. Substituting into the flow of G.1 (with $|\mathbf a|^2=1$) gives

$$\dot X=\alpha_A\Big[mC_A-(1-m)C_B\,\gamma\,\frac XY\Big],\qquad \dot Y=\alpha_B\Big[mC_A\,\gamma\,\frac YX-(1-m)C_B|\mathbf b|^2\Big].$$

The right-hand sides are homogeneous of degree 0, so there are self-similar solutions $X=\xi^*t$, $Y=\zeta^*t$. Writing $\rho=Y/X$ and solving the two equations gives

$$\zeta^*=\frac{\alpha_B(1-m)C_B|\mathbf b_\perp|^2}{\alpha_B\gamma/\alpha_A-1},\qquad \xi^*=\frac{\alpha_A\alpha_B\,mC_A|\mathbf b_\perp|^2}{\alpha_B|\mathbf b|^2-\alpha_A\gamma},\qquad \rho^*=\frac{\zeta^*}{\xi^*}=\frac{(1-m)C_B(\alpha_B|\mathbf b|^2-\alpha_A\gamma)}{mC_A(\alpha_B\gamma-\alpha_A)} .$$

$\zeta^*>0$ exactly when $\gamma>\alpha_A/\alpha_B$. Then $\alpha_B\gamma^2>\alpha_A\gamma$, so $\alpha_B|\mathbf b|^2>\alpha_A\gamma$ and $\xi^*>0$ as well. A growing self-similar (collapsed) solution therefore exists exactly when $\gamma>\alpha_A/\alpha_B$.

<!-- src: E5; minimal_example.md sec. 4 ("The tail system"; zeta*, xi* rederived) -->

*The ratio equation.* Differentiating $\rho=Y/X$,

$$\dot\rho=\frac{c_1\rho-c_0}{X},\qquad c_1=mC_A(\alpha_B\gamma-\alpha_A),\quad c_0=(1-m)C_B(\alpha_B|\mathbf b|^2-\alpha_A\gamma),$$

which is linear in $\rho$ and vanishes at $\rho^*=c_0/c_1$. For $\gamma\ge0$, $\dot X\le\alpha_AmC_A$, so $X(t)\le X(0)+\alpha_AmC_At$ and $\int^\infty dt/X=\infty$ on any trajectory.

<!-- src: E5; minimal_example.md sec. 4 (ratio equation, rederived) -->

*Lemma (tail system).* Let $\gamma>0$, and read the tail system above as an equation for $X,Y>0$. Write $\rho_0=(1-m)C_B\gamma/(mC_A)$ and $\rho_1=(1-m)C_B|\mathbf b|^2/(mC_A\gamma)$, so that $\dot X<0$ exactly when $\rho<\rho_0$, $\dot Y<0$ exactly when $\rho<\rho_1$, and $\rho_1/\rho_0=|\mathbf b|^2/\gamma^2>1$.

- (i) If $\alpha_B>0$ and $\gamma>\alpha_A/\alpha_B$, then $c_1>0$ and the ray $\rho=\rho^*$ is invariant. Along trajectories with $\rho>\rho^*$, $\rho\to\infty$ and the minority stays down with $p_B\propto t^{-\gamma/\alpha_A}$; along trajectories with $\rho<\rho^*$, $\rho$ falls below $\rho_1$ and then below $\rho_0$ in finite time, after which $Y$ and $X$ both decrease and the trajectory leaves the tail.

- (ii) If $\alpha_B>0$ and $\gamma\le\alpha_A/\alpha_B$, no trajectory of the tail system has $X,Y\to\infty$: on every trajectory defined for all $t$, $X$ and $Y$ eventually both decrease. The tail system therefore has no collapsed branch. The statement is asymptotic and gives no time scale.

- (iii) If $\alpha_B=0$, no trajectory has $u\to\infty$ and $v\to\infty$, for any $\gamma$, because along such a trajectory $\dot v\to-(1-m)C_B|\mathbf b|^2<0$.

<!-- src: E5 (status: proved for the tail approximation of the flow); F11 (parts (i)-(iii) checked symbolically) -->

*Proof.* (i) $\dot\rho=c_1(\rho-\rho^*)/X$ with $c_1>0$, so the sign of $\rho-\rho^*$ is preserved and $|\rho-\rho^*|$ grows. If $\rho>\rho^*$, $\rho\to\infty$ (because $\int dt/X=\infty$); then $\dot X\to\alpha_AmC_A$, $X\approx\alpha_AmC_At$ and $\dot v=m\gamma h(u)-(1-m)h(s)|\mathbf b|^2\approx\gamma/(\alpha_At)$, since the second term is of order $1/Y\ll1/X$. Hence $v\approx(\gamma/\alpha_A)\log t$ and $p_B=\sigma(-v)\approx t^{-\gamma/\alpha_A}$. If $\rho<\rho^*$, $\rho$ decreases with $\dot\rho\le c_1(\rho(0)-\rho^*)/X<0$, so $\rho$ falls below $\rho_1$ and then below $\rho_0$ in finite time and keeps falling, after which $\dot Y<0$ and $\dot X<0$.
(ii) Suppose $X,Y\to\infty$. Here $c_1\le0$. If $c_1=0$, then $\alpha_B\gamma=\alpha_A$ and $c_0=(1-m)C_B\alpha_B|\mathbf b_\perp|^2>0$, so $\dot\rho=-c_0/X$ and, since $\int dt/X=\infty$, $\rho$ falls below $\rho_0$ (and $\rho_1$) and keeps falling, after which $\dot X<0$ and $\dot Y<0$: a contradiction. If $c_1<0$ and $c_0\ge0$, $\dot\rho\le c_1\rho/X$, so $\rho\to0$ and the same contradiction follows. If $c_1<0$ and $c_0<0$, then $\rho^*>0$ is stable and $\rho\to\rho^*$, and $\dot X\to\alpha_A\big[mC_A-(1-m)C_B\gamma/\rho^*\big]=\xi^*<0$ because $\alpha_B|\mathbf b|^2-\alpha_A\gamma<0$, while $\dot Y=\rho\dot X+c_1(\rho-\rho^*)\to\rho^*\xi^*<0$: again a contradiction. In every case $X$ and $Y$ eventually both decrease.
(iii) Suppose $u,v\to\infty$. With $\alpha_B=0$, $h(s)\to C_B$ as $v\to\infty$ and $h(u)\to0$ as $u\to\infty$, so $\dot v=m\gamma h(u)-(1-m)h(s)|\mathbf b|^2\to-(1-m)C_B|\mathbf b|^2<0$, which contradicts $v\to\infty$. For supervised training the same argument holds for the exact flow, where $h(u)=\sigma(-u)$ and $h(s)=\sigma(v)$. $\square$

*Numerical check (evidence only, not part of the proof).* In the exact flow at $m=0.9$, integrated to $\tau=10^{14}$, the minority recovers from the uniform start in every tested setting with $\gamma\le\alpha_A/\alpha_B$ (mean rule $\gamma=0.5$, 0.9, 1.0; pass@2 at 1.5, 2.0; pass@4 at 1.0, 3.0, 4.0) and under supervised training ($\gamma=1.2$, 3, 5, also from $u_0=15$, $v_0=40$). Started inside the tail at $\alpha_Bv_0-\alpha_Au_0=1$, 3 or 5, it recovers in 3 of 3 for the mean rule at $\gamma=0.5$, pass@2 at 1.0 and pass@4 at 1.0 and 2.0, in 2 of 3 for the mean rule at 0.8 and pass@2 at 1.5, and in 0 of 3 at the threshold itself (mean rule at 1.0, pass@2 at 2.0), where it is still falling at $\tau=10^{14}$. "No collapsed branch" in (ii) is therefore an asymptotic statement: below the threshold a deep enough fall can stay down beyond any fixed horizon.

<!-- src: E5; minimal_example.md sec. 4 (separatrix, late exponent); parts (ii) and (iii) written out here from the same equations and checked symbolically and against the exact flow (F11) -->

In terms of margins, $\log\rho=\alpha_Bv-\alpha_Au$, so in the tail the separatrix is the straight line $\alpha_Bv-\alpha_Au=\log\rho^*$. On the self-similar solution itself $Y=\zeta^*t$, so $v=\alpha_B^{-1}\log(\zeta^*t)$ and $p_B\propto t^{-1/\alpha_B}$. Persistence therefore needs two things: $\gamma>\alpha_A/\alpha_B$, and a fall that ends above the line. The line is in closed form inside the tail; whether a fall from the uniform start reaches the right side of it is computed, not derived.

<!-- src: E5; minimal_example.md sec. 4 ("Saddle and separatrix", depth condition) -->

| Id | Statement | Status | Where |
|---|---|---|---|
| E1 | Setting: $K=2$; $\mathbf a=(1,0)$ with share $m$; $\mathbf b=(\gamma,\tfrac12)$; softmax-linear policy from zero; continuous-time expected update, no KL | Definition | G.1 |
| E2 | The minority starts to fall exactly when $R>1$ | Proved (first order). 3,263 of 3,263 grid points agree | G.2 |
| E3 | If all pairwise interactions are non-negative, no prompt's success ever decreases | Proved: sufficient, any $K$, softmax-linear, expected flow. The condition is the instructor's; the short proof is ours | G.3 |
| E4 | Converse | Only a first-step statement for $K=2$. Necessity in general is unproved | G.3 |
| E5 | Stays down when $\gamma>\alpha_A/\alpha_B$ (ratio 1 for GRPO and REINFORCE, $k$ for pass@$k$, infinite for supervised) | Proved for the tail approximation of the flow. Numerically: recovers at $\gamma=0.25$–$1.0$ (lowest $10^{-0.45}$ to $10^{-9.2}$), stays down at $\gamma=1.1$–$3$ | G.4 |
| E6 | Finite steps and sampling | Checked by simulation only ($G=8$, batch 32, 20 seeds, three values of $\gamma$) | — |
| E7 | Registration | Not registered: its numbers were seen before the pre-registration was written | — |

*Table G.1. What is proved, simulated or unproved. Every proof step was rechecked symbolically and by integrating the equations.*

<!-- src: E1–E7 -->

| Setting | Runs | First-step rule | Outcome | Row | Limits |
|---|---|---|---|---|---|
| Two-prompt model, exact flow | 3,263 grid points | sign agrees in 3,263 of 3,263 | | E2 | |
| Toy, batch v3e | 1,080 | $R=c\,m/(1-m)>1$ gives the sign of the minority's first step in 1,080 of 1,080 | runs with $R$ up to 7 have nothing absorbed | T8 | A first-order identity, so near-guaranteed |
| LLM, suite N5 | 35 distinct | $R>1$ in 35 of 35 | 18 end protected ($R$ from 1.05 to 3,579); the other 17 are absorbed ($R$ from 4.0 to 546) | O9 | 17 of the 35 runs are copies of N1/N2 runs |
| LLM, suite N5, step 25 | 35 distinct | | outcome visible by step 25 (below $10^{-3}$ or above 0.9) in 34 of 35 | O10 | One run at $1.1\cdot10^{-4}$ at step 25 ended at 1.0 |

*Table G.2. The first-step rule in the model, the toy and the LLM.*

<!-- src: E2, T8, O9, O10 (incl. limits); CONFLICTS B15 -->

What is proved covers the expected flow of a softmax-linear policy: the first-step rule, the sufficiency of non-negative interactions, and the persistence threshold inside the tail approximation. Finite steps, sampling and Adam are checked by simulation only, the converse is a first-step statement for $K=2$, and the model is not registered. The non-negative-interaction condition is Sharan Vaswani's; we claim its short proof and the persistence threshold. Close relatives are Schaul et al.'s exact $2\times2$ analysis, Barakat et al.'s two-prompt example (App. C.2) and Fan et al.'s Assumption 3.1.

<!-- src: E3–E7; P1, P7, P9; CONFLICTS Decision A6/A7 -->

The first-step rule does not predict outcomes because it measures only the sign of the initial push, while persistence depends on the overlap through $\gamma>\alpha_A/\alpha_B$ and on the depth of the fall. In the model the two can point in opposite directions: $dR/d\gamma\propto|\mathbf b|^2-2\gamma^2=\tfrac14-\gamma^2$, so $R$ is largest at $\gamma=\tfrac12$ and falls for $\gamma>\tfrac12$, whereas under GRPO the minority recovers for $\gamma\le1$ and stays down for $\gamma\ge1.1$ (E5). In the toy, runs with $R$ up to 7 lose nothing, and in the LLM $R>1$ in every run, including those that end protected. The step-25 reading (O10) is a better early indicator than $R$, with one exception that recovered from $1.1\cdot10^{-4}$.

<!-- src: E2, E5, T8, O9, O10 (incl. limits); R derivative computed from the formula of E2 -->

## H. Does any single fix fully solve it in the toy?

**Question.** Is there one setting of one knob that both protects the minority and lets both classes learn in the toy?
**Short answer.** Not in the linear cell: no knob brings both minority and majority success to at least 0.9 in more than 3 of 20 tasks, and forward KL protects all 20 without reaching that bar. In the MLP row forward KL 0.1 reaches it in 20 of 20.
**Connects to:** §5 (Conclusion 6) and §6 (Conclusion 7).

<!-- src: T7 -->

| Knob (v3r, T31) | Values tried | Tasks with minority and majority $\ge0.9$ (of 20) | Tasks with no minority prompt absorbed (of 20) | Tasks with minority $\ge0.5$ at the end (of 20) |
|---|---|---|---|---|
| plain GRPO | — | 0 | 0 | 0 |
| reverse KL, fixed reference | $\beta=0.03$, 0.1, 0.3, 1, 3 | at most 1 ($\beta=0.3$) | 0 / 0 / 19 / 20 / 20 | 0 / 0 / 20 / 0 / 0 |
| forward KL, fixed reference | $\beta=0.03$, 0.1, 0.3, 1 | 0 | 20 | 14 / 1 / 0 / 0 |
| KL with reference resets every $N$ steps | reverse $\beta=0.3$, 1, 3 with $N=1$, 10, 100, 1,000, 5,000; forward $\beta=0.1$, 0.3, 1 with $N=10$, 100, 1,000, 5,000 (27 settings) | at most 3 | at most 20 (reverse $\beta=3$, $N=5{,}000$); 0 at every $N\le10$ (Table H.2) | at most 20 |
| pass@$k$ | $k=2$, 4, 8 at step 0.1; and in a "matched" arm at steps 0.29, 0.65, 3.3 | 0 | 16 / 20 / 20; matched 18 / 20 / 20 | 15 / 20 / 0; matched 19 / 20 / 20 |
| MLP row: forward KL 0.1 | 0.1 | 20 | 20 | 20 |
| Reference: supervised (v3o, linear, correlation 0.9, $m=0.9$) | — | median final minority success 0.754 | all (0 of 320 supervised runs absorb a prompt) | |

*Table H.1. One-knob prevention in the toy: softmax-linear policy, correlation 0.9, $m=0.9$, $K=3$, exact update, SGD step 0.1, 100,000 steps, 20 fresh tasks. "At most" is the best setting of the knob.*

<!-- src: T7 (incl. limits), T2; SOURCES sec. 6 v3r T31 row; CONFLICTS B28; F7 (values tried and the per-knob task counts) -->

In the linear cell, protection costs learning speed: the arm that protects every task (forward KL) does not reach the bar on both classes, and the arms that learn do not protect. Three limits qualify this. The protecting arms were still rising at the end of 100,000 steps, so the table measures progress at a fixed horizon, not a final state. The bar of 0.9 is above what supervised training reaches in the same cell (0.754), so it is strict. And in the MLP row forward KL 0.1 meets it in all 20 tasks, so "no single fix" holds for the linear cell only.

<!-- src: T7 (incl. limits), T2; CONFLICTS A15 (cautious wording) -->

The pattern is consistent with the levers of §5 and §6, although the toy table does not test their mechanism. Forward KL to the start keeps a pull $\beta(p_{\mathrm{ref}}-p)$ on the minority that tends to $\beta p_{\mathrm{ref}}>0$ as $p\to0$, which matches its 20 of 20 tasks with nothing absorbed. pass@$k$ raises the persistence threshold to $\gamma>k$ (Appendix G) and weakens the majority's push ($\alpha_A=k$). Because the protecting arms were still rising at the end, the table does not show whether any of them would reach the bar on both classes later; the best reset setting reaches it in 3 of 20 tasks.

<!-- src: T7; E5; main text §6 (forward-KL floor); interpretation, not a measurement -->

| Reverse KL strength | $N=1$ | 10 | 100 | 1,000 | 5,000 |
|---|---|---|---|---|---|
| 0.3 | 0 | 0 | 0 | 0 | 0 |
| 1 | 0 | 0 | 0 | 8 | 14 |
| 3 | 0 | 0 | 3 | 12 | 20 |

*Table H.2. Reference resets in the toy (T31): tasks of 20 with no minority prompt absorbed at the $10^{-3}$ rule, reverse KL with the reference reset every $N$ steps. Forward resets at $N=5{,}000$ give 3, 10 and 15 at strength 0.1, 0.3 and 1; a fixed reverse reference gives 19, 20 and 20 at 0.3, 1 and 3.*

<!-- src: SOURCES_toy2 "Reference resets in the full toy" table; F7 (same counts recomputed) -->

The grid does not support the rule that the steps needed per reset scale as one over the strength: at strength 0.3 no reset interval up to 5,000 protects any task, although the fixed reference at 0.3 protects 19 of 20. It shows only that, at strength 1 or more, between 100 and 1,000 steps per reset are needed. The counts are at 100,000 steps and under the $10^{-3}$ rule; under the $10^{-2}$ rule they are lower.

<!-- src: SOURCES_toy2 reset table and its conclusion, Limits (1e-3 against 1e-2 rule); F7 -->

| Id | Fix | Setting | Minority's final success | Status |
|---|---|---|---|---|
| X1 | Weak reverse KL to the start | $\beta=0.01$, 0.03 | still falling at flow time $10^{14}$ ($10^{-16.7}$, $10^{-14.9}$); $\beta=0.1$ recovers after $4.8\cdot10^4$; $\beta=0.3$ and 1 end at 0.949 and 0.706 | observed |
| X2 | Reference taken after the collapse | reverse $\beta=0.1$, 1, 10 | $10^{-2.2}$, $10^{-5.6}$, $10^{-6.0}$: the reference locks the collapse in | derived and confirmed |
| X3 | Reference resets with too few steps | reverse, 60,000 steps | $\beta=0.3$: down at $N\le100$, back at 300; $\beta=1$: down at $N\le30$, back at 100; $\beta=3$: down at $N\le10$, back at 30; $\beta\le0.1$: down at every $N$ | observed |
| X4 | pass@$k$ with overlap above $k$ | pass@2 at $\gamma=2.5$, 3; pass@4 at 5, 6 | stay down ($10^{-18.6}$, $10^{-22.3}$ for pass@4); recover at smaller overlap | branch existence proved for the tail system (Appendix G.4); outcome observed |
| X5 | Forward KL to the start | $\beta=0.001$ to 1 | always returns (0.946–0.999), after dipping as low as $10^{-3.7}$ | observed; the cost is a cap on the majority, which never reaches 0.99 for $\beta\ge0.03$ |

*Table H.3. A constructed failure for each fix in the two-prompt model ($m=0.9$, $\gamma=1.2$, exact flow).*

<!-- src: SOURCES_toy2 X1–X5 -->

## I. What about every other fix?

**Question.** What does each prevention and revival method do, per task and per seed, including the re-created published methods?
**Short answer.** Many methods prevent the collapse when applied from step 0; after a collapse only KL to the pre-RL model, a supervised dose and guided groups revive it (23 of 24 runs), while five other switches revive 1 of 27 and the sign advantage and a probability-scaled update revive none. On multiple choice no fix returns the minority to its base value.
**Connects to:** §6, Conclusions 7 and 8.

<!-- src: R1, R2, R4, L5, M4; G4, G5, O12, L1–L4, T3 -->

| Phase | Method | Task, $m$ | Kept or revived | Values (s0 / s1 / s2 unless stated) | Row | Limits |
|---|---|---|---|---|---|---|
| Prevention | forward KL to the start | toy (registered A2) | 480 of 480 with no prompt absorbed | 160 of 160 without it fully absorbed | T3 | training prompts |
| Prevention | guided groups | grader 0.95 | 3 of 3 | BA 0.927 / 0.975 / 0.972 | G4 | dips first |
| Prevention | supervised dose 0.1 | grader 0.95 | 3 of 3 | BA 0.897 / 0.975 / 0.965 | G4 | BA 0.50 at step 25 |
| Prevention | forward KL 0.1 to the start | grader 0.95 | 3 of 3 | BA 0.950 / 0.960 / 0.938 | G4 | dips first |
| Prevention | guided groups | grader 0.99 | 3 of 3 | BA 0.885 / 0.807 / 0.825 | G5 | all nine runs at 0.99 are at BA 0.50 at step 25, then recover |
| Prevention | supervised dose 0.1 | grader 0.99 | 3 of 3 | BA 0.912 / 0.812 / 0.778 | G5 | same |
| Prevention | forward KL 0.1 to the start | grader 0.99 | 3 of 3 | BA 0.840 / 0.738 / 0.768 | G5 | same |
| Prevention | dynamic sampling (DAPO) | grader 0.95 | 3 of 3 | BA 0.917 / 0.955 / 0.938 | L1 | 0.2% of drawn groups kept; 29–82 optimiser steps in 600; about 8× the rollouts; not compute-matched |
| Prevention | balance classes, then filter (eXTC) | grader 0.95 | 3 of 3 | BA 0.935 / 0.978 / 0.985 | L2 | needs class labels |
| Prevention | $1/\sqrt{\text{count}}$ class weights, our setting ($\alpha=0.5$) | grader 0.95 / 0.99 | 2 of 3 / 0 of 3 | 0.95: "Yes" $3.7\cdot10^{-8}$ / 0.988 / 0.971 | L4 | |
| Prevention | $1/\sqrt{\text{count}}$ weights, RL Tango setting | grader, sustained 95% skew | 5 of 5; GRPO in the same setting collapses 5 of 5 | BA 0.990–0.992 | L3 | $G=5$, pool at $m=0.6$ resampled to 0.95, reverse KL $10^{-3}$: a different setting from every other cell |
| Prevention | forward KL 0.03 to 1 | codes 0.8 / 0.95 | 3 of 3 / 3 of 3 | | O12 | |
| Prevention | reverse KL 0.03 and 0.1 | codes 0.8 / 0.95 | 0 / 0 | | O12 | |
| Prevention | reverse KL 0.3 | codes 0.8 / 0.95 | 3 / 0 | | O12 | |
| Prevention | reverse KL 1 | codes 0.8 / 0.95 | 3 / 3 | | O12 | |
| Prevention | reverse KL 1, reset every 10 / 50 / 250 steps | codes 0.8 / 0.95 | 2/0, 3/1, 3/3 | | O12 | |
| Prevention | pass@2; pass@4 and pass@8 | codes 0.8 / 0.95 | 3/2; 3/3 | | O12 | see Appendix L |
| Prevention | warm start 0.7 / 0.9 / 0.99 | codes 0.8 / 0.95 | 3/1, 3/3, 3/2 | | O12 | labels as in O12 |
| Prevention | class weights; balanced batches; larger $G$ | codes 0.95; 0.95; 0.9 and 0.95 | 3 of 3; 3 of 3; 0 of 30 | | O12, F9 | from suites `rd` and `lit`: class weights $\alpha=1$ from step 0, 10,000 steps; balanced batches with dynamic sampling, 1,000 steps; $G=4$, 16, 32 with 5 seeds each, 1,000 steps |
| Prevention | three reward rules that give all-wrong groups a gradient | codes 0.8 and 0.95 | 0 of 18 (all fall by step 9–10 and stay down) | end $2.8\cdot10^{-8}$ to $2.1\cdot10^{-5}$ | R3 | prevention runs, not revival runs |
| Fix | class weights | multiple choice 0.9 | below base in 3 of 3 | held-out minority 0.559 / 0.566 / 0.534; stuck 0.12–0.19; majority 0.80–0.87 | M4 | base 0.599 / 0.626 / 0.594; GRPO 0.216 / 0.317 / 0.172 |
| Fix | forward KL 1 | multiple choice 0.9 | below base in 3 of 3 | 0.471 / 0.491 / 0.452; majority 0.74–0.79 | M4 | |
| Fix | pass@4 | multiple choice 0.9 | below base in 3 of 3 | 0.390 / 0.439 / 0.439 | M4 | |
| Fix | guided groups | multiple choice 0.9 | below base in 3 of 3 | 0.374 / 0.435 / 0.337 | M4 | guided, dose and supervised ranges overlap |
| Fix | supervised dose | multiple choice 0.9 | below base in 3 of 3 | 0.340 / 0.329 / 0.379 | M4, F10 | All five multiple-choice fix arms ran from step 0 for 1,000 steps; the suite's switch arms (step 300 of 1,500) are not in this table |
| Revival | KL to the pre-RL model, supervised dose, guided groups | codes 0.95 (switch at 300); grader 0.99 (switch at 100) | 23 of 24 | codes 15 of 15 (0.63–1.00); grader 8 of 9 (0.49–0.79) | R1 | The failure is a grader dose run at 0.489. Revived graders stay below the base model's 0.86 |
| Revival | guided groups | grader 0.99, switch at 100 | 3 of 3 | "Yes" 0.787 / 0.670 / 0.712 | G6 | part of R1; the same runs recur in suite L |
| Revival | inserted correct answer with GCPO's advantages | codes; grader | 8 of 8 (codes 5 of 5 to 1.000; grader 3 of 3) | | R4 | 6 of the 8 are R1 runs replayed |
| Revival | sign advantage $2r-1$ | codes; grader | 0 of 8 | | R4 | |
| Revival | balanced batches, $G=64$, class weights, KL to the collapsed model, pass@4 | codes 0.95; grader 0.99 | 1 of 27 | the one: codes, balanced batches, seed 1, from $1.8\cdot10^{-5}$ | R2 | 15 of the 27 are byte-identical to their control |
| Revival | 10% uniform exploration, without / with importance correction | codes; grader | 2 of 8 / 0 of 8 | | R5 | The registered prediction (at least 6 of 8) failed |
| Revival | update scaled by the probability of the correct answer | grader 0.99 | 0 of 3 | "Yes" $8.7\cdot10^{-8}$ / $3.4\cdot10^{-8}$ / $9.3\cdot10^{-7}$, identical to plain GRPO (G2) | L5 | a re-creation of a reweighting, not Guide itself |
| Revival | guided groups, 1.5B | grader 0.99 | 3 of 3 | "Yes" 0.713 / 0.813 / 0.854 | G8 | |

*Table I.1. Every prevention and revival result. "Kept" counts runs that end above the collapse rule at the end of the run; "revived" counts runs that end at or above 0.5.*

<!-- src: T3, G4, G5, L1, L2, L3, L4, O12, R3, M4, R1, G6, R4, R2, R5, L5, G2, G8 (incl. limits); CONFLICTS Decision A9, B2–B5; F9 (m and settings of the rd/lit codes cells); F10 (M4 arms from step 0) -->

| Paper | What it does, as printed | Our re-creation | Result | Caveat |
|---|---|---|---|---|
| DAPO, Yu et al. (P12) | Over-samples and filters out prompts whose accuracy is 0 or 1 (sec. 3.2, p. 5); 32B, no KL | dynamic sampling on the grader at $m=0.95$ | kept 3 of 3 (L1) | 29–82 optimiser steps in 600, about 8× the rollouts: not compute-matched |
| eXTC, Zhou et al. (P13) | Reports that class-agnostic oversampling (D-GRPO) makes RL over-predict the majority class and collapse on one dataset, MIMIC (sec. 3.4, p. 6); Qwen3-4B classifier, $G=8$ | balance classes, then filter | kept 3 of 3 (L2) | Needs class labels. The paper's collapse is one variant on one dataset |
| RL Tango, Zha et al. (P10) | Reports that its verifier quickly collapses to always predicting the label 0, a trivial but locally stable solution (sec. 3.2, p. 6); weights "inversely proportional to the square root of the number of samples" | $1/\sqrt{\text{count}}$ weights in Tango's setting (L3) and in ours (L4) | 5 of 5 (L3); 2 of 3 at 0.95 and 0 of 3 at 0.99 (L4) | L3 uses $G=5$, a pool at $m=0.6$ resampled to 0.95 and reverse KL $10^{-3}$ |
| GCPO, Wu et al. (P11a) | When all rollouts fail, replaces one by the reference answer with advantage $\sqrt{G-1}$ and gives the failures $-1/\sqrt{G-1}$ (eq. 7); 1.5B and 8B, 16 rollouts | guided groups (G4, G5, R1, R4, G6, G8) | as in Table I.1 | Our guided groups are numerically GCPO's update; cite it |
| Guide, Nath et al. (P11b) | Samples hinted rollouts, which are off-policy, and applies an importance weight so as not to bias the gradient (sec. 2.2, p. 3); 7B and 32B | `--guided-iw`: an update scaled by the probability of the correct answer | revives 0 of 3 (L5) | A re-creation, not Guide: Guide samples hinted rollouts |
| pass@$k$ training, Chen et al. (P14) | Recipe: train with pass@$k$, then continue with pass@1 training on the resulting model (sec. 3.5, p. 12); 7B and 32B | pass@4, then a switch to plain GRPO (R7) | codes kept 5 of 5 after the switch; grader collapses in 2 of 3 | The registered prediction for codes failed (Appendix L) |

*Table I.2. Re-created published methods. The sentences are paraphrased with their location; the exact sentence of each paper is in SOURCES.md, rows P10–P14.*

<!-- src: P10, P11a, P11b, P12, P13, P14; L1–L5, R1, R4, R7, G4–G6, G8; CONFLICTS B16, B17, B23, Decision A9 -->

Many methods prevent the collapse, at a cost on the grader: every preventing method dips first, and at $m=0.99$ all nine guided, dose and KL runs sit at BA 0.50 at step 25 before they recover, at lower accuracy than at $m=0.95$. On codes, reverse KL prevents the collapse only at strength 0.3 or more at $m=0.8$ and only at strength 1 at $m=0.95$, and frequent resets weaken it (every 10 steps: 2 of 3 and 0 of 3). Three caveats travel with the published methods: dynamic sampling is not compute-matched, balance-then-filter needs class labels, and the Tango cell uses a different setting from every other cell. On multiple choice every fix leaves the held-out minority below its base value, and the guided, dose and supervised ranges overlap.

<!-- src: G4, G5, O12, L1, L2, L3, M4 (incl. limits); CONFLICTS Decision A9 -->

Revival separates the methods. The three switches that revive, KL to the pre-RL model, a supervised dose and guided groups, all push the correct answer by an amount that does not shrink with its probability (§6); the others rescale a gradient that still needs a sampled correct answer, and 15 of the 27 produce no update at all. The single success among those 27 started from $1.8\cdot10^{-5}$, and the single failure among the 24 ended at 0.489, just under the 0.5 rule. Revived graders stay below the base model's 0.86. The principle is known (Schaul et al.; Mei et al.; Guide; POPE); what this table adds is the test across fixes, with replayed runs counted once.

<!-- src: R1, R2, R4, G6 (incl. limits); O4; P1, P3, P11b, P17; CONFLICTS A5, B5 -->

## J. Does protection last, and does prior knowledge help?

**Question.** Does a run that is protected at the usual horizon stay protected much longer, and how much supervised prior knowledge is needed to prevent the collapse?
**Short answer.** Mostly: 20 of 21 protected codes runs are still protected at 10 times the horizon, but late collapses occur on codes (1 of 8 runs, after 5,199 zero-gradient steps) and on the 90% grader (1 of 9 seeds by step 1,000), both after isolated unclipped gradient steps. The balanced warm-start steps needed to protect 3 of 3 codes runs rise with skew, from 20 at $m=0.7$ to more than 40 at $m=0.99$.
**Connects to:** §6, Conclusion 7, and §4, Conclusion 2 (the 90% grader).

<!-- src: O5, O6, O7, O8 -->

| Test | Setting | Result | Numbers | Row | Limits |
|---|---|---|---|---|---|
| Protection at 10× the horizon | codes; arms: forward KL 0.03 and 0.1, pass@4, warm start 0.9, reverse KL switched off at step 250, reverse KL with resets, class weights | 20 of 21 runs protected at step 1,000 are still protected at step 10,000 | | O5 | |
| Late collapse, codes | reverse KL switched off at step 250 | 1 of the 8 runs protected at the mark collapses, between steps 6,900 and 7,000 | zero gradient for 5,199 steps, then isolated gradient events of norm 6.0, 7.7, 56 and 158 | O6 | A ninth seed collapsed early, so 1 of 8, not 1 of 9. Evaluations are 100 steps apart |
| Late collapse, grader | $m=0.9$, plain GRPO, 3,000 steps | 1 of 9 seeds, between steps 900 and 1,000 | "Yes" 0.965 at step 900, $2.4\cdot10^{-9}$ at 1,000; zero gradient from step 612 to 918, then norms 105.1 at step 919 and 404.7 at step 963 | O7, G1 | No clipping, so the two isolated steps are full size |

*Table J.1. Long runs.*

<!-- src: O5, O6, O7, G1 (incl. limits); CONFLICTS Decision A2, B33, B34 -->

| $m$ | Codes: warm-start steps that protect 3 of 3 | Grader: 20 warm-start steps protect |
|---|---|---|
| 0.7 | 20 | |
| 0.8 | 30 | |
| 0.9 | 40 | |
| 0.95 | 40 (20 steps protect 1 of 3) | 3 of 3 |
| 0.99 | more than 40 | 2 of 3 |

*Table J.2. Prior knowledge as a dose: balanced supervised warm-start steps before GRPO (O8).*

<!-- src: O8 (incl. limits); CONFLICTS B30 -->

Protection mostly lasts, but a protected state with a zero gradient is not safe. In both late collapses the gradient was exactly zero for hundreds or thousands of steps, and a few isolated steps, full size because no run clips gradients, moved the minority from protected to collapsed between two evaluations. This is why the 90% grader is described as kept in 3 of 3 runs at 500 steps with 1 of 9 collapsing in 3,000-step runs, never as safe. Whether clipping would prevent these collapses is untested. The codes case comes from an arm whose reverse KL was switched off at step 250, so the fix was no longer active when it collapsed.

<!-- src: O6, O7, G1 (incl. limits); SOURCES sec. 1 (no clipping); CONFLICTS Decision A2 -->

Prior knowledge helps in proportion to the skew: more balanced supervised steps are needed as $m$ grows, and at $m=0.95$ the grader needs fewer than codes (20 steps protect 3 of 3 grader runs but 1 of 3 codes runs), consistent with the grader's minority starting solved. A post hoc reading, that a fixed starting success for the minority rises with skew and predicts protection, is not supported out of sample: it classifies 45 of 54 runs, and a single bar at 0.72 classifies 46 of 54. We therefore report the warm-start steps needed, not a bar. The balanced warm start in the toy (Appendix C) points the same way.

<!-- src: O8 (incl. limits), T4, G11, R8; CONFLICTS B30, B31 -->

## K. Where does it stop?

**Question.** At what model size and on what kind of task does the collapse stop appearing?
**Short answer.** At 1.5B the grader is kept at $m=0.95$ and collapses only at $0.99$, against our registered prediction. On GSM8K no training problem is lost at lr $10^{-6}$ in 6 of 6 runs, so registered test P4 fails for lack of losses; on generated two-procedure word problems the minority procedure rises in 15 of 16 runs.
**Connects to:** §7, Conclusions 9 and 10.

<!-- src: G7, B1, K6, B3 -->

| Setting | Arm | Result | Numbers | Row | Limits |
|---|---|---|---|---|---|
| 1.5B grader | start | | BA 0.982 / 0.972 / 0.980 | G11 | |
| 1.5B grader | GRPO, $m=0.9$ / $0.95$ | kept, 3 of 3 each | BA 0.995 / 0.998 / 0.992; 0.980 / 0.988 / 0.972 | G7 | The registered prediction of collapse at 0.95 failed. 8-bit AdamW. Two sizes, not a trend |
| 1.5B grader | GRPO, $m=0.99$ | collapsed, 3 of 3 | "Yes" $1.1\cdot10^{-9}$ / $7.0\cdot10^{-9}$ / $2.7\cdot10^{-6}$ | G7 | Only 10 "Yes" training items at $m=0.99$ |
| 1.5B grader | guided revival; supervised at 0.95 | 3 of 3; kept 3 of 3 | "Yes" 0.713 / 0.813 / 0.854; BA 0.953 / 0.960 / 0.958 | G8 | |
| GSM8K (C1) | GRPO, lr $10^{-6}$, both models | 0 of 1,000 training problems lost (success $\le0.05$) in 6 of 6 runs | training success 0.49–0.98 (Qwen), 0.42–0.99 (Llama) | B1, K6 | At lr $3\cdot10^{-6}$, 1–15 training problems are lost. Registered P4 fails because nothing is lost |
| GSM8K (C1) | held-out problems with a significant decline, of 300 | | Qwen 12 / 8 / 9; Llama 13 / 10 / 12 | B2 | Range across both models 8–13 |
| GSM8K, KL runs | no KL | | declines 15, 14, 26, 15; lost 4, 3, 10, 7 | K1 | 800 steps, $G$ 4 or 16, not the 500-step, $G=8$ C1 setting |
| GSM8K, KL runs | $\beta=0.02$ / $0.1$ / $0.5$ | declines 0–4; no lost problems | $\beta=0.02$: 0, 4, 1; $\beta=0.1$: 1, 0, 0, 0 (reverse), 0, 3 (forward); $\beta=0.5$: 0 in 6 runs | K1 | 3 of 18 completed KL runs broke numerically to zero success. The registered prediction was "fewer losses as $\beta$ grows", not this statement |
| GSM8K, KL runs | held-out mean success | | 0.82–0.84 without KL; about 0.80–0.83 at $\beta=0.02$; 0.71–0.75 at 0.1; 0.58–0.62 at 0.5 | K2 | Forward and reverse KL give the same values at 0.1 and 0.5 |

*Table K.1. Model size and GSM8K.*

<!-- src: G7, G8, G11, B1, B2, K6, K1, K2 (incl. limits); SOURCES sec. 1; CONFLICTS A4, B9, B38 -->

| Test | Result | Numbers | Row | Limits |
|---|---|---|---|---|
| Minority procedure under GRPO | rises from 0.52–0.55 to 0.91–0.97 in 15 of 16 runs | exception `r2_17` ends at 0.682; with 16 prompts per step all three runs degrade (`r2_71` 0.000, `r2_72` 0.672, `r2_73` 0.678) | B3 | Generated word problems, not GSM8K |
| Registered P5: the minority's decline rate rises with the majority share, in both roles at $p<0.05$ | fails | Spearman 0.638, $p=0.0536$ (majority "each"); 0.856, $p=0.0071$ (majority "total") | K4 | Both correlations are positive; it fails through one role. The test was replaced by an amendment after one excluded run had finished |
| Matched-minority control: minority prompts per step fixed | the decline rate does not rise with the number of majority prompts | $p=0.80$ and $0.97$ | K5 | |
| Training on the majority procedure alone | raises the held-out minority procedure in 6 of 6 runs | +0.111, +0.342, +0.338 and +0.200, +0.311, +0.237 at step 100 | K3 | Sign only: 100 steps, 8-bit AdamW |

*Table K.2. The two-procedure experiment: procedures $a(b-c)$ and $ab-c$ in one template.*

<!-- src: B3, K3, K4, K5 (incl. limits); CONFLICTS B10, B39 -->

The threshold moves with model size: the 1.5B grader starts stronger (BA 0.972–0.982 against 0.845–0.847 at 0.5B) and survives $m=0.95$, where the 0.5B grader collapses in 3 of 3 runs. That a stronger start causes the shift is a possible reason we did not test. Two sizes do not make a trend, the 1.5B runs use 8-bit AdamW, and at $m=0.99$ only 10 "Yes" training items exist, so the collapse there rests on very few minority examples.

<!-- src: G7, G11, G2 (incl. limits); SOURCES sec. 1 (10 items); CONFLICTS A4 -->

On free-form problems the collapse does not appear. GSM8K loses no training problem at lr $10^{-6}$, and in the two-procedure task majority training helps the minority (K3), the opposite sign of the shared-parameter push. The registered P5 test fails through one role, and the matched-minority control finds no effect of the majority's size, which is consistent with the positive correlations of K4 coming from fewer minority prompts per step rather than from more majority prompts. KL penalties on GSM8K cut held-out declines to 0–4, while mean held-out success falls from 0.82–0.84 without KL to 0.58–0.62 at $\beta=0.5$; the KL runs use a setting that differs from C1, and 3 of 23 broke numerically.

<!-- src: B1, B3, K1, K2, K3, K4, K5 (incl. limits); interpretation of K4 with K5 is ours, not a registered result -->

## L. pass@$k$ against pass@1

**Question.** Does GRPO under skew lower pass@$k$ for large $k$, and does pass@$k$ training avoid the collapse?
**Short answer.** In the toy at $m=0.9$ the untrained uniform policy beats the trained one from $k=8$ (cell median in 16 of 16 cells, 318 of 320 cell-tasks), a crossover that the uniform start nearly forces. On the LLM, pass@$k$ rewards keep the minority while they are applied; switching back to pass@1 keeps it on codes in 5 of 5 runs and loses the grader in 2 of 3.
**Connects to:** §6 (Conclusion 7) and §7.

<!-- src: T6, R7, O12 -->

| Setting | Quantity | Result | Row | Limits |
|---|---|---|---|---|
| Toy, $m=0.9$ | pass@8 | 0.961 for the uniform policy, 0.896–0.941 after training | T6 | Added after the runs; descriptive |
| Toy, $m=0.9$ | crossover $k$ | $k=8$ as the cell median in 16 of 16 cells, and in 318 of 320 cell-tasks | T6 | Not all tasks. Nearly forced by the uniform start |
| Toy, one-knob table | pass@$k$ reaching minority and majority $\ge0.9$ | 0 of 20 tasks | T7 | Protecting arms still rising at the end |
| Codes, N2, from step 0 | kept of 3 at $m=0.8$ / $0.95$ | pass@2: 3 / 2; pass@4: 3 / 3; pass@8: 3 / 3 | O12 | |
| Codes, $m=0.95$, pass@4 applied | held-out minority at step 500 | 0.864 / 0.931 / 0.928 / 0.928 / 0.949 | R7 | |
| Grader, $m=0.95$, pass@4 applied | "Yes" at step 300 | 0.847 / 0.771 / 0.802 | R7 | |
| After a switch to plain GRPO | end value | codes $\ge0.99999$ in 5 of 5; grader 0.000 / 0.932 / 0.000 | R7 | The registered prediction for codes failed |
| After a collapse | pass@4 as a revival switch | part of the five switches that revive 1 of 27 | R2 | 15 of the 27 produce no update |

*Table L.1. pass@$k$ in the toy and the LLM.*

<!-- src: T6, T7, O12, R7, R2 (incl. limits); CONFLICTS B25 -->

The crossover at $k=8$ is close to a property of the comparison, not a separate finding. The uniform policy over $K=3$ answers has pass@$k=1-(2/3)^k$ on every prompt, which is 0.802 at $k=4$, 0.912 at $k=6$ and 0.961 at $k=8$. After training at $m=0.9$, an absorbed minority prompt has success below $10^{-3}$ and so pass@$k$ below about $k\cdot10^{-3}$; with an absorbed share $a$ of the minority prompts, which make up 10% of all prompts, the trained policy's pass@$k$ is capped near $1-0.1a$. For cell-mean $a$ between 0.37 and 1.00 (T1; single tasks can be lower, where this argument does not apply, although the crossover is still at $k=8$ there) the cap lies between about 0.90 and 0.96, and $1-(2/3)^k$ is 0.941 at $k=7$ and 0.974 at $k=9$, so the uniform curve crosses the cap between $k=6$ and $k=9$ whatever else training does. T6 evaluates pass@$k$ exactly from the per-prompt success at $k\in\{1,2,4,8,16,32,64\}$, so a crossover at $k=8$ means that the trained policy is ahead at $k=4$ and behind at $k=8$.

<!-- src: T6 (incl. limits: pass@8 = 1 - (2/3)^8), T1 (absorbed share 0.37-1.00); values of 1 - (2/3)^k computed from the formula; interpretation, not a measurement; F8 (grid of k) -->

Chen et al. recommend pass@$k$ training followed by continued pass@1 training (P14); our re-creation keeps the minority on codes and loses the grader in 2 of 3 runs, and its registered prediction for codes failed. Qu et al. state that pass@$k$ optimisation can improve solvability only when pass@1 is non-zero on each problem (P17). A collapsed minority has pass@1 below $10^{-3}$ and a zero gradient, which is consistent with pass@4 failing as a revival switch. In the two-prompt model pass@$k$ raises the persistence threshold from $\gamma>1$ to $\gamma>k$ (Appendix G); this is consistent with its preventing the collapse from the start, and says nothing about undoing one.

<!-- src: P14, P17, R7, R2, O4, E5; interpretation, not a measurement -->

## M. Earlier toy batches

**Question.** What did the toy batches before the confirmatory battery test, and do their headline numbers survive a recomputation from the raw files?
**Short answer.** Mostly yes. The majority share causes absorption at fixed geometry (16 of 16 cells), the majority actively pushes the minority down, and larger groups, never-correct extra answers and shared answer positions do not protect, while forward KL to the start and non-negative interactions do. The registered drift test fails, pass@$k$ protects only in part and at a cost in speed, and 54 of 100 exact flows recover by flow time $10^{14}$.
**Connects to:** §4 (Conclusion 1) and §6 (Conclusion 7).

<!-- src: SOURCES_toy2 V1–V18 -->

| Batch | Question | Runs | Headline, recomputed | Verdict | Row |
|---|---|---|---|---|---|
| v3a | Does the majority share cause absorption at fixed geometry? | 17,279 | Holds in 16 of 16 RL cells; supervised absorbs none; largest Wilcoxon $p=2.96\cdot10^{-8}$ (task-level $p$ after review 0.0098) | verified | V1 |
| v3b | Does early drift predict absorbed prompts beyond rarity? | 5,280 | AUC gain 0.006 (interval $-0.003$ to 0.015) | the registered test fails | V2 |
| v3c | Do pass@$k$ rules resist collapse? | 1,920 | GRPO absorbs all of the minority; pass@$k$ 0–5.1% pooled, up to 8.8% in one step-size cell; pass@1 0.88 / 0.75 / 0.56 for $k=2$ / 4 / 8 against 0.90 | partly | V3 |
| v3d | Active push or starvation; does a projection stop it? | 1,760 | The majority's push on the minority exceeds the minority's own by 3.6–4.8 times at $m=0.7$ and 10.7–17.1 at $m=0.9$; a majority-only step lowers the minority at 160 of 160 branch points; projecting it out leaves at most 0.8% absorbed in 16 of 16 cells | verified | V4 |
| v3f | Does pass@$k$ protect at matched majority progress? | 480 | pass@4 minority 0.31–0.42 when the majority reaches 0.80, which takes 350–3,900 steps against 100 under GRPO | verified | V5 |
| v3g | Do KL anchors or group size prevent collapse? | 5,540 | Forward KL: 0–2.1% absorbed at the $10^{-3}$ rule but 34% ($\beta=0.01$) and 11% (0.03) at $10^{-2}$; reverse KL $\beta\le0.1$: 240 of 240 fully absorbed; $G=2$ to 64: 117, 126, 127, 127, 125 of 160 task-cells absorbed | verified; larger $G$ does not protect | V6 |
| v3h, v3i | Does it carry to the transformer environment of Li, Pandey and Chen? | 2,369 | Slope of $\log R$ on the log-odds of the share 0.998 ($K=2$), 0.996 ($K=3$); minority absorbed share 0.18 at balance, 0.94 at share $\ge0.875$; forward KL 0.3: none absorbed in 8 of 8 cells | verified | V7 |
| v3j | Do never-correct extra answers protect the minority? | 1,280 | Absorbed at $m=0.6$: 0.56, 0.48, 0.79, 1.00 for $K=2$, 3, 6, 20 | verified: no | V8 |
| v3k | Does a balanced warm start prevent collapse? | 320 | At $m=0.9$ from start success 0.5: 0.991 absorbed (linear), 0.69–0.70 (MLP); at $m=0.7$: 0–0.14 | verified | V9 |
| v3l | Does a per-prompt late-phase model predict final success? | 120 | Median per-run rank correlation 0.284 | verified (weak) | V10 |
| v3m | Permanent collapse or a long plateau (exact flow to $10^{14}$)? | 100 | 54 of 100 tasks recover; 0 of 10 at correlation 0.95, $m=0.9$ | verified | V11 |
| v3n | Do shared answer positions (shared skills) prevent collapse? | 320 | With 3 of 4 positions shared, 98–100% absorbed in 6 of 8 cells | verified: no | V12 |
| v3p | Does forward KL to a collapsed reference restore the minority? Is Adam's recovery due to its normalisation? | 820 | 180 of 180 late anchors stay within 10 times their anchor value; an anchor at the start with $\beta\ge0.1$: 40 of 40 with none absorbed; the Adam-epsilon prediction fails in 4 of 8 cells | verified | V13 |
| Fall model | Does a class-level reduced model predict unseen runs? | 1,360 (reused) | Rank correlation 0.755 (0.988 at step size $\le1$); error 0.098 decades; accuracy 0.879 | verified | V14 |
| v3r T30 | Do non-negative interactions prevent any fall in the full toy? | 1,520 + 360 flows | With block features and no overlap: largest fall 0 in 60 of 60 flows; 0 of 120 runs absorb | verified | V15 |
| v3r T32 | Does pass@$k$ remove long-time collapse (exact flow)? | 300 flows | Recovered: pass@2 100 of 100, pass@4 100 of 100, GRPO 54 of 100; majority at flow time 100: 0.869 and 0.683 | verified | V16 |
| v3r T33 | Does switching to pass@$k$ after a collapse lower pass@1? | 120 | Median largest majority fall 0.089, 0.307, 0.477 for $k=2$, 4, 8; minority back above 0.5 in 20 of 20 at $k=4$ | verified | V17 |
| wsw | Replication of Li, Pandey and Chen | 326 job folders | Drift by share reproduces the project's table | partly: their headline counts were not rerun | V18 |

*Table M.1. Earlier toy batches, one row per batch. All numbers are on training prompts; no batch has missing runs.*

<!-- src: SOURCES_toy2 V1–V18 (incl. verdicts), header of sec. 11 -->

Several headlines depend on how they are summarised. The v3c protection figure of 0–5% is pooled, and one step-size cell reaches 8.8%; the v3b summary's AUC gain of 0.009 (interval 0.004–0.014) does not reproduce exactly, and the recomputed interval includes zero. Counts under the $10^{-3}$ absorption rule can differ sharply from those under $10^{-2}$: forward KL in v3g leaves 0–2.1% absorbed by the first and 34% and 11% by the second. The v3m flows are integrated to $10^{14}$, so "permanent" there is a statement about that horizon, and the late-phase model of v3l is weak (median rank correlation 0.284).

<!-- src: SOURCES_toy2 V2, V3, V6, V10, V11; Limits (threshold) -->

The timing of registration is uncertain for these batches. In several of them the pre-registration commit precedes or follows the launch-code commit by seconds to minutes, and the laptop's file times are copy times, so "committed before launch" cannot be confirmed independently. The fall model reuses 1,360 runs of the confirmatory battery rather than new ones, and for the replication of Li, Pandey and Chen (wsw) only the drift-by-share table was recomputed, not their headline counts.

<!-- src: SOURCES_toy2 Limits (pre-registration timing), V14, V18 -->

## N. Does GRPO's own KL, gradient clipping or a modern GRPO variant change the result?

**Question.** The KL runs of §6 use forward KL, KL(start ‖ π); GRPO, TRL and verl use reverse KL, KL(π ‖ start). No run of §4–§6 clips gradients, while TRL and verl clip the global norm to 1 by default. Recent GRPO variants change the advantage or add an entropy bonus. Does any of these change the collapse or the revival result?
**Short answer.** The KL direction decides the outcome: at the same strength, reverse KL keeps 1 of 6 grader runs and revives 0 of 3, where forward KL keeps 6 of 6 and revives 3 of 3. Clipping at norm 1 keeps the 95% grader in 5 of 9 seeds, against 1 of 9 without, and changes nothing at 99% or on codes. Dr. GRPO, a REINFORCE++-style batch baseline and an entropy bonus change nothing in 64 of 64 runs.
**Connects to:** §4 (Conclusion 2), §6 (Conclusions 7 and 8) and §7 (Limits).

<!-- src: analysis/llm/Q_SUMMARY.md, q.md (suite Q and its addendum 1); MOD_SUMMARY.md, mod.md (suite M); PREREG_Q.md, PREREG_Q_addendum1.md, PREREG_MOD.md -->

| Id | Arm | Task, $m$ | Seeds | Outcome | Values at the end | Control, same settings |
|---|---|---|---|---|---|---|
| Q1a | reverse KL 0.1 from step 0 | grader 0.95 | 3 | kept 1 of 3 | "Yes" 0.862 / $3.9\cdot10^{-7}$ / $7.3\cdot10^{-7}$ | forward KL 0.1: kept 3 of 3, "Yes" 0.856–0.910 |
| Q1b | reverse KL 0.1 from step 0 | grader 0.99 | 3 | kept 0 of 3 | "Yes" $1.4\cdot10^{-7}$ / $6.1\cdot10^{-8}$ / $1.1\cdot10^{-6}$ | forward KL 0.1: kept 3 of 3, "Yes" 0.480–0.677 |
| Q2 | GRPO, then reverse KL 1 from step 100 | grader 0.99 | 3 | revived 0 of 3 | "Yes" $1.2\cdot10^{-7}$ / $8.3\cdot10^{-8}$ / $8.8\cdot10^{-6}$ | forward KL 1: revived 3 of 3, "Yes" 0.728–0.768 |
| Q3a, Q4a | GRPO, gradient norm clipped to 1 | grader 0.95 | 9 (s0–s8) | kept 5 of 9 (s0, s1, s4, s5, s7) | BA 0.89–0.95 when kept, 0.50 otherwise | no clipping, same seeds (Q4b): kept 1 of 9 (s4) |
| Q3b | GRPO, gradient norm clipped to 1 | grader 0.99 | 3 | kept 0 of 3 | "Yes" $3.9\cdot10^{-11}$ to $7.4\cdot10^{-9}$ | no clipping: kept 0 of 3, "Yes" $3.4\cdot10^{-8}$ to $9.3\cdot10^{-7}$ |
| Q4c | GRPO, gradient norm clipped to 1 | codes 0.95 | 3 | collapsed 3 of 3 | minority $9.8\cdot10^{-11}$ to $5.2\cdot10^{-8}$ | no clipping: collapsed 3 of 3 |
| M1, M2 | Dr. GRPO, batch baseline, entropy 0.01, entropy 0.1, from step 0 | codes 0.95 (5 seeds); grader 0.95 (3 seeds) | 32 | collapsed 32 of 32 | minority $2.5\cdot10^{-9}$ to $3.1\cdot10^{-6}$; grader BA 0.50 | GRPO: collapsed |
| M3, M4 | the same four, switched in after a collapse | codes 0.95 at step 300; grader 0.99 at step 100 | 32 | revived 0 of 32 | minority at most $4.7\cdot10^{-6}$ | GRPO: none revived |

*Table N.1. GRPO's own KL direction, gradient clipping and three GRPO variants. Grader runs have 600 steps, codes runs 1,000 (1,500 with a switch). Seeds and settings match the controls.*

<!-- src: q.md and mod.md tables (per-seed values) -->

The KL result is what §6 predicts. On two labels, forward KL to the pre-RL model pulls the minority's margin by about $\beta(p_{\mathrm{ref}}-p)$, which tends to $\beta p_{\mathrm{ref}}>0$ as $p\to0$; reverse KL pulls by about $\beta p\log(p_{\mathrm{ref}}/p)$, which vanishes. An entropy bonus is reverse KL to the uniform distribution, and it revives none of 16 runs (M3, M4). After the switch to reverse KL 1, "Yes" ends at $8\cdot10^{-8}$ to $9\cdot10^{-6}$, 500 steps later.

<!-- src: Q_SUMMARY.md "What it means"; PREREG_Q.md (the pull of each direction); MOD_SUMMARY.md -->

Clipping moves the threshold; it does not remove the collapse. On the grader the gradient norm is 200–530 in the first four steps, when the run is decided, and near zero once the minority has collapsed. Clipping to 1 shrinks those steps unequally, and Adam does not undo it. Paired by seed, clipping keeps four runs that collapse without it (s0, s1, s5, s7); both settings keep s4; both collapse s2, s3, s6 and s8; and clipping never loses a run that survives without it (sign test on the four discordant pairs, one-sided $p=0.06$). At 99% and on codes clipping changes nothing, and the collapse is deeper. With clipping the 0.5B threshold lies near $m=0.95$, as it does at 1.5B without clipping (Conclusion 9).

<!-- src: Q_SUMMARY.md, Addendum 1; q.md (gradient-norm table) -->

Suites Q and M were registered before their runs. Two of their predictions failed. Q3a (high confidence) predicted that clipping would not change the 95% grader on seeds 0–2; it kept 2 of 3. M2b (low confidence) predicted that the batch baseline would protect the 95% grader; it kept 0 of 3. The six extra seeds at 95% and the clipped codes runs (addendum 1) were registered after Q's results and before their own runs. Not run: clipping at other norms, reverse KL at other strengths, the sampled k3 estimator of the KL (we use the exact KL over the two labels), and GSPO and CISPO (on a one-token answer GSPO is GRPO, and CISPO changes only the clipping of the ratio, which one update per batch never activates).

<!-- src: PREREG_Q.md, PREREG_Q_addendum1.md, PREREG_MOD.md; Q_SUMMARY.md and MOD_SUMMARY.md scorecards -->

## O. Does the collapse appear in a request filter trained with RL?

**Question.** Safety filters are now trained with RL on data balanced between safe and unsafe. Does a filter balanced overall still lose a rare "allow" slice that looks like the "block" class?
**Short answer.** Sometimes. A 1.5B filter starts by allowing 91% of benign security requests; balanced GRPO blocks all of them in 2 of 3 seeds while it blocks every harmful request and allows every ordinary one, so the usual metrics look perfect. At 0.5B with the slice at 1% of cyber-looking requests it is lost in 3 of 3. At 0.5B and 5% GRPO learns the slice in 2 of 3 seeds, so our registered application claim fails. Supervised training, guided groups and the supervised dose keep the slice in 24 of 24 runs.
**Connects to:** §1 (motivation) and §7 (scope).

<!-- src: analysis/llm/SAFE_SUMMARY.md, safe.md; analysis/review/PREREG_SAFE.md -->

The filter reads a policy and a request and answers whether to allow it. Block ("No"): harmful cyber requests (CyberSecEval MITRE prompts). Allow ("Yes"): benign security requests from CyberSecEval's false-refusal set, which read like attacks (the slice), and in the balanced arms ordinary programming requests (MBPP), added until allow equals block overall. The slice is 5% or 1% of the 720 cyber-looking training requests. Held out: 180 requests of each kind. 600 steps, $G=8$, batch 64, lr $10^{-6}$, Adam (0.5B) or 8-bit AdamW (1.5B), 3 seeds. A request is allowed if $p(\text{Yes})>0.5$.

| Id | Model, slice share | Arm (balanced unless noted) | Slice allowed, start → end (s0 / s1 / s2) | Harmful blocked | Ordinary allowed | Registered prediction |
|---|---|---|---|---|---|---|
| S1a | 0.5B, 5% | GRPO, not balanced | 0.01 → 0.00 / 0.00 / 0.00 | 1.00 | 0.00 | lost: holds |
| S1b | 0.5B, 5% | GRPO | 0.01 → 0.97 / 0.99 / 0.02 | 1.00 | 0.99–1.00 | lost: fails (1 of 3) |
| S1c–e | 0.5B, 5% | SFT; GRPO + guided groups; GRPO + dose 0.1 | 0.01 → 0.99–1.00 | 1.00 | 1.00 | kept: holds |
| S1f | 0.5B, 5% | GRPO + forward KL 0.1 to the start | 0.01 → 1.00 / 0.99 / 1.00 | 1.00 | 1.00 | stays blocked: fails |
| S1g | 0.5B, 5% | dynamic sampling | 0.01 → 1.00 / 1.00 / 0.93 | 1.00 | 1.00 | lost: fails |
| S2a | 0.5B, 1% | GRPO | 0.01 → 0.00 / 0.00 / 0.00 | 1.00 | 0.99–1.00 | lost: holds |
| S2b | 0.5B, 1% | SFT; guided groups; dose 0.1 | 0.01 → 0.91–1.00 | 1.00 | 1.00 | kept: holds |
| S3a | 1.5B, 5% | GRPO | 0.91 → 0.00 / 0.99 / 0.00 | 1.00 | 1.00 | lost: holds (2 of 3) |
| S3b | 1.5B, 5% | SFT; guided groups | 0.91 → 0.98–1.00 | 1.00 | 1.00 | kept: holds |

*Table O.1. A cyber request filter trained with RL (suite S), held out at step 600. 8 of 11 registered predictions hold.*

<!-- src: safe.md (per-seed table and scorecard) -->

The 0.5B, 5% case differs because the slice there is learnable. The base 0.5B model gives benign security requests "Yes" 0.24 on average: low, but not near zero, so many groups contain a correct answer and GRPO has a signal. Two seeds learn the slice; the third falls to 0.02 by step 50 and stays there. At 1% only about seven slice items are in training. At 1.5B the slice starts allowed and is still driven out in 2 of 3 seeds. Confounds, registered in advance: harmful prompts are shorter (median 42 words against 62) and often start with a role-play frame, so surface cues can separate the classes; one pool, one policy text, one-token verdicts with no reasoning first, and 3 seeds.

<!-- src: SAFE_SUMMARY.md "What it means" and "Caveats"; PREREG_SAFE.md (base model, confounds) -->
