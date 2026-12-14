# Novelty: what gets accepted, and what the closest work tells us (2026-12-14)

Merged from three reports in this folder:

- `VENUE_SURVEY.md` (Sonnet): 36 accepted RLVR papers at NeurIPS, ICLR and ICML 2025-2026. Coverage is partial:
  OpenReview began blocking automated requests partway through, and some ratings are inferred from abstracts.
- `COMPARE_MECHANISM.md` (Opus): 11 mechanism and theory papers.
- `COMPARE_FIXES.md` (Opus): 11 application and fix papers.

Reviewer analysis only. Nothing here changes the project branch.

## 1. What degree of novelty gets accepted

**Main track.** Analysis papers that made it had at least one of the following:

- a surprising headline on mainstream maths benchmarks with 1.5B-32B models (pass@k does not grow, spurious rewards
  still work, one example is enough);
- a newly named phenomenon with precise theory;
- a fix with measured gains;
- several models.

The closest main-track neighbours:

| Paper | Venue | Why it is close |
|---|---|---|
| Prompt Interference (Barakat et al., 2602.21189) | NeurIPS 2026 poster | Cross-prompt interference through shared weights |
| Reasoning Boundary Paradox (2510.02230) | NeurIPS 2026 poster | Negative interference plus winner-take-all |
| Lazy Likelihood Displacement (2505.18830) | NeurIPS 2025 poster | Mechanism borrowed from DPO work, newly named for GRPO |
| Expected Return Mode Collapse (2601.21669) | ICML 2026 main | Collapse onto few outcomes, with a fix |
| Implicit Curriculum (2602.14872) | ICML 2026 main | Theory on synthetic compositional tasks |

**Workshops** accept controlled failure-mode studies on narrow tasks and small models, for example:

- LLMs gaming verifiers (ICLR 2026 LLM Reasoning workshop);
- the limits of difficulty scaling (ICLR 2026 ICBINB, up to 3B).

Path Not Taken (2511.08567) shows the usual route: a workshop spotlight first, then a main-track paper.

**Where we sit.** The survey found no main-track paper whose only evidence was a known mechanism in a toy plus a
0.5B single-token setting. On novelty alone that is a workshop paper. Two things would move it up:

- a sharper theory result: our permanence boundary γ > α/β is a candidate if framed as the headline;
- the effect on a 1.5B-7B model with a maths-style or reasoning task.

## 2. The closest work, paper by paper

**Nothing scoops our main results. The mechanism itself is fully published.**

| Paper | Scoop risk | Aligns with us | Conflicts or caveats |
|---|---|---|---|
| Schaul et al. 2019, ray interference | Full, for the mechanism | Push through shared weights; plateau where the gradient vanishes; none in tabular or supervised learning | — |
| Razin et al., ICLR 2024, vanishing gradients | Partial | The lock-in; a supervised phase first as the fix | — |
| Li, Pandey and Chen (2611.13218) | Partial | Push-down of rarely rewarded answers; the m > 1/K threshold (we add the magnitude) | — |
| Barakat et al., NeurIPS 2026 | Partial, already credited | The kernel; pass@k against pass@1 | — |
| Fan et al. 2601.15609, "semantic coupling" | Partial, lower than feared | Training on one input type hurts held-out inputs of another, in a 4-dimensional toy | No imbalance, no supervised arm, no collapse to zero, no permanence or revival. Its LLM evidence is benchmark gains of about 1 point. It says **larger G makes things worse; we say group size is not a lever**. Its "non-negative coupling" is our *negative* interference; a footnote is needed |
| POPE (Qu et al. 2601.18779), new to our notes | Partial | Revives prompts with guided prefixes, close to our guided groups | — |
| Song, Kempe and Munos 2025 | Low | RL narrowing spreads across questions (measured as diversity, not success) | — |
| Mei et al. 2020 and 2021 | None | The "committal rate" gives our six-optimiser result a theory to cite | Read from abstracts only |
| F-GRPO; Nie (Sign advantage); He (AVSPO) | None | Their fixes still scale with ∇p on all-wrong groups, so they cannot revive, matching our 18/18 | — |
| RL Tango (2505.15034) | Partial | Grader collapse under class imbalance; fixed by class reweighting | Gives no collapse numbers and no ablation. Its setting differs: a 7B verifier that reasons first, smoothed per-batch weights and an imbalance that fades. **Not in direct conflict** |
| eXTC (2605.29076; not an "imbalanced-classification GRPO" paper as cited) | Partial, useful | A Qwen3-4B classifier that **reasons before its label** collapses to the majority under GRPO at 22% minority; class balancing fixes it | Evidence in a figure only. It is our first case with reasoning before the answer |
| Invisible Leash (2507.14843) | Partial | Already compares SFT with DAPO on the same data: SFT keeps coverage, DAPO shrinks it | Our "first RL-vs-SFT comparison" holds only "on skewed labels" |
| Guide (2506.13923) and GCPO (2510.07790) | Partial | **Our guided groups are numerically GCPO's update** (advantages √(G−1) and −1/√(G−1)) | Guide reweights the inserted answer by about π(correct) ≈ 1e-7, so **we predict Guide-style guidance cannot revive and GCPO-style can** |
| Pass@k Training (Chen et al. 2508.10751) | Partial | pass@k helps the minority | They find no pass@1 cost on hard tasks at 7B and 32B; we find a cost at matched progress. Different regimes; both can hold |
| Huang et al., reference resets (2611.14467) | Partial | Resets need enough steps per reset | No real conflict. Their "KL to the base fails" is reverse KL only |
| DAPO | None | — | Dynamic sampling moves in GRPO's direction, only rescaled, so it **cannot revive**. Clip-higher does nothing in our code: one update per batch, so the ratio is always 1 |
| DISCO; Maniyar; Rad et al.; Egashira et al. | None or partial | Rad et al.'s Youden J gives a clean "useless grader" measure (J = 0 when collapsed) | — |

## 3. Claims that survive as ours

1. GRPO against supervised training on the same **skewed** labels: both dip early, only RL fails to recover.
2. The grader skew sweep with numbers: it works at 90% and says "always No" at 95% and 99%, under Adam and SGD.
3. Questions the model could solve pushed into the zero-gradient state by interference: 15% at m = 0.9 against 1%
   balanced.
4. The negative half of revival: fixes that act only on all-wrong groups cannot revive. The positive half
   (supervised dose, guided groups) is partly anticipated by Razin and by POPE/GCPO.
5. The six-optimiser study.
6. The toy theory pieces: the permanence boundary γ > α/β, and pass@k failing when γ > k. The instructor's paper may
   overlap; he would be the advisor.
7. The magnitude of the odds law; Li et al. have its sign.

## 4. What to re-create, ranked (after the report; about 40 GPU-hours in total)

| # | Experiment | What it tells us | Cost |
|---|---|---|---|
| 1 | Guide-style (importance-weighted) against GCPO-style guided groups, as a revival test | A direct mechanism test of "only a non-vanishing push on the correct answer revives" | ~10 lines; 3-4 GPU-h |
| 2 | Schaul's off-policy mixing against Nie's Sign advantage in the codes revival and prevention grid | Same test from the other side: a push on the correct answer against a push on the wrong one | ~4.5 GPU-h |
| 3 | DAPO as shipped (dynamic sampling, clip-higher with 4 updates per batch, no KL), plus dynamic-sampling-only and balance-then-filter arms, on codes 95%, grader 90/95% and multiple choice 90% | The modern baseline every reviewer asked for; tests whether the most popular recipe is most at risk | half a day of code; 8-10 GPU-h |
| 4 | An exact RL Tango reweighting arm, plus a skew that fades from 95% to 60% | Whether our "count-based reweighting is insufficient" holds against their actual method and setting | ~40 lines; ~5 GPU-h |
| 5 | Fan's group-size claim on the codes, G = 4 to 32 | Resolves the one direct disagreement in the literature | ~6 GPU-h |
| 6 | Pass@4 then plain GRPO (Chen et al.'s best recipe) | Whether their pass@1 recovery holds in our regime | ~3 GPU-h; needs the switch fix below |
| 7 | No-GPU analyses: Razin's per-question reward spread on N4 and N6; Rad's Youden J for every grader; Invisible Leash's support counts on N4, N6 and G | Separates "started stuck" from "pushed into stuck"; gives standard metrics reviewers know | 0-1.5 GPU-h |

## 5. Candidates to flow back to the project branch

- **Write-up wording.**
  - Footnote Fan's opposite use of "non-negative".
  - Narrow "no paper compares RL with SFT" to "on skewed labels".
  - Say our guided groups are GCPO's update.
  - Cite POPE, Mei 2021, eXTC and Rad.
  - Restate "count-based reweighting fails" as "it prevents in some cells (1/√count 2/3 at 95%; inverse weights
    3/3 on the codes) but cannot revive".
- **A latent code bug.** `apply_switch` in `llm/codes.py` compares a switch against the parser defaults, so a switch
  back to a default value (for example `--adv grpo`) is silently ignored. Checked: every switch in R/D and G went from
  plain GRPO to a non-default value, so no past run is affected. Fix before any run that switches back.
