# Presentation plan: three-person split for the 20-minute talk (2026-12-01)

A proposal for the team, written from Azaan's work on the `azr` branch (`docs/story.md`, `docs/presentation.md`,
`docs/milestone_feedback.md`, `figures/`). It adds no results. Slide numbers in brackets are the slides of
`docs/presentation.md` on `azr`; figure names are files in `figures/out/` (see `figures/README.md` on `azr`).

The story and the order in `docs/presentation.md` are kept. What changes is the size: 19 dense slides is about
30 minutes for this material, and much of it is written for the instructor, not for the class. This plan trims it to
14 slides in three blocks and lists what moves to backup.

## The talk in one sentence

GRPO theory says no prompt can lose ground; that is true when prompts share nothing, and false when they share one
model, where a majority answer pushes a correct minority answer to zero.

**One running example for all three speakers:** 100 similar-looking prompts; 90 have correct answer A, 10 have
correct answer B. Introduce it on slide 2 and return to it on slides 7, 9, 10 and 12.

## Split

Suggested from who built what. Swap if you prefer.

| Speaker | Block | Slides | Time | Why this person |
|---|---|---|---|---|
| Simon | 1. The question and the setup | 1–5 | 6:00 | Built the simulator, the tabular policy and the identity check; summarized Thrampoulidis et al. |
| Azaan | 2. The guarantee breaks: minority collapse | 6–9 | 5:45 | Wrote up the failed main hypothesis and made these figures |
| Ankush | 3. When it happens, what fixes cost, takeaways | 10–14 | 6:15 | Ran the two-prompt example, the lever tests and the LLM runs |

Total 18:00, leaving 2:00 for handoffs and overrun. If questions are inside the 20 minutes, apply the cuts under
"If short on time" (about 15:00).

## Slide flow

### Block 1: Simon (6:00)

| # | Slide | Time | The one thing to say | Figure |
|---|---|---|---|---|
| 1 | Title [1] | 0:30 | The question as one line | none |
| 2 | Why care [2] | 1:30 | Training on checkable answers; a prompt at zero success gives no signal and is lost. Introduce the 90/10 example | none |
| 3 | What theory promises [3 + 4] | 1:30 | Each prompt's own update can only push it up. The three papers each cover one corner (one prompt, or prompts that share nothing) | the corners table |
| 4 | Our setup [5] | 1:30 | A toy where success is exact, with sharing turned up in steps: none, some, a lot | `ladder.png` |
| 5 | Without sharing, the theory is exact [6 + 7] | 1:00 | The known results reproduce, and no prompt ever falls. Handoff: "now turn sharing on" | `h1_identity.png` |

### Block 2: Azaan (5:45)

| # | Slide | Time | The one thing to say | Figure |
|---|---|---|---|---|
| 6 | With sharing, prompts move each other [8] | 1:15 | 93–97% of a prompt's movement comes from other prompts; our main hypothesis failed | `h2_sharing.png` |
| 7 | The finding: minority collapse [9] | 2:00 | As the majority share grows, the minority's success goes to zero while the majority learns. Supervised training loses nothing | `dose_response.png`, `trajectory.png` |
| 8 | It is harmful [10] | 1:00 | At 90/10 the untrained model beats the trained one when given 8 tries | `harm.png` (left panel) |
| 9 | Why: the majority pushes [11] | 1:30 | Not starvation: the majority's update lowers the minority 4–17 times harder than the minority lifts itself. Handoff: "when does this happen?" | `push.png` |

### Block 3: Ankush (6:15)

| # | Slide | Time | The one thing to say | Figure |
|---|---|---|---|---|
| 10 | The simplest case: two prompts [13 + one line of 15] | 1:15 | Three outcomes by how much the two prompts overlap: never falls, falls and recovers, stays down. Recovery usually takes far longer than a training run | `two_prompt_phase.png` |
| 11 | When it cannot happen [14] | 1:15 | The instructor's condition rules it out. Collapse needs three things: sharing, classes that work against each other, imbalance | `t30_condition.png` |
| 12 | Fixes, and what each costs [16 + 17] | 2:00 | Four rows: forward KL, resets, pass@k, group size. None fully protects; pass@k keeps the minority but lowers first-try success | `t31_levers.png` |
| 13 | Beyond the toy [18] | 0:45 | A small transformer collapses the same way; two small LLMs did not, and we do not know why yet | none |
| 14 | Takeaways [19] | 1:00 | Three lines: exact without sharing; fails with sharing; every fix costs something | none |

### If short on time

Cut in this order: slide 13 becomes one sentence on slide 14; slide 5 drops to 30 seconds; slide 8 merges into
slide 7.

## What to keep out of the main talk

Move to backup or drop. Backup slides B1–B5 of `docs/presentation.md` already cover most of the questions these
invite, and `docs/story.md` section 9 has the answers.

| Leave out | Say instead |
|---|---|
| Internal labels: H1–H5, T11, T30–T33, A1–A5, batch names | "our main hypothesis", "the lever test" |
| Statistics terms: Holm p-values, confirmatory/exploratory, 16/16 cells | "we wrote predictions down first, and repeated it on 20 fresh tasks" |
| The weight formula for each rule (1 − 1/G, 1/√(p(1−p)), arcsin) [3] | "the weight is never negative" |
| KL resting points, two stable points, the group-size hypothesis [6] | One figure and "the known results reproduce" |
| Lean proofs | Backup B4 only |
| The odds-law formula, c and m* [11] | "at 90/10 the push is about nine times the pull" in words; the formula in backup |
| "What majority means" [12] | Backup B2 |
| "Does it last?" as its own slide: γ > α/β, flow times 1e2–1e12 [15] | One sentence on slide 10 |
| Reverse KL and warm-start rows of the lever table [16] | Backup |
| pass@1 against pass@k as its own slide [17] | One line on slide 12 |
| K = 3, vocabulary size, 4-token answers [18] | Backup B3 |
| The "known vs ours" paragraph [19] | One spoken sentence; the table in backup |
| Extreme numbers: 1e-17, 10^21, 4.7 orders of magnitude, run counts | "practically zero", "thousands of runs" |
| Our own open disagreements (λ values for H2, best group size) | Not in the talk |

Rule for all 14 slides: one figure, at most three bullets, no symbol that was not explained aloud.

## Points for Azaan

- Slide 16 says pass@k "fails when γ > k". The corrected statement
  (`analysis/review/PREREG_v3d_addendum11.md`, Amendment 1) is that the collapsed state is stable *only* when γ > k:
  the condition is necessary, not sufficient, and pass@4 does not collapse from a uniform start at m = 0.9. The row
  is cut from the main talk in this plan, but the backup wording should say "can fail when γ > k".
- Keep the corners table on slide 3 as it is: it is the instructor's own framing of the project.
- Credit the instructor for the condition on slide 11, as `docs/story.md` already agrees.

## Before the talk

- Each speaker builds the figures locally (`python figures/make_figures.py`, then
  `python figures/compute_figures.py trajectory`); `figures/out/` is git-ignored.
- One timed read-through together: each block should land within 30 seconds of its time.
