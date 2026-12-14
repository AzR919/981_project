# Is it publication-worthy? Verdict of four reviews (2026-12-14)

Kept on branch `publication-review`, apart from the project. The reviews:

- **A, rigour** (`PUB_REVIEW_A.md`): read our write-ups, pre-registrations and raw data.
- **B, novelty and scope** (`PUB_REVIEW_B.md`): read the literature notes and searched the web.
- **C, venue fit** (`PUB_REVIEW_C.md`): a mock review scored for three venues.
- **Cold** (`PUB_REVIEW_COLD.md`): had no project context. It saw only the seven headline claims, the code, the raw
  data and its own literature search, so our framing could not shape its view.

All four used Opus.

## Verdict

**Yes for a workshop, after a rewrite. TMLR after about two weeks of robustness work. Not a main conference this
cycle.** All four reviewers agree on this, including the one without our context.

| Review | Scores | Where |
|---|---|---|
| A | technical quality 5/10 (toy half about 7, LLM half lower) | – |
| B | novelty and significance 4/10 (5 after reframing, 6 with chain-of-thought or ≥ 7B) | workshop or TMLR |
| C | overall: main track 4, workshop 7, TMLR 6 | workshop now; TMLR in about two weeks |
| Cold | soundness 5, novelty 3, significance 3 | workshop as is if framed honestly; TMLR after reframing |

## What every reviewer agreed on

1. **The effect is real and reproduces.** Scorers regenerate byte for byte (A), and the cold reviewer recomputed the
   key numbers from the raw JSON itself. No train/held-out leakage was found.
2. **The mechanism is known; the measurements are ours.** The push through shared weights is ray interference
   (Schaul et al. 2019). The lock-in is the vanishing softmax gradient (Razin et al., ICLR 2024; Mei et al.) plus
   GRPO's zero advantage on all-wrong groups. The grader collapse is described in RL Tango (2505.15034), which fixes
   it with class reweighting. What is ours:
   - GRPO compared with supervised training on the same skewed labels;
   - the skew sweep and the 90/95% grader cliff;
   - the prevention and revival grid;
   - the six-optimiser study;
   - small theory pieces: the permanence boundary and pass@k failing when γ > k.
3. **Scope is the main weakness.** Every collapse is in a task where one fixed answer earns the majority's reward:
   label tokens, letters, Yes/No, one 0.5B model, a skew we imposed. The one free-form task (GSM8K) did not
   collapse.
4. **Statistics are thin in the LLM half.** Most cells have 3 seeds, there are almost no intervals, and there is no
   correction across about 95 predictions. Rerunning the same seed moves results by up to 0.03.

## New problems the reviews found

| Problem | Found by | Checked | What to do |
|---|---|---|---|
| The lock-in is a vanishing signal on the correct answer, not only GRPO's zero advantage. Rules that give all-wrong groups a gradient (NSR, pm_alpha, virtual samples) also collapse, because their gradient scales with π(1−π). | Cold, B | Agrees with our own NSR runs (18/18 fail to revive) | Reword claim 6: revival needs a non-vanishing push on log π(correct): a KL to the pre-RL model, a supervised loss, or an inserted correct answer. Present GRPO's zero advantage as the sharpest case. |
| No gradient clipping (`llm/codes.py:684` clips at infinity). The one late grader collapse at 90% followed two isolated gradient steps of norm 105 (step 918) and 405 (step 962) after a long zero-gradient stretch. | C, Cold | **Verified** from the raw per-step log | Rerun the late-collapse and grader cells with clipping at 1.0 before claiming anything about late collapse. |
| Prevention ranking. On multiple choice, class weights give the best held-out minority (0.55); on codes, class weights and pass@k prevent 3/3. KL partly "prevents" by freezing the model. | Cold | Matches `G_SUMMARY.md` | Do not rank KL, dose and guided groups above class weights for prevention. Their real edge is revival and un-sticking stuck questions. |
| The warm-start pool shrinks with the skew (10 minority codes at 99%), so the knowledge dose is confounded with data scarcity at every skew, not only at 99%. | Cold (A noted 99% in v7) | Code path `codes.py:467-494` | Draw the warm start from a fixed pool independent of m. |
| Seed is confounded with the choice of label tokens (`pick_labels`). | Cold | Code | Decouple labels from seeds; use ≥ 5 seeds where survival is near 50%. |
| "Initially solved" is false on codes and on the grader without the reference: the minority starts at chance. | Cold | Numbers match | Say "a minority the model can learn" there; keep "initially solved" for multiple choice and the grader with the reference. |
| Lion and Muon were never run at small steps on the 90% grader, so step size is confounded with update geometry. | Cold | Matches our runs | Either run small-step Lion and Muon or drop the geometry reading. |
| Post hoc "early dip decides" story. | A | Already labelled post hoc on vermillion; `SGD2_SUMMARY.md` now says the skew decides and momentum sets the depth | Pre-register and test it on fresh cells if it is kept. |
| Exceptions on GSM8K not reported: one run ends at 0.68 and one batch-16 run at 0.0. | Cold | Not rechecked | Report them. |
| Theory attribution (the non-negative-interaction condition is the instructor's). | C | Traced to the 2026-11-26 meeting | Resolved for a paper: the instructor would be the advisor. Cite his paper if it overlaps. |

## The story to tell

When a minority shares a short output with the majority, RL with verifiable rewards can erase it while supervised
training on the same labels does not. Both dip early. Under RL, a minority pushed below the point where correct
answers are still sampled loses its learning signal and stays down. Whether that happens depends on the skew,
the step size and the update rule, and on prior knowledge. Revival needs a push on the correct answer that does not
vanish. GSM8K's free-form reasoning is the boundary of the claim. Lead with the RL-trained grader. Credit ray
interference, Razin et al., RL Tango and Li, Pandey and Chen up front.

Suggested title (B): *When the Majority Label Wins: Interference and Zero-Advantage Lock-In in GRPO on Shared-Label
Tasks.*

## Path to each tier

| Tier | What it needs | Cost |
|---|---|---|
| Workshop | The rewrite above; related-work table (read Fan et al. 2601.15609, "semantic coupling", first); intervals on headline cells; the claim fixes in the table above | no GPU |
| TMLR | Workshop items, plus 8 seeds on headline cells, clipping rerun, fixed warm-start pool, labels decoupled from seeds, small-step Lion and Muon, a pre-registered early-dip test, modern baselines (dynamic sampling, clip-higher, entropy bonus) | about 30-40 GPU-h on eight 4090s, about two weeks |
| Main track | TMLR items, plus a grader that reasons before its Yes/No, at 1.5-7B, on the model's own outputs at their natural failure rate, against RL Tango's reweighting; a second model family | about 150-250 GPU-h and 3-4 days of engineering |

## For the course report (due Thursday)

No new runs are needed. Adopt the framing above. Fix claims 5 and 6 to match the data, and state the scope limits
plainly: one 0.5B model, single-token answers, imposed skew, 3 seeds.
