# Is minority collapse in RLVR a real-world risk? A literature check (2026-12-12)

Question: is the effect we study (a majority class of prompts pushing a minority class's success toward zero
under RL with verifiable rewards) meaningful outside our constructed settings, and if so where and when?

Method: three readers covered three areas: mixed-domain RL, loss of rare correct answers within a task, and
skewed labels inside one shared answer format. Each read the abstract, introduction and main results of each
paper. The two claims this note leans on most were re-checked against the papers' text (RL Tango section 3.2;
2606.15455 sections 1-3). Numbers marked "(table)" came from a fetch tool's summary of a table and should be
checked before they are quoted in the report.

## Verdict

- **The strong form is not shown anywhere.** No paper shows a majority class of prompts driving a minority
  class to near-zero success in realistic LLM RLVR. Our own GSM8K runs (C2, C10) and the mixed-domain papers point
  the same way: when the classes have different correct outputs and the model can already tell them apart,
  imbalance alone does little.
- **Weaker forms of the same mechanism are well documented.**
  - **Within one task:** the problems the model rarely solved at the start are lost while average accuracy
    rises.
  - **Single shared decisions with skewed labels** (a verifier's yes/no, a multiple-choice letter, the language
    of the reasoning): here the majority does take over.
- **The risk is narrow, predictable and silent.** It matters when four conditions meet:
  1. the minority competes with the majority for the same output;
  2. the model cannot yet separate the minority, so the minority starts with low success;
  3. the reward is binary and sparse with small groups, so all-wrong groups give no gradient;
  4. nothing anchors the policy to the base model (no forward KL), and training runs long.
- **Imbalance matters least of the conditions.** It speeds the effect up but rarely causes it alone.

## Evidence by area

### 1. Mixed domains in RL post-training: mostly against the strong form

- **Small losses from imbalance alone.** DISCO (2505.15074) trains GRPO at 75% on one domain and about 8% on each
  of the others. The minority domains end about 1–2 points below balanced training (IMDB 89.6 → 87.8). The paper
  gives no base-model score per domain.
- **Losses come from conflict between domains, at any balance.**
  - Li et al. (2507.17512): Countdown RL drops code from 67.5 to 29.6, and a math+puzzle mix drops code by 22.6
    points.
  - Tsymboi et al. (2609.01572): joint RL on instruction following and function calling lowers function calling
    below its start (61.2 → 54.5).
- **Tasks stall rather than fall.** Wu et al. (2510.19178) find squared gradient norms differ up to 15× between
    tasks, but the paper does not show any task falling. Multi-Task GRPO (2602.05547) reports tasks that
    "stagnate", with many all-same-reward prompts for ARC.
- **RL forgets less than supervised training**, in five independent papers: RL's Razor 2509.04259, Retaining by
    Doing 2510.18874, Lai 2507.05386, Huan 2507.00432 and Zhu 2608.03573.
    - Zhu et al. (Table 4): sequential supervised training changes untrained tasks by −8 to −12 points, while
      RL changes them by +8 to +10.
    - The proposed reasons are on-policy data, small KL distance from the base model, and sparse, nearly
      orthogonal updates.
- **Gap:** no paper sweeps the mixture ratio (50/50 down to 95/5) and compares each minority with the base model.

### 2. Rare correct answers within one task: well established, modest size

- **RLVR shrinks what the model can solve at large k while pass@1 rises.** At least seven groups report this;
  Yue et al. (2504.13837) is the reference result.
  - Typical losses at pass@256 on maths are 1–7 points (for example MATH500 96.2 → 93.0, table).
  - Losses are larger out of distribution and on SQL. DPH-RL (2509.07430) reports Spider pass@16 falling from
    93.2 to 80.6.
- **Overtraining (2606.15455)** gives the closest within-task analogue of our mechanism.
  - Over training, the weight of groups with 7 or 8 correct out of 8 rises from 16.0% to 64.3%: easy,
    nearly-solved prompts take over the update.
  - Pass@1 on MinervaMath and OlympiadBench stays flat (37.3 → 37.7) while pass@256 falls from 75.2 to 70.6.
  - Training only on prompts the model never solves raises pass@256 above the base model (verified in the
    text).
  - About 21% of problems the base model could solve are lost, against a net loss of about 12% (table).
- **The prompts at risk are the ones with low starting success.**
  - F-GRPO (2602.06717): solutions that were rare under the base model lose the most probability.
  - Song et al. (2509.06941): narrowing on solved problems carries over to unsolved problems, which get no
    gradient. This is a push across prompts through shared parameters.
- **All-same groups give no gradient for a large share of training.** They make up 30–99% of batches
  (2509.21880).
- **Known fixes:** forward KL (2509.07430), up-weighting negative samples (2506.01347), F-GRPO, pass@k-style
  rewards, and training on hard prompts.
  - These match what protected in our N2 and N3 runs.
  - They are research additions, not defaults: the widely copied DAPO recipe has no KL term.
- **The effect is partial.** Nothing in the literature resembles our 1e-6 collapse, and some benchmarks show
  RL ahead even at large k.

### 3. Skewed labels in one shared answer format: where takeover is documented

- **RL-trained verifiers.** RL Tango (2505.15034, section 3.2, checked in the text) trains a verifier with RL.
  - Early generator outputs are mostly wrong, so the verifier "quickly collapses" to always answering
    "incorrect", which the authors call a locally stable trivial solution.
  - They fix it by reweighting the advantage by class, in proportion to 1/√(class count).
  - The paper gives no numbers on the collapse. Even so, it is the one naturally arising case with our exact
    structure: one output token, mutually exclusive answers, an imbalance set by the policy's own pass rate, and
    sparse binary reward.
- **Multiple-choice letter.** Maniyar et al. (2608.15445) train GRPO with the answer always A.
  - Accuracy falls toward chance (Llama-3.1-8B 0.82 → 0.31; A-rate 0.26 → 0.94), and the bias spreads to MMLU.
  - Models reason to the right answer and still answer A.
  - This is the only clean demonstration, but it uses 100% skew and has no supervised baseline.
  - PA-GRPO (2603.21016) finds that GRPO on balanced keys reduces letter bias.
- **Language of the reasoning.** In Cross-lingual Collapse (2506.05850), GRPO on translated GSM8K moves the
  reasoning to English within 100–250 steps.
  - Llama-3.2-3B's Ukrainian share falls to 0.3% while accuracy rises 17 points.
  - What collapses is the minority form, not correctness. It depends on the model: Qwen's Ukrainian stays at
    99%.
  - Multilingual GRPO mostly transfers positively (2608.13698).
- **Minority preferences in RLHF.** Preference collapse (2405.16455) and MaxMin-RLHF (2402.08925) are mostly
  theory and synthetic groups. Kirk et al. (2310.06452) show reduced diversity.
- **Gap:** no paper compares RL with supervised training on the same skewed labels. So no paper separates "RL
  overrode what the model knew" from "the model learned the label prior". Maniyar's finding that models reason
  to the right answer and still answer A is the strongest hint that it is more than the prior.

## When it becomes a risk

| Condition | Evidence | Strength |
|---|---|---|
| The minority competes for the same output as the majority (one token, verdict or format) | RL Tango, Maniyar, Cross-lingual Collapse, our N1–N3. Mixed domains with different outputs show small losses (DISCO, our C2) | Decides the outcome |
| The minority starts with low success: the model cannot separate it, or rarely solves it | 2606.15455, F-GRPO, Song et al., our N1 (codes) against C2 (procedures the model already told apart) | Strong |
| Binary sparse reward with small groups, so a low minority gets no gradient and does not come back | 30–99% of batches are all-same groups; our N3 (zero gradient after the fall, no recovery under RL, recovery under supervised training) | Strong as a mechanism |
| No forward KL or other anchor, and long training | DAPO has no KL; losses grow with training (Yue, 2606.15455); forward KL protects (DPH-RL, our N2/N3) | Strong |
| Imbalance | Speeds the effect up; alone it costs 1–2 points (DISCO) | Weakest |

**Where to expect it in practice, from most to least likely:**

1. **RL-trained verifiers, judges and reward models with a yes/no output.** The label ratio follows the policy's
   pass rate, often 70–90% one way. Collapse is documented, though not quantified.
2. **Hard prompts inside a task**, lost silently while pass@1 rises. The losses are modest and the fixes are
   known.
3. **Classification-like RL with skewed labels**: multiple choice, single-label decisions, routing or tool choice.
   The evidence covers only constructed 100% skew.
4. **The form of the output**, such as the language of the reasoning, rather than its correctness.

**Where to expect little:** mixtures of reasoning domains with different outputs that the model already tells
apart, like our GSM8K procedures.

## What this means for the project

- **Reframe the claim.** The project's claim should be a mechanism that predicts when it happens, not
  "minority collapse is a general RLVR hazard". The prediction is: shared output, plus low separation, plus
  sparse binary reward, plus no anchor. Then the GSM8K null result is part of the story, not a problem for it.
- **Two measurements nobody has made, which we can.**
  - (i) GRPO against supervised training on the same skewed labels, with losses split by the base model's
    confidence on each prompt. N4 does this.
  - (ii) A sweep of the imbalance. N4 does this for the letter; nobody has done it for domain mixes or verifiers.
- **Most relevant real-world test:** a yes/no verifier trained with GRPO on real model solutions at their natural
  label ratio. Measure recall on the minority verdict against supervised training on the same labels and against
  class reweighting.

## Citations in the earlier unverified summary

| arXiv id | Finding |
|---|---|
| 2506.05607 | Wrong: about image super-resolution |
| 2512.22740 | Wrong, and withdrawn for data leakage. Do not cite |
| 2510.19178 | Overstated: the 15× is a squared gradient norm, and no task is shown to degrade |
| 2605.27996 | About reward-model bias moving to correlated proxies, not class imbalance |
| 2607.20543 | Weak: a small effect, and its tables are internally inconsistent |
| 2511.16231 | Theory only |
| 2607.07178 | About multi-task agentic RL, not loss within a task |
| 2608.15445, 2603.21016, 2602.05547, 2608.03573, 2602.06717, 2605.00365, 2606.15455, 2509.07430, 2509.06941 | Exist and broadly match how they were described |
