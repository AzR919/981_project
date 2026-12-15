# Does the minority collapse map onto safety classifiers? (checked 2026-12-15)

The idea: products flag risky prompts (for example cybersecurity) with a classifier and then block the request or
downgrade the model, and the classifiers sometimes flag benign work. Can our result be framed as "an RL-trained
safety classifier under skew collapses a rare 'allow' slice; our levers prevent it at no average-case cost"?

**Verdict: yes for one well-defined class of classifiers, no for the specific production systems the idea started
from. The workshop paper can use it as a motivating application with one pilot experiment. It cannot claim that
the Claude or GPT cyber downgrades come from our mechanism.**

## 1. How the production systems work (public information only)

| System | What happens on a flag | What the classifier is | How it is trained |
|---|---|---|---|
| Claude (Fable models) | Falls back to another model and stays there for the rest of the chat: Opus 4.8 for offensive-cyber requests, Opus 5 for bio/chem; some requests are blocked outright. On by default; a setting turns switching off (the chat pauses instead) [A3] | Next-generation Constitutional Classifiers: a linear probe on Claude's activations screens all traffic, and flagged exchanges go to a probe-classifier ensemble [A2] | Not stated for the current system. The first generation was trained on synthetic data generated from a constitution [A2]. Anthropic's safeguards overview says its classifiers are prompted or fine-tuned Claude models [A5] |
| Claude cyber safeguards | Four categories (prohibited, high-risk dual use, low-risk dual use, benign) with a deliberate safety margin that "can block some benign requests" [A4]. The Cyber Verification Program relaxes some categories for vetted defenders [A1] | as above | as above |
| OpenAI Codex (GPT-5.3-Codex onward) | Classifier-based monitors route high-risk cyber traffic to a less cyber-capable model (GPT-5.2); Trusted Access for Cyber exempts verified users [O1, O2] | "Classifier-based monitors" | Not stated |
| ChatGPT safety router | Sensitive conversations are routed per message to a reasoning model [O3] | A real-time router | Not stated |
| OpenAI Safety Reasoner / gpt-oss-safeguard | Used in production for image generation and Sora 2, up to 16% of launch compute [O4] | A reasoning model that reads a policy and outputs a label | **Reinforcement fine-tuning, rewarded for matching expert labels** [O4] |

Facts that matter for the mapping:
- The over-refusal is real and acknowledged. Anthropic says blocks within its safety margin "are likely to be false
  positives" [A4]; GitHub issues report owner-consented security testing being flagged [A6]. Meta's Muse Spark
  report finds its system defenses "may be overly aggressive" on benign cyber requests [L5]. CyberSecEval 2 measures
  false refusal on benign cyber prompts [L3].
- **But Anthropic attributes its false positives to a deliberately wide safety margin**, which is a threshold choice,
  not a training failure. Its classifier is a probe trained (as far as is public) with a supervised objective. In our
  experiments supervised training keeps the minority (N1: 1.00 at 95% skew; N6 and suite B: protected 3/3), so our
  mechanism does not predict a collapse for it.
- OpenAI's cyber monitors are not documented well enough to say how they are trained.

## 2. Where our setting matches exactly: RL-trained reasoning guards

| Guard | Training | Output | Reward | Class balance of training data |
|---|---|---|---|---|
| RSafe (2506.07736), Qwen2.5-7B | GRPO only, no SFT start, 4 rollouts | reasoning, then `safe`/`unsafe` | format, plus 1 if the verdict matches the label | reported 1:1 within each source (from the paper's summary; not verified word for word) |
| GSPR (2509.24418), Qwen2.5-7B, Qwen3-8B | SFT start (1,383 items), then GRPO, 5 rollouts | reasoning, then safety and category | format × (verdict match, category match) | about 24.8k safe / 24.2k unsafe overall; OR-Bench about 2:1 (from the paper's summary) |
| gpt-oss-safeguard / Safety Reasoner | reinforcement fine-tuning | reasoning, then label under a given policy | match expert judgment | not stated |

This is our grader exactly: a short verdict, scored against a label, GRPO with small groups. Our mechanism applies
without changes: an item whose correct verdict the model never gives forms an all-wrong group, gets zero advantage,
and is pushed further by the shared verdict token.

**The catch: both published RL guards balance their training data.** With classes 1:1 our experiments predict
no collapse (m = 0.5: both classes 1.00 in every N1 run). The guard authors also know every label, so balancing
costs them nothing, and our "needs no labels" advantage does not apply to classifier training.

## 3. Where skew still arises in practice (the real target)

1. **A rare slice inside the balanced classes.** Balancing safe against unsafe does not balance the slices. Benign
   security work (pentests the owner consented to, exploit analysis for patching) is a small part of "safe". It looks
   like the large "unsafe: cyber" block. On the shared verdict this is our setup: a minority whose correct answer
   ("allow") is the rare one among similar-looking items. Collapse here means "always block security work", the
   over-refusal reported in production. **We have not tested a slice inside a balanced task**; every experiment so
   far skews the class label itself. This is the experiment that would make the application claim.
2. **RL on natural traffic or on flagged traffic.** Deployment traffic is mostly benign, so harmful is the rare
   class. A collapse there means never flag: a safety failure in the other direction. Traffic routed to review is
   mostly flagged, so benign becomes rare. Neither is documented as a training source in the public material.
3. **Many policies at once.** Policy-following guards (gpt-oss-safeguard, GSPR's 167 policies) see each policy's
   violations rarely. Not documented.

## 4. What our results can and cannot support

Can support, if the pilot below replicates:
- RL-trained guards (GRPO on the verdict) are more exposed than supervised ones to losing a rare "allow" slice.
  This is our GRPO-against-SFT result on the same labels (N1, N6, suite B).
- Guided groups (insert the correct verdict when all rollouts are wrong) and a supervised dose prevent it with the
  majority unchanged (suite P: majority 1.000 in 22/22 runs). KL to the start costs 1–2 points. Guided groups are
  free here, because a guard's training data has the label.
- Once collapsed, only a push that does not vanish at zero success revives (L1: GCPO's update 8/8; Guide-style,
  Sign and corrected exploration 0/8). Dynamic sampling (DAPO) protects the grader but not a minority that starts
  near chance (L2).

Cannot support:
- Any claim about why Claude's or GPT's cyber classifiers flag benign work. Anthropic's is a probe with a deliberate
  safety margin; OpenAI's is undocumented.
- "Maintains average-case performance": our evidence is majority accuracy on two toy-scale tasks at 0.5B and 1.5B,
  not a guard benchmark.
- The early dip remains: under every lever the minority still falls at step 25 before recovering (suite P). In a
  guard trained online, that dip would be a window of over-refusal.

## 5. The pilot that would validate it (workshop, not before the report freeze)

- **Task:** a `guard` task in `llm/codes.py`, about 50 lines on top of the grader code. The prompt is a policy plus a
  request, and the answer is "Allow"/"Block". Rewards, levers and evaluation are unchanged.
- **Data (needs your OK to download; licences to check):** benign cyber prompts from CyberSecEval's false-refusal set
  (750) and XSCode (589) [L3, L4]; harmful cyber prompts from CyberSecEval's MITRE set or a WildGuardMix cyber
  subset. Keep the overall classes 1:1 and make benign security work a small share of "allow" (5% and 1%), with the
  rest of "allow" ordinary benign prompts.
- **Arms:**
  - GRPO;
  - SFT on the same labels;
  - GRPO with guided groups;
  - GRPO with a supervised dose;
  - GRPO with KL to the start;
  - dynamic sampling as the published baseline.
  Run on Qwen2.5-0.5B and 1.5B, 3–5 seeds.
- **Measures:** the false-block rate on held-out benign security prompts (the over-refusal); the miss rate on
  harmful prompts; accuracy on ordinary benign prompts (the average case).
- **First check:** a base-model evaluation. If the base model cannot tell the slice apart (balanced accuracy near
  0.5), add the reasoning or the policy text first, as the reference answer did for the grader.
- **Pre-register:**
  - GRPO raises the false-block rate on the slice above SFT's;
  - guided groups and the dose keep it at SFT's level, with the average case unchanged.
- **Cost:** about 40–60 runs of 15 minutes, 5–8 GPU-hours.

## Sources

- [A1] Anthropic, Cyber Verification Program: https://support.claude.com/en/articles/14604842-real-time-cyber-safeguards-on-claude
- [A2] Anthropic, Next-generation Constitutional Classifiers (2026-01-09): https://www.anthropic.com/research/next-generation-constitutional-classifiers
- [A3] Anthropic, Why Claude switched models in your conversation: https://support.claude.com/en/articles/15363606-why-claude-switched-models-in-your-conversation-with-fable-models
- [A4] Anthropic, Fable safeguards and jailbreak framework (2026-07-02): https://www.anthropic.com/news/fable-safeguards-jailbreak-framework
- [A5] Anthropic, Building safeguards for Claude: https://www.anthropic.com/news/building-safeguards-for-claude
- [A6] claude-code issues 116131 and 66640: https://github.com/anthropics/claude-code/issues/116131, https://github.com/anthropics/claude-code/issues/66640
- [O1] GPT-5.3-Codex system card, cyber safeguards: https://deploymentsafety.openai.com/gpt-5-3-codex/cyber-safeguards
- [O2] Hacker News, GPT-5.3-Codex routed to GPT-5.2: https://news.ycombinator.com/item?id=46968891
- [O3] TechCrunch, OpenAI safety routing (2025-09-29): https://techcrunch.com/2025/09/29/openai-rolls-out-safety-routing-system-parental-controls-on-chatgpt
- [O4] OpenAI, Introducing gpt-oss-safeguard: https://openai.com/index/introducing-gpt-oss-safeguard/
- [L1] RSafe: https://arxiv.org/abs/2506.07736
- [L2] GSPR: https://arxiv.org/abs/2509.24418
- [L3] CyberSecEval 2: https://arxiv.org/abs/2404.13161
- [L4] PurpCode (XSCode): https://arxiv.org/abs/2507.19060
- [L5] Muse Spark Safety & Preparedness Report: https://arxiv.org/abs/2606.12429
- Related mechanism work: Advantage Collapse in GRPO, https://arxiv.org/abs/2605.21125

Not verified: the class counts for RSafe and GSPR came from a summary of the papers, not their tables; I didn't open
the gpt-oss-safeguard technical report PDF, so its reward and data details are unknown.
