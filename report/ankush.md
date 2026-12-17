# Minority Collapse under Shared Parameters in Reinforcement Learning with Verifiable Rewards

Ankush Singh, Simon Doan, Azaan Rehman (Simon Fraser University)

<!-- src: milestone.tex (author block); working title from the brief -->

## Abstract

Reinforcement learning with verifiable rewards (RLVR) is increasingly used to train models that give short answers, such as graders that judge a solution correct or incorrect. In such tasks the training data are often skewed toward one answer. We study GRPO, a standard RLVR algorithm, when prompts with different correct answers share parameters and one answer is correct on most prompts. In a synthetic task and on a 0.5B-parameter grader, GRPO drives the probability of the minority answer below $10^{-3}$ under strong skew: in every grader run at a 99% majority, with or without gradient clipping, and in 8 of 9 at 95% (4 of 9 with clipping). Supervised training on the same labels does not. A two-prompt softmax-linear model gives the condition under which the fall starts, a sufficient condition under which no prompt's success decreases, and the condition under which a collapse persists. Several methods prevent the collapse. After a collapse, only updates whose push on the correct answer does not shrink with that answer's probability revive it: forward KL to the pre-RL model does, the reverse KL that GRPO uses does not. On free-form GSM8K we find no collapse.

<!-- src: G2, G3, T1, T2, E2, E3, E5, R1, R2, B1-B3; motivation: P10, P13 -->

## 1 Introduction

RLVR is a framework for fine-tuning a language model. The model answers prompts, a program checks each answer, and training maximises the expected check score. GRPO [Shao et al., 2024] is one algorithm within this framework. It samples a group of answers per prompt and normalises each reward by the group's mean and standard deviation. All prompts share one set of parameters, so an update that raises the success probability on one prompt also changes it on the others.

<!-- src: P18 -->

Skewed answers arise naturally in this setting. A grader trained on a model's own solutions sees mostly wrong solutions when the model is weak, so "incorrect" is the right answer on most prompts. Zha et al. [2025] train such a verifier with GRPO and report that it collapses to always predicting one label. Zhou et al. [2026] report a GRPO-trained classifier that over-predicts the majority class on one dataset. Both treat the collapse as an obstacle and add class reweighting or balancing. Neither measures when it occurs or what reverses it.

<!-- src: P10, P13; TODO(check): confirm against the PDFs that neither paper measures the onset or a reversal -->

We study this collapse directly. The training prompts have different correct answers, and one answer is correct on a share $m$ of them. We ask three questions. Does GRPO keep the minority answer on the prompts where it is correct? Does supervised training on the same labels behave differently? Which changes to the update prevent a loss, and which reverse one?

<!-- src: none -->

The mechanism behind it is known. Schaul et al. [2019] show, in a contextual bandit with shared parameters, that negative interference creates winner-take-all regions where progress on one context stalls or reverses another. Razin et al. [2024] prove that the expected gradient for an input vanishes when its reward standard deviation under the model is small. Li, Pandey and Chen [2026] show a related push-down for wrong answers that a verifier accepts. We claim no priority for the mechanism. We contribute measurements under a controlled skew, a small exact model, and a systematic test of fixes.

<!-- src: P1, P2, P8; open: A5 -->

**Contribution 1 (collapse under skew, not under supervised training).** In a registered toy test, the share of minority prompts absorbed is higher at $m=0.9$ than at balance on all 20 fresh tasks in all 16 cells; supervised training absorbs no prompt. On a 0.5B grader, GRPO collapses the minority answer in 3 of 3 runs at $m=0.99$ and 8 of 9 at $m=0.95$, and keeps it in 3 of 3 runs at $m=0.9$ over 500 steps. With gradient clipping at norm 1 it still collapses at $m=0.99$, but at $m=0.95$ only in 4 of 9 runs. Supervised training keeps it at $m=0.95$ and $0.99$ (Section 4).

<!-- src: T1, T2, G1, G2, G3 -->

**Contribution 2 (a two-prompt model).** In a softmax-linear model with two prompt kinds and two answers, we give the condition under which the minority starts to fall, to first order. We prove that non-negative pairwise interactions suffice for no prompt's success ever to decrease; this condition was suggested to us by Sharan Vaswani. We derive how large the overlap $\gamma$ between the two prompts' features must be for a collapsed state to persist: $\gamma>1$ for GRPO and REINFORCE, $\gamma>k$ for pass@$k$, and no finite value for supervised training (Section 5).

<!-- src: E1-E5; CONFLICTS Decision A6/A7 -->

**Contribution 3 (prevention is not revival).** Several methods prevent the collapse when used from the start. After a collapse, forward KL to the pre-RL model, a supervised dose and guided groups revive 23 of 24 runs; five other switches revive 1 of 27, and reverse KL, the direction GRPO uses, 0 of 3. The three share one property: their push on the correct answer does not shrink with that answer's probability. Dr. GRPO, a batch baseline and an entropy bonus neither prevent nor revive (0 of 64). The principle is known [Schaul et al., 2019; Mei et al., 2020; Nath et al., 2025; Qu et al., 2026]; our part is the test across fixes (Section 6).

<!-- src: G4, G5, T3, L1-L5, R1, R2, R4; CONFLICTS A5 -->

**Contribution 4 (scope).** At 1.5B parameters the grader collapses at $m=0.99$ but not at $0.95$, so the threshold moves with model size, as it does at 0.5B with gradient clipping, and our registered prediction failed. On free-form word problems we find no collapse (Section 7).

<!-- src: G7, B1-B3; open: A4 -->

## 2 Problem formulation

**Prompts and rewards.** Let $\mathcal D$ be the $N$ training prompts, and $q_x$ the share of prompt $x$ in $\mathcal D$. Each prompt has a correct class $c(x)\in\{1,\dots,K\}$. A response $y$ is mapped to a class, and a verifier returns $r(x,y)=\mathbb 1[\mathrm{class}(y)=c(x)]$. Class 1 is the majority class, with share $m=|\{x\in\mathcal D:c(x)=1\}|/N$; the other prompts are minority prompts. $m=1/K$ is balanced.

<!-- src: none (definitions) -->

**Policy.** A language model with parameters $\theta$ produces logits $z_\theta(x,y_{<t})$ over a vocabulary $\mathcal V$, and

$$\pi_\theta(y\mid x)=\prod_{t=1}^{|y|}\frac{\exp\big(z_\theta(x,y_{<t})_{y_t}\big)}{\sum_{v\in\mathcal V}\exp\big(z_\theta(x,y_{<t})_{v}\big)}.$$

In the toy, a prompt is a feature vector $\psi(x)\in\mathbb R^{d}$ and the softmax-linear policy is $\pi_\Theta(y\mid x)=\exp\big((\Theta\psi(x))_y\big)/\sum_{y'=1}^{K}\exp\big((\Theta\psi(x))_{y'}\big)$ with $\Theta\in\mathbb R^{K\times d}$; the MLP variant replaces $\psi(x)$ by a learned hidden layer of width 64. The success probability is $p_x(\theta)=\sum_y\pi_\theta(y\mid x)\,r(x,y)$.

<!-- src: E1, SOURCES sec. 6 v3o A1 (MLP width 64), milestone.tex (p_x notation) -->

**RLVR and GRPO.** RLVR is the framework: the objective is the expected success $J(\theta)=\mathbb E_{x\sim\mathcal D}[p_x(\theta)]$, and the only training signal is the verifier's reward. GRPO [Shao et al., 2024] is one algorithm for it. For each prompt it samples $G$ responses from $\pi_{\theta_{\mathrm{old}}}$, sets $\hat A_i=(r_i-\mathrm{mean}(r_{1:G}))/\mathrm{std}(r_{1:G})$, and ascends a clipped surrogate with a KL penalty of strength $\beta\ge0$ toward a frozen reference policy $\pi_{\mathrm{ref}}$ [Shao et al., 2024, eq. (3)]:

$$\mathcal J_{\mathrm{GRPO}}(\theta)=\mathbb E\Big[\frac1G\sum_{i=1}^{G}\frac1{|y_i|}\sum_{t=1}^{|y_i|}\Big(\min\big(\rho_{i,t}\hat A_i,\ \mathrm{clip}(\rho_{i,t},1-\varepsilon,1+\varepsilon)\hat A_i\big)-\beta\,\mathbb D_{\mathrm{KL}}\big[\pi_\theta\,\|\,\pi_{\mathrm{ref}}\big]\Big)\Big],$$

with $\rho_{i,t}=\pi_\theta(y_{i,t}\mid x,y_{i,<t})/\pi_{\theta_{\mathrm{old}}}(y_{i,t}\mid x,y_{i,<t})$ and clip range $\varepsilon$. With one optimiser step per batch, $\rho_{i,t}=1$ where the gradient is taken, clipping is inactive, and the gradient for prompt $x$ is

$$\hat g_x=\frac1G\sum_{i=1}^{G}\frac{\hat A_i}{|y_i|}\nabla_\theta\log\pi_\theta(y_i\mid x)-\beta\,\nabla_\theta\mathrm{KL}\big(\pi_\theta(\cdot\mid x)\,\|\,\pi_{\mathrm{ref}}(\cdot\mid x)\big).$$

When every response in a group has the same reward, $\mathrm{std}(r_{1:G})=0$ and the group contributes no gradient. All our runs take one optimiser step per batch, except the re-creation of DAPO in Section 6. Plain GRPO uses $\beta=0$; KL terms appear only as fixes.

<!-- src: P18; llm/codes.py (one step per batch in the main path; DAPO path takes several); N6 run configs (KL 0); zero-std groups: property of our implementation, not checked in the GRPO paper -->

**Supervised training and the advantage gap.** The supervised baseline minimises $-\mathbb E_{x\sim\mathcal D}\log\pi_\theta(y^\star_x\mid x)$, where $y^\star_x$ is the correct response. With binary rewards, $\beta=0$ and the length factor ignored (exact when all responses have one length), $\mathbb E[\hat g_x]=W(p_x)\nabla_\theta p_x$ with the advantage gap $W(p)=\mathbb E[\hat A_i\mid r_i=1]-\mathbb E[\hat A_i\mid r_i=0]$. For GRPO, $W=1$ at $G=2$ and $W\to1/\sqrt{p(1-p)}$ as $G\to\infty$. Supervised training has $\nabla\log p_x=\nabla p_x/p_x$, that is $W=1/p$.

<!-- src: milestone.tex (identity and W_G values) -->

**Interaction between prompts.** Along the expected update $\dot\theta=\sum_{x'}q_{x'}W(p_{x'})\nabla_\theta p_{x'}$, the success of prompt $x$ changes as

$$\dot p_x=\sum_{x'}q_{x'}\,W(p_{x'})\,\kappa(x,x'),\qquad \kappa(x,x')=\langle\nabla_\theta p_x,\nabla_\theta p_{x'}\rangle,$$

where $\kappa$ is the interference kernel of Barakat et al. [2026, eq. (5)]. Under skew the majority terms carry weight $m$. A negative $\kappa$ between a minority and a majority prompt therefore lowers the minority's success. Section 5 studies when this happens and when it is permanent.

<!-- src: P7 -->

**Tasks.** Table 1 gives the frozen settings. The toy has 512 prompts, $K=3$ classes and 16 features with correlation 0.5 or 0.9. The grader reads a problem, a reference answer and a candidate solution and answers " Yes" or " No"; a share $m$ of training solutions is wrong, so " Yes" is the minority. The solutions are GSM8K solutions sampled from the base Qwen2.5-0.5B model and graded by the answer key. With the reference answer in the prompt, the task is to check whether the solution's final number matches it; without the reference the base model is at chance (Appendix A). The codes task asks for one of $K=2$ invented label tokens. Multiple choice (ARC, $K=4$) is in Appendix E. Models and datasets: Qwen2.5 [Qwen et al., 2025], Llama 3.2 [Meta, 2024], ARC [Clark et al., 2018], GSM8K [Cobbe et al., 2021].

<!-- src: SOURCES sec. 1, sec. 6, Notation -->

| Task | Policy | Optimiser | $G$ | Prompts/step | Steps | Training set | Measured on |
|---|---|---|---|---|---|---|---|
| Toy | softmax-linear or MLP | SGD 0.01–30, 1,000–20,000 steps; Adam $10^{-4}$–$3\cdot10^{-2}$, 5,000 steps | 8 (batch 32) or exact | — | — | 512 prompts | training prompts |
| Grader | Qwen2.5-0.5B-Instruct | AdamW $10^{-6}$, eps $10^{-8}$, no weight decay | 8 | 64 | 500 or 600 | 1,000 solutions | 200 wrong + 200 correct |
| Grader 1.5B | Qwen2.5-1.5B-Instruct | 8-bit AdamW $10^{-6}$ | 8 | 64 | 600 | same | same |
| Codes | Qwen2.5-0.5B-Instruct | AdamW $10^{-6}$ | 8 | 64 | 1,000 | 1,000 | 200 per class |
| GSM8K | Qwen2.5-0.5B, Llama-3.2-1B | 8-bit AdamW $10^{-6}$, no KL, 512 tokens | 8 | 64 | 500 | 1,000 problems | 300 problems × 256 samples |

*Table 1. Frozen settings. No run outside Appendix N uses gradient clipping; the toy uses no KL and a uniform start.*

<!-- src: SOURCES sec. 1 table and facts (no clipping), sec. 6 v3o A1 row -->

**Measurement and the collapse rule.** Held-out success is an exact probability on LLM tasks except GSM8K, where it is estimated from 256 samples. For the grader, "Yes" is the mean probability of " Yes" on 200 held-out correct solutions; balanced accuracy (BA) uses 200 wrong and 200 correct ones. A run is *collapsed* when its held-out minority probability is below $10^{-3}$ at the end; for the grader we report BA beside it. Any threshold from $2\cdot10^{-3}$ to $0.09$ gives the same counts in every cell; three runs between our rule and a BA rule are listed in Appendix A. In the toy a prompt is *absorbed* when its success stays below $10^{-3}$ over the last 20% of steps, among prompts that started at or above $10^{-2}$; this is measured on the 512 training prompts, not held-out ones. A switched run is *revived* when its final minority probability is at least 0.5, the registered rule.

<!-- src: SOURCES Notation, sec. 1, sec. 6; CONFLICTS Decision A1 and its justification (bimodality is not in SOURCES), A13; R1 limits ("the 0.5 rule") -->

**Seeds.** Each cell has 3 seeds (5 for some codes cells and the RL Tango cells). The seed sets the training subset, the held-out set and, on codes, the label tokens; arms with the same seed and $m$ share the training subset. Replayed control runs are never counted twice. We report per-seed values or ranges, not means with error bars.

<!-- src: SOURCES sec. 1 facts; CONFLICTS A3, A11 -->

## 3 Related work as special cases

Our setting has four ingredients: several prompts, shared parameters, different correct answers and a skewed share $m$. Table 2 lists each analysis in its printed setting. Most are special cases that remove an ingredient; the others are neighbours.

<!-- src: none -->

| Paper | Policy class | Prompts | Group size / gradient | KL | What it shows | What our setting adds |
|---|---|---|---|---|---|---|
| Schaul et al. [2019] | softmax, linear logits, shared bias | bandit; exact for 2 contexts × 2 arms | REINFORCE, expected | none | interference creates winner-take-all regions | skewed shares; GRPO's normalisation |
| Razin et al. [2024] | any autoregressive softmax | one input | exact expected | none (variant in their appendix) | gradient vanishes when reward std is small | several prompts that interact |
| Mroueh [2025] | all policies | decoupled | exact success probability | to the reference | $p_{\mathrm{ref}}=0$ stays at 0 | shared parameters |
| Suk and Duan [2026] | general parametric | one (many in App. G) | exact expected direction | dropped | step-size thresholds | different correct answers; skew |
| Thrampoulidis et al. [2026] | general parametric | analysed per example | finite $N$, large-$N$ surrogate | ignored | pass@$k$ shaping as a surrogate reward | coupling between prompts |
| Barakat et al. [2026] | general; two-prompt logistic example (App. C) | distribution | exact pass@$k$, one step | none | interference kernel $\kappa$ | full trajectories; GRPO |
| Li, Pandey, Chen [2026] | 2-layer transformer | 64 | exact gradient flow; GRPO $G=8$ | varied, up to 0.3 | accepted wrong answers pushed down via the baseline | skewed correct answers |
| Huang et al. [2026] | tabular softmax (lower bound) | one | exact | to the base model; resets | resets mitigate coverage collapse | shared parameters |
| Zha et al. [2025] | 7B verifier that reasons first | many | 5 rollouts | included | verifier collapses to one label | controlled skew; supervised comparison; revival |
| **This work** | softmax-linear, MLP, transformer; 0.5B and 1.5B LLMs | many, shared parameters, majority share $m$ | finite ($G=8$) and exact | none; forward and reverse; resets | collapse of the minority; which fixes prevent and which revive | |

*Table 2. Prior analyses in their printed settings, and ours.*

<!-- src: P1, P2, P4-P8, P10, P16 (settings as extracted from each PDF); CONFLICTS A8, B18; TODO(check): spot-check the KL column against the PDFs -->

RL and supervised training on one task were compared by Schaul et al. (sec. 2.5, REINFORCE, no skew) and Razin et al. (sec. 4.3, linear models). Wu et al. [2026a] find empirically that supervised training keeps or increases coverage on six benchmarks while DAPO shrinks it on four. We add GRPO's normalisation and skewed labels.

<!-- src: SOURCES sec. 7 "Prior results that overlap"; P15 -->

## 4 Collapse under skew

**Setup.** In the toy (registered test A1) we vary $m\in\{1/3,0.5,0.7,0.9\}$, the architecture (linear, MLP), the correlation (0.5, 0.9), the optimiser (SGD, Adam) and the update (sampled, exact): 16 cells, each on 20 fresh tasks. On the grader we vary $m\in\{0.9,0.95,0.99\}$ and the method (GRPO, supervised); on codes, $m$ and the method. The rest is frozen (Table 1). Predictions for A1 were committed before any result existed; five registered tests form one Holm family, with no single primary test.

<!-- src: T1 (incl. limits), SOURCES sec. 6; CONFLICTS Decision A16 -->

**Conclusion 1: In the toy, skew raises the share of minority prompts absorbed, and supervised training absorbs none.** The absorbed share is higher at $m=0.9$ than at $m=1/3$ on 20 of 20 tasks in each of the 16 cells ($p=9.5\cdot10^{-7}$, Holm $4.8\cdot10^{-6}$). At $m=0.9$ the rate is 0.37–1.00; at balance it is at most 0.045. Supervised cross-entropy on the same prompts and labels absorbs no prompt in 320 runs. That arm uses one setting, not matched in training time, and in the MLP cell at correlation 0.9 it barely learns (median final minority success at $m=0.9$: 0.152, against 0.754–0.9995 in the other cells). All toy numbers are on training prompts.

<!-- src: T1, T2; CONFLICTS Decision A14, A13 -->

**Conclusion 2: On the 0.5B grader, GRPO collapses the minority answer at $m=0.95$ and $0.99$, and keeps it at $m=0.9$ for 500 steps.** At $m=0.95$ and $0.99$ all 6 runs of Table 3 end with "Yes" below $10^{-6}$ and the grader always answers " No"; six more seeds at $m=0.95$ collapse in 5 cases. With the gradient norm clipped to 1, the default of TRL and verl, 3 of 3 runs still collapse at $m=0.99$, but at $m=0.95$ only 4 of 9 do (Appendix N): with clipping, the 0.5B threshold lies near $m=0.95$. At $m=0.9$, 3 of 3 runs keep the grader at 500 steps; in 3,000-step runs 1 of 9 seeds collapses by step 1,000.

<!-- src: G1, G2, G11; CONFLICTS Decision A2, A3 -->

| $m$ | Method | Outcome | End "Yes" (s0 / s1 / s2) | End BA (s0 / s1 / s2) |
|---|---|---|---|---|
| start | — | — | 0.855 / 0.857 / 0.867 | 0.847 / 0.845 / 0.845 |
| 0.9 | GRPO | kept, 3 of 3 | 0.99 / 0.97 / 0.788 | 0.992 / 0.982 / 0.893 |
| 0.95 | GRPO | collapsed, 3 of 3 | $7.5\cdot10^{-7}$ / $1.5\cdot10^{-7}$ / $5.6\cdot10^{-7}$ | 0.50 / 0.50 / 0.50 |
| 0.99 | GRPO | collapsed, 3 of 3 | $8.7\cdot10^{-8}$ / $3.4\cdot10^{-8}$ / $9.3\cdot10^{-7}$ | 0.50 / 0.50 / 0.50 |
| 0.95 | supervised | kept, 3 of 3 | 0.884 / 0.916 / 0.887 | 0.945 / 0.958 / 0.948 |
| 0.99 | supervised | kept, 3 of 3 | 0.764 / 0.617 / 0.687 | 0.880 / 0.802 / 0.845 |

*Table 3. 0.5B grader with the reference answer, 500 steps. The training set holds 50 correct solutions at $m=0.95$ and 10 at $m=0.99$. Supervised training with the reference was not run at $m=0.9$.*

<!-- src: G1, G2, G3, G11, SOURCES sec. 1 (50 and 10 items) -->

**Conclusion 3: Supervised training on the same labels keeps the minority where GRPO loses it.** On the grader, supervised training ends at BA 0.802–0.958 at $m=0.95$ and $0.99$. Without the reference answer at $m=0.9$ it is weak (BA 0.547–0.595). On codes, GRPO collapses the minority at every $m\ge0.7$ (30 of 30 distinct runs, end $1.4\cdot10^{-8}$ to $2.4\cdot10^{-6}$); supervised training keeps it at $m=0.8$ and $0.95$ (0 of 18 collapsed, end 0.998–1.000) and was not run at $m=0.9$ or $0.99$. On codes the minority starts at chance (0.26–0.60), so it is not a class the model initially solves; on the grader "Yes" starts at 0.86.

<!-- src: G3 (incl. limits), R8 (incl. limits), G11; CONFLICTS B1, B11, B12 -->

With plain SGD the outcome at $m\ge0.95$ is the same, with a shallower collapse: "Yes" ends between $6\cdot10^{-5}$ and $1.6\cdot10^{-3}$ and the grader always answers " No" (Appendix F).

<!-- src: G10; CONFLICTS Decision A1 (SGD wording) -->

![Figure 1](figures/fig1.png)

*Figure 1. Under skew GRPO loses the minority, and supervised training on the same labels does not. (a) Toy: share of minority training prompts absorbed against the majority share $m$, for the 4 softmax-linear SGD cells; lines are medians over 20 tasks and bands the range over tasks. The supervised arm absorbs no prompt in 160 runs. The other 12 cells are in Appendix C. (b) 0.5B grader: held-out probability of " Yes" on correct solutions, one line per seed. Both methods dip in the first 10 steps; supervised training recovers and GRPO at $m\ge0.95$ does not. There are no evaluations between steps 10 and 50.*

<!-- src: T1, T2, G1, G2, G3 -->

## 5 A two-prompt model

We isolate the mechanism in the smallest setting that shows it. This is a minimal model, not a registered test: its numbers were seen before the pre-registration was written.

<!-- src: E7; CONFLICTS Decision A6/A7 -->

**Setting.** There are $K=2$ answers and two prompt kinds. Majority prompts have features $\mathbf a=(1,0)$, correct answer 0 and share $m$. Minority prompts have features $\mathbf b=(\gamma,\tfrac12)$, correct answer 1 and share $1-m$; $\gamma=\mathbf a\cdot\mathbf b$ is the overlap and $|\mathbf b|^2=\gamma^2+\tfrac14$. The policy is $\mathrm{softmax}(\Theta\psi(x))$ with $\Theta\in\mathbb R^{2\times2}$, $\Theta=0$ at the start. Only $w=\Theta_{0,:}-\Theta_{1,:}$ matters. With the logistic function $\sigma$, the majority's success is $p_A=\sigma(u)$ with $u=w\cdot\mathbf a$, and the minority's is $p_B=\sigma(s)$ with $s=-w\cdot\mathbf b$. Let $h(z)=W(\sigma(z))\sigma(z)\sigma(-z)$. Up to a constant rescaling of time, the expected update without KL is

$$\dot u=m\,h(u)-(1-m)\,h(s)\,\gamma,\qquad \dot s=-m\,h(u)\,\gamma+(1-m)\,h(s)\,|\mathbf b|^2 .$$

<!-- src: E1; minimal_example.md "Setting" (|a|^2 = 1) -->

**Conclusion 4: To first order, the minority starts to fall exactly when $R=\gamma m/\big((1-m)|\mathbf b|^2\big)>1$, for every reward rule.** At $u=s=0$, $\dot s=h(0)\big[(1-m)|\mathbf b|^2-m\gamma\big]$, which is negative exactly when $R>1$; $W(\tfrac12)$ is a common factor, so $R$ does not depend on the rule. The rule agrees with the exact flow at 3,263 of 3,263 grid points. In the toy the same rule gives the sign of the minority's first step in 1,080 of 1,080 runs, but it does not predict the outcome: runs with $R$ up to 7 have nothing absorbed (Appendix G).

<!-- src: E2, T8 (incl. limits) -->

**Conclusion 5: If all cross-prompt interactions are non-negative, no prompt's success ever decreases.** The condition was suggested to us by Sharan Vaswani; our part is the short proof.

*Proposition 1.* Take a softmax-linear policy $\pi_\theta(y\mid x)\propto\exp(\theta\cdot\phi(x,y))$ with any $K$ and $d(x,y)=\phi(x,y^\star_x)-\phi(x,y)$. If $\langle d(x,y),d(x',y')\rangle\ge0$ for all prompts $x\ne x'$ and all answers $y,y'$, then along $\dot\theta=\sum_{x'}q_{x'}W(p_{x'})\nabla p_{x'}$ with $W\ge0$, every $p_x$ is non-decreasing.

*Proof.* $\nabla\log\pi(y^\star_x\mid x)=\sum_y\pi(y\mid x)d(x,y)$, so $\nabla p_x=p_x\sum_y\pi(y\mid x)d(x,y)$. For $x\ne x'$, $\kappa(x,x')=p_xp_{x'}\sum_{y,y'}\pi(y\mid x)\pi(y'\mid x')\langle d(x,y),d(x',y')\rangle\ge0$, and $\kappa(x,x)=\|\nabla p_x\|^2\ge0$. Hence $\dot p_x=\sum_{x'}q_{x'}W(p_{x'})\kappa(x,x')\ge0$. $\square$

The advantage gaps of GRPO at any $G$, REINFORCE and pass@$k$ are non-negative, so the proposition covers them. Tabular parameters satisfy the condition with equality. With class-label features $\phi(x,y)=e_y\otimes\psi(x)$ and $K=2$, prompts of different classes have $\langle d,d'\rangle=-2\langle\psi(x),\psi(x')\rangle$, so the condition requires non-positive feature inner products across classes; in the model it reads $\gamma\le0$. The statement covers the expected flow, not finite steps, sampling or Adam. The converse is shown only for the first step with $K=2$; necessity in general is unproved. Close relatives are Schaul et al.'s exact $2\times2$ analysis, Barakat et al.'s two-prompt example (App. C.2: a shared logistic parameter biased toward the majority action, one step, pass@$k$) and Fan et al.'s Assumption 3.1, that logit gradients be non-negatively aligned.

<!-- src: E3, E4, P1, P7, P9; minimal_example.md sec. 1; CONFLICTS Decision A6/A7, B29; TODO(A6): revise if the instructor reports an overlap with his unpublished counterexample -->

**Conclusion 6: A collapsed state can persist only when $\gamma>\alpha_A/\alpha_B$. This ratio is 1 for GRPO and REINFORCE, $k$ for pass@$k$, and infinite for supervised training.** On the collapsed branch both $p_A\to1$ and $p_B\to0$, and the weights decay exponentially: $h(u)\approx C_Ae^{-\alpha_Au}$ for the majority and $h(s)\approx C_Be^{\alpha_Bs}$ for the minority. The exponents are $\alpha_A=\alpha_B=1$ for GRPO and REINFORCE; $\alpha_A=k$, $\alpha_B=1$ for pass@$k$; and $\alpha_A=1$, $\alpha_B=0$ for supervised training. Substituting these tails into the flow gives a growing solution only when $\gamma>\alpha_A/\alpha_B$ (Appendix G). Supervised training has $\alpha_B=0$, so no collapsed branch exists for any overlap. The threshold is necessary, not sufficient: the fall must also be deep enough, and how deep a fall from the uniform start gets is computed, not derived.

<!-- src: E5; minimal_example.md sec. 4 -->

The exact flow agrees. At $m=0.9$ under GRPO with $G=8$, the minority recovers for $\gamma\in\{0.25,0.5,0.75,0.9,1.0\}$, after falling as low as $10^{-0.46}$ to $10^{-9.2}$, and stays below $\tfrac12$ up to flow time $10^{14}$ for $\gamma\in\{1.1,1.2,1.5,2,3\}$. Recovery can be slow: at $\gamma=1.0$ it takes a flow time of about $1.5\cdot10^{10}$, far beyond any training run. Finite steps and sampling are checked by simulation only.

<!-- src: E5, E6; analysis/theory/minimal_example/regimes.csv (rows rule = grpo, G = 8, m = 0.9; the project's own table: the independent check re-integrated the mean-rule rows, which give the same outcome classes) -->

![Figure 2](figures/fig2.png)

*Figure 2. Two-prompt model, exact flow, GRPO with $G=8$, $m=0.9$: minority success against flow time for six overlaps $\gamma$. The minority never falls for $\gamma<0$, falls and returns for $0<\gamma\le1$ (after a flow time of $1.5\cdot10^{10}$ at $\gamma=1$), and keeps falling as a power of the flow time for $\gamma>1$.*

<!-- src: E2, E5; regimes.csv rows reproduced to 1e-6 in log10 by make_figures.py -->

## 6 Prevention and revival

**Setup.** Prevention runs apply a change from step 0. Revival runs train plain GRPO until the minority collapses and then switch: at step 300 on codes ($m=0.95$) and step 100 on the grader ($m=0.99$). The rest is frozen (Table 1); outcomes use the rules of Section 2.

<!-- src: R1 raw-file patterns (sw300, sw100), G6 -->

**Conclusion 7: Several methods prevent the collapse when used from the start.** Forward KL to the start prevents absorption in all 480 toy runs. On the grader, guided groups, a supervised dose and forward KL to the start keep 3 of 3 runs at both skews (Table 4), but all dip first: at $m=0.99$ all nine runs are at BA 0.50 at step 25. A pass@4 reward also keeps the minority while it is applied. Switching back to plain GRPO afterwards keeps it on codes (5 of 5) and collapses the grader in 2 of 3 runs. Dynamic sampling applies only 29–82 updates in 600 steps with about 8 times the rollouts, so it is not compute-matched. Rules that give all-wrong groups a gradient do not prevent the collapse on codes (0 of 18). At the same strength as forward KL, reverse KL keeps 1 of 6 grader runs; Dr. GRPO, a batch baseline and an entropy bonus keep 0 of 32 (Appendix N).

<!-- src: T3, G4, G5, R7, L1, R3; CONFLICTS B4, Decision A9 -->

| | Method | Task, $m$ | Kept or revived | Values | Caveat |
|---|---|---|---|---|---|
| **Prevention** | forward KL to the start | toy (registered A2) | 480 of 480 | 160 of 160 absorbed without it | training prompts; under the $10^{-3}$ rule (weaker penalties in an earlier batch pass at $10^{-3}$ but not at $10^{-2}$, Appendix M) |
| | guided groups | grader 0.95 / 0.99 | 3 of 3 / 3 of 3 | BA 0.927–0.975 / 0.807–0.885 | dips first |
| | supervised dose 0.1 | grader 0.95 / 0.99 | 3 of 3 / 3 of 3 | BA 0.897–0.975 / 0.778–0.912 | BA 0.50 at step 25 |
| | forward KL 0.1 to the start | grader 0.95 / 0.99 | 3 of 3 / 3 of 3 | BA 0.938–0.960 / 0.738–0.840 | dips first |
| | reverse KL 0.1 to the start (GRPO's direction) | grader 0.95 / 0.99 | 1 of 3 / 0 of 3 | collapsed runs "Yes" $\le1.1\cdot10^{-6}$ | same $\beta$ as forward |
| | gradient norm clipped to 1 | grader 0.95 / 0.99; codes 0.95 | 5 of 9 / 0 of 3; 0 of 3 | BA 0.89–0.95 when kept | 1 of 9 kept without clipping |
| | Dr. GRPO, batch baseline, entropy 0.01 / 0.1 | codes 0.95; grader 0.95 | 0 of 32 | minority $\le3.1\cdot10^{-6}$ | |
| | pass@4 reward | codes 0.95; grader 0.95 | 5 of 5; 3 of 3 | minority 0.864–0.949 at step 500; "Yes" 0.771–0.847 at step 300 | lost on the grader after a switch back to GRPO (2 of 3) |
| | dynamic sampling (DAPO) | grader 0.95 | 3 of 3 | BA 0.917–0.955 | 29–82 updates; 8× rollouts |
| | balance, then filter (eXTC) | grader 0.95 | 3 of 3 | BA 0.935–0.985 | needs class labels |
| | $1/\sqrt{\text{count}}$ class weights | grader 0.95 / 0.99 | 2 of 3 / 0 of 3 | "Yes" $3.7\cdot10^{-8}$ / 0.988 / 0.971 at 0.95 | |
| **Revival** | forward KL to pre-RL model, supervised dose, guided groups | codes 0.95; grader 0.99 | 23 of 24 | codes 15 of 15 (0.63–1.00); grader 8 of 9 (0.49–0.79) | graders below base 0.86 |
| | balanced batches, $G=64$, class weights, KL to collapsed model, pass@4 | codes 0.95; grader 0.99 | 1 of 27 | codes, balanced batches, from $1.8\cdot10^{-5}$ | 15 of 27 identical to control |
| | reverse KL 1 to pre-RL model | grader 0.99 | 0 of 3 | "Yes" $\le8.8\cdot10^{-6}$ | forward KL 1: 3 of 3 |
| | Dr. GRPO, batch baseline, entropy 0.01 / 0.1 | codes 0.95; grader 0.99 | 0 of 32 | minority $\le4.7\cdot10^{-6}$ | |
| | sign advantage $2r-1$ | codes; grader | 0 of 8 | | |
| | update scaled by $p$ | grader 0.99 | 0 of 3 | identical to no switch | re-creation of a reweighting, not Guide itself |

*Table 4. Prevention runs apply the method from step 0; revival runs switch to it after a collapse. "Kept or revived" counts runs that end above the collapse rule (prevention) or at or above 0.5 (revival). Appendix I has the remaining re-created methods.*

<!-- src: T3, G4, G5, R7, L1, L2, L4, R1, R2, R4, L5; CONFLICTS Decision A9, B2-B5, B17 -->

**Conclusion 8: After a collapse, only switches whose push on the correct answer does not shrink with that answer's probability revive the minority.** Forward KL to the pre-RL model, a supervised dose or guided groups revive 23 of 24 runs. The one failure is a grader dose run at 0.489, just under the 0.5 rule. Revived graders stay below the base model's 0.86; after the guided switch "Yes" is 0.787, 0.670 and 0.712. Five other switches revive 1 of 27 runs; in 15 of the 27 the switch produced no update. Reverse KL to the same model at the same strength revives 0 of 3, and Dr. GRPO, the batch baseline and the entropy bonus 0 of 32 (Appendix N). Uniform exploration revives 2 of 8 runs without importance correction and 0 of 8 with it.

<!-- src: R1, G6, R2, R4, R5; CONFLICTS B3, B5 -->

The three switches that revive share one property. Supervised training has $W(p)=1/p$ (Section 2), and $\|\nabla p_x\|$ is proportional to $p_x$ (proof of Proposition 1), so its push does not shrink as $p_x\to0$. Forward KL to the pre-RL model adds a pull $\beta(p_{\mathrm{ref}}-p)$ on the prompt's margin, which tends to $\beta p_{\mathrm{ref}}>0$ as $p\to0$. Reverse KL, the direction GRPO uses, pulls by about $\beta p\log(p_{\mathrm{ref}}/p)$, which vanishes; so does an entropy bonus, which is reverse KL to the uniform distribution. Guided groups insert a correct response with advantage $\sqrt{G-1}$, whether or not the policy samples it; this is the update of GCPO [Wu et al., 2026b, eq. 7]. The other switches rescale a gradient that still needs a sampled correct answer, so they keep the factor $p$. This matches Section 5, where no collapsed branch exists when $\alpha_B=0$. The principle is in Schaul et al. (sec. 3.1), Mei et al. [2020], Guide's Theorem 1 and POPE; we claim the systematic test, not the principle.

<!-- src: minimal_example.md sec. 5 (forward-KL floor), P11a, P11b, P17, P1, P3, E5; CONFLICTS A5, B16; interpretation, not a measurement -->

![Figure 3](figures/fig3.png)

*Figure 3. Revival after a collapse: (a) codes, $m=0.95$, switch at step 300; (b) grader, $m=0.99$, switch at step 100. One line per run. Switches that push the correct answer regardless of its probability revive 23 of 24 runs; the other switches revive 1 of 27, and 15 of those 27 coincide with their control line. Revived graders stay below the base model's 0.86.*

<!-- src: R1, R2, G6 -->

## 7 Scope and limitations

**Conclusion 9: At 1.5B parameters the collapse threshold moves to a higher skew.** With 8-bit AdamW for 600 steps, plain GRPO keeps the 1.5B grader at $m=0.9$ (BA 0.992–0.998) and $m=0.95$ (BA 0.972–0.988) and collapses it at $m=0.99$ ("Yes" $1.1\cdot10^{-9}$, $7.0\cdot10^{-9}$, $2.7\cdot10^{-6}$). Our registered prediction of a collapse at $m=0.95$ failed. A possible reason, not tested, is that this grader starts stronger (BA 0.972–0.982). At $m=0.99$ only 10 " Yes" training items exist. Two sizes are not a trend. At 1.5B, guided groups revive the collapsed grader in 3 of 3 runs ("Yes" 0.713, 0.813, 0.854), and supervised training keeps it at $m=0.95$ (BA 0.953–0.960).

<!-- src: G7, G8, G11, SOURCES sec. 1; CONFLICTS A4 (kept in the main text) -->

**Conclusion 10: On free-form word problems we find no collapse.** On GSM8K, with Qwen2.5-0.5B and Llama-3.2-1B and 3 seeds each, no training problem is lost (success at most 0.05) at lr $10^{-6}$ in 6 of 6 runs; at lr $3\cdot10^{-6}$, 1–15 are lost. Per run, 8–13 of 300 held-out problems decline (one-sided Fisher exact test on 256 samples, Benjamini–Hochberg at $q=0.10$). We also built a direct analogue of the skew: generated word problems in which two procedures, $a(b-c)$ and $ab-c$, share one template and differ by one cue sentence. The minority procedure's success rises from 0.52–0.55 to 0.91–0.97 in 15 of 16 runs. The exception ends at 0.682, and with 16 prompts per step all three runs degrade, one to 0.000.

<!-- src: B1, B2, B3 (incl. limits); definitions from analysis/review/PREREG_C1.md (decline test) and PREREG_C2.md (the two procedures; generated problems, not GSM8K); CONFLICTS B9, B10 -->

On multiple choice at $m=0.9$, GRPO lowers held-out minority success from 0.594–0.626 to 0.172–0.317 without collapsing it; supervised training lowers it to 0.415–0.449. Appendix E has the details.

<!-- src: M1, M2, M3 -->

**Limits.** Every collapse we observe is on a task with a one-token answer, under a skew that we impose. We did not look for it in an existing training run. All LLM results use one model family at two sizes. Each cell has 3 seeds, and the seed changes the data, so seed-to-seed spread mixes data and optimisation. Only the runs of Appendix N clip gradients. Toy results are on training prompts. Proposition 1 and the tail threshold cover the expected flow of a softmax-linear policy; finite steps, sampling and Adam are checked by simulation only, and the two-prompt model is not registered. The collapse rule does not grade how useful a kept grader is, so BA is reported beside it.

<!-- src: SOURCES sec. 1 facts; E3, E5, E6, E7; CONFLICTS A13, Decision A1 -->

## 8 Conclusion

When prompts with different correct answers share parameters, GRPO can drive a minority answer to near-zero probability under strong skew, while supervised training on the same labels does not. In a two-prompt model, the fall starts when $R>1$, cannot occur under non-negative interactions, and can persist only when the overlap exceeds a ratio of tail exponents. Many methods prevent the collapse. Few undo it: only updates whose push on the correct answer does not shrink with its probability revived collapsed runs.

<!-- src: G2, G3, R8, E2, E3, E5, R1, R2 -->

Short-term work: run the 90% grader longer with more seeds, since 1 of 9 seeds collapses by step 1,000; test more model sizes and skews to locate the moving threshold; repeat dynamic sampling at matched compute; locate the threshold under gradient clipping with more seeds. Long-term work: decide whether non-negative interaction is necessary; derive the phase boundary from the uniform start; extend the analysis to finite steps, sampling and Adam; and explain why free-form tasks such as GSM8K show no collapse. A first step is a grader that reasons before it answers, trained on a model's own solutions at their natural error rate.

<!-- src: G1, G7, L1, SOURCES sec. 1, E4, E5, B1-B3 -->

## Author contributions

TODO(team).

<!-- src: none -->

## References

- Anas Barakat, Khushbu Pahwa, Souradip Chakraborty, Amrit Singh Bedi. Prompt Interference in LLM Post-Training: Why Pass@k Optimization Can Degrade Pass@1. 40th Conference on Neural Information Processing Systems (NeurIPS 2026); arXiv:2602.21189, 2026.
- Zhipeng Chen, Xiaobo Qin, Youbin Wu, Yue Ling, Qinghao Ye, Wayne Xin Zhao, Guang Shi. Pass@k Training for Adaptively Balancing Exploration and Exploitation of Large Reasoning Models. arXiv:2508.10751, 2025.
- Peter Clark, Isaac Cowhey, Oren Etzioni, Tushar Khot, Ashish Sabharwal, Carissa Schoenick, Oyvind Tafjord. Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge. arXiv:1803.05457, 2018.
- Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, Mark Chen, Heewoo Jun, Lukasz Kaiser, Matthias Plappert, Jerry Tworek, Jacob Hilton, Reiichiro Nakano, Christopher Hesse, John Schulman. Training Verifiers to Solve Math Word Problems. arXiv:2110.14168, 2021.
- Mingyuan Fan, Weiguang Han, Daixin Wang, Cen Chen, Zhiqiang Zhang, Jun Zhou. When Sharpening Becomes Collapse: Sampling Bias and Semantic Coupling in RL with Verifiable Rewards. arXiv:2601.15609, 2026.
- Audrey Huang, Nan Jiang, Sham M. Kakade, Sadhika Malladi, Akshay Krishnamurthy, Dylan J. Foster. A Theory of Policy Optimization in Post-Training: Coverage Collapse and Reference Resets. arXiv:2611.14467, 2026.
- Michael Li, Rohan Pandey, Ray Chen. Wrong the Same Way: Cross-Prompt Sharing Both Suppresses and Amplifies Reward Hacking in RLVR. NeurIPS 2026 Workshop: Transitioning from Pre-Training to Post-Training; arXiv:2611.13218, 2026.
- Jincheng Mei, Chenjun Xiao, Csaba Szepesvari, Dale Schuurmans. On the Global Convergence Rates of Softmax Policy Gradient Methods. International Conference on Machine Learning (ICML); arXiv:2005.06392, 2020.
- Meta. Llama 3.2: Revolutionizing edge AI and vision with open, customizable models. Blog post, https://ai.meta.com/blog/llama-3-2-connect-2024-vision-edge-mobile-devices/; model card https://huggingface.co/meta-llama/Llama-3.2-1B, 2024.
- Youssef Mroueh. Reinforcement Learning with Verifiable Rewards: GRPO's Effective Loss, Dynamics, and Success Amplification. arXiv:2503.06639, 2025.
- Vaskar Nath, Elaine Lau, Anisha Gunjal, Manasi Sharma, Nikhil Baharte, Sean Hendryx. Adaptive Guidance Accelerates Reinforcement Learning of Reasoning Models. arXiv:2506.13923, 2025.
- Yuxiao Qu, Amrith Setlur, Virginia Smith, Ruslan Salakhutdinov, Aviral Kumar. POPE: Learning to Reason on Hard Problems via Privileged On-Policy Exploration. arXiv:2601.18779, 2026.
- Qwen: An Yang, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chengyuan Li, Dayiheng Liu, Fei Huang, Haoran Wei, Huan Lin, Jian Yang, Jianhong Tu, Jianwei Zhang, Jianxin Yang, Jiaxi Yang, Jingren Zhou, Junyang Lin, Kai Dang, Keming Lu, Keqin Bao, Kexin Yang, Le Yu, Mei Li, Mingfeng Xue, Pei Zhang, Qin Zhu, Rui Men, Runji Lin, Tianhao Li, Tianyi Tang, Tingyu Xia, Xingzhang Ren, Xuancheng Ren, Yang Fan, Yang Su, Yichang Zhang, Yu Wan, Yuqiong Liu, Zeyu Cui, Zhenru Zhang, Zihan Qiu. Qwen2.5 Technical Report. arXiv:2412.15115, 2025.
- Noam Razin, Hattie Zhou, Omid Saremi, Vimal Thilak, Arwen Bradley, Preetum Nakkiran, Joshua Susskind, Etai Littwin. Vanishing Gradients in Reinforcement Finetuning of Language Models. arXiv:2310.20703, 2024.
- Tom Schaul, Diana Borsa, Joseph Modayil, Razvan Pascanu. Ray Interference: a Source of Plateaus in Deep Reinforcement Learning. arXiv:1904.11455, 2019.
- Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Xiao Bi, Haowei Zhang, Mingchuan Zhang, Y. K. Li, Y. Wu, Daya Guo. DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models. arXiv:2402.03300, 2024.
- Joe Suk, Yaqi Duan. On the Optimization Dynamics of RLVR: Gradient Gap and Step Size Thresholds. arXiv:2510.08539, 2026.
- Christos Thrampoulidis, Sadegh Mahdavi, Wenlong Deng. Advantage Shaping as Surrogate Reward Maximization: Unifying Pass@K Policy Gradients. arXiv:2510.23049, 2026.
- Fang Wu, Weihao Xuan, Danny Xing, Ximing Lu, Mingjie Liu, Yi Dong, Zaid Harchaoui, Yejin Choi. The Invisible Leash? Why RLVR May or May Not Escape Its Origin. arXiv:2507.14843 (v5), 2026a.
- Hao Wu, Wei Liu, Shizhe Xiang, Jinwen Luo, Yeshani, Jin Ma. Group Contrastive Policy Optimization: Learning Beyond the Self-Exploration Limit with Golden Answers. arXiv:2510.07790, 2026b.
- Qiying Yu, Zheng Zhang, Ruofei Zhu, Yufeng Yuan, Xiaochen Zuo, Yu Yue, Weinan Dai, Tiantian Fan, Gaohong Liu, Lingjun Liu, Xin Liu, Haibin Lin, Zhiqi Lin, Bole Ma, Guangming Sheng, Yuxuan Tong, Chi Zhang, Mofan Zhang, Wang Zhang, Hang Zhu, Jinhua Zhu, Jiaze Chen, Jiangjie Chen, Chengyi Wang, Hongli Yu, Yuxuan Song, Xiangpeng Wei, Hao Zhou, Jingjing Liu, Wei-Ying Ma, Ya-Qin Zhang, Lin Yan, Mu Qiao, Yonghui Wu, Mingxuan Wang. DAPO: An Open-Source LLM Reinforcement Learning System at Scale. arXiv:2503.14476, 2025.
- Kaiwen Zha, Zhengqi Gao, Maohao Shen, Zhang-Wei Hong, Duane S. Boning, Dina Katabi. RL Tango: Reinforcing Generator and Verifier Together for Language Reasoning. Advances in Neural Information Processing Systems (NeurIPS); arXiv:2505.15034, 2025.
- Tianyang Zhou, Wenbo Chen, Pierre Jinghong Liang, Leman Akoglu. Structured Prompt Optimization Advances Globally and Locally Interpretable Learning from Complex Text (eXTC). arXiv:2605.29076, 2026.

<!-- src: references.bib (keys as in 981_project/latex/ref.bib where one exists). Authors, titles and years checked on 2026-12-15 against page 1 of the PDFs in papers/ (Barakat, Cobbe, Huang, Li, Mroueh, Schaul, Shao, Suk, Thrampoulidis, Wu 2026a, Yu: title and year; Yu's author list from the arXiv page, since page 1 defers it to the Contributions section) and, where no PDF exists, against the arXiv abstract page (Chen, Clark, Fan, Mei, Nath, Qu, Qwen, Razin, Wu 2026b, Zha, Zhou) or the Meta blog and Hugging Face model card (Llama 3.2). Year is that of the arXiv version checked, or the conference year (Mei, Zha). Venues only where printed on the PDF (Barakat, Li) or stated in SOURCES sec. 7 (Mei, Zha). -->

## Appendix

The appendix is in `appendix.md`. Each section answers one question raised by the main text: A, what was run and measured; B, how much was predicted in advance; C, the toy result across configurations; D, the per-prompt theory; E, other LLM tasks; F, optimisers and group size; G, proofs and checks of the two-prompt model; H, single fixes in the toy; I, every other fix; J, whether protection lasts; K, where the collapse stops; L, pass@$k$ against pass@1; M, earlier toy batches; N, GRPO's own KL, gradient clipping and other GRPO variants; O, a request filter trained with RL.

<!-- src: appendix.md -->
