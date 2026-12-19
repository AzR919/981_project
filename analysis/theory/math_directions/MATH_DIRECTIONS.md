# What in this project can be proved, and what is mathematically interesting

Written 2026-12-18, after the report freeze. It does not change the report. It lists results that
could go into the workshop version, sorted by how much work each needs.

Status words used below:
- **proved**: the argument is complete and short; it is written out here.
- **sketch**: the argument is clear but not written to the standard of a proof.
- **conjecture**: supported by the model or by numerics only.
- **checked**: run numerically in `checks_flow.py`, `checks_revival_sign.py` or `checks_knowledge.py` in this folder.
- **compared with logs**: computed from the saved run files by `adam_logs.py`; output in `adam_logs.txt`.

Sections 6 and 7 were added later the same day: 6 has four complete proofs for the exact flow, and 7
turns them into a metric of pre-existing knowledge and tests it on saved runs.

Novelty is not checked for any item. Papers to check each against are named in section 5.

Notation is the report's: $p_x$ success of prompt $x$, $q_x$ its share, $W(p)$ the advantage gap,
$\kappa$ the interference kernel, the two-prompt model with overlap $\gamma$, and tail exponents
$\alpha_A,\alpha_B$ (Appendix G).

## 1. The one object behind most of the results: a potential

For binary rewards the expected update of every rule we study is $\dot\theta=\sum_x q_xW(p_x)\nabla p_x$.
Since $W$ depends on $\theta$ only through $p_x$, this is the gradient flow of

$$\Psi(\theta)=\sum_x q_x\,\Phi(p_x(\theta)),\qquad \Phi'(p)=W(p).$$

This holds for any policy class and any $K$ (**proved**: one line).

| Rule | $W(p)$ | $\Phi(p)$ | $\Phi(0)$ |
|---|---|---|---|
| REINFORCE, Dr. GRPO, batch baseline | 1 | $p$ | 0 |
| GRPO, $G=\infty$ | $1/\sqrt{p(1-p)}$ | $2\arcsin\sqrt p$ | 0 |
| GRPO, finite $G$ | $W_G(p)$ below | polynomial of degree $G-1$ | 0 |
| pass@$k$ | $k(1-p)^{k-1}$ | $1-(1-p)^k$ | 0 |
| supervised | $1/p$ | $\log p$ | $-\infty$ |

Additive terms: forward KL adds $\beta\sum_y\pi_{\rm ref}(y)\log\pi(y)$ (unbounded below); reverse KL
and the entropy bonus add bounded terms; a guided group adds a multiple of $\log p_x$.

**Finite-$G$ GRPO in closed form** (**proved**, **checked** against enumeration for $G=2,4,8$). With
$k\sim\mathrm{Bin}(G,p)$ correct responses in a group,

$$W_G(p)=\frac{\mathbb E\sqrt{k(G-k)}}{G\,p(1-p)}=\frac1G\sum_{k=1}^{G-1}\binom Gk\sqrt{k(G-k)}\;p^{k-1}(1-p)^{G-k-1}.$$

So $W_G$ is a Bernstein polynomial of degree $G-2$ that approximates $1/\sqrt{p(1-p)}$. Its value at
$p=0$ is $\sqrt{G-1}$ (2.65 at $G=8$): a group of $G$ samples caps GRPO's boost of a rare success at
$\sqrt{G-1}$, where supervised training gives $1/p$. $W_2=1$, so GRPO at $G=2$ is REINFORCE. The
large-$G$ potential $2\arcsin\sqrt p$ is the variance-stabilising transform of a binomial share.

## 2. Results that are proved or need only writing up

### 2.1 The barrier dichotomy (explains suite Q and Conclusion 8)

*Statement.* Along the gradient flow of $\Psi$, $\Psi$ never decreases. Hence:

1. If the objective contains $c\,q_x\log p_x$ with $c>0$ and the rest is bounded above by $M$, then
   $p_x(t)\ge\exp\!\big((\Psi(0)-M)/(c\,q_x)\big)>0$ for all $t$. No prompt can collapse to zero.
2. If the objective is bounded near $p_x=0$, nothing in $\Psi$ forbids $p_x\to0$.

**Proved** for any policy class and any $K$; it is two lines. Supervised training, the supervised
dose, forward KL to a reference with $\pi_{\rm ref}(y^\star)>0$ ($c=\beta\,\pi_{\rm ref}(y^\star_x\mid x)$),
and guided groups are case 1. GRPO at every $G$, Dr. GRPO, the batch baseline, pass@$k$, reverse KL
and the entropy bonus are case 2: $\mathrm{KL}(\pi\,\|\,\pi_{\rm ref})\to\log\frac1{1-p_{\rm ref}}$ as
$p\to0$, a finite cost.

This is the report's "push that does not shrink", stated as a property of the objective: **the three
fixes that revive are the three that put a log-barrier at $p_x=0$.** Forward KL is cross-entropy to
the reference's own labels, so it is a supervised dose with soft labels.

*Limits.* The floor itself is numerically tiny when $q_x$ is one prompt's share. The statement is for
the expected flow; it says nothing about finite steps or Adam.

### 2.2 The persistence threshold in one line, and what it means

Appendix G.4 derives $\gamma>\alpha_A/\alpha_B$ from a self-similar solution. A shorter argument:

In the two-prompt model $\dot w=m\,h(u)\,\mathbf a-(1-m)\,h(s)\,\mathbf b$. Suppose the minority's
total push $\int_0^\infty h(s)\,dt$ is finite. Then $w=\lambda(t)\,\mathbf a+O(1)$: the weights diverge
along the majority's direction alone. Along it $u=\lambda$ and $s=-\gamma\lambda$, so
$h(u)\sim e^{-\alpha_A\lambda}$, $h(s)\sim e^{-\alpha_B\gamma\lambda}$ and $\lambda\sim\alpha_A^{-1}\log t$.
The assumption is consistent exactly when $\int t^{-\alpha_B\gamma/\alpha_A}dt<\infty$, that is
$\gamma>\alpha_A/\alpha_B$. (**sketch**; **checked**: at $\gamma=2$, $v-\gamma u$ is constant to four
digits from $t=10^4$ to $10^{12}$ and $p_B\,t^{\gamma}$ is constant.)

Three readings of the same condition:

- **Integrability.** The collapse is permanent exactly when the minority's cumulative restoring force
  is finite.
- **Implicit bias.** Supervised training on separable data converges in direction to the max-margin
  separator of all prompts (Soudry et al.). On the collapsed branch the RL flow converges to the
  max-margin direction of the majority alone. It is a critical point at infinity of $\Psi$ with value
  $m\,\Phi(1)$ instead of $\Phi(1)$.
- **Group size is irrelevant** (**proved**): $\alpha_A=\alpha_B=1$ for every finite $G$ and
  $\alpha_A=\alpha_B=\tfrac12$ at $G=\infty$, so the threshold is $\gamma>1$ for all $G$. This matches
  batch v3g, where $G=2$ to 64 did not protect.
- **The skew $m$ is not in the threshold.** Skew decides which basin the uniform start is in, not
  whether a collapsed branch exists.

### 2.3 Why outcomes are bimodal

In the two-prompt model with $\mathbf a,\mathbf b$ linearly independent and $W>0$, $\nabla\Psi=0$ would
need $m\,h(u)\,\mathbf a=(1-m)\,h(s)\,\mathbf b$, which is impossible. So $\Psi$ has **no finite
critical point**, every trajectory leaves every bounded set, and each $p$ tends to 0 or 1
(**sketch**: the no-critical-point step is proved; the limit step needs a short argument). There is
no resting state in between. This is the model's version of the empirical gap: none of 1,106 runs
ends between $1.6\cdot10^{-3}$ and 0.095.

### 2.4 How long a collapse lasts below the threshold

Below the threshold the collapsed branch does not exist, but a deep fall still takes long to undo.
From the ratio equation of G.4, $\rho\propto X^{-(\alpha_A-\alpha_B\gamma)/\alpha_A}$, so for GRPO and
REINFORCE the escape time from a state with majority error $1-p_A$ and minority success $p_B$ scales as

$$t_{\rm esc}\;\propto\;\Big(\frac{1-p_A}{p_B}\Big)^{1/(1-\gamma)}\qquad(\gamma<1),$$

and is exponential in the depth at $\gamma=1$. (**sketch**; **checked**: the fitted exponent is 1.995
at $\gamma=0.5$, predicted 2, and 4.87 at $\gamma=0.8$, predicted 5.) The exponent diverges as
$\gamma\to1$. So for a training run of fixed length, "collapsed" and "will recover after $10^{10}$
steps" are the same thing, and the practical threshold is lower than $\gamma=1$. This is the report's
remark that recovery at $\gamma=1$ takes flow time $1.5\cdot10^{10}$, turned into a law.

### 2.5 Forward against reverse KL: a separation in revival time

With reverse KL on both prompts, $h$ becomes $\sigma'(z)\,[W-\beta(z-z_{\rm ref})]$. Each prompt then
has a single preferred margin $z^\star=z_{\rm ref}+W/\beta$, the majority can no longer diverge, and
$\Psi$ has exactly one critical point, its global maximum. So in the flow reverse KL *also* has no
permanent collapse. What separates the two directions is the time to revive from depth
$d=\log(1/p_B)$:

| KL direction | pull on a collapsed prompt | revival time |
|---|---|---|
| forward | $\beta\,(p_{\rm ref}-p)\to\beta\,p_{\rm ref}$ | linear in $d$ |
| reverse | $\beta\,p\,\log(p_{\rm ref}/p)\to0$ | about $e^{d}/(\beta d)$ |

(**sketch**; **checked** from a symmetric collapsed state at $\beta=1$: forward takes 6.9, 10.8, 14.7,
18.7 time units at $d=8,12,16,20$; reverse takes $4.5\cdot10^2$, $1.5\cdot10^4$, $5.9\cdot10^5$,
$2.5\cdot10^7$.) At the depth our graders reach ($p\approx10^{-7}$, $d=16$) the ratio is about
$4\cdot10^4$. That is suite Q: forward KL revives 3 of 3 in 500 steps, reverse KL 0 of 3.

In the model reverse KL revives through the *majority*: it pulls the majority back to its reference
and the shared direction carries the minority with it. That needs the majority's own off-probability
not to be tiny, which fails in a grader that answers " No" on everything.

### 2.6 A converse for Proposition 1

The report says necessity is unproved. A uniform version is easy (**sketch**): suppose the policy
class can put almost all mass on any wrong answer of $x$ and of $x'$ at once (true for class-label
features when $\psi(x),\psi(x')$ are linearly independent). If $\langle d(x,y),d(x',y')\rangle<0$ for
some wrong $y,y'$, then near that point $\kappa(x,x')<0$, and with enough share on $x'$ the success
$p_x$ strictly decreases. So the condition of Proposition 1 is **necessary and sufficient for "no
prompt decreases, from every starting point and for every choice of shares"**. What stays open is
necessity from the uniform start, which is a reachability question.

### 2.7 pass@$k$: an exact price for protection

From the tail system, $X=e^{ku}$ grows linearly, so the majority's error decays as $1-p_A\sim t^{-1/k}$,
while the threshold rises to $\gamma>k$ (**sketch**). Protection against overlaps up to $k$ costs a
majority convergence rate of $t^{-1/k}$ instead of $t^{-1}$. This is the trade-off batch v3f measured
(350–3,900 steps against 100).

## 3. Conjectures and harder questions

### 3.1 Many prompts: a folded max-margin problem (conjecture)

For $K=2$ and difference vectors $d_x$, let a limit direction $\hat w$ have margins $\mu_x=\hat w\cdot d_x$.
A prompt's weight decays at rate $\alpha_A\mu_x$ if it is right and $\alpha_B|\mu_x|$ if it is wrong.
The argument of 2.2 suggests: *the limit directions of the flow are the local maximisers of the folded
margin $\min_x\rho(\hat w\cdot d_x)$, with $\rho(z)=\alpha_Az$ for $z\ge0$ and $\alpha_B|z|$ for $z<0$.*
A subset of prompts can stay collapsed when the max-margin direction of the others misclassifies it
by a margin larger than $\alpha_A/\alpha_B$ times theirs. Supervised training has $\alpha_B=0$, so the
fold vanishes and only the true max-margin separator remains. Policy gradient rewards a confident
error like a confident success. This would generalise Soudry et al. to RL objectives and would give a
combinatorial count of collapsed attractors in the 512-prompt toy, testable on CPU.

### 3.2 Sampling: when is the collapse truly absorbing? (sketch)

An all-wrong group gives exactly zero gradient. A minority prompt gets a non-zero update only when a
correct answer is sampled, with probability about $G\,p_B(t)$. If $\sum_tp_B(t)<\infty$, then by
Borel–Cantelli only finitely many such updates ever occur. Under the flow $p_B\sim t^{-\gamma}$, which
is summable exactly when $\gamma>1$: the same threshold, from a different argument. Making this
rigorous for SGD is a stochastic-approximation problem of the kind solved for bandits by Mei et al.

The practical form is a waiting time. With batch $B$, the expected number of steps until one minority
group has a correct sample is $1/\big((1-m)\,B\,G\,p\big)$: 39,000 steps at $m=0.95$, $p=10^{-6}$,
$B=64$, $G=8$, and 195,000 at $m=0.99$. Every fix that revives is one that does not wait for a sampled
success.

### 3.3 Adam changes the geometry and the speed (checked in the model; conjecture for LLMs)

Replace the flow by sign descent, the small-step shape of Adam. In the two-prompt model:

- The minority's private coordinate always moves the right way at full speed, however small its
  gradient. The threshold moves from $\gamma>1$ to $\gamma>\tfrac32$, in general to
  $\gamma>\alpha_A/\alpha_B+\|\mathbf b_\perp\|_1$. (**checked**: recovers at $\gamma=1.45$ after a
  dip to $9\cdot10^{-16}$; collapses at $\gamma=1.55$.) The threshold now depends on the coordinate
  basis, as the $\ell_\infty$ implicit bias of Adam would suggest.
- Margins grow linearly in time, so the collapse is **exponential**, $p_B\sim e^{-ct}$, where the
  flow gives a power law $t^{-\gamma}$. A power law cannot reach $10^{-7}$ in 100 steps at lr
  $10^{-6}$; our graders do. The depth of the LLM collapses is an Adam effect.

**Clipping: compared with the run logs (2026-12-18).** The first version of this note predicted that
an unclipped run is "nearly frozen" after its first large gradients, because they sit in Adam's second
moment and shrink every later step 20 to 500 times. The logs of the 18 runs of the 95% grader (seeds
0–8, with and without clipping at norm 1; `adam_logs.py`, output in `adam_logs.txt`) do not support
that. They show something more specific.

*What the logs show.*

1. **Steps 1–4 are the same with and without clipping.** The pre-clip norms are 350–500, then
   260–350, then 200–290, and the ratio clipped/unclipped is 0.94–1.07 at every one of these steps in
   all 9 seeds. Adam is invariant to a common rescaling of its gradients, so clipping does nothing
   while the norms are equal.
2. **The arms separate at steps 5–10.** There the pre-clip norm has fallen to 10–90. Without clipping,
   Adam's relative step for these gradients is 0.04–0.35 of a full step (median 0.10), and steps 1–4
   still carry 96% to 85% of its momentum by norm. With clipping every gradient has norm 1: the
   relative step is 1.0 and the share of steps 1–4 falls from 76% to 33%. So without clipping the run
   coasts on its first four gradients through the window in which it is decided; with clipping the
   current gradients steer.
3. **A lost run stops because its gradient is exactly zero.** In 11 of 12 lost runs (both arms) every
   step after step 12 has gradient norm 0: no group in any batch has mixed rewards. Adam plays no part
   in that.
4. **A run with gradients left is not frozen.** The 6 kept runs have 22 to 52 later steps with a
   non-zero gradient, of norm 30–110. In the unclipped kept run (seed 4) their relative step is 0.2 to
   2.8, median 0.5. Four of the six kept runs pass through a held-out "Yes" of $10^{-3.2}$ to
   $10^{-6.0}$ at some evaluation and come back.

*What this changes.* The formula was right and the conclusion drawn from it was wrong. I had assumed
later gradients of norm about 1; they are either exactly 0 or 30–110, and at step 100 a gradient of
norm 57 gets 0.8 of a full step. The effect of clipping on this task is confined to steps 5–10.

*What the logs cannot show.* They hold norms, not directions, so "the first four gradients steer the
unclipped run" is an account that fits the timing and the weights, not a measurement. A direct test
needs new runs with clipping switched on only in a window of steps; suite W below does it.

Points 3 and 4 bear on section 3.2 and on 2.4. Point 3 is the absorbing event of 3.2, observed: a run
is lost when the batches stop containing a mixed group, and it then never moves again. Point 4 is the
escape of 2.4, observed: a fall to $10^{-5}$ is not final while some groups are still mixed.

**Test on new runs: suite W1 (registered in `analysis/review/PREREG_W.md`; results in
`analysis/llm/w.md`).** The same grader, clipping at norm 1 only inside a window of optimiser steps.
All four registered predictions hold.

| Clipping at | Kept | Prediction | Seeds whose outcome differs from |
|---|---|---|---|
| every step (control) | 5 of 9 | | |
| no step (control) | 1 of 9 | | |
| steps 1–4 only | 5 of 9 | at least 5 of 9 (the rival, "clipping must limit steps 5–12", said at most 2) | full clipping: 4 of 9 |
| steps 1–12 only | 4 of 5 kept seeds, 0 of 4 lost seeds | at least 3 of 5; 0 of 4 | full clipping: 1 of 9 |
| from step 13 on | 1 of 3 | same as no clipping in 3 of 3 | no clipping: 0 of 3 |

What this settles:

1. **What happens after step 12 does not matter.** Clipping only from step 13 gives the unclipped
   outcomes; clipping only in steps 1–12 gives the clipped ones in 8 of 9 seeds.
2. **Clipping helps by changing the weights inside Adam, not by limiting the steps of 5–12.**
   Clipping only the first four gradients, and leaving steps 5–12 at full size, keeps the minority as
   often as clipping every step. What the two arms share is that the first four gradients no longer
   dominate Adam's moments, so the gradients of steps 5–12 steer. This is the account of point 2 above,
   now tested by intervention rather than read from norms.
3. **Which seeds survive is close to chance.** The count is the same, but clipping steps 1–4 keeps a
   different set of seeds from clipping every step (4 of 9 differ). The rate is a property of the
   setting; the individual run is decided by small differences in steps 5–12.

One registered sanity check fails. The pre-clip norms of steps 1–12 of the "from step 13" runs should
match the unclipped controls, since the code is the same until step 13; they differ by up to 49%
(steps 1–4 by up to 6.7%, and by 10.8% in one run of the steps 1–4 arm against the 10% registered). The
controls and the new runs ran on different GPU models, and the floating-point differences grow from
step 1. All three runs still end as their controls did, which says the outcome is robust to that noise
at this level, but a seed-by-seed comparison across machines should not be read closely.

### 3.4 Open questions

- **The basin boundary.** For which $(m,\gamma)$ does the uniform start lie on the collapsing side of
  the separatrix? Appendix G computes it; a closed form or sharp bounds for $m^\star(\gamma)$ would
  complete Conclusion 6. Since the flow is a gradient flow with its saddle at infinity, this is a
  question about a stable manifold of a critical point at infinity.
- **Seed dependence as a committor.** Near the threshold (95% grader with clipping: 5 of 9; 1.5B at
  95%) the outcome varies by seed. For a bistable flow with small noise, the probability of collapse
  as a function of $m$ should be a sigmoid whose width shrinks like $1/\sqrt{BG}$. Testable in the toy.
- **The right kernel ratio for LLMs.** We measured the first-step ratio $R=m\,\kappa_{AB}/((1-m)\kappa_{BB})$;
  it exceeds 1 in 35 of 35 runs and predicts nothing. The model says persistence is governed by
  $\gamma_{\rm eff}=|\kappa_{AB}|/\kappa_{AA}$, normalised by the *majority's* self-kernel and free of
  $m$. It has not been measured.

## 4. What I would put in the workshop paper

1. **2.1 and 2.5 together** as one theorem with a corollary. They turn Conclusion 8 from an observation
   over 62 runs into a statement about objectives (log-barrier or not), valid for any architecture,
   and they predict the suite Q result with a rate separation.
2. **2.2**, replacing the tail-system derivation in the main text; the appendix keeps the lemma. The
   max-margin reading makes the link to the implicit-bias literature.
3. **The $W_G$ formula** of section 1 as a remark; it settles the group-size question.
4. **2.4** as the answer to "is a sub-threshold collapse temporary?".
5. **3.3** as a discussion paragraph, with suite W1 as its test: clipping decides the run inside the first
   12 steps, and clipping only the first four gradients protects as often as clipping every step. A
   lost run is one whose gradient becomes exactly zero.
6. **Section 7 with suite W2**: a registered out-of-sample test in which the model's knowledge metric
   beats the minority's starting accuracy, 28 of 30 against 22.

Items 3.1 and 3.2 are a separate, more theoretical paper.

## 5. Check novelty against

- Mroueh (2025), GRPO's effective loss: the potential view of section 1 may be implicit there.
- Soudry et al. (2018), Ji and Telgarsky, Lyu and Li: implicit bias on separable data (2.2, 3.1).
- Mei et al. (2020, 2021, 2023): softmax policy-gradient rates and "committal" behaviour (3.2).
- Zhang, Zou and Cao (2024): Adam's $\ell_\infty$ implicit bias (3.3).
- Schaul et al. (2019): the exact $2\times2$ analysis already has plateaus and winner-take-all regions.

## 6. Proofs written out (added 2026-12-18)

Appendix G proves the persistence threshold only for a tail approximation of the flow. The four
results below are proved for the **exact** expected flow of the two-prompt model. Together they give
the threshold at overlap 1 without any approximation, a bound on how deep a fall can go, and a
condition under which prior knowledge protects. All four use one new observation, the monotone
quantity of 6.1. Every statement was also checked numerically (`checks_knowledge.py`, output in
`checks_knowledge.txt`): no violation in 709 starts.

**Setting.** As in Appendix G: $\dot u=m\,h(u)-(1-m)\gamma\,h(s)$, $\dot s=-m\gamma\,h(u)+(1-m)|\mathbf b|^2h(s)$,
with $|\mathbf b|^2=\gamma^2+\tfrac14$, $v=-s$, and $R=\gamma m/((1-m)|\mathbf b|^2)$. We assume $\gamma>0$ and

$$c_1e^{-|z|}\le h(z)\le c_2e^{-|z|}\quad\text{for all }z,\qquad 0<c_1\le c_2 .$$

REINFORCE, Dr. GRPO and the batch baseline have $h=\sigma'$, so $c_1=\tfrac14$, $c_2=1$. GRPO at any
finite $G$ satisfies the assumption too, because $W_G$ is a positive polynomial on $[0,1]$ (section 1);
only the constants change. pass@$k$ and supervised training do not satisfy it (their tails differ on
the two sides) and are not covered here.

### 6.1 A quantity that never decreases

**Lemma 1.** $L=\gamma u+s$ satisfies $\dot L=\tfrac14(1-m)\,h(s)>0$.

*Proof.* $\dot L=\gamma\dot u+\dot s=(1-m)h(s)\,(|\mathbf b|^2-\gamma^2)=\tfrac14(1-m)h(s)$. $\square$

$L$ is, up to a factor, the weight on the minority's private feature. Only the minority's own
gradient moves it. Two consequences are used below: $L(t)\ge L(0)$, that is

$$u(t)\ \ge\ K+\frac{v(t)}{\gamma},\qquad K:=u_0+\frac{s_0}{\gamma}, \tag{1}$$

and $L(t)-L(0)$ is one quarter of the minority's total push $(1-m)\int_0^th(s)$. Also, since
$\dot u\le m\,c_2e^{-u}$,

$$e^{u(t)}\le e^{u_0}+c_2\,m\,t. \tag{2}$$

### 6.2 Below overlap 1 the minority cannot collapse, and the fall has a floor

**Theorem 1.** Let $0<\gamma<1$. Then for all $t\ge0$

$$v(t)\ \le\ \max\Big\{v_0,\ 0,\ \frac{\gamma}{1-\gamma}\Big[\log\frac{c_2R}{c_1}-K\Big]\Big\}.$$

In particular $p_B(t)$ is bounded away from 0: there is no collapsed branch.

*Proof.* At a time with $v\ge0$, using $h(u)\le c_2e^{-u}$, $h(s)\ge c_1e^{-v}$ and (1),

$$\dot v=m\gamma\,h(u)-(1-m)|\mathbf b|^2h(s)\ \le\ m\gamma c_2\,e^{-K}e^{-v/\gamma}-(1-m)|\mathbf b|^2c_1\,e^{-v}.$$

The right side is negative exactly when $e^{v(1/\gamma-1)}>c_2Re^{-K}/c_1$, that is when $v$ exceeds
$v^\star=\frac{\gamma}{1-\gamma}[\log(c_2R/c_1)-K]$. So $v$ decreases whenever $v>\max(v^\star,0)$, and
it can never rise above $\max(v_0,v^\star,0)$. $\square$

For REINFORCE from the uniform start ($K=0$) the floor is $p_B\ge(4R)^{-\gamma/(1-\gamma)}$ up to the
logistic. The exponent $\gamma/(1-\gamma)$ diverges as $\gamma\to1$, matching the escape-time exponent
of 2.4. The bound is not tight: at $\gamma=0.7$, $m=0.99$ the flow reaches $2.8\cdot10^{-4}$ and the
bound is $10^{-6}$.

### 6.3 Above overlap 1 there is an explicit region from which the collapse is permanent

**Theorem 2.** Let $\gamma>1$ and

$$D^{\star}=\max\Big\{\log\frac{c_2(1-m)(\gamma-\frac12)^2}{c_1m(\gamma-1)},\ \log\frac{c_2(1-m)|\mathbf b|^2}{c_1m\gamma},\ \log\frac{c_2(1-m)\gamma}{c_1m},\ 0\Big\}.$$

If $u_0\ge0$, $v_0\ge0$ and $v_0-u_0>D^\star$, then $u$ and $v$ never decrease, $v-u>D^\star$ for all
$t$, and $v(t)\to\infty$: the minority's success tends to 0.

*Proof.* Let $D=v-u$. Since $|\mathbf b|^2-\gamma=(\gamma-\tfrac12)^2$,
$\dot D=m(\gamma-1)h(u)-(1-m)(\gamma-\tfrac12)^2h(s)$. While $u,v\ge0$,

$$\dot D\ge e^{-u}\big[m(\gamma-1)c_1-(1-m)(\gamma-\tfrac12)^2c_2e^{-D}\big],\quad
\dot v\ge e^{-u}\big[m\gamma c_1-(1-m)|\mathbf b|^2c_2e^{-D}\big],\quad
\dot u\ge e^{-u}\big[mc_1-(1-m)\gamma c_2e^{-D}\big].$$

Each bracket is non-negative when $D\ge D^\star$, and the second is positive when $D>D^\star$. So the
set $\{u\ge0,\ v\ge0,\ D>D^\star\}$ cannot be left, and inside it $\dot v\ge\varepsilon e^{-u}$ for a
constant $\varepsilon>0$. By (2), $\dot v\ge\varepsilon/(e^{u_0}+c_2mt)$, whose integral diverges. $\square$

Theorems 1 and 2 together are the threshold $\gamma>1$ of Conclusion 6 for the exact flow, for every
rule with symmetric exponential tails. **Open:** $\gamma=1$ exactly; pass@$k$ (threshold $k$); and the
gap between the two regions, which contains the uniform start.

### 6.4 Prior knowledge protects, and otherwise buys time

**Theorem 3 (protection).** Let $\gamma>0$ (any value, also above 1), $s_0\ge0$ and

$$K=u_0+\frac{s_0}{\gamma}\ \ge\ \log\frac{c_2R}{h(0)}\qquad(\text{REINFORCE: }\log 4R).$$

Then $s(t)\ge0$ for all $t$: the minority's success never falls below $\tfrac12$.

*Proof.* If $s$ reaches 0 at some time, then by (1) $u\ge K$ there, so
$\dot s=-m\gamma h(u)+(1-m)|\mathbf b|^2h(0)\ge-m\gamma c_2e^{-K}+(1-m)|\mathbf b|^2h(0)\ge0$. The
trajectory cannot cross $s=0$ downwards. $\square$

**Theorem 4 (time bought).** For any $\gamma>0$ and $s_0>0$, the minority stays above $\tfrac12$ at
least until

$$T=\frac{e^{u_0}\big(e^{s_0/\gamma}-1\big)}{c_2\,m}=\frac{\text{odds}_A(0)\,\big(\text{odds}_B(0)^{1/\gamma}-1\big)}{c_2\,m}.$$

*Proof.* By (1) with $v=-s$, $e^{-u}\le e^{-K}e^{s/\gamma}$, so $\dot s\ge-m\gamma c_2e^{-K}e^{s/\gamma}$,
that is $\frac{d}{dt}e^{-s/\gamma}\le c_2me^{-K}$. Hence $e^{-s(t)/\gamma}\le e^{-s_0/\gamma}+c_2me^{-K}t$,
which is below 1 for $t<T$. $\square$

Numerically the bound is within a factor 1.2 to 2.6 of the true time when the minority does fall.

## 7. Pre-existing knowledge as a metric (added 2026-12-18)

### 7.1 The metric the model gives

The proofs of section 6 all pass through one number,

$$K=\text{logit}\,p_A(0)+\frac1\gamma\,\text{logit}\,p_B(0),$$

the log-odds the model already gives the majority's answer plus $1/\gamma$ times the log-odds it gives
the minority's. It is compared with the log of the first-step ratio, $\log(c\,R)$ with
$R\propto m/(1-m)$. In words:

- **Knowledge is measured in log-odds, not in accuracy.** Going from 0.9 to 0.99 is worth as much as
  going from 0.5 to 0.9.
- **The majority's knowledge counts too**, with full weight. A majority answer the model already gives
  has a small gradient, so it pushes the minority less. The report's earlier bar used the minority's
  starting success alone.
- **Knowledge trades against skew one for one in log-odds.** Protection needs
  $K\ge\log\frac{m}{1-m}+\text{const}$ (Theorem 3): each factor $e$ in the odds of the skew needs one
  more unit of $K$.
- **If it does not protect it buys time**: the fall takes at least
  $\text{odds}_A\cdot\text{odds}_B^{1/\gamma}/m$ (Theorem 4), and for $\gamma<1$ it sets the floor of
  the fall (Theorem 1).

### 7.2 Test on the saved runs

`knowledge_metric.py` (output in `knowledge_metric.txt`) computes $u_0$ and $s_0$ as the mean log-odds
of the correct answer on majority and minority training prompts when RL starts, and
$M=u_0+s_0-\log\frac{m}{1-m}$, that is $\gamma=1$ with nothing fitted but one bar. Data: the warm-start
grid on codes (suite O; 5 skews, 0 to 40 balanced supervised steps, 3 seeds; 105 runs, 49 kept).

| Rule: kept if ... is above one bar | In sample | Leave one skew out |
|---|---|---|
| minority success (the report's bar) | 87 of 105 | 79 of 105 |
| minority log-odds $s_0$ | 82 | 72 |
| $s_0-\log$ skew odds | 92 | 89 |
| majority only, $u_0-\log$ skew odds | 92 | 88 |
| **$M=u_0+s_0-\log$ skew odds** | **96** | **95** |
| $u_0+c\,s_0-\log$ skew odds, $c$ fitted (1.1) | 97 | 92 |

On the 54 runs of the report's own test (Appendix J: a single bar on minority success classified 46),
$M$ classifies 51 in sample and 51 leaving one skew out, against 46 and 41.

*Limits, stated plainly.*

- **Post hoc.** $M$ was fixed from the model before these numbers were computed, but the bar ($-0.48$)
  is fitted, and these are runs the project has already analysed. It needs a registered test on new
  runs.
- **The two terms are confounded.** A balanced warm start raises $u_0$ and $s_0$ together, so this
  grid cannot say that the majority term matters on its own; the majority-only rule already gets 92.
- **It is not a guarantee.** Theorem 3 does not carry over: 4 runs with $M>4.5$ still collapse on
  codes, and on the grader 8 of 18 warm-started runs collapse with $M$ between 1.1 and 14. Appendix J
  shows why: a protected run with zero gradient can be lost to a few isolated full-size steps, which
  the flow does not have.
- **The bar is specific to the task and the model.** Without a warm start the 0.5B grader has $M=0.86$
  at $m=0.9$ (kept 3 of 3) and 0.25 at 0.95 (kept 1 of 9); the 1.5B grader has 4.40 at 0.95 (kept 3
  of 3) and 2.95 at 0.99 (kept 0 of 3). One bar cannot separate both models with $c=1$. It can only
  if the minority's weight is at most 0.39, that is $\gamma\ge2.6$; two models cannot test that.

So the model's metric orders runs better than the minority's success does, within one task and model.
It does not give a universal bar, and it does not make a run safe.

### 7.3 What a real test needs

Three things the saved runs cannot give, all short jobs on the lab GPUs:

1. **New cells, rule registered first.** Skews and warm-start lengths that were never run, with the bar
   $-0.48$ and the rival bar (minority success 0.71) written down before the runs.
2. **The two terms separated.** A warm start weighted toward one class moves $u_0$ without $s_0$ or the
   reverse. The model predicts that raising the majority's log-odds alone protects the minority. The
   minority-only reading predicts it does not.
3. **$\gamma$ measured.** $\gamma_{\rm eff}=|\kappa_{AB}|/\kappa_{AA}$ from the gradients of the two
   classes at the start (3.4) would fix the weight $1/\gamma$ instead of fitting it.

### 7.4 The registered test: suite W2 (2026-12-18)

Registered in `analysis/review/PREREG_W.md` before any run; results in `analysis/llm/w.md`. 30 new codes
runs, same settings as suite O: 18 at skews never run before ($m=0.85$ and $0.97$; balanced warm starts
of 10, 20 or 30 steps; 3 seeds) and 12 with a warm start weighted 0.9:0.1 toward one class ($m=0.9$
and $0.95$, 20 steps, 3 seeds). Both bars were fixed from the saved runs: $M\ge-0.48$, and the rival
minority success $\ge0.71$. All three registered predictions hold.

| | Rule $M$ | Minority success |
|---|---|---|
| all 30 | **28** | 22 |
| new skews, balanced warm start (18) | 16 | 16 |
| weighted warm starts (12) | **12** | 6 |
| the 8 runs where the two rules disagree | **7** | 1 |

What the weighted warm starts show:

- **A minority-heavy warm start leaves the minority unprotected.** It brings the minority's starting
  success to 0.75–0.91, above the rival bar, but pushes the majority's log-odds to $-1.3$ to $-1.6$. All
  6 runs collapse. The majority's knowledge counts, as the model says: an unknown majority answer has a
  large gradient and drives the shared direction against the minority.
- **A majority-heavy warm start does not protect either.** It raises $u_0$ to 1.4–2.8 but pushes $s_0$
  to $-0.9$ to $-2.3$; $M$ stays below the bar and all 6 collapse. So this design did not test the
  model's sharper claim that raising $u_0$ alone, with $s_0$ unchanged, protects. A warm start that
  trains the majority without moving the minority is the run that would.
- **No weighted run was kept**, so these 12 runs test only the "lost" side of the rule.

On the new skews the two rules tie (16 each). $M$'s two errors are both close to its bar: $-0.65$ (kept
at $m=0.85$) and $-0.12$ (lost at $m=0.97$). The bar fitted on skews 0.7–0.99 carried over to two new
skews without refitting.

What remains open: whether the weight $1/\gamma$ on the minority term is right (here $\gamma=1$, and
$\gamma_{\rm eff}$ is not yet measured), whether the bar transfers across models (7.2 says it does not
with $c=1$), and the case $u_0$ up with $s_0$ fixed.
