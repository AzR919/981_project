# Milestone feedback (instructor's comments on the PDF)

48 comments, extracted from the annotated milestone PDF on 2026-11-30. The highlighted text is quoted roughly (the
PDF's text layer is imperfect). The last column says what the final report should do about each one. The instructor's
spoken feedback of 2026-11-26 is a separate thing and is recorded in `docs/EXPERIMENTS.md` §8.

## The one comment that matters most (end of page 3)

> I would have related the papers as special cases of what we want to do, rather than the equation:
> - Mroueh: tabular, G = ∞, multiple prompts
> - "Sun": only 1 prompt *(we read this as Suk & Duan)*
> - Christos (Thrampoulidis): multiple prompts, but only G = ∞
>
> Then say that the more realistic setting is tabular/linear/NN policies, multiple prompts, finite G, and different
> forms of the KL (forward/reverse, to π_ref and to π_t). Run experiments for all; for the special cases, reproduce
> the results in these papers. Figure out data-dependent assumptions that prevent the collapse of coverage. Study how
> different things are for pass@1 vs pass@k.

Paired with this comment on Table 1: *"don't think this unification is very natural … seems a bit forced"* and
*"connecting the methods in terms of the updates has been done in multiple papers; it's not clear how the project
is helped/informed by Table 1."*

**What this means for us.** Drop "one equation behind three papers" as the frame. Use a grid of settings with each
paper as a corner of it. We have now run every item on his list (see `docs/story.md`):

| His item | Where we have it |
|---|---|
| tabular / linear / NN policies | the sharing ladder (tab, lin, ρ = 0.5, ρ = 0.9, MLP-64, MLP-256) |
| multiple prompts, finite G | every batch |
| reproduce the special cases | H4 (Mroueh's fixed points, finite G), H2 (Thrampoulidis's surrogate), tabular stability (one prompt per parameter block) |
| forward/reverse KL to π_ref | A2, T17, T31 |
| KL to π_t (reference resets) | T31 |
| data-dependent assumptions that prevent collapse | his non-negative-interaction condition (T30, 60/60); the overlap threshold γ > α/β (two-prompt example) |
| pass@1 vs pass@k | harm measures (v3o), T32, T33 |

## Definitions and notation (fix in the report's setup section)

| Text | Comment | Fix |
|---|---|---|
| "A policy π_θ" | undefined | Define the policy, explicitly as a softmax over logits |
| success probability p(x) = E[r] | r(x, y) | Write the reward as r(x, y) ∈ {0, 1} |
| "optionally minus β∇KL(π‖π_ref)" | informal; add it to the update, say β = 0 if unused | Put the KL term in the update equation |
| RLOO "mean of the other G − 1 rewards" | write in math | Give A_i for each rule as a formula |
| "normalization gives Ω ≡ 1" | should be explicitly defined using the softmax | Same |
| "batch size B" | what batch? no mention of a batch so far; B undefined | Define the batch of prompts before using B |
| the KL fixed point in H4 | for what policy parametrization? | Say tabular |
| g± = E[∇log π \| r = 1 or 0] | weird way of defining this; not clear for what method | Define once, say for which rule |
| "advantage gap" | not a standard term, defined in this paper | Say it is our name (and that Jia et al. use the term differently) |
| "PPO, the earlier standard" | reference | Cite |
| "for any parameterization and response length" | cite | Cite Davis & Recht |
| "In practice, RLVR fine-tunes a language model…" | redundant | Cut |
| "The three papers below serve as the basis…" | too informal | Rewrite |

## The paper summaries

| Paper | Comments | Fix |
|---|---|---|
| Mroueh | not clear what "each iteration exactly maximizes…" means or how it relates to the update; **this paper has only tabular policies, an important piece of info**; is ω a function?; "reframe" on success amplification; "an exactly solved inner problem" was never introduced; "loosely follow these dynamics": what is "loosely"?; "Mirror GRPO" needs motivation (he links arXiv 2611.14467, Huang et al., which is the reference-resets paper we used in T31) | State tabular and G = ∞ up front; say what problem each iteration solves; drop "loosely" |
| Suk & Duan | which identity?; the logistic law and the M(K) term are unexplained; **isn't Dr. GRPO also stable, with better results? isn't this whole analysis for one prompt?**; "sub-exponential in what?"; "overshoot" needs a different term; is there an assumption on the policy? | Say one prompt and state the policy assumption; drop M(K) or explain it; don't conclude "GRPO is unstable" |
| Thrampoulidis et al. | "okay good, but would have liked more detail: what is the conclusion, why is this view helpful, what is the assumption on the policy structure"; the claim that the gap, not ∇p, measures the direction needs qualifying for GRPO/log-RLOO, whose direction differs | Add conclusion and policy assumption; qualify |

## The identity, Table 1 and the hypotheses

| Text | Comment | Fix |
|---|---|---|
| W_G for each rule | what is the explicit form for each method, and how does it depend on G? It is easy to check that all are roughly the same at G = 2 and recover the surrogate gradients as G → ∞ | Give the formulas and that sentence |
| Table 1 rows | "this is only for tabular, right?"; "this is W_G as G → ∞?" | Scrap Table 1 (see the top section) |
| "the weight that sets the objective also sets how close training is to its threshold" | for one prompt with assumptions on the policy | Qualify, or drop (our H3 failed anyway) |
| **H1** (identity holds at finite G; rules match after rescaling) | **isn't this true by definition?** | Present as a sanity check of the simulator, not a finding |
| **H2** (G alone moves the surrogate) | **also true by definition** | Same |
| "common RLVR algorithms ascend monotone transforms of p" | reframe | Rewrite |
