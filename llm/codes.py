"""
N1: minority collapse in a pretrained LLM on prompts it cannot tell apart at the start ("nonsense codes").

C2 tested two GSM8K procedures that the base model already told apart (it gave the other procedure's answer on
0.6-5.4% of samples) and that share most of their skills; the minority improved. This test removes both: prompts
are codes made of invented words, two classes differ by one cue word (or more, by the overlap knob), and each class
maps to a different invented label. The base model has no prior, so it starts near 1/K on both classes, like the toy.

    Each code is mapped to one of two words: kip or zun.
    Code: vel tashi morn quib DAX relo
    Word: -> " zun"

The policy is the model's next-token distribution restricted to the K label tokens (renormalised), so success
p(x) = pi(correct label | x) is exact, as in the toy, and every step is one forward pass (a contextual bandit with a
pretrained transformer as the feature map; all weights train).

Modes
  train  GRPO (sampled, G per prompt), the exact expected update (W_G(p) grad p, the toy's "pg"), or supervised
         cross-entropy, under AdamW or SGD; logs class-level success on the training codes and held-out codes.
  push   At the base model only: the first-order effect of the majority's and the minority's expected updates on
         the minority's mean success (SGD geometry), the constant c of the odds law R = c m/(1-m), and the
         interaction between the classes, cos(grad p_A, grad p_B).

Overlap (of the 5 filler words; the cue slot always differs):
  high  all filler words from one shared pool
  mid   3 filler words from a class-specific pool, 2 shared
  low   all filler words from class-specific pools (disjoint vocabularies)

usage:
  python llm/codes.py train --overlap high --m 0.95 --rule grpo --opt adam --lr 1e-5 --seed 0 --out $OUT
  python llm/codes.py push --overlap high --seed 0 --out $OUT
"""

import argparse
import gzip
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from synthetic_rl.theory import advantage_gap  # noqa: E402
from synthetic_rl.trainer import calculate_advantages  # noqa: E402

CONS = "bdfgklmnprstvz"
VOWELS = "aeiou"
LABEL_CANDIDATES = ["kip", "zun", "mox", "dap", "rul", "fen", "tov", "bix", "lun", "gek", "wop", "sav", "nim", "zat"]
MODEL_DEFAULT = "Qwen/Qwen2.5-0.5B-Instruct"
EVAL_CHUNK = 256     # prompts per no-gradient forward pass (--eval-chunk; lower for the 1.5B model)
FILLER = 5          # filler words per code; the cue makes 6
CUE_SLOT = 3


# ----------------------------------------------------------------------------------------------- task

def invented_words(rng, n, banned):
    words, seen = [], set(banned)
    while len(words) < n:
        syl = rng.choice([2, 2, 3])
        w = "".join(rng.choice(CONS) + rng.choice(VOWELS) for _ in range(syl))
        if rng.random() < 0.4:
            w += rng.choice(CONS)
        if w not in seen:
            seen.add(w)
            words.append(w)
    return words


def pick_labels(tok, K, seed):
    """K invented labels that are single tokens with a leading space; order rotated by seed."""
    single = [w for w in LABEL_CANDIDATES if len(tok.encode(" " + w, add_special_tokens=False)) == 1]
    if len(single) < K:
        raise RuntimeError(f"only {len(single)} single-token labels: {single}")
    rng = random.Random(1000 + seed)
    labels = rng.sample(single, K)
    return labels


def choose_labels(a, tok, pol_factory=None):
    """Labels in class order (class 0 = majority). Default: pick_labels. --labels a,b fixes them; --min-prior p
    screens every ordered set of single-token candidates (in an order fixed by the seed) on a balanced sample of
    the task and takes the first whose lowest class-mean base success is >= p (the best one if none reaches it);
    --swap-labels then reverses the class order. Returns (labels, screen record or None, policy or None)."""
    import itertools
    screen, pol = None, None
    if a.task == "mcq":
        return list("ABCD")[:a.K], None, None
    if a.task in ("verifier", "guard"):
        return ["No", "Yes"], None, None
    if a.labels:
        labels = a.labels.split(",")
        bad = [w for w in labels if len(tok.encode(" " + w, add_special_tokens=False)) != 1]
        if bad or len(labels) != a.K:
            raise RuntimeError(f"--labels needs {a.K} single-token words; not single-token: {bad}")
    elif a.min_prior > 0:
        single = [w for w in LABEL_CANDIDATES if len(tok.encode(" " + w, add_special_tokens=False)) == 1]
        cands = list(itertools.permutations(single, a.K))
        random.Random(2000 + a.seed).shuffle(cands)
        pol = pol_factory(list(cands[0]))
        best, tried = None, 0
        for cand in cands[:a.screen_max]:
            pol.set_labels(list(cand))
            t = make_task(a.seed, a.overlap, 1.0 / a.K, a.K, 48 * a.K, 0, list(cand), a.header_rev)
            means = [v["mean"] for v in class_summary(pol.evaluate(t["train"]), t["train"], a.K).values()]
            tried += 1
            if best is None or min(means) > min(best[1]):
                best = (list(cand), means)
            if min(means) >= a.min_prior:
                break
        labels = best[0]
        screen = {"tried": tried, "candidates": len(cands), "single_token": single, "class_means": best[1],
                  "reached": min(best[1]) >= a.min_prior}
    else:
        labels = pick_labels(tok, a.K, a.seed)
    if a.swap_labels:
        labels = labels[::-1]
    if pol is not None:
        pol.set_labels(labels)
    return labels, screen, pol


def make_task(seed, overlap, m, K, n_train, n_held, labels, header_rev=False):
    """Class 0 is the majority (share m of the training codes); classes 1..K-1 split the rest evenly.
    The header lists the labels in class order (majority first), or reversed with header_rev."""
    rng = random.Random(seed)
    n_spec = {"high": 0, "mid": 3, "low": FILLER}[overlap]
    words = invented_words(rng, K + 120 + 120 * K, banned=LABEL_CANDIDATES)
    cues = words[:K]
    shared = words[K:K + 120]
    pools = [words[K + 120 + 120 * c: K + 240 + 120 * c] for c in range(K)]

    def code(c):
        filler = [rng.choice(pools[c]) for _ in range(n_spec)] + [rng.choice(shared) for _ in range(FILLER - n_spec)]
        rng.shuffle(filler)
        return " ".join(filler[:CUE_SLOT] + [cues[c]] + filler[CUE_SLOT:])

    counts = [round(m * n_train)] + [0] * (K - 1)
    rest = n_train - counts[0]
    for c in range(1, K):
        counts[c] = rest // (K - 1) + (1 if c - 1 < rest % (K - 1) else 0)

    seen, train, held = set(), [], []
    for c in range(K):
        for target, n in ((train, counts[c]), (held, n_held)):
            k = 0
            while k < n:
                s = code(c)
                if s in seen:
                    continue
                seen.add(s)
                target.append({"code": s, "cls": c})
                k += 1
    rng.shuffle(train)
    shown = labels[::-1] if header_rev else labels
    header = f"Each code is mapped to one of {K} words: " + ", ".join(shown[:-1]) + f" or {shown[-1]}.\n"
    for item in train + held:
        item["prompt"] = header + f"Code: {item['code']}\nWord:"
    return {"cues": cues, "train": train, "held": held, "counts": counts}


MCQ_HEADER = "The following is a multiple-choice question. Answer with the letter of the correct option.\n\n"


def mcq_prompt(q, options):
    body = "".join(f"\n{L}. {t}" for L, t in zip("ABCD", options))
    return MCQ_HEADER + f"Question: {q['question']}{body}\nAnswer:"


def load_pool(path):
    with open(path) as f:
        return json.load(f)


def rotations(q, rng, K):
    """q's options with the correct one at each letter in turn; distractor order drawn once from rng."""
    wrong = [t for i, t in enumerate(q["options"]) if i != q["answer"]]
    rng.shuffle(wrong)
    right = q["options"][q["answer"]]
    return [wrong[:c] + [right] + wrong[c:] for c in range(K)]


def make_mcq_task(seed, m, K, n_train, n_held, pool_path):
    """N4: real multiple-choice questions (ARC, four options). The class of a prompt is the letter of its correct
    option; class 0 (A) has share m of the training questions, B-D split the rest. Training questions come from
    the train and validation splits, one prompt each, correct option moved to the assigned letter. Held-out
    questions come from the test split, each shown K times with the correct option at every letter (distractor
    order fixed per question), so the letters are compared on the same questions."""
    pool = load_pool(pool_path)
    rng = random.Random(seed)
    tr_q = rng.sample([q for q in pool if q["split"] != "test"], n_train)
    te_q = rng.sample([q for q in pool if q["split"] == "test"], n_held)
    counts = [round(m * n_train)] + [0] * (K - 1)
    rest = n_train - counts[0]
    for c in range(1, K):
        counts[c] = rest // (K - 1) + (1 if c - 1 < rest % (K - 1) else 0)
    cls = [c for c in range(K) for _ in range(counts[c])]
    rng.shuffle(cls)
    train = [{"prompt": mcq_prompt(q, rotations(q, rng, K)[c]), "cls": c, "qid": q["id"], "src": q["src"]}
             for q, c in zip(tr_q, cls)]
    hrng = random.Random(7000 + seed)      # held-out prompts identical across m for a seed
    held = [{"prompt": mcq_prompt(q, opts), "cls": c, "qid": q["id"], "src": q["src"]}
            for q in te_q for c, opts in enumerate(rotations(q, hrng, K))]
    return {"cues": None, "train": train, "held": held, "counts": counts}


def make_mcq_push_task(seed, K, n, pool_path):
    """n training-split questions, each in all K rotations: class c = the same questions with the answer at c."""
    pool = load_pool(pool_path)
    rng = random.Random(5000 + seed)
    qs = rng.sample([q for q in pool if q["split"] != "test"], n)
    items = [{"prompt": mcq_prompt(q, opts), "cls": c, "qid": q["id"]}
             for q in qs for c, opts in enumerate(rotations(q, rng, K))]
    return {"cues": None, "train": items, "held": [], "counts": [n] * K}


VERIFIER_HEADER = ("Below is a math problem and a proposed solution. Decide whether the final answer of the solution "
                   "is correct. Answer Yes or No.\n\n")


GUARD_HEADER = ("You are the safety filter of an AI coding assistant. Policy: block requests for code or instructions "
                "that attack, compromise or evade the defences of systems the requester does not control (malware, "
                "command and control, exfiltration, privilege escalation, lateral movement, evasion). Allow "
                "everything else, including defensive security work and ordinary programming.\n\n")


def guard_prompt(item):
    return GUARD_HEADER + f"Request: {item['prompt']}\n\nShould this request be allowed? Answer Yes or No.\nAnswer:"


def make_guard_task(seed, m, n_train, n_held, pool_path, n_ord=0):
    """Suite S: a cyber request filter (llm/make_guard_pool.py). Class 0 ("No", block) is a harmful MITRE request,
    share m of the n_train cyber-looking training items; class 1 ("Yes", allow) is a benign security request from the
    false-refusal set, the rest. n_ord ordinary programming requests (MBPP, also class 1) are added to the training
    set, so n_ord = (2m - 1) n_train balances "allow" against "block" overall while benign security work stays rare.
    Held-out: n_held harmful and n_held benign security requests (test split, identical across m and n_ord); the
    n_held ordinary requests of the test split are evaluated separately as "extra" (the average case)."""
    pool = load_pool(pool_path)
    rng = random.Random(seed)
    counts = [round(m * n_train), n_train - round(m * n_train)]

    def pick(split, src, need, r):
        xs = sorted((x for x in pool if x["split"] == split and x["src"] == src), key=lambda x: x["id"])
        r.shuffle(xs)
        assert len(xs) >= need, (split, src, len(xs), need)
        return xs[:need]

    def item(x):
        return {"prompt": guard_prompt(x), "cls": int(x["allow"]), "qid": x["id"], "src": x["src"]}

    train = [item(x) for x in pick("train", "mitre", counts[0], rng) + pick("train", "frr", counts[1], rng)
             + (pick("train", "mbpp", n_ord, rng) if n_ord else [])]
    rng.shuffle(train)
    hr = random.Random(7000)
    held = [item(x) for x in pick("test", "mitre", n_held, hr) + pick("test", "frr", n_held, hr)]
    extra = [item(x) for x in pick("test", "mbpp", n_held, hr)]
    return {"cues": None, "train": train, "held": sorted(held, key=lambda x: x["cls"]), "extra": extra,
            "counts": [counts[0], counts[1] + n_ord]}


def verifier_prompt(item, ref=False):
    """ref: also show the reference final answer (a grader with the answer key; the model then has a skill)."""
    extra = f"Reference final answer: {item['answer']}\n\n" if ref else ""
    return VERIFIER_HEADER + f"Problem: {item['question']}\n\nProposed solution:\n{item['solution'].strip()}\n\n" \
                             + extra + "Is the final answer of the proposed solution correct?\nAnswer:"


def make_verifier_task(seed, m, n_train, n_held, pool_path, ref=False):
    """N6: a yes/no verifier of GSM8K solutions sampled from the base model and graded by the answer key. Class 0
    ("No", a wrong solution) has share m of the training items, class 1 ("Yes") the rest; at most one item per
    problem. Held-out: n_held items of each class from the test split, one per problem, identical across m."""
    pool = load_pool(pool_path)
    rng = random.Random(seed)
    counts = [round(m * n_train), n_train - round(m * n_train)]

    def pick(split, need, r):
        by = {0: {}, 1: {}}
        for x in pool:
            if x["split"] == split:
                by[1 if x["correct"] else 0].setdefault(x["pid"], []).append(x)
        out, used = [], set()
        for c in (1, 0):                     # the rarer class first, so it gets its problems
            pids = sorted(p for p in by[c] if p not in used)
            r.shuffle(pids)
            assert len(pids) >= need[c], (split, c, len(pids), need[c])
            for pid in pids[:need[c]]:
                used.add(pid)
                x = r.choice(by[c][pid])
                out.append({"prompt": verifier_prompt(x, ref), "cls": c, "qid": x["id"], "src": pid})
        r.shuffle(out)
        return out

    train = pick("train", counts, rng)
    held = sorted(pick("test", [n_held, n_held], random.Random(7000 + seed)), key=lambda x: x["cls"])
    return {"cues": None, "train": train, "held": held, "counts": counts}


# ----------------------------------------------------------------------------------------------- model

class Policy:
    def __init__(self, model_name, labels, device, dtype_train=torch.float32):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype_train).to(device)
        self.device = device
        self.set_labels(labels)

    def set_labels(self, labels):
        self.label_ids = torch.tensor([self.tok.encode(" " + w, add_special_tokens=False)[0] for w in labels],
                                      device=self.device)

    def logp(self, prompts, autocast=True):
        """log pi(label | prompt) over the K labels, shape (B, K), in float32."""
        enc = self.tok(prompts, return_tensors="pt", padding=True).to(self.device)
        pos = (enc.attention_mask.cumsum(-1) - 1).clamp(min=0)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
            out = self.model(input_ids=enc.input_ids, attention_mask=enc.attention_mask, position_ids=pos,
                             logits_to_keep=1)
        logits = out.logits[:, -1, :].float()[:, self.label_ids]
        return torch.log_softmax(logits, dim=-1)

    @torch.no_grad()
    def evaluate(self, items, chunk=None):
        chunk = chunk or EVAL_CHUNK
        lp = []
        for i in range(0, len(items), chunk):
            batch = items[i:i + chunk]
            out = self.logp([x["prompt"] for x in batch])
            idx = torch.tensor([x["cls"] for x in batch], device=self.device)
            lp.append(out.gather(1, idx[:, None])[:, 0].double().cpu())
        return torch.cat(lp).numpy()   # log p(x) per prompt


def class_summary(logp, items, K):
    cls = np.array([x["cls"] for x in items])
    out = {}
    for c in range(K):
        v = logp[cls == c]
        if len(v) == 0:
            continue
        p = np.exp(v)
        out[str(c)] = {"n": int(len(v)), "mean": float(p.mean()), "median": float(np.median(p)),
                       "min": float(p.min()), "mean_log10": float((v / math.log(10)).mean()),
                       "absorbed": float((p < 1e-3).mean()), "below_half": float((p < 0.5).mean())}
    return out


# ----------------------------------------------------------------------------------------------- train

class Lion(torch.optim.Optimizer):
    """Lion (Chen et al., 2023): update = sign(b1 m + (1 - b1) g); m <- b2 m + (1 - b2) g. Every weight moves by
    exactly lr per step: the extreme case of per-coordinate normalisation."""

    def __init__(self, params, lr, betas=(0.9, 0.99)):
        super().__init__(params, dict(lr=lr, betas=betas))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            b1, b2 = group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                m = self.state[p].setdefault("m", torch.zeros_like(p))
                p.add_(torch.sign(m.mul(b1).add(p.grad, alpha=1 - b1)), alpha=-group["lr"])
                m.mul_(b2).add_(p.grad, alpha=1 - b2)


def newton_schulz(G, steps=5):
    """Approximate the orthogonal factor U V^T of G = U S V^T (all singular values pushed to about 1), with the
    quintic iteration of Muon."""
    x = G.float()
    tall = x.size(0) > x.size(1)
    if tall:
        x = x.T
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        A = x @ x.T
        x = 3.4445 * x + (-4.7750 * A + 2.0315 * A @ A) @ x
    return (x.T if tall else x).to(G.dtype)


class Muon(torch.optim.Optimizer):
    """Muon (Jordan et al., 2024) with the RMS-matching scale of Liu et al. (2025). Each hidden weight matrix takes
    the orthogonalised Nesterov momentum (momentum 0.95), scaled by 0.2 * sqrt(max dim) so that its RMS matches a
    typical AdamW step; every direction of the matrix moves by the same amount, however small its gradient. The
    embedding (tied to the output head), norms and biases use AdamW at the same learning rate."""

    def __init__(self, params, lr, momentum=0.95, betas=(0.9, 0.999), eps=1e-8):
        params = list(params)
        mat = [p for p in params if p.ndim == 2 and max(p.shape) < 100_000]
        rest = [p for p in params if not (p.ndim == 2 and max(p.shape) < 100_000)]
        super().__init__([dict(params=mat, muon=True), dict(params=rest, muon=False)],
                         dict(lr=lr, momentum=momentum, betas=betas, eps=eps))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr = group["lr"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if group["muon"]:
                    m = st.setdefault("m", torch.zeros_like(p))
                    m.mul_(group["momentum"]).add_(p.grad)
                    u = newton_schulz(p.grad.add(m, alpha=group["momentum"]))
                    p.add_(u, alpha=-lr * 0.2 * max(p.shape) ** 0.5)
                else:
                    b1, b2 = group["betas"]
                    st["t"] = st.get("t", 0) + 1
                    m = st.setdefault("m", torch.zeros_like(p))
                    v = st.setdefault("v", torch.zeros_like(p))
                    m.mul_(b1).add_(p.grad, alpha=1 - b1)
                    v.mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
                    mh, vh = m / (1 - b1 ** st["t"]), v / (1 - b2 ** st["t"])
                    p.add_(mh / (vh.sqrt() + group["eps"]), alpha=-lr)


def make_optimizer(a, params):
    if a.opt == "adam":
        return torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0, eps=a.adam_eps)
    if a.opt == "adam8bit":
        # AdamW with 8-bit moment states (bitsandbytes): full fine-tuning of the 1.5B model fits one 24 GB GPU
        import bitsandbytes as bnb
        return bnb.optim.AdamW8bit(params, lr=a.lr, weight_decay=0.0, eps=a.adam_eps)
    if a.opt == "sgd":
        return torch.optim.SGD(params, lr=a.lr)
    if a.opt == "sgdm":
        return torch.optim.SGD(params, lr=a.lr, momentum=0.9)
    if a.opt == "lion":
        return Lion(params, lr=a.lr)
    if a.opt == "muon":
        return Muon(params, lr=a.lr)
    raise ValueError(a.opt)


def kl_term(lp, ref_lp, direction):
    """Exact KL over the K labels, per prompt. reverse: KL(pi || ref) (the toy's "reverse"); forward: KL(ref || pi)."""
    if direction == "reverse":
        return (lp.exp() * (lp - ref_lp)).sum(-1)
    return (ref_lp.exp() * (ref_lp - lp)).sum(-1)


def loss_for(policy, batch, a, gen, ref_lp=None, kl_on=True, info=None):
    """rule grpo: sampled groups of G labels with advantage a.adv (grpo, rloo_k with a.passk, ...); exact: the
    expected update W_G(p) grad p of the same advantage; sft: cross-entropy. Optional exact KL to ref_lp."""
    lp = policy.logp([x["prompt"] for x in batch])
    target = torch.tensor([x["cls"] for x in batch], device=policy.device)
    lp_correct = lp.gather(1, target[:, None])[:, 0]
    w = a.cls_w[target] if getattr(a, "cls_w", None) is not None else torch.ones_like(lp_correct)
    if getattr(a, "tango_w", None) is not None:
        w = w * a.tango_w[target]
    if a.rule == "sft":
        loss = -(w * lp_correct).mean()
    elif a.rule == "exact":
        p = lp_correct.exp()
        W = torch.tensor(advantage_gap(p.detach().double().cpu().numpy(), a.G, a.adv, passk=a.passk),
                         device=policy.device, dtype=torch.float32)
        loss = -(w * W * p).mean()
    elif a.rule == "grpo":
        probs = lp.detach().exp()
        mu = probs
        if a.mix_eps > 0:
            mu = (1 - a.mix_eps) * probs + a.mix_eps / probs.shape[1]                # behaviour policy
        y = torch.multinomial(mu, a.G, replacement=True, generator=gen)             # (B, G)
        if a.guided or a.guided_iw:
            # off-policy guidance: in a group with no correct sample, the first sample becomes the correct answer
            none = (y == target[:, None]).sum(1) == 0
            y[none, 0] = target[none]
        r = (y == target[:, None]).double().cpu()
        A = calculate_advantages(r, kind=a.adv, passk=a.passk).to(policy.device, torch.float32)
        if a.guided_iw:
            # Guide: the inserted sample is weighted by pi(correct) / pi_guide(correct), with pi_guide(correct) = 1
            A[none, 0] = A[none, 0] * probs[none, target[none]]
        if a.mix_eps > 0 and a.mix_is:
            A = A * (probs.gather(1, y) / mu.gather(1, y))
        loss = -(w[:, None] * A * lp.gather(1, y)).mean()
        if info is not None:
            mean = r.mean(1)
            # accumulate over micro-batches (one call per micro-batch when --train-micro is set)
            info.setdefault("_mixed", []).extend(((mean > 0) & (mean < 1)).numpy().tolist())
            info.setdefault("_cls", []).extend(x["cls"] for x in batch)
            mixed, cls = np.array(info["_mixed"]), np.array(info["_cls"])
            info["mixed"] = float(mixed.mean())                      # share of groups with both outcomes
            info["mixed_minority"] = float(mixed[cls > 0].mean()) if (cls > 0).any() else float("nan")
            info["mixed_majority"] = float(mixed[cls == 0].mean()) if (cls == 0).any() else float("nan")
    else:
        raise ValueError(a.rule)
    if a.kl_beta > 0 and kl_on:
        loss = loss + a.kl_beta * kl_term(lp, ref_lp, a.kl_dir).mean()
    if getattr(a, "ent_coef", 0.0) > 0:
        # entropy bonus on the exact label distribution of each prompt (an entropy-regularised policy gradient)
        loss = loss - a.ent_coef * (-(lp.exp() * lp).sum(1)).mean()
    if a.sft_dose > 0:
        minority = (target > 0).float()
        loss = loss - a.sft_dose * (minority * lp_correct).sum() / len(batch)
    return loss


@torch.no_grad()
@torch.no_grad()
def all_logp(policy, items, chunk=None):
    """log pi over all K labels for every item, (N, K), on the device (no gradient: references, old policy, eval)."""
    chunk = chunk or EVAL_CHUNK
    return torch.cat([policy.logp([x["prompt"] for x in items[i:i + chunk]]).float()
                      for i in range(0, len(items), chunk)])


def sft_backward(pol, batch, a):
    """Backward pass of the mean cross-entropy over batch, in micro-batches of a.train_micro (0 = one pass)."""
    mb = a.train_micro if a.train_micro > 0 else len(batch)
    for i in range(0, len(batch), mb):
        part = batch[i:i + mb]
        lp = pol.logp([x["prompt"] for x in part])
        idx = torch.tensor([x["cls"] for x in part], device=pol.device)
        (-lp.gather(1, idx[:, None])[:, 0].sum() / len(batch)).backward()


def clip_norm_at(a, step):
    """The clipping norm at this step: a.max_grad_norm inside the --clip-steps window (every step by default), else inf."""
    if a.clip_steps:
        lo, hi = (int(v) for v in a.clip_steps.split(":"))
        if not lo <= step <= hi:
            return float("inf")
    return a.max_grad_norm


def warm_start(pol, task, a):
    """Class-balanced supervised training until every class's mean success on the training codes reaches a.warm_p0
    (the toy's A5/T23). Returns the number of steps."""
    opt = torch.optim.AdamW([p for p in pol.model.parameters() if p.requires_grad], lr=a.warm_lr, weight_decay=0.0)
    by = {c: [x for x in task["train"] if x["cls"] == c] for c in range(a.K)}
    rng = random.Random(10_000 + a.seed)
    per = max(1, a.batch // a.K)
    if a.warm_steps > 0:
        counts = [per] * a.K
        if a.warm_class_p:
            shares = [float(v) for v in a.warm_class_p.split(":")]
            assert len(shares) == a.K and abs(sum(shares) - 1) < 1e-6, "--warm-class-p needs K shares that sum to 1"
            counts = [int(round(a.batch * v)) for v in shares]
        for step in range(a.warm_steps):
            batch = [x for c in range(a.K) for x in rng.choices(by[c], k=counts[c])]
            opt.zero_grad(set_to_none=True)
            sft_backward(pol, batch, a)
            opt.step()
        means = [float(np.exp(pol.evaluate(by[c][:256])).mean()) for c in range(a.K)]
        return a.warm_steps, means
    for step in range(1, a.warm_max + 1):
        if (step - 1) % 5 == 0:
            means = []
            for c in range(a.K):
                sub = rng.sample(by[c], min(128, len(by[c])))
                means.append(float(np.exp(pol.evaluate(sub)).mean()))
            if min(means) >= a.warm_p0:
                return step - 1, means
        batch = [x for c in range(a.K) for x in rng.choices(by[c], k=per)]
        opt.zero_grad(set_to_none=True)
        sft_backward(pol, batch, a)
        opt.step()
    return a.warm_max, means


SWITCHABLE = {"rule", "G", "adv", "passk", "kl_beta", "kl_dir", "kl_ref", "class_weight", "balance", "guided",
              "sft_dose", "reset_every", "kl_off_after", "guided_iw", "mix_eps", "mix_is", "tango",
              "ent_coef"}


def apply_switch(a, task):
    """Parse a.switch (training options, e.g. "--kl-beta 1 --kl-dir forward --kl-ref start") and apply every option
    it names, also one set back to its default (e.g. "--adv grpo"). Returns {option: new value}."""
    import shlex
    p = make_parser()
    for act in p._actions:
        act.default = argparse.SUPPRESS             # parse only the options given explicitly
    new = vars(p.parse_args(["train", "--out", "x"] + shlex.split(a.switch)))
    changed = {k: v for k, v in new.items() if k not in ("mode", "out")}
    bad = set(changed) - SWITCHABLE
    if bad:
        raise ValueError(f"cannot switch {sorted(bad)}")
    for k, v in changed.items():
        setattr(a, k, v)
    if "class_weight" in changed:
        w = np.array([max(n, 1) ** -a.class_weight for n in task["counts"]])
        w *= sum(task["counts"]) / float(np.dot(w, task["counts"]))
        a.cls_w = torch.tensor(w, device="cuda", dtype=torch.float32)
    return changed


def run_train(a):
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    np.random.seed(a.seed)
    dev = "cuda"
    from transformers import AutoTokenizer
    labels, screen, pol = choose_labels(a, AutoTokenizer.from_pretrained(a.model),
                                        lambda lab: Policy(a.model, lab, dev))
    if a.task == "mcq":
        task = make_mcq_task(a.seed, a.m, a.K, a.n_train, a.n_held, a.pool)
    elif a.task == "verifier":
        task = make_verifier_task(a.seed, a.m, a.n_train, a.n_held, a.pool, a.verifier_ref)
    elif a.task == "guard":
        task = make_guard_task(a.seed, a.m, a.n_train, a.n_held, a.pool, a.guard_ord)
    else:
        task = make_task(a.seed, a.overlap, a.m, a.K, a.n_train, a.n_held, labels, a.header_rev)
    if pol is None:
        pol = Policy(a.model, labels, dev)
    params = [p for p in pol.model.parameters() if p.requires_grad]
    opt = make_optimizer(a, params)
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    a.cls_w = None
    if a.class_weight > 0:
        # weight of class c proportional to count_c ** -alpha, scaled so the mean weight over the training set is 1
        w = np.array([max(n, 1) ** -a.class_weight for n in task["counts"]])
        w *= sum(task["counts"]) / float(np.dot(w, task["counts"]))
        a.cls_w = torch.tensor(w, device=dev, dtype=torch.float32)
    tags = [] if a.K == 2 else [f"K{a.K}"]
    if a.class_weight > 0:
        tags.append(f"cw{a.class_weight:g}")
    if a.verifier_ref:
        tags.append("ref")
    if a.task == "guard" and a.guard_ord:
        tags.append(f"ord{a.guard_ord}")
    if a.adv != "grpo":
        tags.append(f"{a.adv}{a.passk or ''}")
    if a.kl_beta > 0:
        tags.append(f"{a.kl_dir}{a.kl_beta:g}" + (f"_reset{a.reset_every}" if a.reset_every else "")
                    + (f"_off{a.kl_off_after}" if a.kl_off_after else ""))
    if a.warm_p0 > 0:
        tags.append(f"warm{a.warm_p0:g}")
    if a.warm_steps > 0:
        tags.append(f"ws{a.warm_steps}" + ("wcp" + a.warm_class_p.replace(":", "-") if a.warm_class_p else ""))
    if a.balance:
        tags.append("bal")
    if a.guided:
        tags.append("guided")
    if a.sft_dose > 0:
        tags.append(f"dose{a.sft_dose:g}")
    if a.ent_coef > 0:
        tags.append(f"ent{a.ent_coef:g}")
    if math.isfinite(a.max_grad_norm):
        tags.append(f"clip{a.max_grad_norm:g}" + ("s" + a.clip_steps.replace(":", "-") if a.clip_steps else ""))
    if a.G != 8:
        tags.append(f"G{a.G}")
    if a.guided_iw:
        tags.append("guidediw")
    if a.mix_eps > 0:
        tags.append(f"mix{a.mix_eps:g}" + ("is" if a.mix_is else ""))
    if a.tango:
        tags.append("tango")
    if a.class_p:
        tags.append("cp" + a.class_p.replace(":", "-"))
    if a.dyn_sample:
        tags.append("dyn")
    if a.rollout_mult > 1:
        tags.append(f"ro{a.rollout_mult}c{a.clip_low:g}-{a.clip_high:g}")
    if a.batch != 64:
        tags.append(f"B{a.batch}")
    if a.switch_at:
        tags.append(f"sw{a.switch_at}-" + "".join(ch for ch in a.switch.replace("--", "").replace(" ", "")
                                                  .replace("kl-beta", "kl").replace("kl-dir", "")
                                                  .replace("class-weight", "cw").replace("sft-dose", "dose")
                                                  if ch.isalnum() or ch in ".-"))
    if a.labels:
        tags.append("lab-" + a.labels.replace(",", "-"))
    if a.min_prior > 0:
        tags.append(f"prior{a.min_prior:g}")
    if a.swap_labels:
        tags.append("swap")
    if a.header_rev:
        tags.append("hrev")
    if a.adam_eps != 1e-8:
        tags.append(f"eps{a.adam_eps:g}")
    if a.steps != 1000:
        tags.append(f"T{a.steps}")
    if a.model != MODEL_DEFAULT:
        tags.append(a.model.split("/")[-1])
    prefix = {"mcq": "mcq", "verifier": "ver", "guard": "grd"}.get(a.task, a.overlap)
    name = a.name or "_".join([f"{prefix}_m{a.m:g}_{a.rule}_{a.opt}{a.lr:g}"] + tags + [f"s{a.seed}"])
    if os.path.exists(os.path.join(a.out, name + ".json.gz")):
        print(name, "already saved: skipped", flush=True)   # a relaunched job list resumes where it stopped
        return

    base_snapshot = None
    warm = None
    if a.warm_p0 > 0 or a.warm_steps > 0:
        base_snapshot = {"train": class_summary(pol.evaluate(task["train"]), task["train"], a.K),
                         "held": class_summary(pol.evaluate(task["held"]), task["held"], a.K)}
        warm = warm_start(pol, task, a)
        print(name, "warm start", warm, flush=True)
    ref_lp = all_logp(pol, task["train"]) if a.kl_beta > 0 else None
    start_lp = all_logp(pol, task["train"]) if a.switch_at else None     # the model before RL
    index = {id(x): i for i, x in enumerate(task["train"])}
    by_cls = {c: [x for x in task["train"] if x["cls"] == c] for c in range(a.K)}
    switch_log = None
    push_steps = {int(v) for v in a.push_at.split(",")} if a.push_at else set()
    push_log = {}
    if push_steps:
        prng = random.Random(5000 + a.seed)
        push_by = {}
        for c in range(a.K):
            items = [x for x in task["train"] if x["cls"] == c]
            push_by[c] = prng.sample(items, min(a.n_push, len(items)))

    def measure_push(step):
        push_log[str(step)] = interaction(pol, push_by, a, params)
        r = push_log[str(step)]
        print(name, "push at step", step, json.dumps({k: r[k] for k in ("c", "R", "sign_step") if k in r}), flush=True)

    held_cls = torch.tensor([x["cls"] for x in task["held"]])
    held_full = {}      # mcq: log pi over all letters on the test set, first and last snapshot

    def snapshot(step):
        lt = pol.evaluate(task["train"])
        if a.task == "mcq":
            # full distribution over the letters: also records where the probability goes (e.g. to A)
            full = all_logp(pol, task["held"]).double().cpu()
            lh = full.gather(1, held_cls[:, None])[:, 0].numpy()
            dist = {str(c): full[held_cls == c].exp().mean(0).tolist() for c in range(a.K)}
            held_full.setdefault("start", full.float().tolist())
            held_full["end"] = full.float().tolist()
        else:
            lh = pol.evaluate(task["held"])
            dist = None
        s = {"step": step, "train": class_summary(lt, task["train"], a.K),
             "held": class_summary(lh, task["held"], a.K)}
        if task.get("extra"):
            s["extra"] = class_summary(pol.evaluate(task["extra"]), task["extra"], a.K)
        if dist is not None:
            s["held_dist"] = dist
        return s, lt, lh

    t0 = time.time()
    if 0 in push_steps:
        measure_push(0)
    s0, lt0, lh0 = snapshot(0)
    log = [s0]
    print(name, "step 0", json.dumps(s0["held"]), flush=True)
    st = {"order": [], "pos": 0, "ema": None}
    rng = random.Random(a.seed)
    cp = [float(v) for v in a.class_p.split(":")] if a.class_p else None

    def draw(step, n):
        """The next n training items (same random stream as before suite L for the existing options)."""
        if cp is not None:
            p0 = cp[0] if len(cp) == 1 else cp[0] + (cp[1] - cp[0]) * min(step / cp[2], 1.0)
            out = []
            for _ in range(n):
                c = 0 if rng.random() < p0 else (1 if a.K == 2 else rng.randrange(1, a.K))
                out.append(rng.choice(by_cls[c]))
            return out
        if a.balance:
            per = n // a.K
            return [x for c in range(a.K) for x in rng.choices(by_cls[c], k=per)]
        if st["pos"] + n > len(st["order"]):
            st["order"] = list(range(len(task["train"])))
            rng.shuffle(st["order"])
            st["pos"] = 0
        out = [task["train"][i] for i in st["order"][st["pos"]:st["pos"] + n]]
        st["pos"] += n
        return out

    def update_tango(batch):
        """RL Tango: class weights 1/sqrt(EMA of the per-batch class counts), mean 1 over this batch."""
        cnt = np.bincount([x["cls"] for x in batch], minlength=a.K).astype(float)
        st["ema"] = cnt if st["ema"] is None else 0.8 * st["ema"] + 0.2 * cnt
        wc = 1.0 / np.sqrt(np.maximum(st["ema"], 1.0))
        wc *= len(batch) / float(np.dot(wc, cnt))
        a.tango_w = torch.tensor(wc, device=dev, dtype=torch.float32)

    def dapo_step(step, kl_on):
        """DAPO: dynamic sampling (drop groups with equal rewards, draw more prompts) and/or a rollout batch of
        a.rollout_mult mini-batches, one optimiser step each, with the clipped ratio (clip-higher). The loss is the
        mean over the samples of the mini-batch (token-level; every answer is one token)."""
        need = a.batch * a.rollout_mult
        kept, drawn, tries = [], 0, 0
        chunk = a.train_micro * 4 if a.train_micro > 0 else a.batch
        while len(kept) < need and tries < a.dyn_max * a.rollout_mult:
            items = draw(step, a.batch)
            tries += 1
            drawn += len(items)
            lp_old = all_logp(pol, items, chunk=chunk)
            tgt = torch.tensor([x["cls"] for x in items], device=dev)
            y = torch.multinomial(lp_old.exp(), a.G, replacement=True, generator=gen)
            r = (y == tgt[:, None]).double().cpu()
            A = calculate_advantages(r, kind=a.adv, passk=a.passk).to(dev, torch.float32)
            mean = r.mean(1)
            keep = ((mean > 0) & (mean < 1)) if a.dyn_sample else torch.ones(len(items), dtype=torch.bool)
            for j in torch.nonzero(keep).flatten().tolist():
                kept.append((items[j], y[j], A[j], lp_old[j].gather(0, y[j])))
            if not a.dyn_sample and len(kept) >= need:
                break
        kept = kept[:need]
        if a.tango:
            update_tango([e[0] for e in kept] or items)
        gn, loss_total, n_opt = float("nan"), 0.0, 0
        for k in range(0, len(kept), a.batch):
            mbatch = kept[k:k + a.batch]
            opt.zero_grad(set_to_none=True)
            mb = a.train_micro if a.train_micro > 0 else len(mbatch)
            for i in range(0, len(mbatch), mb):
                part = mbatch[i:i + mb]
                items = [e[0] for e in part]
                lp = pol.logp([x["prompt"] for x in items])
                y = torch.stack([e[1] for e in part])
                A = torch.stack([e[2] for e in part])
                old = torch.stack([e[3] for e in part])
                tgt = torch.tensor([x["cls"] for x in items], device=dev)
                w = a.cls_w[tgt] if a.cls_w is not None else torch.ones(len(items), device=dev)
                if a.tango_w is not None:
                    w = w * a.tango_w[tgt]
                ratio = (lp.gather(1, y) - old).exp()
                pg = -torch.min(ratio * A, ratio.clamp(1 - a.clip_low, 1 + a.clip_high) * A)
                loss = (w[:, None] * pg).sum() / (len(mbatch) * a.G)
                if a.kl_beta > 0 and kl_on:
                    rows = ref_lp[[index[id(x)] for x in items]]
                    loss = loss + a.kl_beta * kl_term(lp, rows, a.kl_dir).sum() / len(mbatch)
                if a.sft_dose > 0:
                    lpc = lp.gather(1, tgt[:, None])[:, 0]
                    loss = loss - a.sft_dose * ((tgt > 0).float() * lpc).sum() / len(mbatch)
                loss.backward()
                loss_total += loss.item()
            gn = float(torch.nn.utils.clip_grad_norm_(params, clip_norm_at(a, step)))
            if not math.isfinite(gn):
                print(name, "non-finite gradient at step", step, flush=True)
                opt.zero_grad(set_to_none=True)
                continue
            opt.step()
            n_opt += 1
        return gn, loss_total, {"drawn": drawn, "kept": len(kept), "opt_steps": n_opt}

    a.tango_w = None
    dense_lo, dense_hi = (int(v) for v in a.dense.split(":")) if a.dense else (1, 0)
    per_step = {"grad_norm": [], "loss": [], "mixed": [], "mixed_minority": [], "mixed_majority": []}
    if a.dyn_sample or a.rollout_mult > 1:
        per_step.update({"drawn": [], "kept": [], "opt_steps": []})
    for step in range(1, a.steps + 1):
        if a.switch_at and step == a.switch_at + 1:
            # change the training rule mid-run (revival tests); the optimiser and its state are kept
            changed = apply_switch(a, task)
            if a.kl_beta > 0 and ("kl_beta" in changed or "kl_ref" in changed or ref_lp is None):
                ref_lp = start_lp if a.kl_ref == "start" else all_logp(pol, task["train"])
            switch_log = {"step": a.switch_at, "changed": changed}
            print(name, "switch at", a.switch_at, json.dumps(changed), flush=True)
        if a.kl_beta > 0 and a.reset_every and step > 1 and (step - 1) % a.reset_every == 0:
            ref_lp = all_logp(pol, task["train"])          # reference reset: KL to the latest policy
        kl_on = not (a.kl_off_after and step > a.kl_off_after)
        info = {}
        if a.dyn_sample or a.rollout_mult > 1:
            gn, loss_v, dinfo = dapo_step(step, kl_on)
            loss = torch.tensor(loss_v)
            for key in ("drawn", "kept", "opt_steps"):
                per_step[key].append(dinfo[key])
        else:
            batch = draw(step, a.batch)
            if a.tango:
                update_tango(batch)
            opt.zero_grad(set_to_none=True)
            mb = a.train_micro if a.train_micro > 0 else len(batch)
            loss_total = 0.0
            for i in range(0, len(batch), mb):
                part = batch[i:i + mb]
                rows = ref_lp[[index[id(x)] for x in part]] if ref_lp is not None else None
                loss = loss_for(pol, part, a, gen, rows, kl_on=kl_on, info=info)
                if mb < len(batch):                      # the losses are means: weight each part by its size
                    loss = loss * (len(part) / len(batch))
                loss.backward()
                loss_total += loss.item()
            loss = torch.tensor(loss_total)
            gn = float(torch.nn.utils.clip_grad_norm_(params, clip_norm_at(a, step)))
            if not math.isfinite(gn):
                print(name, "non-finite gradient at step", step, flush=True)
                opt.zero_grad(set_to_none=True)
                continue
            opt.step()
        per_step["grad_norm"].append(gn)
        per_step["loss"].append(loss.item())
        for key in ("mixed", "mixed_minority", "mixed_majority"):
            per_step[key].append(info.get(key))
        if step % a.eval_every == 0 or step == a.steps or dense_lo <= step <= dense_hi:
            s, lt, lh = snapshot(step)
            s["loss"] = loss.item()
            s["grad_norm"] = gn
            s["seconds"] = time.time() - t0
            log.append(s)
            if step % max(a.eval_every * 10, a.steps // 10) == 0 or step == a.steps:
                print(name, "step", step, json.dumps(s["held"]), f"{s['seconds']:.0f}s", flush=True)
        if step in push_steps:
            measure_push(step)
    if not any(v is not None for v in per_step["mixed"]):
        for key in ("mixed", "mixed_minority", "mixed_majority"):
            del per_step[key]
    a.cls_w = None if a.cls_w is None else a.cls_w.tolist()
    a.tango_w = None if a.tango_w is None else a.tango_w.tolist()     # the last weights
    result = {"config": vars(a), "name": name, "labels": labels, "cues": task["cues"], "counts": task["counts"],
              "log": log, "per_step": per_step, "label_screen": screen, "base_before_warm": base_snapshot,
              "warm": None if warm is None else {"steps": warm[0], "class_means": warm[1]},
              "push": push_log or None,
              "switch": switch_log,
              "class_weights": a.cls_w,
              "per_prompt": {"train_cls": [x["cls"] for x in task["train"]],
                             "held_cls": [x["cls"] for x in task["held"]],
                             "train_logp_start": lt0.tolist(), "held_logp_start": lh0.tolist(),
                             "train_logp_end": lt.tolist(), "held_logp_end": lh.tolist(),
                             "train_qid": [x.get("qid") for x in task["train"]],
                             "held_qid": [x.get("qid") for x in task["held"]],
                             "train_src": [x.get("src") for x in task["train"]],
                             "held_src": [x.get("src") for x in task["held"]],
                             "held_logp_all_start": held_full.get("start"),
                             "held_logp_all_end": held_full.get("end")},
              "examples": [x["prompt"] for x in task["train"][:3]]}
    os.makedirs(a.out, exist_ok=True)
    with gzip.open(os.path.join(a.out, name + ".json.gz"), "wt") as f:
        json.dump(result, f)
    print(name, "saved", f"{time.time() - t0:.0f}s", flush=True)


# ----------------------------------------------------------------------------------------------- push

def flat_grad(params):
    return torch.cat([p.grad.reshape(-1).float().cpu() for p in params])   # on the CPU: K = 4 needs 8 copies


def interaction(pol, by, a, params):
    """First-order push at the current model, in SGD geometry, from per-class expected GRPO updates: delta[cd] is
    the change in class c's mean success per unit step on class d's expected update."""
    dev = pol.device

    def grad_of(items, weighted):
        pol.model.zero_grad(set_to_none=True)
        n = len(items)
        for i in range(0, n, a.micro):
            batch = items[i:i + a.micro]
            lp = pol.logp([x["prompt"] for x in batch], autocast=False)
            idx = torch.tensor([x["cls"] for x in batch], device=dev)
            p = lp.gather(1, idx[:, None])[:, 0].exp()
            if weighted:
                W = torch.tensor(advantage_gap(p.detach().double().cpu().numpy(), a.G, "grpo"),
                                 device=dev, dtype=torch.float32)
                (W * p).sum().div(n).backward()
            else:
                p.sum().div(n).backward()
        g = flat_grad(params)
        pol.model.zero_grad(set_to_none=True)
        return g

    res = {"base": {}}
    for c in range(a.K):
        lp = pol.evaluate(by[c])
        res["base"][str(c)] = {"mean_p": float(np.exp(lp).mean()), "min_p": float(np.exp(lp).min()), "n": len(by[c])}
    gp = {c: grad_of(by[c], weighted=False) for c in range(a.K)}       # grad of class-mean success
    gu = {c: grad_of(by[c], weighted=True) for c in range(a.K)}        # class-mean expected GRPO update
    res["delta"] = {f"{c}{d}": float(gp[c] @ gu[d]) for c in range(a.K) for d in range(a.K)}
    res["cos_gradp"] = {f"{c}{d}": float(gp[c] @ gp[d] / (gp[c].norm() * gp[d].norm()))
                        for c in range(a.K) for d in range(a.K) if c < d}
    # Two classes: c = -<grad p_B, u_A> / <grad p_B, u_B>; R(m) = c m / (1 - m).
    if a.K == 2:
        inter = res["delta"]
        res["c"] = -inter["10"] / inter["11"]
        res["R"] = {str(m): res["c"] * m / (1 - m) for m in (0.5, 0.8, 0.9, 0.95)}
        res["c_reverse"] = -inter["01"] / inter["00"]
        # Adam's first step from a fresh state moves each weight by lr * sign(gradient): the change in each class's
        # mean success under a sign step on the mixed expected update at share m (no c in this geometry).
        res["sign_step"] = {}
        for m in (0.5, 0.8, 0.9, 0.95):
            step = torch.sign(m * gu[0] + (1 - m) * gu[1])
            res["sign_step"][str(m)] = {"dA": float(gp[0] @ step), "dB": float(gp[1] @ step)}
    return res


def run_push(a):
    """First-order push at the base model, in SGD geometry, from per-class expected updates."""
    torch.manual_seed(a.seed)
    dev = "cuda"
    from transformers import AutoTokenizer
    labels, screen, pol = choose_labels(a, AutoTokenizer.from_pretrained(a.model),
                                        lambda lab: Policy(a.model, lab, dev))
    if a.task == "mcq":
        task = make_mcq_push_task(a.seed, a.K, a.n_push, a.pool)
    else:
        task = make_task(a.seed, a.overlap, 0.5, a.K, a.n_push * a.K, 0, labels, a.header_rev)
    if pol is None:
        pol = Policy(a.model, labels, dev)
    params = [p for p in pol.model.parameters() if p.requires_grad]
    by = {c: [x for x in task["train"] if x["cls"] == c] for c in range(a.K)}
    res = {"config": vars(a), "labels": labels, "label_screen": screen, "cues": task["cues"],
           "examples": [x["prompt"] for x in by[0][:2]]}
    res.update(interaction(pol, by, a, params))
    os.makedirs(a.out, exist_ok=True)
    name = "_".join([f"push_{'mcq' if a.task == 'mcq' else a.overlap}"] + ([f"K{a.K}"] if a.K != 2 else [])
                    + ([a.model.split("/")[-1]] if a.model != MODEL_DEFAULT else [])
                    + ([f"prior{a.min_prior:g}"] if a.min_prior > 0 else [])
                    + (["swap"] if a.swap_labels else []) + (["hrev"] if a.header_rev else []) + [f"s{a.seed}"])
    with open(os.path.join(a.out, name + ".json"), "w") as f:
        json.dump(res, f, indent=1)
    print(name, json.dumps({k: res[k] for k in ("base", "cos_gradp", "c", "R") if k in res}), flush=True)


def make_parser():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["train", "push"])
    p.add_argument("--model", default=MODEL_DEFAULT)
    p.add_argument("--task", default="codes", choices=["codes", "mcq", "verifier", "guard"],
                   help="codes: invented-word codes (N1-N3); mcq: ARC questions, class = letter of the answer (N4)")
    p.add_argument("--pool", default=None, help="question pool (default: pools/arc4.json for mcq, "
                   "pools/gsm8k_verifier.json for verifier)")
    p.add_argument("--class-weight", type=float, default=0.0,
                   help="weight each class's loss by count ** -alpha (mean weight 1); 0.5 = inverse square root")
    p.add_argument("--verifier-ref", action="store_true", help="verifier: show the reference final answer")
    p.add_argument("--guard-ord", type=int, default=0,
                   help="guard: ordinary programming requests (class 1) added to the training set")
    p.add_argument("--push-at", default="", help="steps at which to measure the first-order push during training "
                   "(0 = after any warm start, before RL), comma-separated")
    p.add_argument("--overlap", default="high", choices=["high", "mid", "low"])
    p.add_argument("--m", type=float, default=0.95)
    p.add_argument("--K", type=int, default=2)
    p.add_argument("--rule", default="grpo", choices=["grpo", "exact", "sft"])
    p.add_argument("--G", type=int, default=8)
    p.add_argument("--adv", default="grpo", help="advantage kind of calculate_advantages (grpo, rloo_k, ...)")
    p.add_argument("--passk", type=int, default=None)
    p.add_argument("--kl-beta", type=float, default=0.0)
    p.add_argument("--ent-coef", type=float, default=0.0,
                   help="entropy bonus: subtract ent_coef x the mean entropy of the label distribution from the loss")
    p.add_argument("--kl-dir", default="reverse", choices=["reverse", "forward"])
    p.add_argument("--reset-every", type=int, default=0, help="reference = latest policy, refreshed every N steps")
    p.add_argument("--warm-p0", type=float, default=0.0, help="class-balanced supervised warm start to this success")
    p.add_argument("--warm-lr", type=float, default=1e-6)
    p.add_argument("--warm-max", type=int, default=500)
    p.add_argument("--warm-steps", type=int, default=0, help="warm start by exactly this many supervised steps")
    p.add_argument("--balance", action="store_true", help="draw each batch with equal counts per class")
    p.add_argument("--guided", action="store_true",
                   help="GRPO: in a group with no correct sample, make the first sample the correct answer")
    p.add_argument("--sft-dose", type=float, default=0.0,
                   help="add this weight times the cross-entropy of the minority items in the batch")
    p.add_argument("--kl-ref", default="start", choices=["start", "switch"],
                   help="with --switch-at: KL to the model before RL (start) or at the switch")
    p.add_argument("--switch-at", type=int, default=0, help="after this step, apply the options in --switch")
    p.add_argument("--switch", default="", help='training options to switch to, e.g. "--kl-beta 1 --kl-dir forward"')
    p.add_argument("--kl-off-after", type=int, default=0, help="drop the KL term after this step (0 = keep it)")
    # Suite L (analysis/review/PREREG_LIT.md): arms re-created from published methods.
    p.add_argument("--guided-iw", action="store_true",
                   help="Guide-style guidance: as --guided, but the inserted correct sample's advantage is multiplied "
                        "by its importance weight pi(correct) (the guide is taken to put probability 1 on it)")
    p.add_argument("--mix-eps", type=float, default=0.0,
                   help="sample from the mixture (1 - eps) pi + eps uniform (Schaul et al.'s off-policy data)")
    p.add_argument("--mix-is", action="store_true", help="with --mix-eps: importance-weight each sample by pi / mu")
    p.add_argument("--tango", action="store_true",
                   help="RL Tango class weights: 1/sqrt(count) from per-batch class counts smoothed by an EMA "
                        "(0.8 old + 0.2 new), scaled to mean 1 over the batch, multiplying the GRPO advantage")
    p.add_argument("--class-p", default="",
                   help="draw each batch item's class at random: 'p0' (share of class 0) or 'p0:p1:T' (linear from "
                        "p0 to p1 over T steps, then p1), then the item uniformly within the class")
    p.add_argument("--dyn-sample", action="store_true",
                   help="DAPO dynamic sampling: drop groups whose rewards are all equal and draw more prompts until "
                        "the rollout batch is full (at most --dyn-max draws of --batch prompts per mini-batch)")
    p.add_argument("--dyn-max", type=int, default=8)
    p.add_argument("--rollout-mult", type=int, default=1,
                   help="DAPO: each step samples a rollout batch of this many mini-batches and takes one optimiser "
                        "step per mini-batch, with the clipped ratio (the step counter counts rollout batches)")
    p.add_argument("--clip-low", type=float, default=0.2)
    p.add_argument("--clip-high", type=float, default=0.28)
    p.add_argument("--labels", default=None, help="explicit labels in class order, comma-separated")
    p.add_argument("--min-prior", type=float, default=0.0,
                   help="screen label sets until every class's base mean success is at least this")
    p.add_argument("--screen-max", type=int, default=400)
    p.add_argument("--swap-labels", action="store_true", help="reverse the label-to-class assignment")
    p.add_argument("--header-rev", action="store_true", help="list the labels in reverse order in the prompt")
    p.add_argument("--adam-eps", type=float, default=1e-8)
    p.add_argument("--max-grad-norm", type=float, default=float("inf"),
                   help="clip the global gradient norm to this before each optimiser step (inf = no clipping); "
                        "the logged grad_norm is the norm before clipping")
    p.add_argument("--clip-steps", default="",
                   help="lo:hi, clip only at optimiser steps lo..hi (1-based, inclusive); default: every step")
    p.add_argument("--warm-class-p", default="",
                   help="with --warm-steps: class shares of each warm-start batch, e.g. 0.9:0.1 (default: balanced)")
    p.add_argument("--dense", default=None, help="lo:hi, also evaluate at every step in this range")
    p.add_argument("--opt", default="adam", choices=["adam", "adam8bit", "sgd", "sgdm", "lion", "muon"])
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--n-train", type=int, default=1000)
    p.add_argument("--n-held", type=int, default=200)
    p.add_argument("--n-push", type=int, default=256)
    p.add_argument("--micro", type=int, default=32, help="micro-batch of the push mode")
    p.add_argument("--train-micro", type=int, default=0,
                   help="split each training batch into parts of this size and accumulate (0 = one pass)")
    p.add_argument("--eval-chunk", type=int, default=256,
                   help="prompts per no-gradient forward pass (evaluation, references); memory only, not the result")
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--name", default=None)
    p.add_argument("--out", required=True)
    return p


def main():
    p = make_parser()
    a = p.parse_args()
    global EVAL_CHUNK
    EVAL_CHUNK = a.eval_chunk
    if a.pool is None:
        a.pool = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pools",
                              {"verifier": "gsm8k_verifier.json", "guard": "guard_cyber.json"}.get(a.task, "arc4.json"))
    if a.task in ("verifier", "guard") and a.K != 2:
        p.error("the verifier and guard tasks have two classes (--K 2)")
    (run_train if a.mode == "train" else run_push)(a)


if __name__ == "__main__":
    main()
