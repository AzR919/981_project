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


def make_task(seed, overlap, m, K, n_train, n_held, labels):
    """Class 0 is the majority (share m of the training codes); classes 1..K-1 split the rest evenly."""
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
    header = f"Each code is mapped to one of {K} words: " + ", ".join(labels[:-1]) + f" or {labels[-1]}.\n"
    for item in train + held:
        item["prompt"] = header + f"Code: {item['code']}\nWord:"
    return {"cues": cues, "train": train, "held": held, "counts": counts}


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
        self.label_ids = torch.tensor([self.tok.encode(" " + w, add_special_tokens=False)[0] for w in labels],
                                      device=device)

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
    def evaluate(self, items, chunk=256):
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

def kl_term(lp, ref_lp, direction):
    """Exact KL over the K labels, per prompt. reverse: KL(pi || ref) (the toy's "reverse"); forward: KL(ref || pi)."""
    if direction == "reverse":
        return (lp.exp() * (lp - ref_lp)).sum(-1)
    return (ref_lp.exp() * (ref_lp - lp)).sum(-1)


def loss_for(policy, batch, a, gen, ref_lp=None):
    """rule grpo: sampled groups of G labels with advantage a.adv (grpo, rloo_k with a.passk, ...); exact: the
    expected update W_G(p) grad p of the same advantage; sft: cross-entropy. Optional exact KL to ref_lp."""
    lp = policy.logp([x["prompt"] for x in batch])
    target = torch.tensor([x["cls"] for x in batch], device=policy.device)
    lp_correct = lp.gather(1, target[:, None])[:, 0]
    if a.rule == "sft":
        loss = -lp_correct.mean()
    elif a.rule == "exact":
        p = lp_correct.exp()
        W = torch.tensor(advantage_gap(p.detach().double().cpu().numpy(), a.G, a.adv, passk=a.passk),
                         device=policy.device, dtype=torch.float32)
        loss = -(W * p).mean()
    elif a.rule == "grpo":
        probs = lp.detach().exp()
        y = torch.multinomial(probs, a.G, replacement=True, generator=gen)          # (B, G)
        r = (y == target[:, None]).double().cpu()
        A = calculate_advantages(r, kind=a.adv, passk=a.passk).to(policy.device, torch.float32)
        loss = -(A * lp.gather(1, y)).mean()
    else:
        raise ValueError(a.rule)
    if a.kl_beta > 0:
        loss = loss + a.kl_beta * kl_term(lp, ref_lp, a.kl_dir).mean()
    return loss


@torch.no_grad()
def all_logp(policy, items, chunk=256):
    """log pi over all K labels for every item, (N, K), on the device."""
    return torch.cat([policy.logp([x["prompt"] for x in items[i:i + chunk]]).float()
                      for i in range(0, len(items), chunk)])


def warm_start(pol, task, a):
    """Class-balanced supervised training until every class's mean success on the training codes reaches a.warm_p0
    (the toy's A5/T23). Returns the number of steps."""
    opt = torch.optim.AdamW([p for p in pol.model.parameters() if p.requires_grad], lr=a.warm_lr, weight_decay=0.0)
    by = {c: [x for x in task["train"] if x["cls"] == c] for c in range(a.K)}
    rng = random.Random(10_000 + a.seed)
    per = max(1, a.batch // a.K)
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
        lp = pol.logp([x["prompt"] for x in batch])
        idx = torch.tensor([x["cls"] for x in batch], device=pol.device)
        (-lp.gather(1, idx[:, None])[:, 0].mean()).backward()
        opt.step()
    return a.warm_max, means


def run_train(a):
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    np.random.seed(a.seed)
    dev = "cuda"
    from transformers import AutoTokenizer
    labels = pick_labels(AutoTokenizer.from_pretrained(a.model), a.K, a.seed)
    task = make_task(a.seed, a.overlap, a.m, a.K, a.n_train, a.n_held, labels)
    pol = Policy(a.model, labels, dev)
    params = [p for p in pol.model.parameters() if p.requires_grad]
    if a.opt == "adam":
        opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    else:
        opt = torch.optim.SGD(params, lr=a.lr)
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    tags = [] if a.K == 2 else [f"K{a.K}"]
    if a.adv != "grpo":
        tags.append(f"{a.adv}{a.passk or ''}")
    if a.kl_beta > 0:
        tags.append(f"{a.kl_dir}{a.kl_beta:g}" + (f"_reset{a.reset_every}" if a.reset_every else ""))
    if a.warm_p0 > 0:
        tags.append(f"warm{a.warm_p0:g}")
    name = a.name or "_".join([f"{a.overlap}_m{a.m:g}_{a.rule}_{a.opt}{a.lr:g}"] + tags + [f"s{a.seed}"])

    base_snapshot = None
    warm = None
    if a.warm_p0 > 0:
        base_snapshot = {"train": class_summary(pol.evaluate(task["train"]), task["train"], a.K),
                         "held": class_summary(pol.evaluate(task["held"]), task["held"], a.K)}
        warm = warm_start(pol, task, a)
        print(name, "warm start", warm, flush=True)
    ref_lp = all_logp(pol, task["train"]) if a.kl_beta > 0 else None
    index = {id(x): i for i, x in enumerate(task["train"])}

    def snapshot(step):
        lt = pol.evaluate(task["train"])
        lh = pol.evaluate(task["held"])
        return {"step": step, "train": class_summary(lt, task["train"], a.K),
                "held": class_summary(lh, task["held"], a.K)}, lt, lh

    t0 = time.time()
    s0, lt0, lh0 = snapshot(0)
    log = [s0]
    print(name, "step 0", json.dumps(s0["held"]), flush=True)
    order, pos = [], 0
    rng = random.Random(a.seed)
    for step in range(1, a.steps + 1):
        if pos + a.batch > len(order):
            order = list(range(len(task["train"])))
            rng.shuffle(order)
            pos = 0
        batch = [task["train"][i] for i in order[pos:pos + a.batch]]
        pos += a.batch
        if a.kl_beta > 0 and a.reset_every and step > 1 and (step - 1) % a.reset_every == 0:
            ref_lp = all_logp(pol, task["train"])          # reference reset: KL to the latest policy
        opt.zero_grad(set_to_none=True)
        rows = ref_lp[[index[id(x)] for x in batch]] if ref_lp is not None else None
        loss = loss_for(pol, batch, a, gen, rows)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(params, float("inf")))
        if not math.isfinite(gn):
            print(name, "non-finite gradient at step", step, flush=True)
            opt.zero_grad(set_to_none=True)
            continue
        opt.step()
        if step % a.eval_every == 0 or step == a.steps:
            s, lt, lh = snapshot(step)
            s["loss"] = loss.item()
            s["grad_norm"] = gn
            s["seconds"] = time.time() - t0
            log.append(s)
            if step % (a.eval_every * 10) == 0 or step == a.steps:
                print(name, "step", step, json.dumps(s["held"]), f"{s['seconds']:.0f}s", flush=True)
    result = {"config": vars(a), "name": name, "labels": labels, "cues": task["cues"], "counts": task["counts"],
              "log": log, "base_before_warm": base_snapshot,
              "warm": None if warm is None else {"steps": warm[0], "class_means": warm[1]},
              "per_prompt": {"train_cls": [x["cls"] for x in task["train"]],
                             "held_cls": [x["cls"] for x in task["held"]],
                             "train_logp_start": lt0.tolist(), "held_logp_start": lh0.tolist(),
                             "train_logp_end": lt.tolist(), "held_logp_end": lh.tolist()},
              "examples": [x["prompt"] for x in task["train"][:3]]}
    os.makedirs(a.out, exist_ok=True)
    with gzip.open(os.path.join(a.out, name + ".json.gz"), "wt") as f:
        json.dump(result, f)
    print(name, "saved", f"{time.time() - t0:.0f}s", flush=True)


# ----------------------------------------------------------------------------------------------- push

def flat_grad(params):
    return torch.cat([p.grad.reshape(-1).float() for p in params]).clone()


def run_push(a):
    """First-order push at the base model, in SGD geometry, from per-class expected updates."""
    torch.manual_seed(a.seed)
    dev = "cuda"
    from transformers import AutoTokenizer
    labels = pick_labels(AutoTokenizer.from_pretrained(a.model), a.K, a.seed)
    task = make_task(a.seed, a.overlap, 0.5, a.K, a.n_push * a.K, 0, labels)
    pol = Policy(a.model, labels, dev)
    params = [p for p in pol.model.parameters() if p.requires_grad]
    by = {c: [x for x in task["train"] if x["cls"] == c] for c in range(a.K)}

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
        return flat_grad(params)

    res = {"config": vars(a), "labels": labels, "cues": task["cues"], "examples": [x["prompt"] for x in by[0][:2]]}
    base = {}
    for c in range(a.K):
        lp = pol.evaluate(by[c])
        base[str(c)] = {"mean_p": float(np.exp(lp).mean()), "min_p": float(np.exp(lp).min())}
    res["base"] = base
    gp = {c: grad_of(by[c], weighted=False) for c in range(a.K)}       # grad of class-mean success
    gu = {c: grad_of(by[c], weighted=True) for c in range(a.K)}        # class-mean expected GRPO update
    inter = {}
    for c in range(a.K):
        for d in range(a.K):
            inter[f"{c}{d}"] = float(gp[c] @ gu[d])    # change in class c's mean success per unit step on class d
    res["delta"] = inter
    res["cos_gradp"] = {f"{c}{d}": float(gp[c] @ gp[d] / (gp[c].norm() * gp[d].norm()))
                        for c in range(a.K) for d in range(a.K) if c < d}
    # Two classes: c = -<grad p_B, u_A> / <grad p_B, u_B>; R(m) = c m / (1 - m).
    if a.K == 2:
        c_const = -inter["10"] / inter["11"]
        res["c"] = c_const
        res["R"] = {str(m): c_const * m / (1 - m) for m in (0.5, 0.8, 0.95)}
        c_rev = -inter["01"] / inter["00"]
        res["c_reverse"] = c_rev
    os.makedirs(a.out, exist_ok=True)
    name = f"push_{a.overlap}_s{a.seed}"
    with open(os.path.join(a.out, name + ".json"), "w") as f:
        json.dump(res, f, indent=1)
    print(name, json.dumps({k: res[k] for k in ("base", "cos_gradp", "c", "R") if k in res}), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["train", "push"])
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--overlap", default="high", choices=["high", "mid", "low"])
    p.add_argument("--m", type=float, default=0.95)
    p.add_argument("--K", type=int, default=2)
    p.add_argument("--rule", default="grpo", choices=["grpo", "exact", "sft"])
    p.add_argument("--G", type=int, default=8)
    p.add_argument("--adv", default="grpo", help="advantage kind of calculate_advantages (grpo, rloo_k, ...)")
    p.add_argument("--passk", type=int, default=None)
    p.add_argument("--kl-beta", type=float, default=0.0)
    p.add_argument("--kl-dir", default="reverse", choices=["reverse", "forward"])
    p.add_argument("--reset-every", type=int, default=0, help="reference = latest policy, refreshed every N steps")
    p.add_argument("--warm-p0", type=float, default=0.0, help="class-balanced supervised warm start to this success")
    p.add_argument("--warm-lr", type=float, default=1e-6)
    p.add_argument("--warm-max", type=int, default=500)
    p.add_argument("--opt", default="adam", choices=["adam", "sgd"])
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--n-train", type=int, default=1000)
    p.add_argument("--n-held", type=int, default=200)
    p.add_argument("--n-push", type=int, default=256)
    p.add_argument("--micro", type=int, default=32)
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--name", default=None)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    (run_train if a.mode == "train" else run_push)(a)


if __name__ == "__main__":
    main()
