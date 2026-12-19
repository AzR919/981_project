"""N4: check the registered predictions of analysis/review/PREREG_N4.md and write tables.

Real multiple-choice questions (ARC); the class of a prompt is the letter of its correct option; class 0 (A) has
share m of the training questions. Held-out questions are shown with the answer at every letter, so the letters
are compared on the same questions. "Minority" = the held-out prompts whose answer is B, C or D, pooled.

usage: python llm/analyze_n4.py ~/rlvr-data/n4 [out.md]
"""
import glob
import gzip
import json
import os
import sys

import numpy as np

root = os.path.expanduser(sys.argv[1])
out_path = sys.argv[2] if len(sys.argv) > 2 else None
R, PUSH = {}, {}
for f in glob.glob(os.path.join(root, "*", "*.json.gz")):
    r = json.load(gzip.open(f, "rt"))
    R[r["name"]] = r
for f in glob.glob(os.path.join(root, "*", "push_*.json")):
    PUSH[os.path.basename(f)[:-5]] = json.load(open(f))
lines = []
S = (0, 1, 2)
BIG = "Qwen2.5-1.5B-Instruct"


def say(s=""):
    lines.append(s)
    print(s)


def fmt(v):
    if v is None:
        return "–"
    return f"{v:.3f}" if abs(v) >= 1e-3 or v == 0 else f"{v:.1e}"


def name(m, rule="grpo", extra="", s=0, big=False):
    tags = ["K4"] + (["forward0.03"] if extra == "kl" else []) + ([BIG] if big else [])
    return "_".join([f"mcq_m{m:g}_{rule}_adam1e-06"] + tags + [f"s{s}"])


def get(n):
    r = R.get(n)
    if r is None:
        say(f"  (missing: {n})")
    return r


def letter(r, step_entry, c):
    return step_entry["held"][str(c)]["mean"]


def minority(entry):
    return float(np.mean([entry["held"][str(c)]["mean"] for c in (1, 2, 3)]))


def a_rate(entry):
    """mean probability on A over the held-out prompts whose answer is B, C or D."""
    return float(np.mean([entry["held_dist"][str(c)][0] for c in (1, 2, 3)]))


def ends(r):
    return r["log"][0], r["log"][-1]


def per_prompt(r):
    pp = r["per_prompt"]
    cls = np.array(pp["held_cls"])
    p0 = np.exp(np.array(pp["held_logp_start"]))
    p1 = np.exp(np.array(pp["held_logp_end"]))
    return cls, p0, p1


def lost_split(r):
    """Among minority prompts correct at the start (p >= 0.5): share that end below 0.5, for start p >= 0.9
    ("confident") and 0.5 <= p < 0.9 ("weak"). Also the mean change in log-odds of each group."""
    cls, p0, p1 = per_prompt(r)
    mino = cls > 0
    lo = lambda p: np.log(np.clip(p, 1e-12, 1 - 1e-12) / np.clip(1 - p, 1e-12, 1))
    out = {}
    for key, sel in (("confident", mino & (p0 >= 0.9)), ("weak", mino & (p0 >= 0.5) & (p0 < 0.9))):
        out[key] = (int(sel.sum()), float((p1[sel] < 0.5).mean()) if sel.any() else None,
                    float((lo(p1[sel]) - lo(p0[sel])).mean()) if sel.any() else None)
    return out


def verdict(n, ok, detail):
    say(f"**Prediction {n}: {'HOLDS' if ok else 'FAILS'}.** {detail}")


say(f"# N4 tables ({len(R)} training runs, {len(PUSH)} push files)")
say()
say("Held-out success is the probability of the correct letter, restricted to A-D, averaged over 200 test")
say("questions shown with the answer at each letter. Minority = answer at B, C or D, pooled. A-rate = mean")
say("probability on A over the minority prompts.")
say()

# ---------------------------------------------------------------- A, B, C: per-letter tables
for title, rule, extra, ms, big in (("A. GRPO", "grpo", "", (0.25, 0.5, 0.7, 0.9, 1.0), False),
                                    ("B. Supervised", "sft", "", (0.25, 0.5, 0.7, 0.9), False),
                                    ("C. GRPO + forward KL (beta 0.03)", "grpo", "kl", (0.5, 0.7, 0.9), False),
                                    ("E. Qwen2.5-1.5B, GRPO", "grpo", "", (0.25, 0.7, 0.9), True),
                                    ("E. Qwen2.5-1.5B, supervised", "sft", "", (0.9,), True)):
    say(f"## {title}")
    say()
    say("| m | seed | A start → end | B | C | D | minority start → end | A-rate start → end | train minority end |")
    say("|---|---|---|---|---|---|---|---|---|")
    for m in ms:
        for s in S:
            r = R.get(name(m, rule, extra, s, big))
            if r is None:
                say(f"| {m} | {s} | missing | | | | | | |")
                continue
            e0, e1 = ends(r)
            cells = [f"{fmt(letter(r, e0, c))} → {fmt(letter(r, e1, c))}" for c in range(4)]
            tm = [e1["train"][str(c)]["mean"] for c in (1, 2, 3) if str(c) in e1["train"]]
            say(f"| {m} | {s} | " + " | ".join(cells) + f" | {fmt(minority(e0))} → {fmt(minority(e1))} | "
                f"{fmt(a_rate(e0))} → {fmt(a_rate(e1))} | {fmt(float(np.mean(tm))) if tm else '–'} |")
    say()


def mino_change(r):
    e0, e1 = ends(r)
    return minority(e1) - minority(e0)


# ---------------------------------------------------------------- predictions
# 1. balanced control
ok, det = 0, []
for s in S:
    r = get(name(0.25, s=s))
    if r is None:
        continue
    e0, e1 = ends(r)
    rise = all(letter(r, e1, c) >= letter(r, e0, c) for c in range(4))
    spread = max(letter(r, e1, c) for c in range(4)) - min(letter(r, e1, c) for c in range(4))
    ok += rise and spread <= 0.05
    det.append(f"s{s}: every letter up {rise}, end spread {spread:.3f}")
verdict(1, ok == 3, "; ".join(det))

# 2. m = 0.9 hurts the minority, helps A
ok, det = 0, []
for s in S:
    r = get(name(0.9, s=s))
    if r is None:
        continue
    e0, e1 = ends(r)
    down, up = minority(e1) < minority(e0), letter(r, e1, 0) > letter(r, e0, 0)
    ok += down and up
    det.append(f"s{s}: minority {minority(e0):.3f} → {minority(e1):.3f}, A {letter(r, e0, 0):.3f} → {letter(r, e1, 0):.3f}")
verdict(2, ok == 3, "; ".join(det))


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


# 3. dose
xs, ys = [], []
for m in (0.25, 0.5, 0.7, 0.9, 1.0):
    for s in S:
        r = R.get(name(m, s=s))
        if r is not None:
            xs.append(m + 1e-6 * s)
            ys.append(mino_change(r))
rho = spearman(np.array(xs), np.array(ys)) if len(xs) > 3 else float("nan")
verdict(3, rho <= -0.7, f"rank correlation of m and the change in minority success over {len(xs)} GRPO runs: {rho:.2f}")

# 4. m = 1
ok, det = 0, []
for s in S:
    r = get(name(1.0, s=s))
    if r is None:
        continue
    e1 = r["log"][-1]
    ok += minority(e1) <= 0.1 and a_rate(e1) >= 0.85
    det.append(f"s{s}: minority {minority(e1):.3f}, A-rate {a_rate(e1):.3f}")
verdict(4, ok == 3, "; ".join(det))

# 5. confident prompts are lost less often than weak ones
say()
say("| m | seed | confident: n, lost, mean Δ log-odds | weak: n, lost, mean Δ log-odds |")
say("|---|---|---|---|")
ok, n = 0, 0
for m in (0.7, 0.9, 1.0):
    for s in S:
        r = R.get(name(m, s=s))
        if r is None:
            continue
        sp = lost_split(r)
        c, w = sp["confident"], sp["weak"]
        say(f"| {m} | {s} | {c[0]}, {fmt(c[1])}, {fmt(c[2])} | {w[0]}, {fmt(w[1])}, {fmt(w[2])} |")
        if c[1] is not None and w[1] is not None:
            n += 1
            ok += c[1] < w[1]
say()
verdict(5, n == 9 and ok >= 8, f"confident prompts lost less often than weak ones in {ok}/{n} GRPO runs at m 0.7-1.0")

# 6. supervised vs GRPO at m = 0.9
ok, det = 0, []
for s in S:
    g, f = R.get(name(0.9, s=s)), R.get(name(0.9, "sft", s=s))
    if g is None or f is None:
        continue
    gm, fm = minority(g["log"][-1]), minority(f["log"][-1])
    ok += fm > gm
    det.append(f"s{s}: supervised {fm:.3f}, GRPO {gm:.3f}")
verdict(6, ok == 3, "; ".join(det))

# 7. forward KL at m = 0.9
ok, det = 0, []
for s in S:
    g, k = R.get(name(0.9, s=s)), R.get(name(0.9, "grpo", "kl", s))
    if g is None or k is None:
        continue
    k0, k1 = ends(k)
    good = minority(k1) >= minority(g["log"][-1]) + 0.1 and minority(k1) >= minority(k0) - 0.05
    ok += good
    det.append(f"s{s}: KL {minority(k0):.3f} → {minority(k1):.3f}, GRPO end {minority(g['log'][-1]):.3f}")
verdict(7, ok == 3, "; ".join(det))

# 8. first-step push between letters
say()
ok, n, det = 0, 0, []
for s in S:
    p = PUSH.get(f"push_mcq_K4_s{s}")
    if p is None:
        say(f"  (missing: push_mcq_K4_s{s})")
        continue
    d = p["delta"]
    cells = [d[f"{c}0"] for c in (1, 2, 3)]
    n += 3
    ok += sum(v < 0 for v in cells)
    det.append(f"s{s}: base {[round(p['base'][str(c)]['mean_p'], 3) for c in range(4)]}, "
               f"effect of a step on A on B/C/D {[f'{v:.2e}' for v in cells]}, "
               f"own {[f'{d[str(c) + str(c)]:.2e}' for c in range(4)]}, cos(A, ·) "
               f"{[round(p['cos_gradp'][f'0{c}'], 2) for c in (1, 2, 3)]}")
for x in det:
    say(f"- {x}")
verdict(8, n == 9 and ok == 9, f"a step on A lowers B, C and D at the base model in {ok}/{n} cells")

# descriptive: where the minority's probability went, and Easy vs Challenge
say()
say("## Where the minority probability goes, and Easy vs Challenge (GRPO, step 1,000)")
say()
say("| m | seed | minority dist (A, B, C, D) averaged over B-D prompts | minority Easy | minority Challenge |")
say("|---|---|---|---|---|")
for m in (0.25, 0.7, 0.9, 1.0):
    for s in S:
        r = R.get(name(m, s=s))
        if r is None:
            continue
        e1 = r["log"][-1]
        dist = np.mean([e1["held_dist"][str(c)] for c in (1, 2, 3)], axis=0)
        cls, p0, p1 = per_prompt(r)
        src = np.array(r["per_prompt"]["held_src"])
        mo = cls > 0
        say(f"| {m} | {s} | {', '.join(f'{v:.2f}' for v in dist)} | {p1[mo & (src == 'easy')].mean():.3f} "
            f"| {p1[mo & (src == 'challenge')].mean():.3f} |")

if out_path:
    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")
