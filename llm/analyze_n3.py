"""N3: check the registered predictions of analysis/review/PREREG_N3.md and write tables.

usage: python llm/analyze_n3.py ~/rlvr-data/n3 [out.md]
"""
import glob
import gzip
import json
import math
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


def say(s=""):
    lines.append(s)
    print(s)


def series(r, cls="1", part="held"):
    return [(s["step"], s[part][cls]["mean"]) for s in r["log"] if cls in s[part]]


def first_below(r, thr=1e-3, cls="1"):
    for step, v in series(r, cls):
        if step > 0 and v < thr:
            return step
    return None


def end(r, cls="1"):
    return series(r, cls)[-1][1]


def low(r, cls="1"):
    return min(v for _, v in series(r, cls))


def at(r, step, cls="1"):
    for s, v in series(r, cls):
        if s == step:
            return v
    return None


def get(name):
    r = R.get(name)
    if r is None:
        say(f"  (missing: {name})")
    return r


def fmt(v):
    if v is None:
        return "–"
    return f"{v:.2f}" if v >= 0.01 else f"{v:.1e}"


def verdict(n, ok, detail):
    say(f"**Prediction {n}: {'HOLDS' if ok else 'FAILS'}.** {detail}")
    say()


S = range(3)
G = "grpo_adam1e-06"
say(f"# N3 tables ({len(R)} training runs, {len(PUSH)} push files)")
say()

# ------------------------------------------------------------------ 1, 2: the fall
say("## A. The fall, step by step (held-out minority mean)")
say()
say("| m | seed | start | step 1 | 2 | 5 | 10 | 15 | 20 | 25 | 50 | 100 | 1000 | first < 1e-3 |")
say("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
ok1, ok2, det2 = True, True, []
for m in ("0.8", "0.95"):
    for s in S:
        r = get(f"high_m{m}_{G}_s{s}")
        if r is None:
            ok1 = ok2 = False
            continue
        fb = first_below(r)
        say(f"| {m} | {s} | " + " | ".join(fmt(at(r, t)) for t in (0, 1, 2, 5, 10, 15, 20, 25, 50, 100, 1000))
            + f" | {fb} |")
        ok1 &= at(r, 5) < at(r, 0) and fb is not None and 5 <= fb <= 25
        if fb is not None:
            mm = [v for v in r["per_step"]["mixed_minority"][fb:] if v is not None and not math.isnan(v)]
            worst = max(mm) if mm else 0.0
            det2.append(f"m={m} s{s}: max {worst:.2f}")
            ok2 &= worst < 0.05
        else:
            ok2 = False
say()
bal = []
for s in S:
    r = get(f"high_m0.5_{G}_s{s}")
    if r is not None:
        bal.append(min(v for c in "01" for t, v in series(r, c) if t <= 100))
ok1 &= sum(v >= 0.05 for v in bal) >= 2
verdict(1, ok1, f"Balanced runs: lowest class mean in the first 100 steps {[fmt(v) for v in bal]}.")
verdict(2, ok2, "Share of mixed minority groups after the fall: " + "; ".join(det2) + ".")

say("Other arms in block A (held-out minority mean):")
say()
say("| arm | seed | start | 1 | 5 | 10 | 25 | 50 | 100 | 1000 | lowest | first < 1e-3 |")
say("|---|---|---|---|---|---|---|---|---|---|---|---|")
for label, name in (("exact SGD 1e-4, m 0.8", "high_m0.8_exact_sgd0.0001_s{}"),
                    ("supervised, m 0.95", "high_m0.95_sft_adam1e-06_s{}"),
                    ("GRPO, m 0.5", f"high_m0.5_{G}_s{{}}")):
    for s in S:
        r = get(name.format(s))
        if r is not None:
            say(f"| {label} | {s} | " + " | ".join(fmt(at(r, t)) for t in (0, 1, 5, 10, 25, 50, 100, 1000))
                + f" | {fmt(low(r))} | {first_below(r)} |")
say()

# ------------------------------------------------------------------ 3, 4: step size
say("## B. Step size")
say()
say("| arm | m | seed | start min. | end min. | lowest min. | end maj. | first < 1e-3 |")
say("|---|---|---|---|---|---|---|---|")
res3 = {}
for label, pat in (("GRPO Adam 1e-7, 3,000 steps", "high_m{m}_grpo_adam1e-07_T3000_s{s}"),
                   ("exact SGD 1e-5, 3,000 steps", "high_m{m}_exact_sgd1e-05_T3000_s{s}"),
                   ("GRPO Adam 3e-8, 10,000 steps", "high_m{m}_grpo_adam3e-08_T10000_s{s}"),
                   ("exact SGD 1e-6, 10,000 steps", "high_m{m}_exact_sgd1e-06_T10000_s{s}")):
    for m in ("0.5", "0.8"):
        for s in S:
            name = pat.format(m=m, s=s)
            if name not in R:
                if "T3000" in name:
                    say(f"  (missing: {name})")
                continue
            r = R[name]
            res3.setdefault((label, m), []).append((end(r), end(r, "0"), first_below(r)))
            say(f"| {label} | {m} | {s} | {fmt(at(r, 0))} | {fmt(end(r))} | {fmt(low(r))} | {fmt(end(r, '0'))} | "
                f"{first_below(r)} |")
say()
a8 = res3.get(("GRPO Adam 1e-7, 3,000 steps", "0.8"), [])
s8 = res3.get(("exact SGD 1e-5, 3,000 steps", "0.8"), [])
a5 = res3.get(("GRPO Adam 1e-7, 3,000 steps", "0.5"), [])
s5 = res3.get(("exact SGD 1e-5, 3,000 steps", "0.5"), [])
ok3 = (len(a8) == 3 and all(x[0] < 1e-3 for x in a8) and len(s8) == 3 and all(x[0] < 1e-3 for x in s8)
       and len(a5) == 3 and all(min(x[0], x[1]) >= 0.9 for x in a5)
       and len(s5) == 3 and all(min(x[0], x[1]) >= 0.9 for x in s5))
verdict(3, ok3, f"m = 0.8 absorbed: Adam 1e-7 {sum(x[0] < 1e-3 for x in a8)}/{len(a8)}, SGD 1e-5 "
        f"{sum(x[0] < 1e-3 for x in s8)}/{len(s8)}. m = 0.5 both classes at 0.9 or more: Adam 1e-7 "
        f"{sum(min(x[0], x[1]) >= 0.9 for x in a5)}/{len(a5)}, SGD 1e-5 {sum(min(x[0], x[1]) >= 0.9 for x in s5)}/{len(s5)}.")
t4 = [first_below(R[n]) for n in (f"high_m0.8_exact_sgd0.0001_s{s}" for s in S) if n in R]
t5 = [x[2] for x in s8]
if t4 and t5 and all(v is not None for v in t4 + t5):
    ratio = (np.median(t5) * 1e-5) / (np.median(t4) * 1e-4)
    verdict(4, 1 / 3 <= ratio <= 3, f"First step below 1e-3: SGD 1e-4 {t4} (every step logged to 100), SGD 1e-5 {t5} "
            f"(logged every 25); ratio of step × rate = {ratio:.2f}.")
else:
    verdict(4, False, f"A run never went below 1e-3: SGD 1e-4 {t4}, SGD 1e-5 {t5}.")

# ------------------------------------------------------------------ 5, 6: labels
say("## C. Labels")
say()
say("| arm | m | seed | labels (maj., min.) | header | base maj. | base min. | lowest min. | end min. | end maj. |")
say("|---|---|---|---|---|---|---|---|---|---|")
rows5 = []
arms = [("as N2", ""), ("swap", "_swap"), ("header reversed", "_hrev"), ("swap + header reversed", "_swap_hrev"),
        ("screened 0.4", "_prior0.4")]
for label, tag in arms:
    for m in ("0.55", "0.6", "0.65", "0.7", "0.8"):
        for s in S:
            name = f"high_m{m}_{G}{tag}_s{s}"
            if name not in R:
                continue
            r = R[name]
            head = r["examples"][0].split("\n")[0].split(": ")[1]
            say(f"| {label} | {m} | {s} | {', '.join(r['labels'])} | {head} | {fmt(at(r, 0, '0'))} | {fmt(at(r, 0))} | "
                f"{fmt(low(r))} | {fmt(end(r))} | {fmt(end(r, '0'))} |")
            if float(m) <= 0.7 and not (tag == "" and m != "0.65"):
                rows5.append((at(r, 0), math.log10(max(end(r), 1e-300))))
say()


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


sw = R.get(f"high_m0.65_{G}_swap_s1")
sw8 = [R[n] for n in (f"high_m0.8_{G}_swap_s{s}" for s in S) if n in R]
rho = spearman([a for a, _ in rows5], [b for _, b in rows5]) if len(rows5) > 3 else float("nan")
ok5 = sw is not None and end(sw) >= 1e-3 and rho > 0 and len(sw8) == 3 and all(end(r) < 1e-3 for r in sw8)
verdict(5, ok5, f"m = 0.65, seed 1, swapped: minority ends at {fmt(end(sw)) if sw else '–'}. Rank correlation of base "
        f"prior and final log success over {len(rows5)} runs at m ≤ 0.7: {rho:.2f}. m = 0.8 swapped: absorbed "
        f"{sum(end(r) < 1e-3 for r in sw8)}/{len(sw8)}.")
dose, valid = {}, {}
for m in ("0.55", "0.6", "0.65", "0.7", "0.8"):
    rs = [R[n] for n in (f"high_m{m}_{G}_prior0.4_s{s}" for s in S) if n in R]
    dose[m] = (sum(end(r) < 1e-3 for r in rs), len(rs))
    valid[m] = sum(bool(r["label_screen"] and r["label_screen"]["reached"]) for r in rs)
firsts = [m for m in ("0.55", "0.6", "0.65", "0.7", "0.8") if dose[m][1] and dose[m][0] >= 2]
ok6 = dose["0.55"] == (0, 3) and dose["0.8"] == (3, 3) and bool(firsts) and firsts[0] in ("0.6", "0.65", "0.7")
verdict(6, ok6, "Screened pairs, absorbed: " + ", ".join(f"m = {m}: {a}/{n}" for m, (a, n) in dose.items())
        + f". Screens that reached 0.4 for both classes: {valid}.")

# ------------------------------------------------------------------ 7: all-wrong rules
say("## D. Rules with a gradient on all-wrong groups")
say()
say("| rule | m | seed | lowest min. | min. at 100 | min. at 500 | end min. | end maj. | mean gradient norm, steps 500–1000 |")
say("|---|---|---|---|---|---|---|---|---|")
fell = absorbed = n7 = 0
for adv in ("nsr", "virtual", "pm_alpha"):
    for m in ("0.8", "0.95"):
        for s in S:
            r = get(f"high_m{m}_{G}_{adv}_s{s}")
            if r is None:
                continue
            n7 += 1
            fell += low(r) < 1e-3
            absorbed += end(r) < 1e-3
            say(f"| {adv} | {m} | {s} | {fmt(low(r))} | {fmt(at(r, 100))} | {fmt(at(r, 500))} | {fmt(end(r))} | "
                f"{fmt(end(r, '0'))} | {np.mean(r['per_step']['grad_norm'][500:]):.1e} |")
say()
verdict(7, n7 == 18 and fell >= 15 and absorbed >= 12, f"Fell in {fell}/{n7}; absorbed at step 1,000 in {absorbed}/{n7}.")

# ------------------------------------------------------------------ 8: KL then off
say("## E. Reverse KL (β = 1), then no KL")
say()
say("| KL off after | m | seed | min. at switch-off | maj. at switch-off | lowest min. after | end min. | end maj. |")
say("|---|---|---|---|---|---|---|---|")
res8 = {}
for off in (50, 250):
    for m in ("0.8", "0.95"):
        for s in S:
            r = get(f"high_m{m}_{G}_reverse1_off{off}_s{s}")
            if r is None:
                continue
            after = min(v for t, v in series(r) if t >= off)
            res8.setdefault((off, m), []).append((end(r), end(r, "0")))
            say(f"| {off} | {m} | {s} | {fmt(at(r, off))} | {fmt(at(r, off, '0'))} | {fmt(after)} | {fmt(end(r))} | "
                f"{fmt(end(r, '0'))} |")
say()
both250 = [min(x) >= 0.9 for m in ("0.8", "0.95") for x in res8.get((250, m), [])]
abs50 = [x[0] < 1e-3 for x in res8.get((50, "0.95"), [])]
verdict(8, len(both250) == 6 and sum(both250) >= 5 and len(abs50) == 3 and sum(abs50) >= 2,
        f"KL off after 250: both classes at 0.9 or more in {sum(both250)}/{len(both250)}. KL off after 50, m = 0.95: "
        f"absorbed {sum(abs50)}/{len(abs50)}.")

# ------------------------------------------------------------------ 9: late fall
say("## F. The late fall")
say()


def late_falls(r):
    ser = series(r)
    found = []
    for i, (t, v) in enumerate(ser):
        if t >= 200 and v >= 0.99:
            for t2, v2 in ser[i + 1:]:
                if t2 - t > 50:
                    break
                if v2 < 1e-3:
                    found.append((t, t2))
                    break
    return found[:1]


def describe_fall(r):
    ser = series(r)
    drop = next((t for t, v in ser if t > 100 and v < 0.5), None)
    if drop is None:
        return None, "no fall"
    ps = r["per_step"]
    gn = ps["grad_norm"]
    hits = []
    for t in range(max(1, drop - 10), drop + 1):
        i = t - 1
        zeros_before = 0
        j = i - 1
        while j >= 0 and gn[j] == 0:
            zeros_before += 1
            j -= 1
        if gn[i] > 0:
            hits.append((t, gn[i], ps["mixed_majority"][i], ps["mixed_minority"][i], zeros_before))
    return drop, hits


ok9 = True
for name in (f"high_m0.95_{G}_warm0.99_s1", f"high_m0.95_{G}_warm0.99_eps1e-06_s1"):
    r = get(name)
    if r is None:
        ok9 = False
        continue
    drop, hits = describe_fall(r)
    nz = sum(g > 0 for g in r["per_step"]["grad_norm"])
    say(f"- `{name}`: warm start {r['warm']}; steps with a non-zero gradient: {nz} of {len(r['per_step']['grad_norm'])}; "
        f"minority first below 0.5 at step {drop}; end {fmt(end(r))}.")
    if drop is not None:
        say(f"  Non-zero-gradient steps in the 10 before it (step, norm, mixed majority share, mixed minority share, "
            f"zero-gradient steps just before): {[(t, float(f'{g:.2g}'), a, b, z) for t, g, a, b, z in hits]}")
        say("  Minority around it: " + ", ".join(f"{t}: {fmt(v)}" for t, v in series(r) if drop - 6 <= t <= drop + 6))
    if "eps" in name:
        ok9 &= drop is None
    else:
        ok9 &= drop is not None and 700 <= drop <= 800 and any(
            a and a > 0 and (b == 0 or b is None) and z >= 20 for _, _, a, b, z in hits)
say()
say("| warm start | seed | reached | end min. | end maj. | late falls (from ≥ 0.99 to < 1e-3 within 50 steps) | steps with non-zero gradient |")
say("|---|---|---|---|---|---|---|")
n_late = 0
for p0 in ("0.9", "0.99"):
    for s in S:
        r = get(f"high_m0.95_{G}_warm{p0}_T3000_s{s}")
        if r is None:
            continue
        lf = late_falls(r)
        n_late += bool(lf)
        say(f"| {p0} | {s} | {[round(v, 2) for v in r['warm']['class_means']]} | {fmt(end(r))} | {fmt(end(r, '0'))} | "
            f"{lf or 'none'} | {sum(g > 0 for g in r['per_step']['grad_norm'])} |")
say()
verdict(9, ok9 and n_late >= 1, f"Late falls in the 3,000-step runs: {n_late} of 6.")

# ------------------------------------------------------------------ 10: K = 3
say("## G. K = 3 with screened labels")
say()
say("| m | seed | labels | base (classes 0, 1, 2) | end (0, 1, 2) | valid | rule |")
say("|---|---|---|---|---|---|---|")
res10, agree, cells = {}, 0, 0
for rule, m_list in (("grpo", ("0.333333", "0.5", "0.7", "0.9")), ("sft", ("0.9",))):
    for m in m_list:
        for s in S:
            r = get(f"high_m{m}_{rule}_adam1e-06_K3_prior0.2_s{s}")
            if r is None:
                continue
            base = [at(r, 0, c) for c in "012"]
            fin = [end(r, c) for c in "012"]
            ok = min(base) >= 0.2
            res10.setdefault((rule, m), []).append((ok, fin))
            say(f"| {m} | {s} | {', '.join(r['labels'])} | {', '.join(fmt(v) for v in base)} | "
                f"{', '.join(fmt(v) for v in fin)} | {'yes' if ok else 'NO'} | {rule} |")
            push = PUSH.get(f"push_high_K3_prior0.2_s{s}")
            if rule == "grpo" and push is not None and at(r, 1, "0") is not None:
                w = np.array(r["counts"]) / sum(r["counts"])
                for c in range(3):
                    pred = sum(w[d] * push["delta"][f"{c}{d}"] for d in range(3))
                    obs = at(r, 1, str(c)) - at(r, 0, str(c))
                    cells += 1
                    agree += (pred > 0) == (obs > 0)
say()


def count(rule, m, test):
    rs = res10.get((rule, m), [])
    return sum(test(f) for _, f in rs), len(rs), sum(ok for ok, _ in rs)


c13 = count("grpo", "0.333333", lambda f: min(f) >= 1e-3)
c07 = count("grpo", "0.7", lambda f: max(f[1:]) < 1e-3)
c09 = count("grpo", "0.9", lambda f: max(f[1:]) < 1e-3)
c05 = count("grpo", "0.5", lambda f: max(f[1:]) < 1e-3)
csf = count("sft", "0.9", lambda f: min(f[1:]) >= 0.9)
share = agree / cells if cells else float("nan")
ok10 = (c13[:2] == (3, 3) and c07[:2] == (3, 3) and c09[:2] == (3, 3) and csf[:2] == (3, 3)
        and cells == 36 and share >= 0.8)
verdict(10, ok10, f"(count, runs, valid runs) m = 1/3 no class absorbed {c13}; m = 0.7 both minorities absorbed {c07}; "
        f"m = 0.9 {c09}; supervised keeps both {csf}; descriptive m = 0.5 both absorbed {c05}. First-step sign "
        f"agreement {agree}/{cells} = {share:.2f}.")
for k in sorted(PUSH):
    p = PUSH[k]
    say(f"- `{k}`: labels {p['labels']}, base {[round(p['base'][c]['mean_p'], 2) for c in sorted(p['base'])]}, "
        f"cos {dict((a, round(b, 2)) for a, b in p['cos_gradp'].items())}")

if out_path:
    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")
