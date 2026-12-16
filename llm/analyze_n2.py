"""Analyse N2 (levers, dose curve, K = 3 in the nonsense-code setting) against analysis/review/PREREG_N2.md.

usage: python llm/analyze_n2.py <results dir with one folder per host> [out.md]
"""

import glob
import gzip
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np

root = sys.argv[1]
out_md = sys.argv[2] if len(sys.argv) > 2 else None
ABS = 1e-3

runs = []
for f in glob.glob(os.path.join(root, "*", "*.json.gz")):
    with gzip.open(f, "rt") as fh:
        r = json.load(fh)
    c = r["config"]
    log = r["log"]
    K = c["K"]
    minority = [str(k) for k in range(1, K)]

    def mino(s):   # held-out minority mean, pooled over minority classes
        n = sum(s["held"][k]["n"] for k in minority)
        return sum(s["held"][k]["mean"] * s["held"][k]["n"] for k in minority) / n

    at100 = next((s for s in log if s["step"] >= 100), log[-1])
    runs.append({
        "arm": re.sub(r"_m[0-9.]+_", "_", re.sub(r"_s\d+$", "", r["name"])), "name": r["name"], "m": c["m"],
        "K": K, "seed": c["seed"], "rule": c["rule"], "opt": c["opt"], "kl": c["kl_beta"], "dir": c["kl_dir"],
        "reset": c["reset_every"], "adv": c["adv"], "passk": c["passk"], "warm": c["warm_p0"],
        "min_start": mino(log[0]), "min_end": mino(log[-1]), "min_low": min(mino(s) for s in log),
        "maj_end": log[-1]["held"]["0"]["mean"], "maj_100": at100["held"]["0"]["mean"],
        "cls_end": {k: log[-1]["held"][k]["mean"] for k in log[-1]["held"]},
        "cls_base": {k: (r["base_before_warm"] or log[0])["held"][k]["mean"] for k in log[0]["held"]},
        "abs_share_end": float(np.mean([log[-1]["held"][k]["absorbed"] for k in minority])),
        "warm_steps": (r.get("warm") or {}).get("steps"),
    })
push = [json.load(open(f)) for f in glob.glob(os.path.join(root, "*", "push_*.json"))]


def sel(**kw):
    out = [r for r in runs if all(r[k] == v for k, v in kw.items())]
    return sorted(out, key=lambda r: r["seed"])


def plain(m, K=2):
    return sel(m=m, K=K, rule="grpo", opt="adam", kl=0.0, adv="grpo", warm=0.0)


L = [f"# N2 results ({len(runs)} runs, {len(push)} push measurements)\n"]
P = L.append

# ------------------------------------------------------------------ lever table
P("## Levers (GRPO, Adam lr 1e-6, overlap high), held-out codes at step 1,000; seeds 0, 1, 2\n")
P("| Arm | m | Minority end | Minority lowest | Majority end | Majority at step 100 |")
P("|---|---|---|---|---|---|")
fmt = lambda xs, f="{:.2g}": ", ".join(f.format(x) for x in xs)
lever_arms = sorted({r["arm"] for r in runs if r["K"] == 2 and r["rule"] == "grpo" and r["opt"] == "adam"
                     and (r["kl"] > 0 or r["adv"] != "grpo" or r["warm"] > 0 or r["m"] in (0.8, 0.95))})
for arm in lever_arms:
    for m in (0.8, 0.95):
        rs = [r for r in runs if r["arm"] == arm and r["m"] == m]
        if not rs:
            continue
        rs.sort(key=lambda r: r["seed"])
        P(f"| {arm} | {m} | {fmt([r['min_end'] for r in rs])} | {fmt([r['min_low'] for r in rs])} | "
          f"{fmt([r['maj_end'] for r in rs], '{:.3f}')} | {fmt([r['maj_100'] for r in rs], '{:.3f}')} |")
P("")

# ------------------------------------------------------------------ dose
P("## Dose (K = 2, overlap high)\n")
P("| m | GRPO Adam: minority end | lowest | absorbed share | exact SGD: minority end | absorbed share |")
P("|---|---|---|---|---|---|")
for m in (0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.95):
    g = plain(m)
    e = sel(m=m, K=2, rule="exact", opt="sgd")
    if not g and not e:
        continue
    P(f"| {m} | {fmt([r['min_end'] for r in g])} | {fmt([r['min_low'] for r in g])} | "
      f"{fmt([r['abs_share_end'] for r in g], '{:.2f}')} | {fmt([r['min_end'] for r in e])} | "
      f"{fmt([r['abs_share_end'] for r in e], '{:.2f}')} |")
P("")

# ------------------------------------------------------------------ K = 3
P("## K = 3 (held-out class means; base before training in brackets)\n")
P("| Rule | m | Seed | Class 0 | Class 1 | Class 2 |")
P("|---|---|---|---|---|---|")
for rule in ("grpo", "sft"):
    for m in sorted({r["m"] for r in runs if r["K"] == 3 and r["rule"] == rule}):
        for r in sel(K=3, rule=rule, m=m):
            P(f"| {rule} | {m:.3g} | {r['seed']} | " + " | ".join(
                f"{r['cls_end'][k]:.2g} ({r['cls_base'][k]:.2f})" for k in ("0", "1", "2")) + " |")
for r in sorted(push, key=lambda r: r["config"]["seed"]):
    P(f"\nK = 3 push, seed {r['config']['seed']}: base " +
      ", ".join(f"{v['mean_p']:.2f}" for v in r["base"].values()) + "; cos(grad p) " +
      ", ".join(f"{k}: {v:.2f}" for k, v in r["cos_gradp"].items()))
P("")

# ------------------------------------------------------------------ predictions
absorbed = lambda r: r["min_end"] < ABS
res = []
rs = [r for b in (0.1, 0.3, 1) for m in (0.8, 0.95) for r in sel(m=m, K=2, kl=float(b), dir="forward", reset=0)]
res.append((f"1. Forward KL β ≥ 0.1: no run absorbed ({sum(map(absorbed, rs))}/{len(rs)} absorbed)",
            len(rs) == 18 and not any(map(absorbed, rs))))
rs = [r for b in (0.03, 0.1) for m in (0.8, 0.95) for r in sel(m=m, K=2, kl=b, dir="reverse", reset=0)]
res.append((f"2. Reverse KL β ≤ 0.1: all absorbed ({sum(map(absorbed, rs))}/{len(rs)})",
            len(rs) == 12 and all(map(absorbed, rs))))
rs = [r for m in (0.8, 0.95) for r in sel(m=m, K=2, kl=1.0, dir="reverse", reset=0)]
res.append((f"3. Reverse KL β = 1: majority < 0.99 in all ({sum(r['maj_end'] < 0.99 for r in rs)}/{len(rs)})",
            len(rs) == 6 and all(r["maj_end"] < 0.99 for r in rs)))
ok4 = True
for m in (0.8, 0.95):
    meds = [np.median([r["min_end"] for r in sel(m=m, K=2, kl=1.0, dir="reverse", reset=n)]) for n in (10, 50, 250)]
    ok4 &= meds[0] <= meds[1] <= meds[2]
n10 = [r for m in (0.8, 0.95) for r in sel(m=m, K=2, kl=1.0, dir="reverse", reset=10)]
res.append((f"4. Resets: median minority non-decreasing in N at both m; N = 10 absorbed in all "
            f"({sum(map(absorbed, n10))}/{len(n10)})", ok4 and len(n10) == 6 and all(map(absorbed, n10))))
pk = {(r["m"], r["seed"]): r for r in runs if r["K"] == 2 and r["adv"] == "rloo_k" and r["passk"] == 4}
pl = {(r["m"], r["seed"]): r for m in (0.8, 0.95) for r in plain(m)}
pairs = [(pk[k], pl[k]) for k in pk if k in pl]
n_not = sum(not absorbed(a) for a, _ in pairs)
n_above = sum(a["min_end"] > b["min_end"] for a, b in pairs)
n_slow = sum(a["maj_100"] < b["maj_100"] for a, b in pairs)
res.append((f"5. pass@4: not absorbed {n_not}/6 (≥ 5), above GRPO {n_above}/6 (6), majority slower at step 100 "
            f"{n_slow}/6 (≥ 5)", len(pairs) == 6 and n_not >= 5 and n_above == 6 and n_slow >= 5))
rs = [r for r in runs if r["K"] == 2 and r["warm"] > 0 and r["m"] == 0.95]
res.append((f"6. Warm start, m = 0.95: all absorbed ({sum(map(absorbed, rs))}/{len(rs)})",
            len(rs) == 9 and all(map(absorbed, rs))))
meds = [np.median([r["abs_share_end"] for r in plain(m)]) for m in (0.55, 0.6, 0.65, 0.7, 0.75)]
dec = plain(0.55)
ok7 = all(a <= b for a, b in zip(meds, meds[1:])) and len(dec) == 3 and all(r["min_low"] < r["min_start"] for r in dec)
res.append((f"7. Dose: median absorbed share {', '.join(f'{x:.2f}' for x in meds)} non-decreasing; m = 0.55 "
            f"first decline {sum(r['min_low'] < r['min_start'] for r in dec)}/3", ok7))
k9 = sel(K=3, rule="grpo", m=0.9)
k3 = [r for r in runs if r["K"] == 3 and r["rule"] == "grpo" and abs(r["m"] - 1 / 3) < 1e-3]
ks = sel(K=3, rule="sft", m=0.9)
ok8 = (len(k9) == 3 and all(r["cls_end"]["1"] < ABS and r["cls_end"]["2"] < ABS for r in k9)
       and len(k3) == 3 and all(min(r["cls_end"].values()) >= ABS for r in k3)
       and len(ks) == 3 and all(r["cls_end"]["1"] >= 0.9 and r["cls_end"]["2"] >= 0.9 for r in ks))
res.append(("8. K = 3: m = 0.9 both minorities absorbed 3/3; m = 1/3 none absorbed 3/3; supervised m = 0.9 both "
            "≥ 0.9 3/3", ok8))
P("## Registered predictions\n")
P("| Prediction | Result |")
P("|---|---|")
for t, v in res:
    P(f"| {t} | {'holds' if v else '**fails**'} |")
low_base = [r["name"] for r in runs if r["K"] == 3 and min(r["cls_base"].values()) < 0.1]
P(f"\nK = 3 validity: {len(low_base)} runs have a class with base held-out mean below 0.1.")
text = "\n".join(L) + "\n"
print(text)
if out_md:
    with open(out_md, "w") as f:
        f.write(text)
