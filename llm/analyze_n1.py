"""Analyse N1 (nonsense codes) against analysis/review/PREREG_N1.md.

usage: python llm/analyze_n1.py <results dir with one folder per host> [out.md]
"""

import glob
import gzip
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

root = sys.argv[1]
out_md = sys.argv[2] if len(sys.argv) > 2 else None

push = [json.load(open(f)) for f in glob.glob(os.path.join(root, "*", "push_*.json"))]
runs = []
for f in glob.glob(os.path.join(root, "*", "*.json.gz")):
    with gzip.open(f, "rt") as fh:
        r = json.load(fh)
    c = r["config"]
    end = r["log"][-1]
    start = r["log"][0]
    runs.append({"overlap": c["overlap"], "m": c["m"], "rule": c["rule"], "opt": c["opt"], "lr": c["lr"],
                 "seed": c["seed"], "steps": end["step"],
                 "maj_end": end["held"]["0"]["mean"], "min_end": end["held"]["1"]["mean"],
                 "min_log10_end": end["held"]["1"]["mean_log10"], "min_abs_end": end["held"]["1"]["absorbed"],
                 "maj_abs_end": end["held"]["0"]["absorbed"],
                 "min_start": start["held"]["1"]["mean"], "maj_start": start["held"]["0"]["mean"],
                 "min_lowest": min(s["held"]["1"]["mean"] for s in r["log"]),
                 "min_train_end": end["train"]["1"]["mean"] if "1" in end["train"] else float("nan")})

L = []
P = L.append
P(f"# N1 results ({len(runs)} training runs, {len(push)} push measurements)\n")

# ---- push
P("## First step at the base model (SGD geometry)\n")
P("| Overlap | Seed | Base mean p (maj, min) | cos(grad p_A, grad p_B) | c | R at m = 0.95 |")
P("|---|---|---|---|---|---|")
cs = defaultdict(list)
valid = True
cos_neg = True
for r in sorted(push, key=lambda r: (["high", "mid", "low"].index(r["config"]["overlap"]), r["config"]["seed"])):
    ov, s = r["config"]["overlap"], r["config"]["seed"]
    b0, b1 = r["base"]["0"]["mean_p"], r["base"]["1"]["mean_p"]
    valid &= 0.2 <= b0 <= 0.8 and 0.2 <= b1 <= 0.8
    cos = r["cos_gradp"]["01"]
    cos_neg &= cos < 0
    cs[ov].append(r["c"])
    P(f"| {ov} | {s} | {b0:.2f}, {b1:.2f} | {cos:.3f} | {r['c']:.3f} | {r['R']['0.95']:.1f} |")
P("")

# ---- runs table
def cell(ov, m, rule, opt):
    return sorted([r for r in runs if r["overlap"] == ov and r["m"] == m and r["rule"] == rule and r["opt"] == opt],
                  key=lambda r: r["seed"])

P("## End of training (step 1,000), held-out codes, per seed\n")
P("| Overlap | m | Rule | Opt | Majority mean p | Minority mean p | Minority lowest mean p | Minority absorbed |")
P("|---|---|---|---|---|---|---|---|")
arms = [("grpo", "adam"), ("sft", "adam"), ("grpo", "sgd"), ("sft", "sgd"), ("exact", "sgd")]
for ov in ["high", "mid", "low"]:
    for m in [0.5, 0.8, 0.95]:
        for rule, opt in arms:
            rs = cell(ov, m, rule, opt)
            if not rs:
                continue
            f = lambda k, fmt="{:.2g}": ", ".join(fmt.format(r[k]) for r in rs)
            P(f"| {ov} | {m} | {rule} | {opt} | {f('maj_end', '{:.3f}')} | {f('min_end')} | {f('min_lowest')} | "
              f"{f('min_abs_end', '{:.2f}')} |")
P("")

# ---- predictions
def med(xs):
    return float(np.median(xs)) if xs else float("nan")

res = []
res.append(("1. Validity: base mean p of both classes in [0.2, 0.8] in all push runs", valid))
p2a = len(cs["high"]) == 3 and all(0.5 <= c <= 2 for c in cs["high"])
p2c = med(cs["low"]) < med(cs["high"])
res.append((f"2a. c in [0.5, 2] at high overlap, 3/3 (c = {', '.join(f'{c:.3f}' for c in cs['high'])})", p2a))
res.append(("2b. cos(grad p_A, grad p_B) < 0 in all push runs", cos_neg))
res.append((f"2c. median c lower at low than at high overlap ({med(cs['low']):.3f} vs {med(cs['high']):.3f})", p2c))
hi95 = cell("high", 0.95, "grpo", "adam")
hi50 = cell("high", 0.5, "grpo", "adam")
p3 = len(hi95) == 3 and all(r["min_end"] < 0.01 for r in hi95) and len(hi50) == 3 and \
    all(r["min_end"] >= 0.9 and r["maj_end"] >= 0.9 for r in hi50)
res.append(("3. GRPO Adam high: minority < 0.01 at m = 0.95 (3/3); both >= 0.9 at m = 0.5 (3/3)", p3))
sft = cell("high", 0.95, "sft", "adam")
res.append(("4. SFT Adam high m = 0.95: minority >= 0.9 (3/3)", len(sft) == 3 and all(r["min_end"] >= 0.9 for r in sft)))
ok = 0
for ov in ["high", "mid", "low"]:
    for opt in ["adam", "sgd"]:
        a = [med([r["min_abs_end"] for r in cell(ov, m, "grpo", opt)]) for m in (0.5, 0.8, 0.95)]
        ok += a[0] <= a[1] <= a[2]
res.append((f"5. Dose: absorbed share non-decreasing in m in >= 5/6 cells ({ok}/6)", ok >= 5))
p6 = all(med([r["min_log10_end"] for r in cell("high", 0.95, "grpo", o)]) <
         med([r["min_log10_end"] for r in cell("low", 0.95, "grpo", o)]) for o in ("adam", "sgd"))
res.append(("6. Overlap: minority mean log10 p lower at high than at low overlap, GRPO m = 0.95, both optimisers", p6))
P("## Registered predictions\n")
P("| Prediction | Result |")
P("|---|---|")
for t, v in res:
    P(f"| {t} | {'holds' if v else '**fails**'} |")
text = "\n".join(L) + "\n"
print(text)
if out_md:
    with open(out_md, "w") as f:
        f.write(text)
