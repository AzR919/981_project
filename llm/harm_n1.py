"""Harm measures for the N1 / N2 code runs, with the definitions of analysis/v3o/HARM.md.

Per run, from per-prompt success at the start and at step 1,000, on the training codes (share m, as in the toy)
and on the held-out codes (200 per class):
  pass@k = mean over prompts of 1 - (1 - p)^k, k in {1, 2, 4, 8, 16, 32, 64}
  crossover k* = smallest k at which the start model's pass@k is at least the trained model's (none if never)
  coverage log10 C, C = mean over prompts of 1/p (p clipped at 1e-30)
  worst-class pass@1 = smallest class mean of p at the end
Descriptive, no tests.

usage: python llm/harm_n1.py <results dir> [out.md] [--by-arm]
"""

import glob
import gzip
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np

KS = [1, 2, 4, 8, 16, 32, 64]
root = sys.argv[1]
out_md = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else None


def measures(lp_start, lp_end, cls):
    ps, pe = np.exp(np.asarray(lp_start)), np.exp(np.asarray(lp_end))
    cls = np.asarray(cls)
    passk = lambda p: [float(np.mean(1 - (1 - p) ** k)) for k in KS]
    a, b = passk(ps), passk(pe)
    kstar = next((k for k, x, y in zip(KS, a, b) if x >= y), None)
    cov = lambda p: float(np.log10(np.mean(1 / np.clip(p, 1e-30, None))))
    worst = min(float(pe[cls == c].mean()) for c in np.unique(cls))
    return {"pass_start": a, "pass_end": b, "kstar": kstar, "logC_start": cov(ps), "logC_end": cov(pe),
            "worst_end": worst}


cells = defaultdict(list)
for f in sorted(glob.glob(os.path.join(root, "*", "*.json.gz"))):
    with gzip.open(f, "rt") as fh:
        r = json.load(fh)
    c, pp = r["config"], r["per_prompt"]
    key = ((re.sub(r"_s\d+$", "", r["name"]),) if "--by-arm" in sys.argv else (c["rule"], c["opt"]))
    key = key + (c["m"],)
    cells[key].append({"train": measures(pp["train_logp_start"], pp["train_logp_end"], pp["train_cls"]),
                       "held": measures(pp["held_logp_start"], pp["held_logp_end"], pp["held_cls"])})

L = ["# Harm measures, N1 code runs (definitions of analysis/v3o/HARM.md)\n",
     "Median over runs (3 overlaps × 3 seeds per cell), range in brackets. Training codes carry share m.\n",
     "| Rule | Opt | m | Set | pass@1 start → end | pass@8 start → end | pass@64 start → end | k* (runs with one) | log10 C start → end | worst-class pass@1 end |",
     "|---|---|---|---|---|---|---|---|---|---|"]
med = lambda xs: float(np.median(xs))
for key in sorted(cells):
    *arm, m = key
    rule, opt = (arm[0], "") if len(arm) == 1 else arm
    for s in ("train", "held"):
        rs = [x[s] for x in cells[key]]
        def pk(i):
            return f"{med([r['pass_start'][i] for r in rs]):.3f} → {med([r['pass_end'][i] for r in rs]):.3f}"
        ks = [r["kstar"] for r in rs if r["kstar"] is not None]
        kstr = f"{int(np.median(ks))} ({len(ks)}/{len(rs)})" if ks else f"none (0/{len(rs)})"
        L.append(f"| {rule} | {opt} | {m} | {s} | {pk(0)} | {pk(3)} | {pk(6)} | {kstr} | "
                 f"{med([r['logC_start'] for r in rs]):.2f} → {med([r['logC_end'] for r in rs]):.2f} | "
                 f"{med([r['worst_end'] for r in rs]):.2g} [{min(r['worst_end'] for r in rs):.2g}, "
                 f"{max(r['worst_end'] for r in rs):.2g}] |")
text = "\n".join(L) + "\n"
print(text)
if out_md:
    with open(out_md, "w") as f:
        f.write(text)
