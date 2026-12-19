"""Post hoc (not registered): does the early dip of held-out "Yes" predict whether the grader is absorbed?
For every grader run with the reference answer and plain GRPO: dip = lowest held-out "Yes" over steps 0-10;
absorbed = "Yes" < 1e-3 at the end. usage: python analysis/review/v7/early_dip.py dir1 dir2 ..."""
import glob, gzip, json, os, sys, re, collections, math

R = {}
for d in sys.argv[1:]:
    for f in glob.glob(os.path.join(os.path.expanduser(d), "**", "ver_*_ref_*.json.gz"), recursive=True):
        r = json.load(gzip.open(f, "rt"))
        R.setdefault(r["name"], r)
rows = []
for n, r in R.items():
    m = re.match(r"ver_m([\d.]+)_grpo_([a-z]+)([\d.e-]+)_ref_T(\d+)_s(\d+)$", n)
    if not m:
        continue
    y = {l["step"]: l["held"]["1"]["mean"] for l in r["log"]}
    if not all(s in y for s in range(0, 11)):
        continue
    dip = min(y[s] for s in range(0, 11))
    rows.append(dict(m=float(m[1]), opt=m[2], lr=m[3], T=int(m[4]), seed=int(m[5]), dip=dip,
                     y10=y[10], end=r["log"][-1]["held"]["1"]["mean"]))
for x in rows:
    x["absorbed"] = x["end"] < 1e-3
rows.sort(key=lambda x: (x["opt"], x["lr"], x["m"], x["T"], x["seed"]))
print("| optimiser | lr | m | T | seeds | dip (steps 0-10) | \"Yes\" at 10 | end | absorbed |\n|---|---|---|---|---|---|---|---|---|")
G = collections.defaultdict(list)
for x in rows:
    G[(x["opt"], x["lr"], x["m"], x["T"])].append(x)
for k, v in G.items():
    f = lambda key: ", ".join(f"{x[key]:.2g}" for x in v)
    print(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {len(v)} | {f('dip')} | {f('y10')} | {f('end')} | "
          f"{sum(x['absorbed'] for x in v)}/{len(v)} |")


def best(rs):
    """Best single threshold on log10(dip): absorbed if dip < t. Returns (correct, n, t)."""
    vals = sorted(set(x["dip"] for x in rs))
    cands = [vals[0] / 2] + [math.sqrt(a * b) for a, b in zip(vals, vals[1:])] + [vals[-1] * 2]
    sc = [(sum((x["dip"] < t) == x["absorbed"] for x in rs), t) for t in cands]
    c, t = max(sc)
    return c, len(rs), t


c, n, t = best(rows)
print(f"\nAll runs: one dip threshold {t:.2g} classifies {c}/{n}.")
for grp, sel in [("Adam and SGD (decaying steps)", lambda x: x["opt"] in ("adam", "sgd")),
                 ("Lion, Muon, momentum SGD", lambda x: x["opt"] in ("lion", "muon", "sgdm"))]:
    rs = [x for x in rows if sel(x)]
    if rs:
        c, n, t = best(rs)
        print(f"{grp}: threshold {t:.2g} classifies {c}/{n}.")
