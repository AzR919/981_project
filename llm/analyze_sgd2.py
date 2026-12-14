"""Score SGD on the 95% and 99% grader (analysis/review/PREREG_SGD2.md).
usage: python llm/analyze_sgd2.py ~/rlvr-data/sgd2 ~/rlvr-data/n6"""
import glob, gzip, json, os, sys

ABS = 1e-3


def load(*dirs):
    R = {}
    for d in dirs:
        for f in glob.glob(os.path.join(os.path.expanduser(d), "**", "ver_*.json.gz"), recursive=True):
            r = json.load(gzip.open(f, "rt"))
            R.setdefault(r["name"], r)
    return R


def st(r):
    y = {l["step"]: l["held"]["1"]["mean"] for l in r["log"]}
    no = r["log"][-1]["held"]["0"]["mean"]
    pick = lambda s: y.get(s, float("nan"))
    return dict(low=min(y.values()), end=r["log"][-1]["held"]["1"]["mean"], y4=pick(4), y10=pick(10), y30=pick(30),
                y50=pick(50), bacc=(r["log"][-1]["held"]["1"]["mean"] + no) / 2)


R = load(*sys.argv[1:])
print("# SGD on the 95% and 99% grader\n")
print('Held-out "Yes" (class 1 mean). Absorbed: below 1e-3 at step 500. Seeds 0, 1, 2.\n')
print('| m | optimiser | lr | step 4 | step 10 | step 30 or 50 | lowest | end | balanced acc. | absorbed |')
print("|---|---|---|---|---|---|---|---|---|---|")
T = {}
for m in ("0.95", "0.99"):
    for o, lr in (("adam", "1e-06"), ("sgd", "1e-05"), ("sgd", "3e-06")):
        rows = [st(R[n]) for s in range(3) if (n := f"ver_m{m}_grpo_{o}{lr}_ref_T500_s{s}") in R]
        T[m, o, lr] = rows
        J = lambda k: ", ".join(f"{x[k]:.2g}" for x in rows)
        mid = ", ".join(f"{x['y30'] if x['y30'] == x['y30'] else x['y50']:.2g}" for x in rows)
        print(f"| {m} | {o} | {lr} | {J('y4')} | {J('y10')} | {mid} | {J('low')} | {J('end')} | {J('bacc')} | "
              f"{sum(x['end'] < ABS for x in rows)}/{len(rows)} |")
print()
ok1 = all(sum(x["end"] >= ABS for x in T["0.95", "sgd", lr]) >= 2 for lr in ("1e-05", "3e-06"))
print(f"- **1. {'HOLDS' if ok1 else 'FAILS'}.** m = 0.95, SGD not absorbed: " +
      ", ".join(f"{lr} {sum(x['end'] >= ABS for x in T['0.95', 'sgd', lr])}/3" for lr in ("1e-05", "3e-06")) + ".")
res = {}
for lr in ("1e-05", "3e-06"):
    k = sum(T[m, "sgd", lr][s]["low"] > T[m, "adam", "1e-06"][s]["low"] for m in ("0.95", "0.99") for s in range(3))
    res[lr] = k
ok2 = all(v >= 5 for v in res.values())
print(f"- **2. {'HOLDS' if ok2 else 'FAILS'}.** SGD's lowest above Adam's, paired: " +
      ", ".join(f"{lr} {v}/6" for lr, v in res.items()) + ".")
