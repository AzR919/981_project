"""Score the speed-matched SGD check (analysis/review/PREREG_SGD.md).
usage: python llm/analyze_sgdm.py ~/rlvr-data/sgdm ~/rlvr-data/ok ~/rlvr-data/n6"""
import glob, gzip, json, os, sys, statistics

ABS = 1e-3


def load(*dirs):
    R = {}
    for d in dirs:
        for f in glob.glob(os.path.join(os.path.expanduser(d), "**", "*.json.gz"), recursive=True):
            r = json.load(gzip.open(f, "rt"))
            R.setdefault(r["name"], r)
    return R


def stats(r):
    lg = r["log"]
    speed = next((l["step"] for l in lg if l["step"] > 0 and l["held"]["0"]["mean"] >= 0.98), None)
    yes = [l["held"]["1"]["mean"] for l in lg]
    no = lg[-1]["held"]["0"]["mean"]
    return dict(speed=speed, low=min(yes), end=yes[-1], bacc=(yes[-1] + no) / 2, absorbed=yes[-1] < ABS)


def main():
    R = load(*sys.argv[1:])
    arms = [("adam", "1e-06"), ("sgd", "0.0001"), ("sgd", "3e-05"), ("sgd", "1e-05"), ("sgd", "3e-06")]
    T = {}
    print("# Speed-matched SGD on the 90% grader\n")
    print("Speed = first step with held-out \"No\" ≥ 0.98. Absorbed = held-out \"Yes\" < 1e-3 at step 500. Seeds 0, 1, 2.\n")
    print("| Optimiser | lr | speed | lowest \"Yes\" | \"Yes\" end | balanced acc. end | absorbed |")
    print("|---|---|---|---|---|---|---|")
    for o, lr in arms:
        rows = [stats(R[n]) for s in range(3) if (n := f"ver_m0.9_grpo_{o}{lr}_ref_T500_s{s}") in R]
        T[o, lr] = rows
        J = lambda k, f: ", ".join(format(x[k], f) if x[k] is not None else ">30" for x in rows)
        print(f"| {o} | {lr} | {J('speed', 'd')} | {J('low', '.2g')} | {J('end', '.3g')} | {J('bacc', '.2f')} | "
              f"{sum(x['absorbed'] for x in rows)}/{len(rows)} |")
    med = {lr: statistics.median([x["speed"] if x["speed"] is not None else 99 for x in T["sgd", lr]])
           for lr in ("3e-05", "1e-05", "3e-06")}
    print("\nMedian speed:", ", ".join(f"SGD {lr} {v:g}" for lr, v in med.items()))
    ok1 = med["3e-05"] <= med["1e-05"] <= med["3e-06"]
    print(f"\n- **1. {'HOLDS' if ok1 else 'FAILS'}.** Speed ordered by rate.")
    matched = [lr for lr, v in med.items() if 3 <= v <= 7]
    if not matched:
        faster = [lr for lr, v in med.items() if v < 3]; slower = [lr for lr, v in med.items() if v > 7]
        matched = ([faster[-1]] if faster else []) + ([slower[0]] if slower else [])
        how = "bracketing rates"
    else:
        how = "matched rate(s)"
    res = {lr: sum(x["absorbed"] for x in T["sgd", lr]) for lr in matched}
    ok2 = all(v >= 2 for v in res.values())
    print(f"- **2. {'HOLDS' if ok2 else 'FAILS'}.** {how} {', '.join(matched)}: absorbed "
          + ", ".join(f"{lr} {v}/3" for lr, v in res.items()) + ".")


main()
