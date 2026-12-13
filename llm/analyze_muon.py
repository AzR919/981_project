"""Muon suite (analysis/review/PREREG_MUON.md): six predictions, against the suite O baselines (Adam, Lion, SGD).
usage: python llm/analyze_muon.py ~/rlvr-data/muon ~/rlvr-data/ok ~/rlvr-data/n6 > analysis/llm/muon.md"""
import glob
import gzip
import json
import os
import sys

ABS, REV = 1e-3, 0.5
PAIR = {"muon": ("1e-05", "3e-06"), "adam": ("1e-06", "3e-07"), "lion": ("1e-06", "3e-07"), "sgd": ("0.0001", "3e-05"),
        "sgdm": ("1e-05", "3e-06")}


def load(*dirs):
    R = {}
    for d in dirs:
        for f in glob.glob(os.path.join(os.path.expanduser(d), "**", "*.json.gz"), recursive=True):
            with gzip.open(f, "rt") as fh:
                r = json.load(fh)
            R[r["name"]] = r
    return R


def stats(r):
    s = [l["held"]["1"]["mean"] for l in r["log"]]
    last = r["log"][-1]["held"]
    return dict(min=min(s), end=s[-1], absorbed=s[-1] < ABS, recovered=min(s) < ABS and s[-1] >= REV,
                maj=last["0"]["mean"], bacc=sum(1 - last[c]["below_half"] for c in "01") / 2)


def J(rows, k, fmt):
    return ", ".join(format(x[k], fmt) for x in rows)


def verdict(i, ok, text):
    print(f"- **{i}. {'HOLDS' if ok else 'FAILS'}.** {text}")
    return ok


def main():
    R = load(*sys.argv[1:])
    code = lambda opt, li, m, s: stats(R[f"high_m{m:g}_grpo_{opt}{PAIR[opt][li]}_T3000_s{s}"])
    ver = lambda opt, lr, m, s: stats(R[f"ver_m{m:g}_grpo_{opt}{lr}_ref_T500_s{s}"])
    print("# Muon: results against PREREG_MUON\n")
    print("Held-out minority mean success; three seeds per cell, in seed order. Baselines from suite O (`ok.md`).\n")
    print("## Codes (3,000 steps)\n")
    print("| m | Optimiser | lr | lowest minority | minority end | absorbed | recovered | majority end |")
    print("|---|---|---|---|---|---|---|---|")
    C = {}
    for m in (0.8, 0.95):
        for opt in ("muon", "adam", "lion", "sgd", "sgdm"):
            for li in (0, 1):
                rows = [code(opt, li, m, s) for s in range(3)]
                C[m, opt, li] = rows
                print(f"| {m} | {opt} | {float(PAIR[opt][li]):g} | {J(rows, 'min', '.0e')} | {J(rows, 'end', '.2g')} | "
                      f"{sum(x['absorbed'] for x in rows)}/3 | {sum(x['recovered'] for x in rows)}/3 | {J(rows, 'maj', '.3f')} |")
    print("\n## Verifier (reference answer, 500 steps)\n")
    print("| m | Optimiser | lr | lowest \"Yes\" | \"Yes\" end | absorbed | recovered | balanced acc. end |")
    print("|---|---|---|---|---|---|---|---|")
    V = {}
    base = {"adam": "1e-06", "lion": "1e-06", "sgd": "0.0001", "sgdm": "1e-05"}
    for m in (0.9, 0.95):
        for opt, lr in [("muon", "1e-05"), ("muon", "3e-06")] + list(base.items()):
            rows = [ver(opt, lr, m, s) for s in range(3)]
            V[m, opt, lr] = rows
            print(f"| {m} | {opt} | {float(lr):g} | {J(rows, 'min', '.0e')} | {J(rows, 'end', '.2g')} | "
                  f"{sum(x['absorbed'] for x in rows)}/3 | {sum(x['recovered'] for x in rows)}/3 | {J(rows, 'bacc', '.2f')} |")

    print("\n## Predictions\n")
    res = []
    mu = [x for m in (0.8, 0.95) for li in (0, 1) for x in C[m, "muon", li]]
    res.append(verdict(1, sum(x["absorbed"] for x in mu) == 12, f"codes absorbed: {sum(x['absorbed'] for x in mu)}/12."))
    deeper = sum(C[0.95, "muon", li][s]["min"] < C[0.95, "adam", li][s]["min"] for li in (0, 1) for s in range(3))
    res.append(verdict(2, deeper >= 5, f"Muon's lowest minority below Adam's (paired): {deeper}/6."))
    shallower = sum(C[0.95, "muon", li][s]["min"] > C[0.95, "lion", li][s]["min"] for li in (0, 1) for s in range(3))
    res.append(verdict(3, shallower >= 5, f"Muon's lowest minority above Lion's (paired): {shallower}/6."))
    v95 = V[0.95, "muon", "1e-05"] + V[0.95, "muon", "3e-06"]
    res.append(verdict(4, sum(x["absorbed"] for x in v95) == 6, f"verifier m = 0.95 absorbed: {sum(x['absorbed'] for x in v95)}/6."))
    v90 = V[0.9, "muon", "1e-05"] + V[0.9, "muon", "3e-06"]
    res.append(verdict(5, sum(x["absorbed"] for x in v90) >= 4, f"verifier m = 0.9 absorbed: {sum(x['absorbed'] for x in v90)}/6 "
                       f"(Adam {sum(x['absorbed'] for x in V[0.9, 'adam', '1e-06'])}/3)."))
    rec = sum(x["recovered"] for x in mu + v95 + v90)
    res.append(verdict(6, rec == 0, f"Muon runs that recovered: {rec}/24."))
    print(f"\n**{sum(res)} of 6 hold.**")


if __name__ == "__main__":
    main()
