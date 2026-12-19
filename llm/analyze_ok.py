"""Suites O (optimisers) and K (knowledge dose), pre-registered in analysis/review/PREREG_OK.md (predictions 1-12;
13 is llm/analyze_k7.py). Adam's verifier baseline at m = 0.9 comes from N6.
usage: python llm/analyze_ok.py ~/rlvr-data/ok ~/rlvr-data/n6 > analysis/llm/ok.md"""
import glob
import gzip
import json
import os
import sys

ABS, REV = 1e-3, 0.5
OPTS = [("Adam", "adam", ""), ("SGD", "sgd", ""), ("SGD+momentum", "sgdm", ""), ("Adam eps 1e-3", "adam", "_eps0.001"),
        ("Lion", "lion", "")]
LRS = {"adam": ("1e-06", "3e-07"), "sgd": ("0.0001", "3e-05"), "sgdm": ("1e-05", "3e-06"), "lion": ("1e-06", "3e-07")}
VLR = {"sgd": "0.0001", "sgdm": "1e-05", "adam": "1e-06", "lion": "1e-06"}
WS = (0, 5, 10, 15, 20, 30, 40)
MS = (0.7, 0.8, 0.9, 0.95, 0.99)
BARS = {0.8: 0.65, 0.9: 0.78, 0.95: 0.86}


def load(*dirs):
    R = {}
    for d in dirs:
        for f in glob.glob(os.path.join(os.path.expanduser(d), "**", "*.json.gz"), recursive=True):
            with gzip.open(f, "rt") as fh:
                r = json.load(fh)
            R.setdefault(r["name"], r)      # earlier directories win (ok before n6)
    return R


def mino(r):
    return [l["held"]["1"]["mean"] for l in r["log"]]


def stats(r):
    s = mino(r)
    lo = min(s)
    return dict(start=s[0], min=lo, end=s[-1], absorbed=s[-1] < ABS, recovered=lo < ABS and s[-1] >= REV,
                maj=r["log"][-1]["held"]["0"]["mean"])


def J(rows, k, fmt):
    return ", ".join(format(x[k], fmt) for x in rows)


def N(rows, k):
    return sum(x[k] for x in rows)


def code_o(m, opt, eps, lr, s):
    return f"high_m{m:g}_grpo_{opt}{lr}{eps}_T3000_s{s}"


def ver_o(m, opt, eps, s):
    return f"ver_m{m:g}_grpo_{opt}{VLR[opt]}_ref{eps}_T500_s{s}"


def code_k(m, w, s):
    return f"high_m{m:g}_grpo_adam1e-06" + (f"_ws{w}" if w else "") + f"_s{s}"


def ver_k(m, w, s):
    return f"ver_m{m:g}_grpo_adam1e-06_ref" + (f"_ws{w}" if w else "") + f"_T500_s{s}"


def verdict(i, ok, text):
    print(f"- **{i}. {'HOLDS' if ok else 'FAILS'}.** {text}")
    return ok


def main():
    R = load(*sys.argv[1:])
    g = lambda n: stats(R[n])
    print("# Suites O and K: results against PREREG_OK\n")
    print("Held-out minority mean success. Absorbed: below 1e-3 at the end. Recovered: fell below 1e-3, ended at 0.5 or "
          "more. Three seeds per cell, in seed order.\n")

    # O, codes
    print("## O, codes (3,000 steps)\n")
    print("| m | Optimiser | lr | lowest minority | minority end | absorbed | recovered | majority end |")
    print("|---|---|---|---|---|---|---|---|")
    O = {}
    for m in (0.8, 0.95):
        for lab, opt, eps in OPTS:
            for li, lr in enumerate(LRS[opt]):
                rows = [g(code_o(m, opt, eps, lr, s)) for s in range(3)]
                O[m, lab, li] = rows
                print(f"| {m} | {lab} | {float(lr):g} | {J(rows, 'min', '.0e')} | "
                      f"{J(rows, 'end', '.2g')} | {N(rows, 'absorbed')}/3 | "
                      f"{N(rows, 'recovered')}/3 | {J(rows, 'maj', '.3f')} |")

    # O, verifier
    print("\n## O, verifier (reference answer, 500 steps; Adam at m = 0.9 from N6, at 0.95 from suite K, w = 0)\n")
    print("| m | Optimiser | lowest \"Yes\" | \"Yes\" end | absorbed | recovered | balanced acc. end |")
    print("|---|---|---|---|---|---|---|")
    VO = {}
    for m in (0.9, 0.95):
        for lab, opt, eps in OPTS:
            names = [(f"ver_m{m:g}_grpo_adam1e-06_ref_T500_s{s}") for s in range(3)] if lab == "Adam" else \
                [ver_o(m, opt, eps, s) for s in range(3)]
            rows = [g(n) for n in names]
            bacc = [sum(1 - R[n]["log"][-1]["held"][c]["below_half"] for c in "01") / 2 for n in names]
            VO[m, lab] = rows
            print(f"| {m} | {lab} | {J(rows, 'min', '.0e')} | {J(rows, 'end', '.2g')} | "
                  f"{N(rows, 'absorbed')}/3 | {N(rows, 'recovered')}/3 | "
                  f"{', '.join(f'{b:.2f}' for b in bacc)} |")

    # K, codes
    print("\n## K, codes (warm start of w balanced supervised steps, then GRPO Adam 1e-6 for 1,000 steps)\n")
    print("Each cell: absorbed seeds / 3, and the held-out minority after the warm start (the knowledge measure).\n")
    print("| m | " + " | ".join(f"w = {w}" for w in WS) + " | smallest w protecting 3/3 |")
    print("|---|" + "---|" * len(WS) + "---|")
    K, kn, first = {}, {}, {}
    for m in MS:
        cells = []
        for w in WS:
            rows = [g(code_k(m, w, s)) for s in range(3)]
            K[m, w] = rows
            kn[m, w] = [x["start"] for x in rows]
            cells.append(f"{N(rows, 'absorbed')}/3 ({J(rows, 'start', '.2f')})")
        first[m] = next((w for w in WS if not any(x["absorbed"] for x in K[m, w])), None)
        print(f"| {m} | " + " | ".join(cells) + f" | {first[m] if first[m] is not None else '>40'} |")

    # K, verifier
    print("\n## K, verifier (reference answer, warm start w steps, then GRPO 500 steps)\n")
    print("| m | w | \"Yes\" after warm start | \"Yes\" end | absorbed |")
    print("|---|---|---|---|---|")
    KV = {}
    for m in (0.95, 0.99):
        for w in (0, 5, 10, 20):
            rows = [g(ver_k(m, w, s)) for s in range(3)]
            KV[m, w] = rows
            print(f"| {m} | {w} | {J(rows, 'start', '.2f')} | {J(rows, 'end', '.2g')} | "
                  f"{N(rows, 'absorbed')}/3 |")

    print("\n## Predictions\n")
    res = []
    ab = lambda rows: sum(x["absorbed"] for x in rows)
    rec = lambda rows: sum(x["recovered"] for x in rows)
    n = sum(ab(O[0.95, lab, li]) for lab, _, _ in OPTS for li in (0, 1))
    res.append(verdict(1, n == 30, f"codes m = 0.95 absorbed: {n}/30 (" + ", ".join(
        f"{lab} {sum(ab(O[0.95, lab, li]) for li in (0, 1))}/6" for lab, _, _ in OPTS) + ")."))
    pairs = lambda lab, cmp: sum(cmp(O[0.95, lab, li][s]["min"], O[0.95, "Adam", li][s]["min"]) for li in (0, 1) for s in range(3))
    sg, sm, li_ = pairs("SGD", lambda a, b: a > b), pairs("SGD+momentum", lambda a, b: a < b), pairs("Lion", lambda a, b: a < b)
    res.append(verdict(2, sg >= 5 and sm >= 5 and li_ >= 5, f"lowest minority vs Adam (paired, 6): SGD shallower {sg}/6, "
                       f"momentum SGD deeper {sm}/6, Lion deeper {li_}/6."))
    n = sum(rec(O[m, lab, li]) for m in (0.8, 0.95) for lab in ("SGD", "SGD+momentum") for li in (0, 1))
    res.append(verdict(3, n == 0, f"SGD and momentum SGD runs that recovered: {n}/24."))
    a = sum(rec(O[0.8, lab, li]) for lab in ("Adam", "Lion") for li in (0, 1))
    b = sum(rec(O[0.8, lab, li]) for lab in ("SGD", "SGD+momentum") for li in (0, 1))
    res.append(verdict(4, a > b, f"recovered at m = 0.8: Adam + Lion {a}/12, SGD + momentum SGD {b}/12."))
    res.append(verdict(5, ab(VO[0.9, "SGD"]) >= 2, f"verifier m = 0.9, SGD absorbed {ab(VO[0.9, 'SGD'])}/3 "
                       f"(Adam {ab(VO[0.9, 'Adam'])}/3)."))
    four = ["SGD", "SGD+momentum", "Adam eps 1e-3", "Lion"]
    res.append(verdict(6, all(ab(VO[0.95, l]) >= 2 for l in four), "verifier m = 0.95 absorbed: " +
                       ", ".join(f"{l} {ab(VO[0.95, l])}/3" for l in four) + "."))
    n = sum(x["end"] >= REV for x in VO[0.9, "Lion"])
    res.append(verdict(7, n >= 2, f"verifier m = 0.9, Lion ends with \"Yes\" ≥ 0.5 in {n}/3."))

    viol = {m: sum(ab(K[m, WS[i + 1]]) > ab(K[m, WS[i]]) for i in range(len(WS) - 1)) for m in MS}
    res.append(verdict(8, all(v <= 1 for v in viol.values()), "increases in absorbed seeds along w: " +
                       ", ".join(f"m {m}: {v}" for m, v in viol.items()) + "."))
    fw = [first[m] if first[m] is not None else 99 for m in MS]
    res.append(verdict(9, all(fw[i] <= fw[i + 1] for i in range(len(fw) - 1)), "smallest protecting w over m: " +
                       ", ".join(f"{m}: {first[m] if first[m] is not None else '>40'}" for m in MS) + "."))
    tot = cor = 0
    for m, bar in BARS.items():
        for w in WS[1:]:
            for x in K[m, w]:
                tot += 1
                cor += (x["start"] >= bar) == (not x["absorbed"])
    res.append(verdict(10, cor >= 0.8 * tot, f"N5's bars classify {cor}/{tot} warm-started runs correctly "
                       f"({cor / tot:.0%})."))
    p = lambda rows: 3 - ab(rows)
    res.append(verdict(11, ab(KV[0.95, 0]) == 3 and p(KV[0.95, 20]) >= 2,
                       f"verifier m = 0.95: w = 0 absorbed {ab(KV[0.95, 0])}/3; w = 20 protected {p(KV[0.95, 20])}/3."))
    ok12 = [p(KV[0.99, w]) <= p(KV[0.95, w]) for w in (0, 5, 10, 20)]
    res.append(verdict(12, all(ok12), "protected at m = 0.99 vs 0.95 by w: " + ", ".join(
        f"w {w}: {p(KV[0.99, w])} vs {p(KV[0.95, w])}" for w in (0, 5, 10, 20)) + "."))
    print(f"\n**{sum(res)} of 12 hold** (prediction 13, the N4 re-analysis, holds: `k7.md`).")


if __name__ == "__main__":
    main()
