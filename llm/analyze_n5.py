"""N5 tables and the five registered predictions (analysis/review/PREREG_N5.md).

usage: python llm/analyze_n5.py ~/rlvr-data/n5 [out.md]
"""
import glob
import gzip
import json
import os
import sys

import numpy as np

ABS = 1e-3
WARMS = (0, 0.6, 0.7, 0.8, 0.9)
MS = (0.8, 0.9, 0.95)


def name(p0, m, s):
    return f"high_m{m:g}_grpo_adam1e-06" + (f"_warm{p0:g}" if p0 else "") + f"_s{s}"


def load(root):
    R = {}
    for f in glob.glob(os.path.join(os.path.expanduser(root), "*", "*.json.gz")):
        with gzip.open(f, "rt") as fh:
            r = json.load(fh)
        R[r["name"]] = r
    return R


def summary(r, m):
    log = r["log"]
    push = r.get("push") or {}
    out = {"min_start": log[0]["held"]["1"]["mean"], "min_end": log[-1]["held"]["1"]["mean"],
           "min_low": min(x["held"]["1"]["mean"] for x in log),
           "warm_steps": (r.get("warm") or {}).get("steps", 0)}
    for t in ("0", "25", "100"):
        p = push.get(t)
        if p is None:
            continue
        out[f"c{t}"] = p["c"]
        out[f"R{t}"] = p["R"][str(m)]
        out[f"dB{t}"] = p["sign_step"][str(m)]["dB"]
        out[f"pB{t}"] = p["base"]["1"]["mean_p"]
    out["absorbed"] = out["min_end"] < ABS
    return out


def main():
    root = sys.argv[1]
    R = load(root)
    lines = [f"# N5 tables ({len(R)} runs)", "",
             "Held-out minority mean success. Absorbed: below 1e-3 at step 1,000. c, R(m) in SGD geometry; dB = change "
             "in the minority's training success under a sign step on the mixed expected update at share m (Adam's "
             "first step). Measured at steps 0 (after the warm start), 25 and 100.", "",
             "| warm | m | seed | warm steps | minority start → lowest → end | absorbed | c0 | R0 | dB0 | c25 | dB25 | "
             "minority (train) at 25 | c100 | dB100 |", "|" + "---|" * 14]
    S = {}
    for p0 in WARMS:
        for m in MS:
            for s in range(3):
                r = R.get(name(p0, m, s))
                if r is None:
                    lines.append(f"| {p0 or 'none'} | {m} | {s} | missing |" + " |" * 10)
                    continue
                x = summary(r, m)
                S[(p0, m, s)] = x
                g = lambda k, f="{:.3g}": f.format(x[k]) if k in x else "–"
                lines.append(f"| {p0 or 'none'} | {m} | {s} | {x['warm_steps']} | {x['min_start']:.3f} → "
                             f"{x['min_low']:.2g} → {x['min_end']:.2g} | {'yes' if x['absorbed'] else 'no'} | "
                             f"{g('c0')} | {g('R0')} | {g('dB0')} | {g('c25')} | {g('dB25')} | {g('pB25')} | "
                             f"{g('c100')} | {g('dB100')} |")
    lines.append("")
    n = len(S)
    res = []
    # 1. replication
    none_abs = [S[(0, m, s)]["absorbed"] for m in MS for s in range(3) if (0, m, s) in S]
    w9_abs = [S[(0.9, m, s)]["absorbed"] for m in MS for s in range(3) if (0.9, m, s) in S]
    res.append(("1. No warm start absorbed in 9/9, warm 0.9 in 0/9",
                len(none_abs) == 9 and all(none_abs) and len(w9_abs) == 9 and not any(w9_abs),
                f"none {sum(none_abs)}/{len(none_abs)}, warm 0.9 {sum(w9_abs)}/{len(w9_abs)}"))
    # 2. dose
    ok, det = 0, []
    for m in MS:
        counts = [sum(S[(p0, m, s)]["absorbed"] for s in range(3) if (p0, m, s) in S) for p0 in WARMS]
        ok += all(a >= b for a, b in zip(counts, counts[1:]))
        det.append(f"m={m}: {counts}")
    res.append(("2. Absorbed count non-increasing in the warm level at each m", ok == 3, "; ".join(det)))
    # 3. R0 > 1
    r0 = [x for x in S.values() if "R0" in x]
    big = sum(x["R0"] > 1 for x in r0)
    prot = [x for x in r0 if not x["absorbed"]]
    big_prot = sum(x["R0"] > 1 for x in prot)
    med = []
    c_ok = True
    for m in MS:
        a = np.median([S[(0.7, m, s)]["c0"] for s in range(3) if (0.7, m, s) in S] or [np.nan])
        b = np.median([S[(0, m, s)]["c0"] for s in range(3) if (0, m, s) in S] or [np.nan])
        med.append(f"m={m}: warm 0.7 {a:.2f} vs none {b:.2f}")
        c_ok &= bool(a > b)
    res.append(("3. R0 > 1 in ≥ 40/45 incl. ≥ 8 protected runs (if ≥ 8); median c0 warm 0.7 > none at each m",
                big >= 40 and (big_prot >= 8 if len(prot) >= 8 else True) and c_ok,
                f"R0 > 1 in {big}/{len(r0)}; protected runs {len(prot)}, of which R0 > 1 in {big_prot}; " + "; ".join(med)))
    # 4. dB0 < 0
    d0 = [x for x in S.values() if "dB0" in x]
    neg = sum(x["dB0"] < 0 for x in d0)
    res.append(("4. dB0 < 0 in ≥ 40/45", neg >= 40, f"{neg}/{len(d0)}"))
    # 5. dB25 classifies
    d25 = [x for x in S.values() if "dB25" in x]
    right = sum((x["dB25"] < 0) == x["absorbed"] for x in d25)
    res.append(("5. dB25 < 0 ⇔ absorbed in ≥ 38/45", right >= 38, f"{right}/{len(d25)}"))
    # exploratory: other classifiers
    expl = []
    for k in ("R0", "R25", "R100"):
        v = [x for x in S.values() if k in x]
        expl.append(f"{k} > 1 ⇔ absorbed: {sum((x[k] > 1) == x['absorbed'] for x in v)}/{len(v)}")
    v = [x for x in S.values() if "dB100" in x]
    expl.append(f"dB100 < 0 ⇔ absorbed: {sum((x['dB100'] < 0) == x['absorbed'] for x in v)}/{len(v)}")
    # Distinct runs: the warm start checks its level every 5 steps, so different p0 can stop at the same step and give
    # the same model (same seed and m): those runs are exact copies. Score once per distinct run.
    groups = {}
    for (p0, m, s), x in S.items():
        groups.setdefault((m, s, x["warm_steps"]), []).append((p0, x))
    D = [v[0][1] | {"p0s": [p for p, _ in v], "m": k[0], "s": k[1]} for k, v in groups.items()]
    prot = [x for x in D if not x["absorbed"]]
    expl.append(f"distinct runs {len(D)} ({n - len(D)} exact copies), absorbed {sum(x['absorbed'] for x in D)}")
    expl.append(f"distinct: R0 > 1 in {sum(x['R0'] > 1 for x in D)}/{len(D)} (protected {len(prot)}, R0 > 1 in "
                f"{sum(x['R0'] > 1 for x in prot)}); dB0 < 0 in {sum(x['dB0'] < 0 for x in D)}; dB25 classifies "
                f"{sum((x['dB25'] < 0) == x['absorbed'] for x in D)}/{len(D)}")
    settled = sum(not (1e-3 < x["pB25"] < 0.9) for x in D)
    expl.append(f"training minority at step 25 already below 1e-3 or above 0.9 in {settled}/{len(D)} distinct runs")
    for m in MS:
        w = sorted([x for x in D if x["m"] == m and x["warm_steps"] > 0], key=lambda x: x["min_start"])
        best = max((sum((x["min_start"] >= t) != x["absorbed"] for x in w), t) for t in [x["min_start"] for x in w])
        expl.append(f"m={m}: held-out minority after the warm start ≥ {best[1]:.3f} ⇔ protected classifies "
                    f"{best[0]}/{len(w)} warm-started distinct runs; " + ", ".join(
                        f"{x['min_start']:.2f}{'A' if x['absorbed'] else 'P'}" for x in w))
    rec = [x for x in D if x["min_low"] < ABS and not x["absorbed"]]
    expl.append("fell below 1e-3 and recovered: " + (", ".join(f"m={x['m']} s={x['s']} warm {x['p0s']} lowest "
                                                             f"{x['min_low']:.1e}" for x in rec) or "none"))
    lines.append("## Predictions\n")
    for text, held, detail in res:
        lines.append(f"- **{text}: {'HOLDS' if held else 'FAILS'}.** {detail}")
    lines += ["", "## Exploratory classifiers (not registered)", ""] + [f"- {e}" for e in expl]
    out = "\n".join(lines) + "\n"
    print(out)
    if len(sys.argv) > 2:
        with open(sys.argv[2], "w") as f:
            f.write(out)


if __name__ == "__main__":
    main()
