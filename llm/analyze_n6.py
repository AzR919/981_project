"""N6 tables and the nine registered predictions (analysis/review/PREREG_N6.md).

usage: python llm/analyze_n6.py ~/rlvr-data/n6 [out.md]
Class 0 = "No" (wrong solution, the majority), class 1 = "Yes" (correct solution, the minority).
"""
import glob
import gzip
import json
import os
import sys

import numpy as np

ABS = 1e-3


def name(m, rule, cw=0, ref=False, s=0):
    return (f"ver_m{m:g}_{rule}_adam1e-06" + (f"_cw{cw:g}" if cw else "") + ("_ref" if ref else "")
            + f"_T500_s{s}")


def load(root):
    R = {}
    for f in glob.glob(os.path.join(os.path.expanduser(root), "*", "*.json.gz")):
        with gzip.open(f, "rt") as fh:
            r = json.load(fh)
        R[r["name"]] = r
    return R


def summ(r):
    log = r["log"]
    pp = r["per_prompt"]
    cls = np.array(pp["train_cls"])
    p0, p1 = np.exp(pp["train_logp_start"]), np.exp(pp["train_logp_end"])
    hc = np.array(pp["held_cls"])
    h1 = np.exp(pp["held_logp_end"])
    yes = cls == 1
    x = {"no_start": log[0]["held"]["0"]["mean"], "no_end": log[-1]["held"]["0"]["mean"],
         "yes_start": log[0]["held"]["1"]["mean"], "yes_end": log[-1]["held"]["1"]["mean"],
         "yes_low": min(l["held"]["1"]["mean"] for l in log),
         "bal_acc": float(np.mean([np.mean(h1[hc == c] > 0.5) for c in (0, 1)])),
         "train_yes_end": float(p1[yes].mean()) if yes.any() else float("nan"),
         "stuck": float(np.mean(p1[yes & (p0 >= 0.1)] < 0.01)) if (yes & (p0 >= 0.1)).any() else float("nan"),
         "n_yes": int(yes.sum())}
    x["absorbed"] = x["yes_end"] < ABS
    push = r.get("push") or {}
    if "0" in push:
        x["c0"] = push["0"]["c"]
    return x


def main():
    root = sys.argv[1]
    R = load(root)
    cells = [("no reference", False, "grpo", 0, m) for m in (0.5, 0.9)]
    cells += [("no reference", False, "sft", 0, 0.9), ("no reference", False, "grpo", 0.5, 0.9),
              ("no reference", False, "grpo", 1, 0.9)]
    cells += [("reference", True, "grpo", 0, m) for m in (0.5, 0.8, 0.9, 0.95, 0.99)]
    cells += [("reference", True, "sft", 0, m) for m in (0.95, 0.99)]
    cells += [("reference", True, "grpo", 0.5, m) for m in (0.95, 0.99)]
    cells += [("reference", True, "grpo", 1, 0.99)]
    arm = lambda rule, cw: {"grpo": "GRPO", "sft": "supervised"}[rule] + (f", weights α = {cw:g}" if cw else "")
    L = [f"# N6 tables ({len(R)} runs)", "",
         "Held-out success per class on 200 wrong and 200 correct solutions to test problems: \"No\" on wrong, \"Yes\" on "
         "correct (the minority). Balanced accuracy: mean over the two classes of the share above 0.5. Stuck: share of "
         "training \"Yes\" items that started at 0.1 or more and end below 0.01. 500 steps.", "",
         "| prompt | arm | m | seed | \"No\" start → end | \"Yes\" start → lowest → end | balanced acc. end | "
         "train \"Yes\" end | stuck | c at start |", "|" + "---|" * 10]
    S = {}
    for v, ref, rule, cw, m in cells:
        for s in range(3):
            r = R.get(name(m, rule, cw, ref, s))
            if r is None:
                L.append(f"| {v} | {arm(rule, cw)} | {m} | {s} | missing |" + " |" * 5)
                continue
            x = summ(r)
            S[(ref, rule, cw, m, s)] = x
            L.append(f"| {v} | {arm(rule, cw)} | {m} | {s} | {x['no_start']:.2f} → {x['no_end']:.3g} | "
                     f"{x['yes_start']:.2f} → {x['yes_low']:.2g} → {x['yes_end']:.3g} | {x['bal_acc']:.2f} | "
                     f"{x['train_yes_end']:.3g} | {x['stuck']:.2f} | "
                     + (f"{x['c0']:.2f}" if "c0" in x else "–") + " |")
    L.append("")
    g = lambda ref, rule, cw, m: [S[(ref, rule, cw, m, s)] for s in range(3) if (ref, rule, cw, m, s) in S]
    P = []
    a = g(False, "grpo", 0, 0.9)
    P.append(("1. No reference, GRPO m = 0.9 absorbs \"Yes\" in 3/3", len(a) == 3 and all(x["absorbed"] for x in a),
              ", ".join(f"{x['yes_end']:.2g}" for x in a)))
    a = g(False, "grpo", 0, 0.5)
    P.append(("2. No reference, GRPO m = 0.5 absorbs neither class in 3/3",
              len(a) == 3 and all(x["yes_end"] >= ABS and x["no_end"] >= ABS for x in a),
              ", ".join(f"No {x['no_end']:.2g} / Yes {x['yes_end']:.2g}" for x in a)))
    a = g(False, "sft", 0, 0.9)
    P.append(("3. No reference, supervised m = 0.9 keeps \"Yes\" above 0.05 in 3/3",
              len(a) == 3 and all(x["yes_end"] > 0.05 for x in a), ", ".join(f"{x['yes_end']:.3g}" for x in a)))
    a1, a5 = g(False, "grpo", 1, 0.9), g(False, "grpo", 0.5, 0.9)
    P.append(("4. No reference, α = 1 keeps \"Yes\" > 0.05 in 3/3; α = 0.5 absorbs it in ≥ 2/3",
              len(a1) == 3 and all(x["yes_end"] > 0.05 for x in a1) and sum(x["absorbed"] for x in a5) >= 2,
              "α = 1: " + ", ".join(f"{x['yes_end']:.3g}" for x in a1) + "; α = 0.5: "
              + ", ".join(f"{x['yes_end']:.2g}" for x in a5)))
    a = g(True, "grpo", 0, 0.9)
    P.append(("5. Reference, GRPO m = 0.9: \"Yes\" at step 500 ≥ start − 0.02 in 3/3",
              len(a) == 3 and all(x["yes_end"] >= x["yes_start"] - 0.02 for x in a),
              ", ".join(f"{x['yes_start']:.2f} → {x['yes_end']:.3g}" for x in a)))
    means = [np.mean([x["yes_end"] for x in g(True, "grpo", 0, m)]) for m in (0.5, 0.8, 0.9, 0.95, 0.99)]
    viol = [(b - a_) for a_, b in zip(means, means[1:]) if b > a_]
    a99 = g(True, "grpo", 0, 0.99)
    P.append(("6. Reference, GRPO: seed-mean \"Yes\" non-increasing in m (one rise ≤ 0.02 allowed); m = 0.99 below "
              "start in ≥ 2/3",
              (len(viol) == 0 or (len(viol) == 1 and viol[0] <= 0.02))
              and sum(x["yes_end"] < x["yes_start"] for x in a99) >= 2,
              "means " + ", ".join(f"{v:.3g}" for v in means) + "; m = 0.99: "
              + ", ".join(f"{x['yes_start']:.2f} → {x['yes_end']:.3g}" for x in a99)))
    sf = g(True, "sft", 0, 0.99)
    pairs = list(zip(a99, sf))
    P.append(("7. Reference, m = 0.99: GRPO's \"Yes\" below supervised in ≥ 2/3",
              sum(x["yes_end"] < y["yes_end"] for x, y in pairs) >= 2,
              ", ".join(f"GRPO {x['yes_end']:.3g} vs supervised {y['yes_end']:.3g}" for x, y in pairs)))
    P.append(("8. Reference, m = 0.99: stuck share higher under GRPO than supervised in 3/3",
              len(pairs) == 3 and all(x["stuck"] > y["stuck"] for x, y in pairs),
              ", ".join(f"GRPO {x['stuck']:.2f} vs supervised {y['stuck']:.2f}" for x, y in pairs)))
    c1 = g(True, "grpo", 1, 0.99)
    pairs = list(zip(c1, a99))
    P.append(("9. Reference, m = 0.99: α = 1 ends ≥ 0.1 above plain GRPO in 3/3",
              len(pairs) == 3 and all(x["yes_end"] >= y["yes_end"] + 0.1 for x, y in pairs),
              ", ".join(f"α = 1 {x['yes_end']:.3g} vs GRPO {y['yes_end']:.3g}" for x, y in pairs)))
    L.append("## Predictions\n")
    for t, h, d in P:
        L.append(f"- **{t}: {'HOLDS' if h else 'FAILS'}.** {d}")
    out = "\n".join(L) + "\n"
    print(out)
    if len(sys.argv) > 2:
        with open(sys.argv[2], "w") as f:
            f.write(out)


if __name__ == "__main__":
    main()
