"""G1 (multiple choice: prevention, revival, baselines), G2 (prior-corrected accuracy) and G4 (late collapse, 9 seeds),
scored against analysis/review/PREREG_G.md.
usage: python llm/analyze_g.py ~/rlvr-data/g ~/rlvr-data/n4 ~/rlvr-data/rd > analysis/llm/g.md"""
import glob
import gzip
import json
import math
import os
import sys

import numpy as np


def load(d):
    R = {}
    for f in glob.glob(os.path.join(os.path.expanduser(d), "**", "*.json.gz"), recursive=True):
        with gzip.open(f, "rt") as fh:
            r = json.load(fh)
        R[r["name"]] = r
    return R


def arm(r):
    """Short arm label from the run's config."""
    c = r["config"]
    if c.get("switch_at"):
        return "revive:" + (c.get("switch") or "").replace("--", "").strip()
    if c.get("rule") == "sft":
        return "supervised"
    parts = []
    if c.get("sft_dose"):
        parts.append(f"dose {c['sft_dose']:g}")
    if c.get("guided"):
        parts.append("guided")
    if c.get("kl_beta"):
        parts.append(f"fwd KL {c['kl_beta']:g}")
    if c.get("class_weight"):
        parts.append(f"cw {c['class_weight']:g}")
    if c.get("adv") == "rloo_k":
        parts.append(f"pass@{c['passk']}")
    if c.get("steps") == 1500:
        return "revive:control"
    return ", ".join(parts) or "GRPO"


def mcq_stats(r):
    held = r["log"][-1]["held"]
    mi = [held[k] for k in ("1", "2", "3")]
    H = sum(x["n"] * x["mean"] for x in mi) / sum(x["n"] for x in mi)
    pp = r["per_prompt"]
    cls = np.array(pp["train_cls"])
    end = np.exp(np.array(pp["train_logp_end"]))
    return dict(H=H, M=held["0"]["mean"], S=float((end[cls > 0] < 0.01).mean()))


def corrected(r):
    """Raw and letter-bias-corrected argmax accuracy on minority test presentations (answer B-D)."""
    L = np.array(r["per_prompt"]["held_logp_all_end"])
    y = np.array(r["per_prompt"]["held_cls"])
    raw = (L.argmax(1) == y)[y > 0].mean()
    cor = ((L - L.mean(0)).argmax(1) == y)[y > 0].mean()
    return raw, cor


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0, c - h), min(1, c + h)


def late(r, mark):
    s = [(l["step"], l["held"]["1"]["mean"]) for l in r["log"]]
    at = lambda t: [v for k, v in s if k <= t][-1]
    delayed = at(mark) >= 0.5 and s[-1][1] < 1e-3
    abrupt, when = None, None
    if delayed:
        for (k0, v0), (k1, v1) in zip(s, s[1:]):
            if v0 >= 0.5 and v1 < 1e-3:
                abrupt, when = k1 - k0 <= 100, (k0, k1)
            elif v0 >= 0.5 and v1 < 0.5:
                abrupt, when = False, (k0, k1)
    return delayed, abrupt, when


def verdict(i, ok, text):
    print(f"- **{i}. {'HOLDS' if ok else 'FAILS'}.** {text}")
    return ok


def main():
    G, N4, RD = (load(d) for d in sys.argv[1:4])
    mcq = {}
    for r in G.values():
        if r["config"]["task"] == "mcq":
            mcq.setdefault((r["config"]["m"], arm(r)), {})[r["config"]["seed"]] = r
    print("# G: multiple-choice prevention and revival, prior-corrected accuracy, late collapse\n")
    print("H = held-out minority success, S = share of minority training questions stuck below 0.01, M = held-out "
          "majority success; end of run, seeds 0, 1, 2.\n")
    print("| m | Arm | H | S | M |")
    print("|---|---|---|---|---|")
    st = {}
    order = ["GRPO", "supervised", "fwd KL 0.03", "dose 0.1", "guided", "fwd KL 0.1", "fwd KL 1", "cw 1", "pass@4",
             "revive:control", "revive:guided", "revive:sft-dose 0.1", "revive:kl-beta 0.1 kl-dir forward"]
    for (m, a) in sorted(mcq, key=lambda k: (-k[0], order.index(k[1]) if k[1] in order else 99)):
        rows = [mcq_stats(mcq[m, a][s]) for s in sorted(mcq[m, a])]
        st[m, a] = rows
        f = lambda k: ", ".join(f"{x[k]:.2f}" for x in rows)
        print(f"| {m} | {a} | {f('H')} | {f('S')} | {f('M')} |")

    n4 = {"GRPO": "mcq_m0.9_grpo_adam1e-06_K4_s{s}", "supervised": "mcq_m0.9_sft_adam1e-06_K4_s{s}",
          "fwd KL 0.03": "mcq_m0.9_grpo_adam1e-06_K4_forward0.03_s{s}"}
    print("\n## G2: prior-corrected accuracy on minority test presentations, m = 0.9\n")
    print("| Arm | raw accuracy | corrected accuracy |")
    print("|---|---|---|")
    acc = {}
    for a in ("GRPO", "supervised", "fwd KL 0.03"):
        acc[a] = [corrected(mcq[0.9, a][s]) for s in range(3)]
        print(f"| {a} | {', '.join(f'{x[0]:.2f}' for x in acc[a])} | {', '.join(f'{x[1]:.2f}' for x in acc[a])} |")
    L0 = np.array(mcq[0.9, "GRPO"][0]["per_prompt"]["held_logp_all_start"])
    y0 = np.array(mcq[0.9, "GRPO"][0]["per_prompt"]["held_cls"])
    print(f"\nStart (base model): raw {(L0.argmax(1) == y0)[y0 > 0].mean():.2f}, "
          f"corrected {((L0 - L0.mean(0)).argmax(1) == y0)[y0 > 0].mean():.2f}.")

    print("\n## G4: late collapse, seeds 0-8\n")
    print("| Arm | seed | delayed | abrupt | fall between steps |")
    print("|---|---|---|---|---|")
    g4 = {}
    for lab, pat, mark in (("codes, reverse KL off at 250", "high_m0.95_grpo_adam1e-06_reverse1_off250_T10000_s{s}", 1000),
                           ("verifier m 0.9, plain", "ver_m0.9_grpo_adam1e-06_ref_T3000_s{s}", 500)):
        g4[lab] = []
        for s in range(9):
            r = (RD if s < 3 else G)[pat.format(s=s)]
            d, ab, when = late(r, mark)
            g4[lab].append((s, d, ab))
            print(f"| {lab} | {s} | {'yes' if d else 'no'} | {'' if ab is None else ('yes' if ab else 'no')} | "
                  f"{'' if when is None else f'{when[0]}-{when[1]}'} |")

    print("\n## Predictions\n")
    res = []
    diffs = [abs(mcq_stats(mcq[0.9, a][s])["H"] - mcq_stats(N4[n4[a].format(s=s)])["H"]) for a in n4 for s in range(3)]
    res.append(verdict(1, sum(d <= 0.02 for d in diffs) == 9, f"H matches N4 within 0.02 in {sum(d <= 0.02 for d in diffs)}/9 "
                       f"(largest difference {max(diffs):.3f})."))
    g = st[0.9, "GRPO"]
    ok2 = {a: sum(x["S"] <= 0.05 and x["M"] >= g[i]["M"] - 0.02 for i, x in enumerate(st[0.9, a])) for a in ("dose 0.1", "guided")}
    res.append(verdict(2, all(v == 3 for v in ok2.values()), "S ≤ 0.05 and M within 0.02 of GRPO: " +
                       ", ".join(f"{a} {v}/3" for a, v in ok2.items()) + "."))
    ok3 = {a: (sum(x["H"] >= 0.41 for x in st[0.9, a]), sum(x["H"] < 0.55 for x in st[0.9, a])) for a in ("dose 0.1", "guided")}
    res.append(verdict(3, all(u >= 2 and v == 3 for u, v in ok3.values()), "H ≥ 0.41 / H < 0.55: " +
                       ", ".join(f"{a} {u}/3, {v}/3" for a, (u, v) in ok3.items()) + "."))
    cw = st[0.9, "cw 1"]
    res.append(verdict(4, sum(x["H"] >= 0.45 for x in cw) == 3 and sum(x["S"] <= 0.10 for x in cw) == 3,
                       f"class weights: H ≥ 0.45 in {sum(x['H'] >= 0.45 for x in cw)}/3, S ≤ 0.10 in {sum(x['S'] <= 0.10 for x in cw)}/3."))
    k1 = st[0.9, "fwd KL 1"]
    res.append(verdict(5, sum(x["H"] >= 0.5 for x in k1) == 3 and sum(x["M"] <= 0.9 for x in k1) == 3,
                       f"forward KL 1: H ≥ 0.50 in {sum(x['H'] >= 0.5 for x in k1)}/3, M ≤ 0.90 in {sum(x['M'] <= 0.9 for x in k1)}/3."))
    k01 = st[0.9, "fwd KL 0.1"]
    res.append(verdict(6, sum(x["S"] <= 0.10 for x in k01) == 3, f"forward KL 0.1: S ≤ 0.10 in {sum(x['S'] <= 0.10 for x in k01)}/3."))
    pk = st[0.9, "pass@4"]
    res.append(verdict(7, sum(pk[i]["S"] < g[i]["S"] for i in range(3)) == 3,
                       f"pass@4: S below GRPO's (paired) in {sum(pk[i]['S'] < g[i]['S'] for i in range(3))}/3."))
    n8 = sum(x["S"] <= 0.05 for a in ("dose 0.1", "guided", "cw 1") for x in st[0.7, a])
    res.append(verdict(8, n8 == 9, f"m = 0.7, S ≤ 0.05: {n8}/9 (" + ", ".join(
        f"{a} {sum(x['S'] <= 0.05 for x in st[0.7, a])}/3" for a in ("dose 0.1", "guided", "cw 1")) + ")."))
    c = st[0.9, "revive:control"]
    res.append(verdict(9, sum(x["S"] >= 0.4 for x in c) == 3, f"revival control: S ≥ 0.40 in {sum(x['S'] >= 0.4 for x in c)}/3."))
    rv = {a: sum(x["S"] <= 0.05 for x in st[0.9, a]) for a in ("revive:guided", "revive:sft-dose 0.1")}
    res.append(verdict(10, all(v == 3 for v in rv.values()), "after the switch, S ≤ 0.05: " +
                       ", ".join(f"{a[7:]} {v}/3" for a, v in rv.items()) + "."))
    kr = st[0.9, "revive:kl-beta 0.1 kl-dir forward"]
    res.append(verdict(11, sum(x["S"] <= 0.15 for x in kr) >= 2, f"after the switch to KL 0.1, S ≤ 0.15 in "
                       f"{sum(x['S'] <= 0.15 for x in kr)}/3."))
    gap_c = [acc["supervised"][s][1] - acc["GRPO"][s][1] for s in range(3)]
    gap_r = [acc["supervised"][s][0] - acc["GRPO"][s][0] for s in range(3)]
    res.append(verdict(12, all(x > 0 for x in gap_c) and all(gap_c[s] < gap_r[s] for s in range(3)),
                       "supervised minus GRPO, raw: " + ", ".join(f"{x:+.2f}" for x in gap_r) + "; corrected: " +
                       ", ".join(f"{x:+.2f}" for x in gap_c) + "."))
    new = {lab: sum(d for s, d, _ in v if s >= 3) for lab, v in g4.items()}
    res.append(verdict(13, all(x >= 1 for x in new.values()), "delayed among the 6 new seeds: " +
                       ", ".join(f"{lab} {x}/6" for lab, x in new.items()) + "."))
    dl = [(lab, s, ab) for lab, v in g4.items() for s, d, ab in v if d]
    res.append(verdict(14, all(ab for _, _, ab in dl), f"abrupt among delayed runs: {sum(bool(ab) for _, _, ab in dl)}/{len(dl)}."))
    for lab, v in g4.items():
        k = sum(d for _, d, _ in v)
        lo, hi = wilson(k, 9)
        print(f"  - {lab}: delayed {k}/9, Wilson 95% interval {lo:.2f}-{hi:.2f}.")
    print(f"\n**{sum(res)} of 14 hold.**")


if __name__ == "__main__":
    main()
