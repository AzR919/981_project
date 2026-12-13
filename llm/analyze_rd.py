"""Batch R and D (analysis/review/PREREG_RD.md): revival after a collapse, and prevent-or-delay over long runs.
Scores the twelve registered predictions and prints per-arm tables.
usage: python llm/analyze_rd.py ~/rlvr-data/rd > analysis/llm/rd.md"""
import glob
import gzip
import json
import os
import sys

ABS, REV = 1e-3, 0.5
C = "high_m0.95_grpo_adam1e-06"
V = "ver_m0.99_grpo_adam1e-06_ref"
R_CODES = {"control": "", "balance": "sw300-balance", "G64": "sw300-G64", "cw1": "sw300-cw1",
           "KL1 to switch": "sw300-kl1forwardkl-refswitch", "KL0.1 to start": "sw300-kl0.1forward",
           "KL1 to start": "sw300-kl1forward", "pass@4": "sw300-advrlookpassk4", "dose0.1": "sw300-dose0.1",
           "dose1": "sw300-dose1", "guided": "sw300-guided"}
R_VER = {"control": "", "balance": "sw100-balance", "cw1": "sw100-cw1", "KL1 to switch": "sw100-kl1forwardkl-refswitch",
         "pass@4": "sw100-advrlookpassk4", "KL1 to start": "sw100-kl1forward", "dose0.1": "sw100-dose0.1",
         "guided": "sw100-guided"}
D_CODES = {"fwd KL 0.03": "forward0.03", "fwd KL 0.1": "forward0.1", "pass@4": "rloo_k4", "warm 0.9": "warm0.9",
           "rev KL off@250": "reverse1_off250", "rev KL reset 250": "reverse1_reset250", "cw1": "cw1"}


def load(d):
    R = {}
    for f in glob.glob(os.path.join(os.path.expanduser(d), "*", "*.json.gz")):
        with gzip.open(f, "rt") as fh:
            r = json.load(fh)
        R[r["name"]] = r
    return R


def series(r, c):
    return {l["step"]: l["held"][str(c)]["mean"] for l in r["log"]}


def at(s, step):
    """Value at the last logged step <= step."""
    return s[max(k for k in s if k <= step)]


def bal_acc(r, step=None):
    l = r["log"][-1] if step is None else max((x for x in r["log"] if x["step"] <= step), key=lambda x: x["step"])
    return sum(1 - l["held"][c]["below_half"] for c in ("0", "1")) / 2


def rname(prefix, tag, T, s):
    return "_".join(x for x in (prefix, tag, f"T{T}", f"s{s}") if x)


def revival_table(R, prefix, arms, T, sw, title):
    print(f"\n### {title}\n")
    print("| Arm | minority at switch | minority min after | minority end | revived | first step ≥ 0.5 | majority end"
          + (" | balanced acc. end" if prefix == V else "") + " |")
    print("|---|---|---|---|---|---|---|" + ("---|" if prefix == V else ""))
    out = {}
    for arm, tag in arms.items():
        rows = []
        for s in range(3):
            r = R[rname(prefix, tag, T, s)]
            mi, ma = series(r, 1), series(r, 0)
            after = {k: v for k, v in mi.items() if k > sw}
            first = next((k for k in sorted(after) if after[k] >= REV), None)
            rows.append(dict(sw=at(mi, sw), mn=min(after.values()), end=mi[T], maj=ma[T], first=first,
                             bacc=bal_acc(r) if prefix == V else None))
        out[arm] = rows
        f = lambda k, fmt: ", ".join(fmt.format(x[k]) for x in rows)
        print(f"| {arm} | {f('sw', '{:.0e}')} | {f('mn', '{:.0e}')} | {f('end', '{:.2g}')} | "
              f"{sum(x['end'] >= REV for x in rows)}/3 | {', '.join(str(x['first']) if x['first'] else '-' for x in rows)} | "
              f"{f('maj', '{:.3f}')}" + (f" | {f('bacc', '{:.2f}')}" if prefix == V else "") + " |")
    return out


def outcome(mi, T, mark):
    end, mid = mi[T], at(mi, T // 2)
    if end >= REV and end >= mid - 0.05:
        return "prevented"
    if end < ABS and at(mi, mark) >= REV:
        return "delayed"
    if end < ABS:
        return "absorbed"
    return "other"


def prevent_table(R, runs, T, mark, title):
    print(f"\n### {title}\n")
    marks = [mark // 2, mark, T // 4, T // 2, 3 * T // 4, T]
    print("| Arm | seed | " + " | ".join(f"minority @{k}" for k in marks) + " | majority end | outcome |")
    print("|---|---|" + "---|" * len(marks) + "---|---|")
    out = {}
    for arm, name in runs.items():
        oc = []
        for s in range(3):
            r = R[name.format(s=s)]
            mi, ma = series(r, 1), series(r, 0)
            o = outcome(mi, T, mark)
            oc.append(o)
            print(f"| {arm} | {s} | " + " | ".join(f"{at(mi, k):.2g}" for k in marks) + f" | {ma[T]:.3f} | {o} |")
        out[arm] = oc
    return out


def verdict(i, ok, text):
    print(f"- **{i}. {'HOLDS' if ok else 'FAILS'}.** {text}")
    return ok


def main():
    R = load(sys.argv[1])
    print("# Batch R and D: results against PREREG_RD\n")
    print("Held-out minority mean success (codes: the minority code; verifier: \"Yes\", a correct solution). "
          "Three seeds per cell, listed in seed order.")
    rc = revival_table(R, C, R_CODES, 1500, 300, "R, codes (m = 0.95, switch after step 300, end 1,500)")
    rv = revival_table(R, V, R_VER, 600, 100, "R, verifier (reference answer, m = 0.99, switch after step 100, end 600)")
    dc = prevent_table(R, {a: f"{C}_{t}_T10000_s{{s}}" for a, t in D_CODES.items()}, 10000, 1000,
                       "D, codes (m = 0.95, 10,000 steps)")
    dv = prevent_table(R, {"m 0.9, plain": "ver_m0.9_grpo_adam1e-06_ref_T3000_s{s}",
                           "m 0.99, cw1": "ver_m0.99_grpo_adam1e-06_cw1_ref_T3000_s{s}"}, 3000, 500,
                       "D, verifier (reference answer, 3,000 steps)")

    absorbed = lambda rows: sum(x["end"] < ABS for x in rows)
    revived = lambda rows: sum(x["end"] >= REV for x in rows)
    print("\n## Predictions\n")
    res = []
    no_sig = ["control", "balance", "G64", "cw1", "KL1 to switch"]
    n = sum(absorbed(rc[a]) for a in no_sig)
    res.append(verdict(1, n == 15, f"no-signal arms absorbed at the end: {n}/15 "
                       f"({', '.join(f'{a} {absorbed(rc[a])}/3' for a in no_sig)})."))
    res.append(verdict(2, absorbed(rc["pass@4"]) == 3, f"pass@4 after the switch absorbed: {absorbed(rc['pass@4'])}/3."))
    sig = ["KL0.1 to start", "KL1 to start", "dose0.1", "dose1", "guided"]
    n = sum(revived(rc[a]) for a in sig)
    res.append(verdict(3, n == 15, f"gradient-at-zero arms revived: {n}/15 "
                       f"({', '.join(f'{a} {revived(rc[a])}/3' for a in sig)})."))
    fast = {a: sum(x["first"] is not None and x["first"] - 300 <= 200 for x in rc[a]) for a in ("guided", "dose1")}
    res.append(verdict(4, all(v == 3 for v in fast.values()),
                       f"reach 0.5 within 200 steps of the switch: guided {fast['guided']}/3, dose 1 {fast['dose1']}/3."))
    kl_cap = sum(x["maj"] < 0.95 for x in rc["KL1 to start"])
    keep = {a: sum(x["maj"] >= 0.95 for x in rc[a]) for a in ("guided", "dose0.1", "dose1")}
    res.append(verdict(5, kl_cap == 3 and all(v == 3 for v in keep.values()),
                       f"KL β 1 to start ends with the majority below 0.95 in {kl_cap}/3; majority ≥ 0.95 at the end: "
                       + ", ".join(f"{a} {v}/3" for a, v in keep.items()) + "."))
    nsv = ["control", "balance", "cw1", "KL1 to switch", "pass@4"]
    n = sum(absorbed(rv[a]) for a in nsv)
    res.append(verdict(6, n == 15, f"verifier no-signal arms absorbed: {n}/15 "
                       f"({', '.join(f'{a} {absorbed(rv[a])}/3' for a in nsv)})."))
    sv = ["KL1 to start", "dose0.1", "guided"]
    gb = sum(x["bacc"] >= 0.8 for x in rv["guided"])
    res.append(verdict(7, all(revived(rv[a]) >= 2 for a in sv) and gb >= 2,
                       f"verifier revived: {', '.join(f'{a} {revived(rv[a])}/3' for a in sv)}; guided balanced "
                       f"accuracy ≥ 0.8 in {gb}/3."))
    p = lambda oc: sum(o == "prevented" for o in oc)
    a8 = ["fwd KL 0.1", "pass@4", "rev KL reset 250"]
    res.append(verdict(8, all(p(dc[a]) == 3 for a in a8), "prevented: " + ", ".join(f"{a} {p(dc[a])}/3" for a in a8) + "."))
    a9 = ["fwd KL 0.03", "warm 0.9", "rev KL off@250"]
    res.append(verdict(9, all(p(dc[a]) >= 2 for a in a9), "prevented: " + ", ".join(
        f"{a} {p(dc[a])}/3 ({', '.join(dc[a])})" for a in a9) + "."))
    ab = sum(o in ("absorbed", "delayed") for o in dc["cw1"])
    res.append(verdict(10, ab >= 2, f"class weights on the codes absorbed at the end: {ab}/3 ({', '.join(dc['cw1'])})."))
    res.append(verdict(11, p(dv["m 0.9, plain"]) >= 2, f"verifier m 0.9 prevented at 3,000: {p(dv['m 0.9, plain'])}/3 "
                       f"({', '.join(dv['m 0.9, plain'])})."))
    res.append(verdict(12, p(dv["m 0.99, cw1"]) <= 1, f"verifier m 0.99 with cw1 prevented at 3,000: "
                       f"{p(dv['m 0.99, cw1'])}/3 ({', '.join(dv['m 0.99, cw1'])})."))
    print(f"\n**{sum(res)} of 12 hold.**")


if __name__ == "__main__":
    main()
