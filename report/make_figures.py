"""Figures 1-3 of the report, from the raw result files.

usage:  python make_figures.py [--refresh]

Self-contained: reads ~/rlvr-data (raw json.gz files) and, for the Figure 2 cross-check only,
~/rlvr-vermillion/analysis/theory/minimal_example/regimes.csv. Writes figures/fig{1,2,3}.{pdf,png}
next to this script and prints every number a caption may need (run counts, arm-to-group mapping,
end values, the Figure 2 comparison).

Fig. 1 (a) toy test A1 (batch v3o): share of minority TRAINING prompts absorbed vs majority share,
          softmax-linear policy, SGD; median over 20 tasks with min-max band; supervised arm.
       (b) grader with reference (tag n6): held-out mean P(" Yes") on correct solutions vs step.
Fig. 2 two-prompt model, exact expected flow, GRPO (std-normalised, G = 8, eps = 1e-5), m = 0.9.
Fig. 3 revival after a collapse (tag rd): (a) codes, m = 0.95, switch at 300; (b) grader, m = 0.99, switch at 100.

Definitions (as in the verification scripts verify_toy/a1.py, a1_analyze.py, twoprompt.py, verify_fixes/dump.py):
- A1 "absorbed": a training prompt with start success >= 1e-2 whose success stays below 1e-3 over the last
  20% of steps (tail_max < 1e-3). Rate = absorbed minority prompts / all minority prompts (class != 0).
  Per cell (arch, correlation, optimiser, update) the step sizes kept are those whose median share of absorbed
  prompts at balance (m = 1/3) is <= 0.02; a task's rate at each m is the mean over the kept step sizes.
- LLM runs: held-out minority probability = log[i]["held"]["1"]["mean"].
"""

import argparse
import glob
import gzip
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool

import numpy as np
from scipy.integrate import solve_ivp

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

# ------------------------------------------------------------------ paths
DATA = os.path.expanduser("~/rlvr-data")
V3O = os.path.join(DATA, "v3o")                      # toy batch, test A1 in */results/v3_a1/
V3O_LABELS = os.path.join(V3O, "cache", "labels.npz")
N6 = os.path.join(DATA, "n6")
RD = os.path.join(DATA, "rd")
REGIMES = os.path.expanduser("~/rlvr-vermillion/analysis/theory/minimal_example/regimes.csv")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figures")
CACHE = os.path.join(os.path.expanduser("~"), ".cache", "rlvr_report_figs", "a1_summary.json")   # speeds reruns only

# ------------------------------------------------------------------ style
OI = dict(black="#000000", orange="#E69F00", sky="#56B4E9", green="#009E73", yellow="#F0E442",
          blue="#0072B2", vermillion="#D55E00", purple="#CC79A7", grey="#7F7F7F")
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom", "mathtext.rm": "sans", "mathtext.it": "sans:italic", "mathtext.sf": "sans",
    "axes.unicode_minus": True,
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
    "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.dpi": 300, "figure.dpi": 150,
})


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"wrote {OUT}/{name}.pdf and .png")


def panel_letter(ax, s):
    ax.text(-0.16, 1.02, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")


def load(path):
    with gzip.open(path, "rt") as f:
        return json.load(f)


# ================================================================== Figure 1 (a): toy A1
_LABELS = {}


def _init(labels):
    _LABELS.update(labels)


def _a1_row(path):
    d = load(path)
    c = d["config"]
    key = (c["K"], float(c["rho"]), round(c["majority"], 6), c["task_seed"])
    minor = _LABELS[key] != 0
    p0 = np.asarray(d["p_init"])
    tail = np.asarray(d["tail_max"])
    elig = p0 >= 1e-2
    absorbed = (tail < 1e-3) & elig
    return dict(path=path, arch=c["arch"], rho=float(c["rho"]), m=round(c["majority"], 3), ts=c["task_seed"],
                opt=c["optimizer"], update=c["update"], eta=float(c["eta"]), steps=c["steps"],
                persist=float(absorbed[elig].mean()) if elig.any() else float("nan"),
                n_minor=int(minor.sum()), n_minor_abs=int((absorbed & minor).sum()))


def a1_rows(refresh):
    paths = sorted(glob.glob(os.path.join(V3O, "*", "results", "v3_a1", "*.json.gz")))
    if not refresh and os.path.exists(CACHE):
        rows = json.load(open(CACHE))
        if sorted(r["path"] for r in rows) == paths:
            return rows, len(paths)
    z = np.load(V3O_LABELS, allow_pickle=True)
    labels = {(int(k[0]), float(k[1]), round(float(k[2]), 6), int(k[3])): np.asarray(cl)
              for k, cl in zip(z["keys"], z["cls"])}
    with Pool(8, initializer=_init, initargs=(labels,)) as p:
        rows = p.map(_a1_row, paths, chunksize=40)
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    json.dump(rows, open(CACHE, "w"))
    return rows, len(paths)


def a1_cells(rows):
    """Per cell: m -> array of 20 task rates (mean over the kept step sizes)."""
    M = [0.333, 0.5, 0.7, 0.9]
    out = {}
    for rho in (0.5, 0.9):
        for upd in ("sampled", "expected_full"):
            g = [r for r in rows if r["arch"] == "linear" and r["opt"] == "sgd" and r["update"] == upd
                 and r["rho"] == rho]
            etas = sorted({r["eta"] for r in g})
            keep = [e for e in etas if np.median([r["persist"] for r in g if r["eta"] == e and r["m"] == 0.333]) <= 0.02]
            per = defaultdict(list)
            dup = Counter((r["ts"], r["m"], r["eta"]) for r in g)
            assert max(dup.values()) == 1, f"duplicate runs in cell {rho} {upd}"
            for r in g:
                if r["eta"] in keep:
                    per[(r["ts"], r["m"])].append(r["n_minor_abs"] / r["n_minor"])
            tasks = sorted({r["ts"] for r in g})
            rates = {m: np.array([np.mean(per[(t, m)]) for t in tasks]) for m in M}
            n_runs = sum(len(v) for v in per.values())
            out[(rho, upd)] = dict(rates=rates, etas=keep, all_etas=etas, tasks=tasks, n_runs=len(g), n_kept=n_runs)
    sup = [r for r in rows if r["update"] == "supervised" and r["arch"] == "linear"]
    sup_rates = {m: np.array([r["n_minor_abs"] / r["n_minor"] for r in sup if r["m"] == m]) for m in M}
    return out, sup, sup_rates


def fig1a(ax, rows):
    cells, sup, sup_rates = a1_cells(rows)
    M = [0.333, 0.5, 0.7, 0.9]
    x = np.array([1 / 3, 0.5, 0.7, 0.9])
    style = {(0.5, "sampled"): (OI["sky"], "o", "corr. 0.5, sampled"),
             (0.5, "expected_full"): (OI["blue"], "s", "corr. 0.5, exact"),
             (0.9, "sampled"): (OI["orange"], "o", "corr. 0.9, sampled"),
             (0.9, "expected_full"): (OI["vermillion"], "s", "corr. 0.9, exact")}
    print("\n== Figure 1(a): v3o A1, softmax-linear, SGD ==")
    for key, (col, mk, lab) in style.items():
        c = cells[key]
        med = np.array([np.median(c["rates"][m]) for m in M])
        lo = np.array([c["rates"][m].min() for m in M])
        hi = np.array([c["rates"][m].max() for m in M])
        ax.fill_between(x, lo, hi, color=col, alpha=0.12, lw=0)
        ax.plot(x, med, color=col, marker=mk, ms=3.5, lw=1.2, label=lab, zorder=3,
                mfc="white" if key[1] == "sampled" else col, mew=1.0)
        print(f"cell rho={key[0]} {key[1]}: runs {c['n_runs']}, kept step sizes {c['etas']} of {c['all_etas']}, "
              f"tasks {len(c['tasks'])}; runs averaged {c['n_kept']}")
        for m, a, b, cc in zip(M, med, lo, hi):
            print(f"   m={m}: median {a:.4f}  min {b:.4f}  max {cc:.4f}  mean {c['rates'][m].mean():.4f}")
        print(f"   tasks with rate(0.9) > rate(1/3): {int((c['rates'][0.9] > c['rates'][0.333]).sum())} of {len(c['tasks'])}")
    smax = np.array([sup_rates[m].max() for m in M])
    print(f"supervised arm (linear): {len(sup)} runs; per m runs {[len(sup_rates[m]) for m in M]}; "
          f"max absorbed share per m {smax.tolist()}; runs with any absorbed {sum(r['n_minor_abs'] > 0 for r in sup)}")
    ax.plot(x, smax, color=OI["grey"], ls=(0, (4, 2)), lw=1.2, zorder=4)
    ax.text(0.92, smax[3] + 0.025, "supervised (160 runs)", color="0.25", fontsize=7, ha="right", va="bottom")
    ax.set_xlim(0.30, 0.93)
    ax.set_ylim(-0.03, 1.03)
    ax.set_xticks(x)
    ax.set_xticklabels(["1/3", "0.5", "0.7", "0.9"])
    ax.set_xlabel("Majority share of training prompts, m")
    ax.set_ylabel("Minority training prompts\nabsorbed (share)")
    ax.legend(loc="upper left", handlelength=1.6, borderaxespad=0.2, labelspacing=0.3)
    return cells, sup


# ================================================================== Figure 1 (b): grader n6
def held_curve(r, key="1"):
    st = np.array([l["step"] for l in r["log"]], float)
    y = np.array([l["held"][key]["mean"] for l in r["log"]], float)
    return st, y


def fig1b(ax):
    print("\n== Figure 1(b): grader with reference, n6 ==")
    files = sorted(glob.glob(os.path.join(N6, "**", "ver_*_ref_*.json.gz"), recursive=True))
    # Colours distinct from panel (a), where orange/blue mean feature correlation.
    want = {("grpo", 0.9): OI["green"], ("grpo", 0.95): OI["purple"], ("grpo", 0.99): OI["black"],
            ("sft", 0.95): OI["purple"], ("sft", 0.99): OI["black"]}
    pat = re.compile(r"ver_m([0-9.]+)_(grpo|sft)_adam1e-06_ref_T500_s(\d)\.json\.gz$")
    got = defaultdict(list)
    for f in files:
        mt = pat.search(os.path.basename(f))
        if not mt:
            continue
        m, rule, seed = float(mt.group(1)), mt.group(2), int(mt.group(3))
        if (rule, m) in want:
            got[(rule, m)].append((seed, f))
    n_used = 0
    for (rule, m), col in want.items():
        runs = sorted(got[(rule, m)])
        seeds = [s for s, _ in runs]
        flag = "" if sorted(seeds) == [0, 1, 2] else "  <-- EXPECTED seeds 0,1,2"
        print(f"{rule} m={m}: {len(runs)} files, seeds {seeds}{flag}")
        for seed, f in runs:
            r = load(f)
            c = r["config"]
            assert c["m"] == m and c["rule"] == ("grpo" if rule == "grpo" else c["rule"]) and c["verifier_ref"]
            st, y = held_curve(r)
            n_used += 1
            ax.plot(st, y, color=col, lw=0.9, ls="-" if rule == "grpo" else (0, (3, 1.5)), alpha=0.9,
                    marker=None, zorder=3 if rule == "sft" else 2)
            print(f"   s{seed}: step0 {y[0]:.3f}  min {y.min():.3g}  end(step {int(st[-1])}) {y[-1]:.3g}  "
                  f"evals {len(st)}  {os.path.relpath(f, DATA)}")
    print(f"runs plotted: {n_used}")
    ax.axhline(1e-3, color="0.3", ls=":", lw=0.8)
    ax.text(470, 1.5e-3, "collapse rule", fontsize=7, color="0.25", ha="right", va="bottom")
    ax.set_xscale("symlog", linthresh=1, linscale=0.35)
    ax.set_xlim(0, 520)
    ax.set_xticks([0, 1, 10, 100, 500])
    ax.set_xticklabels(["0", "1", "10", "100", "500"])
    ax.set_yscale("log")
    ax.set_ylim(1e-9, 2.0)
    ax.set_xlabel("Training step")
    ax.set_ylabel('Held-out P(" Yes") on\ncorrect solutions')
    h = [Line2D([], [], color=OI["green"], lw=1.2), Line2D([], [], color=OI["purple"], lw=1.2),
         Line2D([], [], color=OI["black"], lw=1.2),
         Line2D([], [], color="0.2", lw=1.0), Line2D([], [], color="0.2", lw=1.0, ls=(0, (3, 1.5)))]
    ax.legend(h, ["m = 0.9", "m = 0.95", "m = 0.99", "GRPO", "supervised"], loc="lower left", ncol=1,
              handlelength=1.6, borderaxespad=0.1, labelspacing=0.25)


def figure1(refresh):
    rows, n = a1_rows(refresh)
    print(f"v3o A1 files read: {n}")
    fig, axs = plt.subplots(1, 2, figsize=(5.5, 2.2), gridspec_kw=dict(wspace=0.42))
    fig1a(axs[0], rows)
    fig1b(axs[1])
    panel_letter(axs[0], "a")
    panel_letter(axs[1], "b")
    save(fig, "fig1")


# ================================================================== Figure 2: two-prompt flow
G, EPS, M2 = 8, 1e-5, 0.9


def grpo_gap_coeffs(G=G, eps=EPS):
    """b_s - a_s: advantage of a correct minus an incorrect sample when s of the other G-1 are correct.
    GRPO advantage (r - mean) / sqrt(mean (1 - mean) + eps), population variance."""
    s = np.arange(G)
    mu_c = (s + 1) / G                       # group mean if this sample is correct
    mu_w = s / G                             # ... if it is wrong
    b = (1 - mu_c) / np.sqrt(mu_c * (1 - mu_c) + eps)
    a = (0 - mu_w) / np.sqrt(mu_w * (1 - mu_w) + eps)
    lb = np.array([math.lgamma(G) - math.lgamma(k + 1) - math.lgamma(G - k) for k in range(G)])
    return b - a, lb


GAP, LOGBIN = grpo_gap_coeffs()


def logsig(z):
    return -np.logaddexp(0.0, -z)


def h(z):
    """W_G(sigma(z)) sigma(z) sigma(-z), from logs (stable for |z| up to hundreds)."""
    lp, lq = logsig(z), logsig(-z)
    s = np.arange(G)
    lw = LOGBIN + s * lp + (G - 1 - s) * lq
    return float(np.sum(np.exp(lw + lp + lq) * GAP))


def two_prompt(gamma, m=M2, tau_end=1e14, taus=None):
    """du/dt = m h(u)|a|^2 - (1-m) h(s) a.b,  ds/dt = -m h(u) a.b + (1-m) h(s)|b|^2, a = (1,0), b = (gamma, 1/2);
    t = 2 tau (both rows of the 2x2 weight matrix move). Integrated in L = log(1 + t) from u = s = 0."""
    b2 = gamma * gamma + 0.25

    def f(L, y):
        J = math.exp(L)                       # dt/dL = 1 + t
        hu, hs = h(y[0]), h(y[1])
        return [J * (m * hu - (1 - m) * hs * gamma), J * (-m * hu * gamma + (1 - m) * hs * b2)]

    Ls = np.log1p(2 * np.asarray(taus))
    sol = solve_ivp(f, (0.0, Ls[-1]), [0.0, 0.0], method="LSODA", rtol=1e-10, atol=1e-12, t_eval=Ls)
    assert sol.status == 0, sol.message
    return logsig(sol.y[1]) / math.log(10), logsig(sol.y[0]) / math.log(10)


def figure2():
    print("\n== Figure 2: two-prompt model, GRPO G = 8, m = 0.9 ==")
    grid = np.logspace(-5, 14, 19 * 40 + 1)          # the grid of regimes.csv (40 per decade)
    import csv
    ref = {}
    with open(REGIMES) as fh:
        for r in csv.DictReader(fh):
            if r["rule"] == "grpo" and r["G"] == "8" and float(r["m"]) == 0.9:
                ref[float(r["gamma"])] = r
    gammas = [-0.5, 0.5, 0.9, 1.0, 1.2, 2.0]
    curves, ok = {}, True
    print(f"{'gamma':>6} {'R':>6} {'log10 min (mine)':>17} {'(csv)':>9} {'diff':>8} {'recovery tau (mine)':>20} {'(csv)':>12}")
    for g in gammas:
        lpb, lpa = two_prompt(g, taus=grid)
        curves[g] = lpb
        i = int(np.argmin(lpb))
        fell = 10 ** lpb[i] < 0.5 - 1e-9
        back = np.nonzero(lpb[i:] > math.log10(0.5))[0]
        rec = grid[i + back[0]] if (fell and len(back)) else float("nan")
        r = ref[g]
        rc = float(r["recovery_tau"]) if r["recovery_tau"] else float("nan")
        diff = lpb[i] - float(r["log10_min_success"])
        same_rec = (math.isnan(rec) and math.isnan(rc)) or (not math.isnan(rec) and not math.isnan(rc)
                                                             and abs(math.log10(rec / rc)) <= 0.026)
        ok &= abs(diff) <= 0.05 and same_rec
        R = g * M2 / ((1 - M2) * (g * g + 0.25))
        print(f"{g:6.2f} {R:6.2f} {lpb[i]:17.4f} {float(r['log10_min_success']):9.4f} {diff:8.1e} "
              f"{rec:20.4g} {rc:12.4g}  {'OK' if abs(diff) <= 0.05 and same_rec else 'MISMATCH'}")
    print("all rows within 0.05 in log10 of the minimum and same recovery grid point:", ok)
    if not ok:
        print("NOT PLOTTING Figure 2: the integration does not reproduce regimes.csv")
        return
    fig, ax = plt.subplots(figsize=(3.2, 2.4))
    cols = {-0.5: OI["black"], 0.5: OI["sky"], 0.9: OI["green"], 1.0: OI["blue"], 1.2: OI["orange"],
            2.0: OI["vermillion"]}
    sel = (grid >= 1e-2) & (grid <= 1e14)
    tau = grid[sel]
    # Direct labels. Recovering lines: above the plateau next to their recovery time; lines that stay down: at
    # the right end; gamma = -0.5 (never falls; drawn on top so it stays visible): at the left.
    rec_tau = {}
    for g in gammas:
        lp = curves[g]
        i = int(np.argmin(lp))
        back = np.nonzero(lp[i:] > math.log10(0.5))[0]
        if 10 ** lp[i] < 0.5 - 1e-9 and len(back):
            rec_tau[g] = grid[i + back[0]]
    for g in [-0.5] + [x for x in gammas if x != -0.5]:     # gamma = -0.5 on top
        ax.plot(tau, 10 ** curves[g][sel], color=cols[g], lw=1.2, zorder=3 if g == -0.5 else 2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-2, 1e14)
    ax.set_ylim(1e-30, 1e2)
    ax.axhline(0.5, color="0.6", lw=0.5, ls=":", zorder=1)
    lab = lambda g: f"γ = {g:g}".replace("-", "\u2212")
    for g in gammas:
        y = 10 ** curves[g][sel]
        if g in rec_tau:
            ha = {0.9: "left"}.get(g, "center")
            x = rec_tau[g] * {"right": 1.5, "left": 1 / 1.5, "center": 1}[ha]
            ax.text(x, 2.2, lab(g), color="0.15", fontsize=7, ha=ha, va="bottom")
        elif y[-1] < 0.5:
            ax.text(tau[-1] * 1.6, y[-1], lab(g), color="0.15", fontsize=7, ha="left", va="center", clip_on=False)
        else:
            ax.text(1.5e-2, 2.2, lab(g), color="0.15", fontsize=7, ha="left", va="bottom")
    ax.set_xticks([1e-2, 1e2, 1e6, 1e10, 1e14])
    ax.set_yticks([1e-30, 1e-20, 1e-10, 1])
    ax.set_xlabel("Flow time τ (step size × steps)")
    ax.set_ylabel("Minority success, $p_B$")
    save(fig, "fig2")


# ================================================================== Figure 3: revival (rd)
GROUP_I = {"kl0.1forward": "KL 0.1 to pre-RL model", "kl1forward": "KL 1 to pre-RL model",
           "dose0.1": "supervised dose 0.1", "dose1": "supervised dose 1", "guided": "guided groups"}
GROUP_II = {"balance": "balanced batches", "G64": "G = 64", "cw1": "class weights",
            "kl1forwardkl-refswitch": "KL 1 to collapsed model", "advrlookpassk4": "pass@4 (unbiased, rloo_k)"}
GCOL = {"i": OI["blue"], "ii": OI["orange"], "control": OI["black"]}


def rd_runs(prefix, sw):
    files = sorted(glob.glob(os.path.join(RD, "**", prefix + "*.json.gz"), recursive=True))
    pat = re.compile(re.escape(prefix) + r"(?:_sw(\d+)-(.+))?_T(\d+)_s(\d+)\.json\.gz$")
    runs, seen = [], Counter()
    for f in files:
        mt = pat.match(os.path.basename(f))
        if not mt:
            continue
        swstep, arm, T, seed = mt.group(1), mt.group(2), int(mt.group(3)), int(mt.group(4))
        if swstep is not None and int(swstep) != sw:
            continue
        if arm is None:
            grp, arm = "control", "control"
        elif arm in GROUP_I:
            grp = "i"
        elif arm in GROUP_II:
            grp = "ii"
        else:
            raise SystemExit(f"arm not mapped to a group: {arm} ({f})")
        seen[(arm, seed)] += 1
        runs.append(dict(f=f, arm=arm, grp=grp, seed=seed, T=T))
    dups = [k for k, v in seen.items() if v > 1]
    return runs, dups


def fig3_panel(ax, prefix, sw, T, base=None):
    runs, dups = rd_runs(prefix, sw)
    runs = [r for r in runs if r["T"] == T]
    print(f"\n-- {prefix}: {len(runs)} files (T = {T}, switch at {sw}); duplicates: {dups or 'none'}")
    arms = defaultdict(list)
    for r in runs:
        arms[(r["grp"], r["arm"])].append(r)
    for (grp, arm), rs in sorted(arms.items()):
        seeds = sorted(x["seed"] for x in rs)
        print(f"   group {grp:7s} {arm:24s} seeds {seeds}{'' if seeds == [0, 1, 2] else '  <-- EXPECTED 0,1,2'}")
    order = {"ii": 1, "i": 2, "control": 3}
    stats = defaultdict(list)
    for r in sorted(runs, key=lambda r: order[r["grp"]]):
        d = load(r["f"])
        c = d["config"]
        if r["grp"] != "control":
            assert c.get("switch_at") == sw and (d.get("switch") or {}).get("step") == sw, r["f"]
        st, y = held_curve(d)
        r.update(end=y[-1], at_sw=y[st <= sw][-1], switch_cmd=c.get("switch"))
        stats[r["grp"]].append(r)
        ax.plot(st, y, color=GCOL[r["grp"]], lw=0.6, alpha=0.85 if r["grp"] != "ii" else 0.75,
                zorder=order[r["grp"]])
    for grp in ("i", "ii", "control"):
        rs = stats[grp]
        rev = sum(x["end"] >= 0.5 for x in rs)
        ends = sorted(x["end"] for x in rs)
        print(f"   group {grp}: {len(rs)} runs, ends >= 0.5: {rev}; end range {ends[0]:.3g} - {ends[-1]:.3g}")
        for x in sorted(rs, key=lambda x: (x["arm"], x["seed"])):
            print(f"      {x['arm']:24s} s{x['seed']} at switch {x['at_sw']:.3g}  end {x['end']:.3g}  [{x['switch_cmd']}]")
    ax.axvline(sw, color="0.3", ls=":", lw=0.8)
    ax.axhline(0.5, color="0.3", ls=":", lw=0.8)
    ax.set_yscale("log")
    ax.set_xlim(0, T)
    ax.set_xlabel("Training step")
    if base is not None:
        ax.axhline(base, color="0.45", ls="-.", lw=0.7)
    return stats


def figure3():
    print("\n== Figure 3: revival after a collapse (rd) ==")
    fig, axs = plt.subplots(1, 2, figsize=(5.5, 2.2), gridspec_kw=dict(wspace=0.45, width_ratios=[1, 1.2]))
    sa = fig3_panel(axs[0], "high_m0.95_grpo_adam1e-06", 300, 1500)
    sb = fig3_panel(axs[1], "ver_m0.99_grpo_adam1e-06_ref", 100, 600, base=0.86)
    for grp in ("i", "ii", "control"):
        print(f"total group {grp}: {len(sa[grp]) + len(sb[grp])} runs "
              f"({len(sa[grp])} codes + {len(sb[grp])} grader); ends >= 0.5: "
              f"{sum(x['end'] >= 0.5 for x in sa[grp] + sb[grp])}")
    axs[0].set_ylabel("Held-out minority\nprobability")
    axs[1].set_ylabel('Held-out P(" Yes") on\ncorrect solutions')
    for ax, sw in ((axs[0], 300), (axs[1], 100)):
        lo = ax.get_ylim()[0]
        ax.set_ylim(lo, 3.0)
        ax.text(sw - ax.get_xlim()[1] * 0.012, 1e-3, "switch", fontsize=7, color="0.25", ha="right", va="center", rotation=90)
        T = ax.get_xlim()[1]
        ax.text(T * 0.99, 0.5 / 2.0, "revival rule", fontsize=7, color="0.25", ha="right", va="top")
    axs[1].text(600 * 0.99, 0.86 * 1.3, "base model", fontsize=7, color="0.25", ha="right", va="bottom")
    h = [Line2D([], [], color=GCOL["i"], lw=1.2), Line2D([], [], color=GCOL["ii"], lw=1.2),
         Line2D([], [], color=GCOL["control"], lw=1.2)]
    axs[1].legend(h, ["KL to pre-RL model,\nsupervised dose,\nguided groups",
                      "balanced batches,\nclass weights, G = 64,\npass@4, KL to\ncollapsed model",
                      "no switch (control)"],
                  loc="center right", bbox_to_anchor=(1.04, 0.54), handlelength=1.0, handletextpad=0.4,
                  borderaxespad=0.0, labelspacing=0.4, fontsize=6.5)
    panel_letter(axs[0], "a")
    panel_letter(axs[1], "b")
    save(fig, "fig3")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="re-read the A1 raw files instead of the scratch cache")
    ap.add_argument("--only", choices=["1", "2", "3"])
    a = ap.parse_args()
    if a.only in (None, "1"):
        figure1(a.refresh)
    if a.only in (None, "2"):
        figure2()
    if a.only in (None, "3"):
        figure3()
