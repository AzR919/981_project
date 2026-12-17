"""Presentation figures that need no new runs.

Each figure reads a table already committed under analysis/ (or is computed
analytically) and is written to figures/out/<name>.png.

    python figures/make_figures.py            # all figures
    python figures/make_figures.py h4 odds    # only those whose name contains a word
"""

import math
import re
import sys

import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

from common import ANALYSIS, LEVEL_COLORS, LEVEL_NAMES, RULE_COLORS, RULE_NAMES, plt, save

from synthetic_rl.theory import advantage_gap  # noqa: E402  (common puts the repo root on the path)

BASE = ANALYSIS / "base" / "tables"


def fig_advantage_gap():
    """Slide 3: W_G(p) for the three rules at several group sizes."""
    p = np.linspace(0.005, 0.995, 400)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for G, style in ((2, ":"), (4, "-."), (16, "--"), (math.inf, "-")):
        label = "∞" if G == math.inf else str(G)
        ax.plot(p, advantage_gap(p, G, "grpo"), style, color=RULE_COLORS["grpo"], label=f"GRPO, G={label}")
    ax.plot(p, advantage_gap(p, 4, "rloo"), color=RULE_COLORS["rloo"], label="RLOO (any G)")
    ax.plot(p, advantage_gap(p, 4, "mean"), color=RULE_COLORS["mean"], label="Mean-only, G=4: (G−1)/G")
    ax.set(xlabel="success probability p", ylabel="advantage gap $W_G(p)$", ylim=(0, 6),
           title="The weight each rule puts on ∇p")
    ax.legend(fontsize=9, loc="upper center", ncol=2)
    save(fig, "advantage_gap")


def ladder():
    """Slide 5: the ladder of parameter sharing (schematic)."""
    rungs = [
        ("tabular", "one-hot prompts\neach prompt owns its logits", "no sharing", "tab"),
        ("linear", "logits = W·x\nGaussian features", "shared W", "lin"),
        ("linear, correlated", "features with ρ = 0.5, 0.9\nprompts look alike", "more", "c09"),
        ("MLP", "two ReLU layers\nwidth 64 / 256", "most", "m64"),
    ]
    fig, ax = plt.subplots(figsize=(9, 2.6))
    ax.set_axis_off()
    for i, (name, body, share, key) in enumerate(rungs):
        x = i * 2.35
        ax.add_patch(FancyBboxPatch((x, 0), 2.0, 1.6, boxstyle="round,pad=0.05",
                                    fc=LEVEL_COLORS[key], alpha=0.18, ec=LEVEL_COLORS[key], lw=2))
        ax.text(x + 1.0, 1.25, name, ha="center", fontsize=12, weight="bold")
        ax.text(x + 1.0, 0.6, body, ha="center", va="center", fontsize=9)
        ax.text(x + 1.0, -0.35, share, ha="center", fontsize=9, color="#555")
        if i:
            ax.annotate("", (x - 0.05, 0.8), (x - 0.3, 0.8), arrowprops=dict(arrowstyle="->", lw=1.5))
    ax.set(xlim=(-0.2, 9.3), ylim=(-0.6, 1.8))
    ax.set_title("One task, increasing parameter sharing", fontsize=13)
    save(fig, "ladder")


def h1_identity():
    """Slide 8: H1. Measured error of the averaged update against its Monte Carlo noise."""
    df = pd.read_csv(BASE / "h1_runs.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ax = axes[0]
    for level, g in df.groupby("level"):
        ax.scatter(g.mc_rel, g.rel_err, s=10, alpha=0.6, color=LEVEL_COLORS.get(level), label=LEVEL_NAMES.get(level, level))
    lim = [df.mc_rel.min() * 0.8, df.mc_rel.max() * 1.2]
    ax.plot(lim, lim, "k--", lw=1, label="error = sampling noise")
    ax.set(xscale="log", yscale="log", xlabel="Monte Carlo standard error (relative)",
           ylabel="‖measured − W_G∇p‖ (relative)", title="No bias beyond sampling noise")
    ax.legend(fontsize=8)
    ax = axes[1]
    order = ["mean", "rloo", "grpo", "passk2", "passk4", "maxrl"]
    data = [df[df.rule == r].cosine.values for r in order if (df.rule == r).any()]
    ax.boxplot(data, tick_labels=[r for r in order if (df.rule == r).any()], showfliers=True)
    ax.set(ylabel="cosine(measured, predicted)", title=f"{len(df)} configurations", ylim=(0.985, 1.0005))
    fig.suptitle("H1: the averaged GRPO update equals $W_G(p)\\,∇p$", y=1.02)
    save(fig, "h1_identity")


def h2_sharing():
    """Slide 9: H2. Per-prompt change relative to the mean rule, against the no-sharing prediction."""
    df = pd.read_csv(BASE / "h2_binned_ratio.csv")
    fo = pd.read_csv(BASE / "h2_first_order_runs.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ax = axes[0]
    g = df[(df.level == "tab") & (df.rule == "grpo")]
    ax.scatter(g.predicted, g.measured, s=14, alpha=0.7, color=LEVEL_COLORS["tab"])
    lo, hi = g.predicted.min() * 0.9, g.predicted.max() * 1.05
    ax.plot([lo, hi], [lo, hi], "k--", lw=1)
    ax.set(xlabel="predicted from the prompt's own $W_G$", ylabel="measured change, GRPO ÷ mean rule",
           title="Tabular: every prompt on the $W_G$ line")
    ax = axes[1]
    levels = [lv for lv in ("tab", "lin", "m64") if (fo.level == lv).any()]
    shares = [100 * fo[fo.level == lv].cross_share.median() for lv in levels]
    bars = ax.bar(range(len(levels)), shares, color=[LEVEL_COLORS[lv] for lv in levels])
    for bar, s in zip(bars, shares):
        ax.text(bar.get_x() + bar.get_width() / 2, s + 2, f"{s:.0f}%", ha="center")
    ax.set_xticks(range(len(levels)), [LEVEL_NAMES[lv] for lv in levels])
    ax.set(ylim=(0, 110), ylabel="share of a prompt's drift from other prompts (%)",
           title="With sharing, other prompts drive the change")
    fig.suptitle("H2: each prompt follows its own $W_G$ only without sharing", y=1.03)
    save(fig, "h2_sharing")


def h4_fixed_points():
    """Slide 10: H4(a). Measured resting point against the finite-G prediction."""
    df = pd.read_csv(BASE / "h4_a_runs.csv")
    agg = df.groupby(["p0", "beta", "G", "rule", "kl"]).agg(pred=("predicted", "first"), meas=("late_mean", "mean"),
                                                            conv=("converged", "all")).reset_index()
    fig, ax = plt.subplots(figsize=(5.2, 5))
    for kl, marker in (("reverse", "o"), ("forward", "s")):
        g = agg[(agg.kl == kl) & agg.conv]
        ax.scatter(g.pred, g.meas, marker=marker, s=22, alpha=0.7, label=f"{kl} KL")
    moving = agg[~agg.conv]
    ax.scatter(moving.pred, moving.meas, marker="x", s=22, color="#999", label="still moving at the end")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set(xlabel="predicted $p^*$ (finite-G fixed point)", ylabel="measured resting point",
           title=f"H4: median error {df.error.abs().median():.0e}")
    ax.legend(fontsize=9)
    save(fig, "h4_fixed_points")


def h3_thresholds():
    """Slide 12: H3. Step-size thresholds per sharing level, and the shift a single s̄ would need."""
    thr = pd.read_csv(BASE / "h3_thresholds.csv")
    col = pd.read_csv(BASE / "h3_collapse.csv")
    levels = ["lin", "c05", "c09", "m64", "m256"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    rng = np.random.default_rng(0)
    for i, level in enumerate(levels):
        g = thr[(thr.level == level) & thr.eta_star.notna()]
        x = i + rng.uniform(-0.25, 0.25, len(g))
        ax.scatter(x, g.eta_star, s=12, alpha=0.6, color=LEVEL_COLORS[level])
    ax.set_xticks(range(len(levels)), [LEVEL_NAMES[lv] for lv in levels], rotation=20)
    ax.set(yscale="log", ylabel="η* (smallest η that loses ≥ 10% of prompts)",
           title="Thresholds span 5 decades (tabular: never)")
    ax.axhline(0.003, color="#999", ls=":", lw=1)
    ax.text(len(levels) - 0.6, 0.0036, "smallest η tried", fontsize=8, color="#777", ha="right")
    ax = axes[1]
    row = col.iloc[0]
    shifts = [row[f"shift_{lv}"] for lv in levels]
    ax.bar(range(len(levels)), shifts, color=[LEVEL_COLORS[lv] for lv in levels])
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(len(levels)), [LEVEL_NAMES[lv] for lv in levels], rotation=20)
    ax.set(ylabel="shift needed to line up (decades of s̄)",
           title="One effective step s̄ does not line them up")
    fig.suptitle("H3 as planned fails", y=1.02)
    save(fig, "h3_thresholds")


def push():
    """Slide 15: the majority's push. T11 branch ratio and the odds law."""
    t11 = pd.read_csv(ANALYSIS / "v3d" / "tables" / "t11_cells.csv")
    odds = pd.read_csv(ANALYSIS / "theory" / "odds_law_runs.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    g = t11[t11["at"] == "0T"]
    for (arch, rho), h in g.groupby(["arch", "rho"]):
        h = h.sort_values("m")
        ax.plot(h.m, h.med_ratio, "o-", label=f"{arch}, ρ={rho}")
    ax.axhline(1, color="k", ls="--", lw=1)
    ax.set(xlabel="majority share m", ylabel="push ÷ minority's own gain", yscale="log",
           title="Measured (T11): the majority outweighs the minority")
    ax.legend(fontsize=8)
    plain_log_ticks(ax.yaxis, [0.5, 1, 2, 5, 10, 20])
    ax = axes[1]
    # The task's realized majority share (share_a), not the grid value m: classes come from a calibrated rule, so
    # the realized share differs from m by up to 0.07, and using m would put the points a median 7% off the line.
    x = odds.c * odds.share_a / (1 - odds.share_a)
    for K, h in odds.groupby("K"):
        ax.scatter(x[h.index], h.R, s=8, alpha=0.5, label=f"K = {K}")
    xx = np.logspace(np.log10(x.min()), np.log10(x.max()), 50)
    ax.plot(xx, xx, "k--", lw=1, label="measured = predicted")
    ax.set(xscale="log", yscale="log",
           xlabel="predicted c · m/(1−m)\n(m = each task's actual share; c from features; no fitting)",
           ylabel="measured push ratio R at step 0",
           title=f"Derived: R = c·m/(1−m); {len(odds)} runs, median error "
                 f"{100 * odds.err_R.abs().median():.2f}%")
    ax.title.set_fontsize(10)
    ax.xaxis.label.set_fontsize(9)
    ax.legend(fontsize=8)
    plain_log_ticks(ax.xaxis, [0.3, 0.5, 1, 2, 3, 5, 8])
    plain_log_ticks(ax.yaxis, [0.3, 0.5, 1, 2, 3, 5, 8])
    save(fig, "push")


def plain_log_ticks(axis, ticks):
    """Label a log axis with plain numbers at the given values (matplotlib's 4×10⁰ style labels overlap)."""
    from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_major_formatter(lambda v, _: f"{v:g}")
    axis.set_minor_locator(NullLocator())
    axis.set_minor_formatter(NullFormatter())


def kl_direction():
    """Slide 17: KL direction as a lever (T17). Minority absorption and majority success against β."""
    df = pd.read_csv(ANALYSIS / "v3g" / "t17_runs.csv")
    none = df[df.kl == "none"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4))
    for kl, color in (("forward", "#4C72B0"), ("reverse", "#C44E52")):
        g = df[df.kl == kl].groupby("beta").minority_absorbed.mean()
        axes[0].plot(g.index, g.values, "o-", color=color, label=f"{kl} KL")
    axes[0].axhline(none.minority_absorbed.mean(), color="#777", ls=":", label="no KL")
    fwd = df[df.kl == "forward"]
    for arch, ls in (("linear", "-"), ("mlp", "--")):
        g = fwd[fwd.arch == arch].groupby("beta").agg(maj=("majority_final", "median"),
                                                     mino=("minority_final", "median"))
        axes[1].plot(g.index, g.maj, "o", ls=ls, color="#4C72B0", label=f"{arch}: majority")
        axes[1].plot(g.index, g.mino, "s", ls=ls, color="#DD8452", label=f"{arch}: minority")
    axes[0].set(xscale="log", xlabel="β", ylabel="minority prompts absorbed", title="Forward KL protects at small β")
    axes[1].set(xscale="log", xlabel="β (forward KL)", ylabel="final success (median)",
                title="The cost: a ceiling that falls with β")
    for ax in axes:
        ax.legend(fontsize=8)
    fig.suptitle("T17: a KL anchor to the start policy (m = 0.9, ρ = 0.9)", y=1.02)
    save(fig, "kl_direction")


V3O = ANALYSIS / "v3o"
V3R = ANALYSIS / "v3r"
ARCH_COLORS = {"linear": "#4C72B0", "mlp": "#C44E52"}


def dose_response():
    """Minority collapse, confirmatory (A1): share of minority prompts absorbed against m, 20 fresh tasks per cell."""
    df = pd.read_csv(V3O / "a1_cells.csv")
    ms = [1 / 3, 0.5, 0.7, 0.9]
    cols = ["rate_m0.333", "rate_m0.5", "rate_m0.7", "rate_m0.9"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for _, row in df.iterrows():
        arch, rho, opt, update = row.cell.split("/")
        ax = axes[0] if update == "expected_full" else axes[1]
        ax.plot(ms, row[cols].astype(float), marker="o", color=ARCH_COLORS[arch], ls="-" if opt == "sgd" else "--",
                alpha=0.9 if rho == "0.9" else 0.45, label=f"{arch}, ρ={rho}, {opt}")
    for ax, title in zip(axes, ("Exact expected update", "Sampled GRPO (G = 8)")):
        ax.set(xlabel="majority share m (1/3 = balanced)", title=title, xticks=ms,
               xticklabels=["1/3", "0.5", "0.7", "0.9"])
    axes[0].set(ylabel="minority prompts absorbed (median over 20 tasks)", ylim=(-0.03, 1.03))
    axes[0].legend(fontsize=7, ncol=2, loc="upper left")
    fig.suptitle("A1 (confirmatory): absorption rises with m in 16/16 cells, on 20 fresh tasks each", y=1.02)
    save(fig, "dose_response")


def harm():
    """Harm measures: pass@k of the trained policy against the start policy, and coverage, on battery A."""
    df = pd.read_csv(V3O / "harm_cells.csv")
    ks = [1, 2, 4, 8, 16, 32, 64]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    ax = axes[0]
    cell = df[(df.grid == "v3_a1") & (df.cell == "linear/0.9/sgd/expected_full")].sort_values("m")
    start = cell.iloc[0]
    ax.plot(ks, [start[f"pass{k}_start_all"] for k in ks], "k--", lw=2, label="start policy (uniform)")
    colors = {0.333: "#55A868", 0.5: "#C4AD66", 0.7: "#DD8452", 0.9: "#C44E52"}
    for _, row in cell.iterrows():
        m = round(row.m, 3)
        ax.plot(ks, [row[f"pass{k}_final_all"] for k in ks], marker="o", color=colors[m],
                label=f"after GRPO, m = {'1/3' if m < 0.34 else m}")
    ax.set(xscale="log", xlabel="k", ylabel="pass@k (all prompts)", ylim=(0.3, 1.02),
           title="pass@k: the start policy overtakes")
    ax.set_xticks(ks, [str(k) for k in ks])
    ax.legend(fontsize=8, loc="lower right")
    ax = axes[1]
    rows = [("start policy", start["logC_start_all"], "#888888")]
    for m in (0.333, 0.9):
        r = cell[cell.m.round(3) == m].iloc[0]
        rows.append((f"GRPO, m = {'1/3' if m < 0.34 else m}", r["logC_final_all"],
                     "#C44E52" if m == 0.9 else "#55A868"))
    a2 = df[df.grid == "v3_a2"].set_index("arm")
    rows.append(("A2: no KL", a2.loc["none", "logC_final_all"], "#C44E52"))
    for beta in ("0.03", "0.1", "0.3"):
        rows.append((f"A2: forward KL β={beta}", a2.loc[f"forward {beta}", "logC_final_all"], "#4C72B0"))
    a3 = df[df.grid == "v3_a3"].set_index("arm")
    rows.append(("A3: GRPO", a3.loc["grpo", "logC_final_all"], "#C44E52"))
    rows.append(("A3: pass@4", a3.loc["passk4", "logC_final_all"], "#8172B3"))
    names, vals, cols = zip(*rows)
    y = np.arange(len(rows))[::-1]
    ax.barh(y, vals, color=cols, alpha=0.85)
    for yi, v in zip(y, vals):
        ax.text(v + 0.1, yi, f"{v:.1f}", va="center", fontsize=8)
    ax.set(yticks=y, yticklabels=names, xlabel="coverage: log10 E[1/p] (lower is better)",
           title="Coverage (m = 0.9 unless stated)")
    ax.grid(axis="y", visible=False)
    fig.subplots_adjust(wspace=0.6)
    fig.suptitle("Harm on the confirmatory runs (left: linear, ρ = 0.9, exact update, SGD; medians over 20 tasks)",
                 y=1.02)
    save(fig, "harm")


def two_prompt_phase():
    """The two-prompt example: outcome over the overlap γ and the majority share m (exact flow to 1e14)."""
    df = pd.read_csv(ANALYSIS / "theory" / "minimal_example" / "phase.csv")
    styles = {"never falls": ("#55A868", "o"), "falls and recovers": ("#DD8452", "s"), "stays down": ("#C44E52", "^")}
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    for outcome, (color, marker) in styles.items():
        d = df[df.outcome == outcome]
        ax.scatter(d.gamma, d.m, s=10, color=color, marker=marker, label=outcome, alpha=0.85, lw=0)
    g = np.linspace(0.01, 3, 300)
    ax.plot(g, (g ** 2 + 0.25) / (g ** 2 + 0.25 + g), "k-", lw=1.5, label="R = 1 (first step falls above it)")
    ax.axvline(0, color="k", ls=":", lw=1)
    ax.axvline(1, color="k", ls="--", lw=1)
    ax.text(-0.48, 0.958, "γ ≤ 0: condition holds", fontsize=8)
    ax.text(1.04, 0.505, "γ = 1 (α/β for GRPO)", fontsize=8)
    ax.set(xlabel="overlap γ of the minority's features with the majority's", ylabel="majority share m",
           ylim=(0.49, 0.975), title="Two prompts, two answers, two weights: three regimes")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1), markerscale=2)
    save(fig, "two_prompt_phase")


def t30_condition():
    """T30: the non-negative-interaction condition at full size (block features, one shared coordinate s)."""
    df = pd.read_csv(V3R / "t30_cells.csv")
    df = df[(df["update"] == "expected_full") & (df.eta_tilde == 0.5)]
    colors = {0.333: "#55A868", 0.7: "#DD8452", 0.9: "#C44E52"}
    xs = sorted(df.s.unique())
    pos = {s: i for i, s in enumerate(xs)}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for m, g in df.groupby(df.m.round(3)):
        g = g.sort_values("s")
        lab = "1/3" if m < 0.34 else m
        axes[0].plot([pos[s] for s in g.s], g["median"], marker="o", color=colors[m], label=f"m = {lab}")
        axes[1].plot([pos[s] for s in g.s], g.minority_final, marker="o", color=colors[m], label=f"m = {lab}")
    for ax in axes:
        ax.set_xticks(range(len(xs)), [f"{s:g}" for s in xs])
        ax.set_xlabel("shared feature strength s (s = 0: the condition holds)")
        ax.axvspan(-0.3, 0.3, color="#55A868", alpha=0.12)
        ax.legend(fontsize=8)
    axes[0].set(ylabel="minority prompts absorbed (median)", ylim=(-0.05, 1.05),
                title="s = 0: nothing falls; break it and collapse returns")
    axes[1].set(yscale="log", ylabel="final minority success (median)", title="The minority at the end")
    fig.suptitle("T30: block features, exact update, 20 tasks per point (sampled GRPO gives the same)", y=1.02)
    save(fig, "t30_condition")


def _first_number(cell):
    try:
        return float(str(cell).split(" ")[0].replace(",", ""))
    except ValueError:
        return np.nan


def t31_levers():
    """T31: every lever in one standard cell, one knob changed, on one yardstick (final minority and majority)."""
    df = pd.read_csv(V3R / "t31_arms_end.csv")
    df = df[df.arm != "start policy"].copy()
    df["mino"] = df.minority.map(_first_number)
    df["maj"] = df.majority.map(_first_number)
    families = [("plain", "plain GRPO", "#333333", "X"), ("fixed-reverse", "reverse KL to start", "#C44E52", "o"),
                ("fixed-forward", "forward KL to start", "#4C72B0", "o"),
                ("reset-reverse", "resets, reverse KL", "#DD8452", "s"),
                ("reset-forward", "resets, forward KL", "#8172B3", "s"), ("passk", "pass@k", "#55A868", "^")]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.add_patch(plt.Rectangle((0.9, 0.9), 0.15, 0.15, color="#55A868", alpha=0.18, lw=0))
    ax.text(0.905, 0.91, "goal", fontsize=9)
    for prefix, name, color, marker in families:
        d = df[df.arm.str.startswith(prefix) & ~df.arm.str.contains("mean")]
        ax.scatter(d.mino, d.maj, color=color, marker=marker, s=45, label=name, alpha=0.85)
    for arm, text, off in [("fixed-reverse β=1", "reverse KL β=1", (6, -4)),
                           ("fixed-forward β=0.03", "forward KL β=0.03", (-100, -4)),
                           ("reset-reverse β=1 N=5000", "resets, ≥ 1,000 steps each", (-40, 10)),
                           ("passk k=8", "pass@8", (6, -4)), ("passk k=2", "pass@2", (-42, -4)),
                           ("fixed-forward β=0.3", "forward KL β=0.3", (6, -4))]:
        r = df[df.arm == arm].iloc[0]
        ax.annotate(text, (r.mino, r.maj), textcoords="offset points", xytext=off, fontsize=7.5)
    n_dead = int((df.mino < 1e-3).sum())
    ax.annotate(f"{n_dead} of {len(df)} arms collapse like plain GRPO\n(weak KL, short resets): minority < 1e-4",
                (0.0, 1.0), textcoords="data", xytext=(0.03, 0.57), fontsize=8,
                arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.set(xlim=(-0.03, 1.05), ylim=(0.4, 1.04), xlabel="final minority success (median, 20 tasks)",
           ylabel="final majority success (median)",
           title="T31: one knob each; none reaches the goal in more than 3 of 20 tasks")
    ax.legend(fontsize=8, loc="lower right")
    save(fig, "t31_levers")


FIGURES = [fig_advantage_gap, ladder, h1_identity, h2_sharing, h4_fixed_points, h3_thresholds, push, dose_response,
           harm, two_prompt_phase, t30_condition, t31_levers, kl_direction]


def main():
    words = sys.argv[1:]
    for make in FIGURES:
        if not words or any(w in make.__name__ for w in words):
            make()


if __name__ == "__main__":
    main()
