"""Figures for the final report (latex/final_report.tex).

Report versions of the presentation figures: no slide titles, sized for a
NeurIPS column, saved as PDF in latex/figures/ (committed, so the report
builds without rerunning anything). Data come from tables under analysis/.

    python latex/make_report_figures.py            # all figures
    python latex/make_report_figures.py sharing    # only names containing a word
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ANALYSIS = ROOT / "analysis"
OUT = Path(__file__).resolve().parent / "figures"

LEVEL_COLORS = {"tab": "#4C72B0", "lin": "#55A868", "m64": "#C44E52"}
LEVEL_NAMES = {"tab": "tabular", "lin": "linear", "m64": "MLP"}

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#E3E6EA", "grid.linewidth": 0.6, "legend.frameon": False,
    "pdf.fonttype": 42,
})


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    path = OUT / f"{name}.pdf"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {path.relative_to(ROOT)}")


def sharing():
    """Sec. 3: tabular prompts follow their own W_G; with sharing, other prompts supply the change."""
    base = ANALYSIS / "base" / "tables"
    binned = pd.read_csv(base / "h2_binned_ratio.csv")
    first = pd.read_csv(base / "h2_first_order_runs.csv")
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.2), gridspec_kw={"wspace": 0.45})

    ax = axes[0]
    for lv in ("tab", "m64"):
        g = binned[(binned.level == lv) & (binned.rule == "grpo")]
        ax.scatter(g.predicted, g.measured, s=6, alpha=0.6, color=LEVEL_COLORS[lv], label=LEVEL_NAMES[lv])
    g = binned[(binned.level == "tab") & (binned.rule == "grpo")]
    lo, hi = g.predicted.min() * 0.9, g.predicted.max() * 1.05
    ax.plot([lo, hi], [lo, hi], "k--", lw=0.8)
    ax.set(xlabel="predicted from the prompt's own $W_G$", ylabel="measured change\n(GRPO / mean rule)",
           title="(a) own-update prediction")
    ax.legend(loc="upper left", handletextpad=0.2)

    ax = axes[1]
    levels = ["tab", "lin", "m64"]
    shares = [100 * first[first.level == lv].cross_share.median() for lv in levels]
    bars = ax.bar(range(3), shares, color=[LEVEL_COLORS[lv] for lv in levels], width=0.6)
    for bar, s in zip(bars, shares):
        ax.text(bar.get_x() + bar.get_width() / 2, s + 2, f"{s:.0f}%", ha="center")
    ax.set_xticks(range(3), [LEVEL_NAMES[lv] for lv in levels])
    ax.set(ylim=(0, 112), ylabel="change from other prompts (%)", title="(b) share from other prompts")
    save(fig, "sharing")



def plain_log_ticks(axis, ticks):
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_major_formatter(lambda v, _: f"{v:g}")
    axis.set_minor_locator(NullLocator())


def odds_two_prompt():
    """Sec. 4.1-4.2: the odds law against step-0 runs, and the two-prompt phase diagram."""
    odds = pd.read_csv(ANALYSIS / "theory" / "odds_law_runs.csv")
    phase = pd.read_csv(ANALYSIS / "theory" / "minimal_example" / "phase.csv")
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.4), gridspec_kw={"wspace": 0.42, "width_ratios": [1, 1.25]})

    ax = axes[0]
    # The realized majority share of each task (share_a), not the grid value m.
    x = odds.c * odds.share_a / (1 - odds.share_a)
    for (K, h), col in zip(odds.groupby("K"), ("#4C72B0", "#DD8452", "#55A868")):
        ax.scatter(x[h.index], h.R, s=4, alpha=0.5, color=col, label=f"$K={K}$", lw=0)
    xx = np.logspace(np.log10(x.min()), np.log10(x.max()), 50)
    ax.plot(xx, xx, "k--", lw=0.8)
    ax.set(xscale="log", yscale="log", xlabel="predicted $c\\,m/(1-m)$", ylabel="measured $R$ at step 0",
           title="(a) odds law, %d runs" % len(odds))
    plain_log_ticks(ax.xaxis, [0.3, 1, 3, 8])
    plain_log_ticks(ax.yaxis, [0.3, 1, 3, 8])
    ax.legend(loc="upper left", handletextpad=0.1, markerscale=2.5)

    ax = axes[1]
    styles = {"never falls": ("#55A868", "o"), "falls and recovers": ("#DD8452", "s"),
              "stays down": ("#C44E52", "^")}
    for outcome, (color, marker) in styles.items():
        d = phase[phase.outcome == outcome]
        ax.scatter(d.gamma, d.m, s=2.5, color=color, marker=marker, label=outcome, lw=0)
    g = np.linspace(0.01, 3, 300)
    ax.plot(g, (g ** 2 + 0.25) / (g ** 2 + 0.25 + g), "k-", lw=1, label="$R=1$")
    ax.axvline(1, color="k", ls="--", lw=0.7)
    ax.set(xlabel="overlap $\\gamma$", ylabel="majority share $m$", ylim=(0.49, 0.96),
           title="(b) two prompts, exact flow")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.02), markerscale=3, handletextpad=0.2, borderaxespad=0)
    save(fig, "odds_two_prompt")


def collapse():
    """Sec. 4.3-4.4: absorption against m on fresh tasks (A1), and the condition at full size (T30)."""
    a1 = pd.read_csv(ANALYSIS / "v3o" / "a1_cells.csv")
    t30 = pd.read_csv(ANALYSIS / "v3r" / "t30_cells.csv")
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.3), gridspec_kw={"wspace": 0.35})

    ax = axes[0]
    ms = [1 / 3, 0.5, 0.7, 0.9]
    cols = ["rate_m0.333", "rate_m0.5", "rate_m0.7", "rate_m0.9"]
    arch_col = {"linear": "#4C72B0", "mlp": "#C44E52"}
    for _, row in a1.iterrows():
        arch, rho, opt, update = row.cell.split("/")
        ax.plot(ms, row[cols].astype(float), marker="o", ms=2.5, lw=0.9, color=arch_col[arch],
                ls="-" if update == "expected_full" else ":", alpha=0.85 if rho == "0.9" else 0.4)
    ax.set(xlabel="majority share $m$", ylabel="minority prompts absorbed", xticks=ms,
           xticklabels=["1/3", "0.5", "0.7", "0.9"], ylim=(-0.03, 1.03), title="(a) collapse on fresh tasks")
    handles = [Line2D([], [], color=arch_col["linear"], label="linear"),
               Line2D([], [], color=arch_col["mlp"], label="MLP"),
               Line2D([], [], color="k", label="exact update"),
               Line2D([], [], color="k", ls=":", label="sampled GRPO")]
    ax.legend(handles=handles, loc="upper left", fontsize=7, handlelength=1.6)

    ax = axes[1]
    d = t30[(t30["update"] == "expected_full") & (t30.eta_tilde == 0.5)]
    xs = sorted(d.s.unique())
    pos = {s: i for i, s in enumerate(xs)}
    colors = {0.333: "#55A868", 0.7: "#DD8452", 0.9: "#C44E52"}
    for m, g in d.groupby(d.m.round(3)):
        g = g.sort_values("s")
        ax.plot([pos[s] for s in g.s], g["median"], marker="o", ms=2.5, lw=0.9, color=colors[m],
                label="$m=1/3$" if m < 0.34 else f"$m={m:g}$")
    ax.axvspan(-0.3, 0.3, color="#55A868", alpha=0.12)
    ax.set_xticks(range(len(xs)), [f"{s:g}" for s in xs])
    ax.set(xlabel="shared feature strength $s$", ylabel="minority prompts absorbed", ylim=(-0.03, 1.03),
           title="(b) breaking the condition")
    ax.legend(loc="center left", fontsize=7)
    save(fig, "collapse")


def _first_number(cell):
    return float(str(cell).split(" ")[0])


def levers():
    """Sec. 5: every lever in one standard cell (T31), final minority against final majority."""
    df = pd.read_csv(ANALYSIS / "v3r" / "t31_arms_end.csv")
    df = df[df.arm != "start policy"].copy()
    df["mino"] = df.minority.map(_first_number)
    df["maj"] = df.majority.map(_first_number)
    families = [("plain", "plain GRPO", "#333333", "X"), ("fixed-reverse", "reverse KL", "#C44E52", "o"),
                ("fixed-forward", "forward KL", "#4C72B0", "o"),
                ("reset-reverse", "resets, reverse KL", "#DD8452", "s"),
                ("reset-forward", "resets, forward KL", "#8172B3", "s"), ("passk", "pass@$k$", "#55A868", "^")]
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    ax.add_patch(plt.Rectangle((0.9, 0.9), 0.15, 0.15, color="#55A868", alpha=0.18, lw=0))
    ax.text(0.91, 0.915, "goal", fontsize=7)
    for prefix, name, color, marker in families:
        d = df[df.arm.str.startswith(prefix) & ~df.arm.str.contains("mean")]
        ax.scatter(d.mino, d.maj, color=color, marker=marker, s=14, label=name, alpha=0.85, lw=0)
    for arm, text, off in [("fixed-reverse β=1", "reverse KL $\\beta=1$", (4, -3)),
                           ("passk k=8", "pass@8", (4, -3)), ("passk k=2", "pass@2", (-26, -8)),
                           ("reset-reverse β=1 N=5000", "resets, $N \\geq 1000$", (-40, 6))]:
        r = df[df.arm == arm].iloc[0]
        ax.annotate(text, (r.mino, r.maj), textcoords="offset points", xytext=off, fontsize=6.5)
    n_dead = int((df.mino < 1e-3).sum())
    ax.annotate(f"{n_dead} of {len(df)} arms: minority $<10^{{-3}}$", (0.0, 1.0), xytext=(0.05, 0.6),
                fontsize=6.5, arrowprops=dict(arrowstyle="->", lw=0.6))
    ax.set(xlim=(-0.03, 1.05), ylim=(0.4, 1.04), xlabel="final minority success",
           ylabel="final majority success")
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=7, handletextpad=0.2, borderaxespad=0)
    save(fig, "levers")


FIGURES = [sharing, odds_two_prompt, collapse, levers]

if __name__ == "__main__":
    words = sys.argv[1:]
    for f in FIGURES:
        if not words or any(w in f.__name__ for w in words):
            f()
