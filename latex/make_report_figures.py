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
import pandas as pd  # noqa: E402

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


FIGURES = [sharing]

if __name__ == "__main__":
    words = sys.argv[1:]
    for f in FIGURES:
        if not words or any(w in f.__name__ for w in words):
            f()
