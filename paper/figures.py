"""Page-sized figures for the paper, drawn from results_ext/.

Run from the project root:  python -m paper.figures
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

from ext import config as C
from ext.style import BLUE, ORANGE

OUT = C.ROOT / "paper" / "figures"
INK, MUTED = "#1a1a1a", "#5c5c5c"
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 9, "mathtext.fontset": "stix",
                     "axes.titlesize": 10, "savefig.dpi": 300})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


def workflow():
    fig, ax = plt.subplots(figsize=(6.3, 1.5))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    ax.axis("off")

    def box(x, y, w, h, text, edge=MUTED):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.5",
                                    fc="white", ec=edge, lw=1.3))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=INK, fontsize=8.5)

    def arrow(a, b):
        ax.annotate("", xy=b, xytext=a, arrowprops={"arrowstyle": "-|>", "color": MUTED, "lw": 1})

    box(0, 23, 20, 14, "CollecTRI\nsigned TF–target\nnetwork")
    box(0, 3, 20, 14, "ChIP-Atlas peaks\n4 cell lines")
    box(27, 23, 28, 14, "A: hard pruning\nkeep bound targets only", BLUE)
    box(27, 3, 28, 14, "B: soft weighting\n$w = s\\,[\\alpha + (1-\\alpha)\\,c]$", ORANGE)
    box(62, 13, 16, 14, "ULM activity\nper TF and\nexperiment")
    box(85, 13, 15, 14, "AUROC on\nKnockTF\nknockdowns")
    for y in (30, 10):
        arrow((20, 30), (27, y))
        arrow((20, 10), (27, y))
        arrow((55, y), (62, 20))
    arrow((78, 20), (85, 20))
    save(fig, "fig1_workflow.png")


def alpha_curve():
    fig, axes = plt.subplots(1, 4, figsize=(6.3, 2.0), sharey=True)
    for ax, line in zip(axes, C.CELL_LINES):
        d = pd.read_csv(C.OUT / "weighted" / f"{line}_alpha_curve.csv")
        d = d[d.context == "All"]
        comp = pd.read_csv(C.OUT / "weighted" / f"{line}_comparison.csv")
        hard = comp[(comp.context == "All") & (comp.network == "Hard pruned")].auroc.iloc[0]
        x = np.arange(len(C.ALPHAS))
        soft = d[d.kind == "soft"].set_index("alpha").loc[C.ALPHAS].auroc
        perm = d[d.kind == "permuted confidence"].set_index("alpha").loc[C.ALPHAS].auroc
        ax.axhline(hard, color=BLUE, lw=1.4, label="A: hard pruning")
        ax.plot(x, soft, "-o", color=ORANGE, ms=3.5, lw=1.4, label="B: soft weighting")
        ax.plot(x, perm, "--s", color=MUTED, ms=3, lw=1, label="Shuffled confidence")
        ax.set_title(line)
        ax.set_xticks(x, [f"{a:g}" for a in C.ALPHAS], rotation=90, fontsize=8)
        ax.set_xlabel("α")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("Pooled AUROC")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.0))
    fig.subplots_adjust(wspace=0.12)
    save(fig, "fig2_alpha.png")


if __name__ == "__main__":
    workflow()
    alpha_curve()
