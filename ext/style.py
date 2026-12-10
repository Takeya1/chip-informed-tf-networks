"""Shared figure style. Colours are a validated colour-blind-safe order and
follow the entity: a network keeps its colour in every figure."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
GREY, INK, MUTED = "#9a9a9a", "#191919", "#666666"

CELL = {"LNCaP": BLUE, "VCaP": ORANGE, "MCF-7": AQUA, "K562": YELLOW, "Pan": MAGENTA}
KIND = {"Full CollecTRI": GREY, "Hard pruned": BLUE, "Soft weighted": ORANGE,
        "Coverage-aware": AQUA, "Random pruned": YELLOW, "Shuffled": MAGENTA}

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.edgecolor": "#bbbbbb", "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "text.color": INK,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight",
})
