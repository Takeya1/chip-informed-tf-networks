"""All figures, drawn from the CSVs in results_ext/ (no recomputation)."""
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from . import config as C
from .style import AQUA, BLUE, GREY, INK, KIND, MUTED, ORANGE, plt

RAMP = LinearSegmentedColormap.from_list("blue", ["#f4f9ff", "#b6d5f8", "#6aabf1", "#257de0", "#1757ac", "#0e3d7e"])
SHORT = {"Haematopoietic_and_lymphoid_tissue": "Blood", "Mammary_gland": "Breast"}
NETWORKS = ["LNCaP", "VCaP", "MCF-7", "K562", "Pan", "Full CollecTRI", "Random pruned"]
CONTEXTS = ["All", "Prostate", "Mammary_gland", "Haematopoietic_and_lymphoid_tissue", "Other"]
MIN_CELL = 5  # fewer knockdown experiments than this: shown faded


def save(fig, name):
    out = C.OUT / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / name)
    plt.close(fig)
    print("  wrote", out / name)


def heatmap():
    sets = [(t, C.OUT / "crosstissue" / f"{t}_auroc.csv") for t in ["four_lines", "three_lines"]]
    sets = [(t, pd.read_csv(p)) for t, p in sets if p.exists()]
    if not sets:
        return
    fig, axes = plt.subplots(1, len(sets), figsize=(6.2 * len(sets), 4.1), squeeze=False,
                             gridspec_kw={"wspace": 0.35})
    for ax, (tag, d) in zip(axes[0], sets):
        d = d[d.design == "matched"]
        rows = [n for n in NETWORKS if n in set(d.network)]
        cols = [c for c in CONTEXTS if c in set(d.context)]
        v = d.pivot(index="network", columns="context", values="auroc").reindex(index=rows, columns=cols)
        n = d.groupby("context")[["experiments", "tfs"]].first()
        im = ax.imshow(v, cmap=RAMP, vmin=0.4, vmax=1.0, aspect="auto")
        for i, row in enumerate(rows):
            for j, col in enumerate(cols):
                x = v.iat[i, j]
                small = n.experiments[col] < MIN_CELL
                if small:  # too few experiments to read: fade the cell
                    ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, color="white", alpha=0.85))
                if np.isfinite(x):
                    ax.text(j, i, f"{x:.2f}", ha="center", va="center", fontsize=8,
                            color=MUTED if small else ("white" if x > 0.7 else INK))
                if C.CONTEXT.get(row) == col:
                    ax.add_patch(Rectangle((j - 0.47, i - 0.47), 0.94, 0.94, fill=False, ec=ORANGE, lw=2.2))
        ax.set_xticks(range(len(cols)), [f"{SHORT.get(c, c)}\n{n.experiments[c]} exp\n{n.tfs[c]} TF" for c in cols],
                      fontsize=7)
        ax.set_yticks(range(len(rows)), rows)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title({"four_lines": "TFs shared by all four lines", "three_lines": "TFs shared without VCaP"}[tag])
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8, label="Pooled AUROC (0.5 = chance)")
    fig.text(0.01, -0.06, "Orange box: tissue-matched. Networks are matched for TFs, ChIP experiments per TF and regulon size.\n"
             f"Faded cells have fewer than {MIN_CELL} knockdown experiments and should not be interpreted.",
             color=MUTED, fontsize=8)
    save(fig, "fig_crosstissue_heatmap.png")


def pairwise():
    path = C.OUT / "crosstissue" / "pairwise.csv"
    if not path.exists():
        return
    d = pd.read_csv(path)
    if "diff" not in d:
        return
    rows, cols = list(C.CELL_LINES), list(C.CELL_LINES) + [C.PAN]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    cmap = LinearSegmentedColormap.from_list("div", ["#b8461a", "#f47230", "#efefef", "#257de0", "#0e3d7e"])
    for i, line in enumerate(rows):
        for j, other in enumerate(cols):
            r = d[(d.matched == line) & (d.comparator == other)]
            if r.empty:
                continue
            r = r.iloc[0]
            if not np.isfinite(r["diff"]):
                ax.text(j, i, "too few\nshared TFs", ha="center", va="center", fontsize=7, color=MUTED)
                continue
            small = r.experiments < MIN_CELL
            colour = "#f4f4f4" if small else cmap((np.clip(r["diff"], -0.2, 0.2) + 0.2) / 0.4)
            ax.add_patch(Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, color=colour))
            strong = not small and abs(r["diff"]) > 0.11
            ax.text(j, i, f"{r['diff']:+.2f}\n{int(r.experiments)} exp, {int(r.shared_tfs)} TF", ha="center",
                    va="center", fontsize=7, color=MUTED if small else ("white" if strong else INK))
    ax.set_xlim(-0.5, len(cols) - 0.5)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(rows)), [f"{x} ({SHORT.get(C.CONTEXT[x], C.CONTEXT[x])})" for x in rows])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("Compared against")
    ax.set_ylabel("Tissue-matched network")
    ax.set_title("AUROC difference on knockdowns in the matched tissue")
    fig.text(0.01, -0.05, f"Blue: matched network scores higher. Grey cells have fewer than {MIN_CELL} experiments.",
             color=MUTED, fontsize=8)
    save(fig, "fig_crosstissue_pairwise.png")


def lines_with(suffix):
    return [x for x in C.CELL_LINES if (C.OUT / "weighted" / f"{x}_{suffix}.csv").exists()]


def alpha_curve():
    lines = lines_with("alpha_curve")
    if not lines:
        return
    fig, axes = plt.subplots(1, len(lines), figsize=(3.3 * len(lines), 3.2), sharey=True, squeeze=False)
    x = np.arange(len(C.ALPHAS))
    for ax, line in zip(axes[0], lines):
        d = pd.read_csv(C.OUT / "weighted" / f"{line}_alpha_curve.csv")
        d = d[d.context == "All"]
        soft = d[d.kind == "soft"].set_index("alpha").loc[C.ALPHAS]
        perm = d[d.kind == "permuted confidence"].set_index("alpha").loc[C.ALPHAS]
        ax.fill_between(x, soft.auroc_lo, soft.auroc_hi, color=ORANGE, alpha=0.15, lw=0)
        ax.plot(x, soft.auroc, color=ORANGE, lw=2, marker="o", ms=5)
        ax.plot(x, perm.auroc, color=MUTED, lw=1.5, ls="--", marker="s", ms=4)
        cmp = pd.read_csv(C.OUT / "weighted" / f"{line}_comparison.csv")
        hard = cmp[(cmp.context == "All") & (cmp.network == "Hard pruned")].auroc.iloc[0]
        ax.axhline(hard, color=BLUE, lw=1.5)
        ax.set_xticks(x, [f"{a:g}" for a in C.ALPHAS])
        ax.set_xlabel("alpha")
        ax.set_title(f"{line} ({int(soft.experiments.iloc[0])} exp, {int(soft.tfs.iloc[0])} TFs)")
    axes[0][0].set_ylabel("Pooled AUROC (95% TF bootstrap)")
    handles = [Line2D([], [], color=ORANGE, marker="o", label="Soft weighted"),
               Line2D([], [], color=MUTED, ls="--", marker="s", label="Confidence permuted within TF"),
               Line2D([], [], color=BLUE, label="Hard pruned")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.13))
    fig.suptitle("alpha = 1 is unmodified CollecTRI", fontsize=8, color=MUTED, y=1.02)
    save(fig, "fig_auroc_vs_alpha.png")


def kind_of(name):
    for k in ["Full CollecTRI", "Hard pruned", "Soft weighted", "Coverage-aware", "Random pruned"]:
        if name.startswith(k):
            return k


def coverage():
    lines = lines_with("coverage")
    if not lines:
        return
    fig, axes = plt.subplots(2, len(lines), figsize=(3.3 * len(lines), 5.8), sharex=True, sharey="row", squeeze=False)
    for j, line in enumerate(lines):
        d = pd.read_csv(C.OUT / "weighted" / f"{line}_coverage.csv")
        for i, col in enumerate(["auroc", "coverage_adjusted_auroc"]):
            ax = axes[i][j]
            for _, r in d.iterrows():
                kind = kind_of(r.network)
                zero = r.network.endswith("alpha=0")
                if kind == "Hard pruned":
                    ax.scatter(r.experiment_coverage, r[col], s=150, facecolor="none", edgecolor=BLUE,
                               linewidth=2, zorder=4)
                else:
                    ax.scatter(r.experiment_coverage, r[col], s=55,
                               marker="o" if zero or "alpha" not in r.network else "D",
                               color=KIND[kind], edgecolor="white", linewidth=1, zorder=3)
            ax.grid(color="#eeeeee", lw=0.8)
        axes[0][j].set_title(line)
        axes[1][j].set_xlabel("Experiments scorable")
    axes[0][0].set_ylabel("AUROC on what it covers")
    axes[1][0].set_ylabel("Coverage-adjusted AUROC\n(uncovered = 0.5)")
    handles = [Line2D([], [], color=KIND[k], marker="o", ls="", label=k) for k in
               ["Full CollecTRI", "Hard pruned", "Soft weighted", "Coverage-aware", "Random pruned"]]
    handles.append(Line2D([], [], color=INK, marker="D", ls="", label="diamond: alpha > 0"))
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.07))
    save(fig, "fig_coverage_vs_auroc.png")


def tf_level():
    lines = [x for x in lines_with("tf_level") if x in ("LNCaP", "K562")] or lines_with("tf_level")
    if not lines:
        return
    data = [pd.read_csv(C.OUT / "weighted" / f"{x}_tf_level.csv").set_index("tf") for x in lines]
    height = max(len(d) for d in data) * 0.17 + 1.4
    fig, axes = plt.subplots(1, len(lines), figsize=(4.6 * len(lines), height), squeeze=False,
                             gridspec_kw={"wspace": 0.4})
    series = [("Full CollecTRI", GREY, "o"), ("Hard pruned", BLUE, "o"), ("Soft weighted (CV alpha)", ORANGE, "D")]
    for ax, line, d in zip(axes[0], lines, data):
        d = d.sort_values("Full CollecTRI")
        y = np.arange(len(d))
        vals = d[[s for s, _, _ in series]]
        ax.hlines(y, vals.min(axis=1), vals.max(axis=1), color="#dddddd", lw=2)
        for name, colour, marker in series:
            ax.scatter(d[name], y, s=26, color=colour, marker=marker, edgecolor="white", linewidth=0.6,
                       label=name, zorder=3)
        ax.set_yticks(y, [f"{t} ({n})" for t, n in zip(d.index, d.experiments)], fontsize=7)
        ax.axvline(0.5, color=INK, lw=0.6, ls=":")
        ax.set_xlim(-0.03, 1.03)
        ax.set_title(f"{line}: TF (knockdown experiments)")
        ax.set_xlabel("Mean per-experiment AUROC")
    axes[0][-1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    save(fig, "fig_tf_level.png")


def ablation():
    lines = lines_with("ablation")
    if not lines:
        return
    fig, axes = plt.subplots(1, len(lines), figsize=(3.2 * len(lines), 3.9), sharey=True, squeeze=False)
    for ax, line in zip(axes[0], lines):
        d = pd.read_csv(C.OUT / "weighted" / f"{line}_ablation.csv")
        d = d[(d.alpha == 0) & (d.variant != "full score")]
        y = np.arange(len(d))
        ax.hlines(y, d.diff_lo, d.diff_hi, color=AQUA, lw=2)
        ax.scatter(d["diff"], y, s=30, color=AQUA, zorder=3)
        ax.axvline(0, color=INK, lw=0.7)
        ax.set_yticks(y, d.variant, fontsize=8)
        ax.invert_yaxis()
        ax.set_title(line)
        ax.set_xlabel("AUROC minus full score")
    fig.suptitle("Feature ablation at alpha = 0 (paired 95% TF bootstrap)", fontsize=9, y=1.02)
    save(fig, "fig_ablation.png")


def evidence():
    path = C.OUT / "weighted" / "evidence_edges.csv"
    if not path.exists():
        return
    d = pd.read_csv(path)
    parts = [("positive", "bound", BLUE), ("negative", "assayed, not bound", ORANGE),
             ("missing_tf", "TF not assayed", "#d0d0d0"), ("missing_target", "target not annotated", "#6f6f6f")]
    scopes = list(d.scope.unique())
    fig, axes = plt.subplots(len(scopes), 1, figsize=(7, 1.9 * len(scopes)), squeeze=False)
    for ax, scope in zip(axes[:, 0], scopes):
        s = d[d.scope == scope].set_index("network")
        left = np.zeros(len(s))
        for key, label, colour in parts:
            share = (s[key] / s.edges).to_numpy()
            ax.barh(s.index, share, left=left, color=colour, label=label, edgecolor="white", linewidth=1.5, height=0.7)
            for i, (l, w) in enumerate(zip(left, share)):
                if w > 0.07:
                    ax.text(l + w / 2, i, f"{w:.0%}", ha="center", va="center", fontsize=7,
                            color="white" if key == "positive" else INK)
            left += share
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_title(f"{scope} (n = {int(s.edges.iloc[0]):,})", fontsize=9)
    axes[-1, 0].set_xlabel("Share of edges")
    axes[0, 0].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    save(fig, "fig_evidence_summary.png")


def run():
    for f in [heatmap, pairwise, alpha_curve, coverage, tf_level, ablation, evidence]:
        f()
