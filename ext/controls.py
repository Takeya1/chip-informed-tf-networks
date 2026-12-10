"""Randomised-control rerun on the ORIGINAL baseline networks (results/).

The first benchmark used a single shuffled network. Here: N_CONTROL shuffles and
N_CONTROL size-matched random prunings, scored overall and by context.

Run:  python -m ext.controls
"""
import decoupler as dc
import numpy as np
import pandas as pd

from . import config as C
from . import evaluate as E
from . import networks as N
from .style import BLUE, GREY, MAGENTA, YELLOW, plt

CONTEXTS = {
    "All": lambda o: np.ones(len(o), bool),
    "Prostate": lambda o: (o["Tissue.Type"] == "Prostate").to_numpy(),
    "LNCaP cells": lambda o: (o["Biosample.Name"] == "LNCaP").to_numpy(),
}


def run(net, expr, obs, pool, exps):
    """Score one network; TFs it lost (<TMIN targets) leave the pool, as in decoupler."""
    acts = E.activities(expr, net)
    p = [t for t in pool if t in acts.columns]
    e = [x for x in exps if obs.source[x] in p]
    return E.score(acts, obs.source, p, e)


def pooled_in(sc, obs, context):
    mask = CONTEXTS[context](obs.loc[sc.exps])
    return sc.pooled(mask.astype(float)) if mask.any() else np.nan


def main():
    out = C.OUT / "controls"
    out.mkdir(parents=True, exist_ok=True)
    expr, obs = E.load_knocktf(C.BASE / "knocktf.h5ad")
    ct = pd.read_csv(C.BASE / "collectri.csv")
    poc = pd.read_csv(C.BASE / "lncap_net.csv")

    acts_poc = E.activities(expr, poc)
    pool = sorted(acts_poc.columns)
    exps = [x for x in obs.index if obs.source[x] in pool]
    same = ct[ct.source.isin(pool)]
    real = {"LNCaP hard (baseline)": run(poc, expr, obs, pool, exps),
            "CollecTRI, same TFs": run(same, expr, obs, pool, exps)}

    # 1. the evaluator must reproduce the original decoupler benchmark
    base = pd.read_csv(C.BASE / "benchmark_summary.csv")
    base = base[(base.metric == "auroc")].set_index(["network", "group"])["mean"]
    original_shuffle = run(dc.pp.shuffle_net(poc, target=True, weight=False, seed=C.SEED), expr, obs, pool, exps)
    checks = []
    for name, key, sc in [("LNCaP network", "LNCaP hard (baseline)", real["LNCaP hard (baseline)"]),
                          ("CollecTRI, same TFs", "CollecTRI, same TFs", real["CollecTRI, same TFs"]),
                          ("Shuffled LNCaP network", None, original_shuffle)]:
        for group in ["All", "Prostate"]:
            new = pooled_in(sc, obs, group)
            checks.append({"network": name, "context": group, "original": base[(name, group)],
                           "recomputed": new, "abs_diff": abs(new - base[(name, group)])})
    checks = pd.DataFrame(checks)
    checks.to_csv(out / "reproduces_baseline.csv", index=False)
    print(checks.round(4).to_string(index=False))

    # 2. the rerun
    draws = []
    for i in range(C.N_CONTROL):
        for kind, net in [("Shuffled", N.shuffled(poc, C.SEED + i)),
                          ("Random pruned", N.random_pruned(poc, ct, C.SEED + i))]:
            sc = run(net, expr, obs, pool, exps)
            for context in CONTEXTS:
                draws.append({"control": kind, "draw": i, "context": context, "auroc": pooled_in(sc, obs, context)})
    draws = pd.DataFrame(draws)
    draws.to_csv(out / "control_draws.csv", index=False)

    rows = []
    for context in CONTEXTS:
        mask = CONTEXTS[context](obs.loc[exps])
        for name, sc in real.items():
            s = E.summarise(sc, mask)
            rows.append({"context": context, "network": name, "auroc": s["auroc"], "lo": s["auroc_lo"],
                         "hi": s["auroc_hi"], "experiments": s["experiments"], "tfs": s["tfs"]})
        for kind in ["Shuffled", "Random pruned"]:
            v = draws[(draws.control == kind) & (draws.context == context)].auroc.dropna()
            mine = real["LNCaP hard (baseline)"].pooled(mask.astype(float))
            rows.append({"context": context, "network": f"{kind} ({len(v)} draws)", "auroc": v.mean(),
                         "lo": v.quantile(0.025), "hi": v.quantile(0.975), "sd": v.std(),
                         "p_draw_ge_LNCaP": (1 + (v >= mine).sum()) / (1 + len(v)),
                         "experiments": int(mask.sum()), "tfs": len(set(real["LNCaP hard (baseline)"].tfs[mask]))})
    table = pd.DataFrame(rows)
    table.to_csv(out / "control_summary.csv", index=False)
    print(table.round(3).to_string(index=False))
    plot(draws, table, out / "fig_controls.png")


def plot(draws, table, path):
    fig, axes = plt.subplots(1, len(CONTEXTS), figsize=(3.6 * len(CONTEXTS), 2.9), sharey=True)
    bins = np.linspace(0.2, 1.0, 41)
    for ax, context in zip(axes, CONTEXTS):
        for kind, colour in [("Shuffled", MAGENTA), ("Random pruned", YELLOW)]:
            v = draws[(draws.control == kind) & (draws.context == context)].auroc.dropna()
            ax.hist(v, bins=bins, color=colour, alpha=0.7, label=kind)
        t = table[table.context == context].set_index("network")
        ax.axvline(t.auroc["LNCaP hard (baseline)"], color=BLUE, lw=2, label="LNCaP hard")
        ax.axvline(t.auroc["CollecTRI, same TFs"], color=GREY, lw=2, ls="--", label="CollecTRI, same TFs")
        ax.axvline(0.5, color="black", lw=0.6, ls=":")
        n = int(t.experiments.iloc[0])
        ax.set_title(f"{context} (n = {n} experiments)")
        ax.set_xlabel("Pooled AUROC")
    axes[0].set_ylabel(f"Draws (of {C.N_CONTROL})")
    axes[-1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
