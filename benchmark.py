"""Benchmark the LNCaP network against CollecTRI on KnockTF (outline steps 5-7).

Run after build_network.py:  python benchmark.py --out results/
Outputs: benchmark_all.csv, benchmark_by_tissue.csv, benchmark_summary.csv,
         knocktf_tissues.csv, fig2_benchmark.png, fig3_tradeoff.csv/.png
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import decoupler as dc

if int(dc.__version__.split(".")[0]) < 2:
    raise SystemExit(f"decoupler {dc.__version__} is too old. Run: pip install -U \"decoupler>=2.1\"")

METRICS = ["auroc", "auprc", "1-qrank"]


def size_matched(poc, collectri, seed):
    """Per TF, the same number of targets drawn at random from its CollecTRI regulon."""
    rng = np.random.default_rng(seed)
    parts = []
    for tf, n in poc.groupby("source").size().items():
        reg = collectri[collectri.source == tf]
        idx = rng.choice(len(reg), size=min(n, len(reg)), replace=False)
        parts.append(reg.iloc[idx])
    return pd.concat(parts, ignore_index=True)


def networks(collectri, poc, n_random=10, seed=0):
    tfs = set(poc.source)
    nets = {
        "CollecTRI": collectri,
        "CollecTRI, same TFs": collectri[collectri.source.isin(tfs)],
        "LNCaP network": poc,
        "Shuffled LNCaP network": dc.pp.shuffle_net(poc, target=True, weight=False, seed=seed),
    }
    for s in range(n_random):
        nets[f"Size-matched random {s}"] = size_matched(poc, collectri, seed + s)
    return nets


def summarise(df):
    """Average the random runs into one row per metric (mean and SD)."""
    df = df.copy()
    df["network"] = df.net.str.replace(r"Size-matched random \d+", "Size-matched random", regex=True)
    keys = ["network", "metric"] + (["group"] if "group" in df else [])
    out = df.groupby(keys).score.agg(["mean", "std", "count"]).reset_index()
    return out


def rank_percentiles(adata, net, tfs):
    """Percentile rank of the knocked-down TF among the shared TFs (0 = most decreased)."""
    es, _ = dc.mt.ulm(adata.to_df(), net, tmin=5)
    es = es[[t for t in es.columns if t in tfs]]
    pct = es.rank(axis=1, method="average").sub(1).div(es.shape[1] - 1)
    out = []
    for exp, tf in adata.obs.source.items():
        if tf in pct.columns:
            out.append({"experiment": exp, "tf": tf, "percentile": pct.at[exp, tf]})
    return pd.DataFrame(out)


def plot_fig2(summary_all, summary_tissue, prostate, path):
    order = ["CollecTRI", "CollecTRI, same TFs", "LNCaP network", "Size-matched random", "Shuffled LNCaP network"]
    panels = [("All experiments", summary_all)]
    if summary_tissue is not None and prostate in set(summary_tissue.get("group", [])):
        panels.append((f"{prostate} experiments", summary_tissue[summary_tissue.group == prostate]))
    fig, axes = plt.subplots(len(panels), len(METRICS), figsize=(4 * len(METRICS), 3.2 * len(panels)), squeeze=False)
    for r, (title, s) in enumerate(panels):
        for c, m in enumerate(METRICS):
            ax = axes[r][c]
            d = s[s.metric == m].set_index("network").reindex(order).dropna(subset=["mean"])
            ax.barh(d.index, d["mean"], xerr=d["std"].fillna(0), color="0.6")
            ax.set_title(f"{title}: {m}", fontsize=9)
            ax.invert_yaxis()
            if m == "auroc":
                ax.axvline(0.5, ls="--", lw=0.8, color="k")
    fig.tight_layout()
    fig.savefig(path, dpi=200)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="results")
    p.add_argument("--knocktf", help="local KnockTF .h5ad (else download with decoupler)")
    p.add_argument("--tissue-col", default="Tissue.Type")
    p.add_argument("--prostate", default="Prostate", help="tissue label for the prostate subset")
    p.add_argument("--n-random", type=int, default=10)
    p.add_argument("--emin", type=int, default=5, help="min experiments per tissue group")
    a = p.parse_args(argv)

    ct = pd.read_csv(os.path.join(a.out, "collectri.csv"))
    poc = pd.read_csv(os.path.join(a.out, "lncap_net.csv"))
    tfs = set(poc.source)

    import anndata as ad
    saved = os.path.join(a.out, "knocktf.h5ad")
    if a.knocktf:
        adata = ad.read_h5ad(a.knocktf)
    elif os.path.exists(saved):  # reuse the first download on reruns
        adata = ad.read_h5ad(saved)
    else:
        print("Downloading KnockTF (large, a few minutes)...")
        adata = dc.ds.knocktf()  # log2FCs; keeps experiments where the TF itself fell by log2FC < -1
        adata.write_h5ad(saved)
    adata.obs[a.tissue_col].value_counts().rename_axis("tissue").reset_index(name="experiments") \
        .to_csv(os.path.join(a.out, "knocktf_tissues.csv"), index=False)
    print(f"KnockTF: {adata.n_obs} experiments")

    # Score only experiments whose TF is in the LNCaP network, so every network faces the same set
    adata = adata[adata.obs.source.isin(tfs)].copy()
    n_pro = int((adata.obs[a.tissue_col] == a.prostate).sum())
    print(f"Experiments on TFs in your network: {adata.n_obs} ({n_pro} {a.prostate})")
    if adata.n_obs == 0:
        raise SystemExit("No KnockTF experiments on TFs in your network.")

    nets = networks(ct, poc, a.n_random)
    kws = {"methods": ["ulm"], "tmin": 5}
    df_all = dc.bm.benchmark(adata=adata, net=nets, kws_decouple=kws)
    df_all.to_csv(os.path.join(a.out, "benchmark_all.csv"), index=False)
    s_all = summarise(df_all)

    s_tis = None
    try:
        df_tis = dc.bm.benchmark(adata=adata, net=nets, groupby=a.tissue_col, emin=a.emin, kws_decouple=kws)
        df_tis.to_csv(os.path.join(a.out, "benchmark_by_tissue.csv"), index=False)
        s_tis = summarise(df_tis)
    except Exception as e:  # too few experiments per tissue
        print(f"Tissue split skipped: {e}")

    summary = s_all.assign(group="All")
    if s_tis is not None:
        summary = pd.concat([summary, s_tis])
    summary.to_csv(os.path.join(a.out, "benchmark_summary.csv"), index=False)
    print(summary[summary.metric.isin(METRICS)].to_string(index=False))
    plot_fig2(s_all, s_tis, a.prostate, os.path.join(a.out, "fig2_benchmark.png"))

    # Figure 3: regulon shrinkage vs change in the knocked-down TF's rank
    r_ct = rank_percentiles(adata, nets["CollecTRI, same TFs"], tfs)
    r_poc = rank_percentiles(adata, poc, tfs)
    m = r_ct.merge(r_poc, on=["experiment", "tf"], suffixes=("_collectri", "_lncap"))
    m["change"] = m.percentile_lncap - m.percentile_collectri  # below 0 = your network ranks it better
    per_tf = m.groupby("tf").change.median().rename("median_rank_change").to_frame()
    per_tf["kept_fraction"] = poc.groupby("source").size() / ct[ct.source.isin(tfs)].groupby("source").size()
    per_tf["experiments"] = m.groupby("tf").size()
    per_tf.reset_index().to_csv(os.path.join(a.out, "fig3_tradeoff.csv"), index=False)

    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.scatter(per_tf.kept_fraction, per_tf.median_rank_change, s=12 + 4 * per_tf.experiments, alpha=0.7)
    ax.axhline(0, ls="--", lw=0.8, color="k")
    ax.set_xlabel("Share of CollecTRI regulon kept")
    ax.set_ylabel("Change in rank percentile (below 0 = better)")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "fig3_tradeoff.png"), dpi=200)
    print("Done. Figures and tables are in", a.out)


if __name__ == "__main__":
    main()
