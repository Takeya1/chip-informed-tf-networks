"""ChIP features per (TF, target) from ChIP-Atlas peak files.

Peak files are MACS2 narrowPeak (q < 1e-5): chrom, start, end, name, score,
strand, fold enrichment, -log10 p, -log10 q, summit offset.

Per experiment and gene (peaks overlapping TSS +/- window):
  strength  percentile of the best peak's -log10 q within that experiment,
            so deep and shallow experiments are comparable
  distance  bp from the nearest summit to the nearest TSS
  n         number of distinct peaks
Per TF, cell line and gene (QC-passing experiments only):
  strength, proximity = exp(-distance / DIST_SCALE), peaks = min(n, CAP) / CAP
            each averaged over the experiments that detect binding
  fraction  supporting experiments / all experiments for the TF
  reproducibility  1 - 0.5 ** (supporting - 1); undefined with one experiment
"""
import numpy as np
import pandas as pd

from . import config as C

FEATURES = ["strength", "proximity", "peaks", "fraction", "reproducibility"]
MAIN_CHROMS = {f"chr{i}" for i in range(1, 23)} | {"chrX", "chrY"}


def load_tss(path, genes=None):
    """{chrom: (sorted TSS positions, gene symbols)} from UCSC refGene.txt(.gz)."""
    df = pd.read_csv(path, sep="\t", header=None, usecols=[2, 3, 4, 5, 12],
                     names=["chrom", "strand", "start", "end", "gene"])
    df = df[df.chrom.isin(MAIN_CHROMS)]
    if genes is not None:
        df = df[df.gene.isin(genes)]
    df["tss"] = np.where(df.strand == "+", df.start, df.end)
    df = df[["chrom", "tss", "gene"]].drop_duplicates().sort_values(["chrom", "tss"])
    return {c: (g.tss.to_numpy(np.int64), g.gene.to_numpy(object)) for c, g in df.groupby("chrom")}


def experiment_features(bed, tss, window=C.WINDOW):
    """DataFrame gene, strength, distance, n for one peak file."""
    empty = pd.DataFrame(columns=["gene", "strength", "distance", "n"])
    try:
        p = pd.read_csv(bed, sep="\t", header=None, usecols=[0, 1, 2, 8, 9],
                        names=["chrom", "start", "end", "q", "offset"])
    except pd.errors.EmptyDataError:
        return empty
    p["strength"] = p.q.rank(pct=True)
    parts = []
    for chrom, g in p.groupby("chrom"):
        if chrom not in tss:
            continue
        pos, genes = tss[chrom]
        start, end = g.start.to_numpy(np.int64), g.end.to_numpy(np.int64)
        # TSS whose window [tss - w, tss + w] overlaps the peak [start, end)
        lo = np.searchsorted(pos, start - window, side="right")
        hi = np.searchsorted(pos, end + window, side="left")
        count = np.maximum(hi - lo, 0)
        if count.sum() == 0:
            continue
        peak = np.repeat(np.arange(len(g)), count)
        t = np.concatenate([np.arange(a, b) for a, b in zip(lo, hi) if b > a])
        summit = (start + g.offset.to_numpy(np.int64))[peak]
        parts.append(pd.DataFrame({"gene": genes[t], "peak": g.index.to_numpy()[peak],
                                   "distance": np.abs(summit - pos[t]),
                                   "strength": g.strength.to_numpy()[peak]}))
    if not parts:
        return empty
    pairs = pd.concat(parts, ignore_index=True)
    # a gene can have several TSS: one row per (gene, peak), nearest TSS
    pairs = pairs.groupby(["gene", "peak"], as_index=False).agg(distance=("distance", "min"),
                                                                strength=("strength", "first"))
    return pairs.groupby("gene", as_index=False).agg(strength=("strength", "max"),
                                                     distance=("distance", "min"), n=("peak", "size"))


def aggregate(tf, per_experiment, scale=C.DIST_SCALE, cap=C.PEAK_CAP):
    """Combine a TF's experiments (list of experiment_features outputs)."""
    total = len(per_experiment)
    rows = [d for d in per_experiment if len(d)]
    if not rows:
        return pd.DataFrame(columns=["source", "target", "n_exp", "k"] + FEATURES)
    d = pd.concat(rows, ignore_index=True)
    d["proximity"] = np.exp(-d.distance.astype(float) / scale)
    d["peaks"] = np.minimum(d.n.astype(float), cap) / cap
    g = d.groupby("gene").agg(k=("n", "size"), strength=("strength", "mean"),
                              proximity=("proximity", "mean"), peaks=("peaks", "mean")).reset_index()
    g["fraction"] = g.k / total
    g["reproducibility"] = 1 - 0.5 ** (g.k - 1) if total >= 2 else np.nan
    g.insert(0, "source", tf)
    g["n_exp"] = total
    return g.rename(columns={"gene": "target"})[["source", "target", "n_exp", "k"] + FEATURES]
