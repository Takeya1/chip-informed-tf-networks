"""Offline check of the extension on synthetic data (no downloads).

    python -m ext.selftest <empty folder>
"""
import os
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve()
os.environ.update(BIOT_BASE=str(ROOT / "results"), BIOT_OUT=str(ROOT / "results_ext"),
                  BIOT_CACHE=str(ROOT / "cache"), BIOT_FAST="1")

import anndata as ad  # noqa: E402
import decoupler as dc  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import config as C  # noqa: E402
from . import crosstissue, evaluate as E, features as F, figures, networks as N, prepare, weighted  # noqa: E402

rng = np.random.default_rng(1)
GENES = [f"G{i:04d}" for i in range(1200)]
TFS = [f"TF{i:02d}" for i in range(24)]
TSS = {g: 100_000 * (i + 1) for i, g in enumerate(GENES)}
TISSUES = ["Prostate", "Mammary_gland", "Haematopoietic_and_lymphoid_tissue", "Liver"]
LABELS = ["LNCAP", "VCaP", "MCF-7", "K-562", "Hep G2"]


def make():
    for d in [C.BASE, C.CACHE / "bed05"]:
        d.mkdir(parents=True, exist_ok=True)
    rows, true = [], {}
    for tf in TFS:
        targets = rng.choice(GENES, 40, replace=False)
        rows += [(tf, g, w) for g, w in zip(targets, rng.choice([1.0, -1.0], 40, p=[.8, .2]))]
        true[tf] = list(targets[:20])
    ct = pd.DataFrame(rows, columns=["source", "target", "weight"])
    ct.to_csv(C.BASE / "collectri.csv", index=False)

    exps, tables, srx = [], {}, 0
    for t, tf in enumerate(TFS[:18]):
        cols = {}
        for label in LABELS:
            if label == "VCaP" and t >= 12:
                continue
            for r in range(int(rng.integers(1, 4))):
                srx += 1
                name = f"SRX{srx:05d}"
                bad = r == 2
                exps.append((name, tf, "x", label, 3e7, 90, 10, 100 if bad else 2000))
                bound = [g for g in true[tf] if rng.random() < .8] + list(rng.choice(GENES, 30, replace=False))
                peaks, hit = [], set()
                for k, g in enumerate(sorted(set(bound))):
                    offset = int(rng.integers(-7000, 7000)) if k % 7 == 0 else int(rng.integers(-1500, 1500))
                    start = TSS[g] + offset - 100
                    peaks.append(("chr1", start, start + 200, f"p{k}", 100, ".", 3.0, 20.0, float(rng.uniform(5, 50)), 100))
                    if start < TSS[g] + 5000 and start + 200 > TSS[g] - 5000:
                        hit.add(g)
                pd.DataFrame(peaks).to_csv(C.CACHE / "bed05" / f"{name}.05.bed", sep="\t", header=False, index=False)
                cols[f"{name}|{label}"] = [500 if g in hit else 0 for g in GENES]
        table = pd.DataFrame({"Target_genes": GENES, f"{tf}|Average": 1, **cols, "STRING": 0})
        table.to_csv(C.CACHE / f"{tf}.5.tsv", sep="\t", index=False)
    cols = ["srx", "antigen", "cell_class", "cell_type", "reads", "pct_mapped", "pct_duplicate", "peaks"]
    pd.DataFrame(exps, columns=cols).to_csv(C.CACHE / "experiments_hg38_tf.csv", index=False)
    ref = [(0, f"NM{i}", "chr1", "+", TSS[g], TSS[g] + 1000, 0, 0, 1, "0,", "1,", 0, g) for i, g in enumerate(GENES)]
    pd.DataFrame(ref).to_csv(C.CACHE / "refGene.txt.gz", sep="\t", header=False, index=False)

    obs, X = [], []
    for i in range(160):
        tf = TFS[i % 20]
        x = rng.normal(0, 1.0, len(GENES))
        reg = ct[ct.source == tf]
        for g, w in zip(reg.target, reg.weight):
            if g in true[tf]:
                x[GENES.index(g)] -= 0.7 * w
        X.append(x)
        tissue = TISSUES[(i // 3) % 4]
        obs.append({"source": tf, "type_p": -1, "Tissue.Type": tissue, "Biosample.Name": "LNCaP"})
    a = ad.AnnData(X=np.array(X), obs=pd.DataFrame(obs, index=[f"E{i}" for i in range(160)]),
                   var=pd.DataFrame(index=GENES))
    a.write_h5ad(C.BASE / "knocktf.h5ad")
    expr, o = E.load_knocktf(C.BASE / "knocktf.h5ad")
    base = N.min_size(ct[[g in true[s] for s, g in zip(ct.source, ct.target)]])
    base.to_csv(C.BASE / "lncap_net.csv", index=False)
    return ct, expr, o


def unit_checks(ct, expr, obs):
    # 1. window overlap, nearest summit and peak counting
    bed = ROOT / "tiny.bed"
    rows = [("chr1", 100_900, 101_100, "a", 1, ".", 1, 1, 30.0, 100),   # 1 kb from TSS
            ("chr1", 104_900, 105_100, "b", 1, ".", 1, 1, 10.0, 100),   # overlaps the 5 kb edge
            ("chr1", 105_000, 105_200, "c", 1, ".", 1, 1, 99.0, 100)]   # just outside
    pd.DataFrame(rows).to_csv(bed, sep="\t", header=False, index=False)
    got = F.experiment_features(bed, {"chr1": (np.array([100_000]), np.array(["A"], dtype=object))})
    assert len(got) == 1 and got.n[0] == 2 and got.distance[0] == 1000 and abs(got.strength[0] - 2 / 3) < 1e-9, got
    # 2. evaluator equals decoupler's benchmark
    a = ad.read_h5ad(C.BASE / "knocktf.h5ad")
    ref = dc.bm.benchmark(adata=a, net=ct, metrics=["auc"], kws_decouple={"methods": ["ulm"], "tmin": 5})
    acts = E.activities(expr, ct)
    exps = [x for x in obs.index if obs.source[x] in acts.columns]
    mine = E.score(acts, obs.source, sorted(acts.columns), exps).pooled()
    theirs = float(ref[ref.metric == "auroc"].score.iloc[0])
    assert abs(mine - theirs) < 2e-3, (mine, theirs)
    # 3. ULM ignores a constant factor on a regulon
    assert np.allclose(E.activities(expr, ct.assign(weight=ct.weight * 0.05)), acts, atol=1e-4)
    print("unit checks passed")


def main():
    ct, expr, obs = make()
    unit_checks(ct, expr, obs)
    prepare.inventory()
    prepare.features()
    crosstissue.run()
    weighted.run()
    figures.run()
    print("\nself-test finished")


if __name__ == "__main__":
    main()
