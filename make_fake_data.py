import sys, os, numpy as np, pandas as pd, anndata as ad
d = sys.argv[1]; os.makedirs(d + "/cache", exist_ok=True)
rng = np.random.default_rng(0)
genes = [f"G{i:04d}" for i in range(2000)]
tfs = [f"TF{i:02d}" for i in range(30)]
rows, true = [], {}
for tf in tfs:
    tg = rng.choice(genes, 40, replace=False)
    w = rng.choice([1.0, -1.0], 40, p=[.8, .2])
    rows += [{"source": tf, "target": g, "weight": x} for g, x in zip(tg, w)]
    true[tf] = set(tg[:20])  # the half that really responds
ct = pd.DataFrame(rows); ct.to_csv(d + "/collectri_fake.csv", index=False)
chip_tfs = tfs[:15]
open(d + "/tfs.txt", "w").write("\n".join(chip_tfs + ["NOT_IN_COLLECTRI"]))
for tf in chip_tfs:
    reg = ct[ct.source == tf]
    sig = reg.weight.to_numpy()
    tab = pd.DataFrame({"Target_genes": genes})
    tab[f"{tf}|Average"] = rng.integers(0, 300, len(genes))
    lb = np.isin(genes, list(true[tf])) | (rng.random(len(genes)) < .02)
    tab["SRX100|LNCaP"] = np.where(lb, rng.integers(60, 900, len(genes)), 0)
    tab["SRX101|MCF-7"] = rng.integers(0, 900, len(genes))  # other cell line, must be ignored
    tab["SRX102|LNCaP clone FGC"] = 0
    tab["STRING"] = rng.integers(0, 999, len(genes))
    tab.to_csv(f"{d}/cache/{tf}.5.tsv", sep="\t", index=False)
# fake KnockTF
obs, X = [], []
for i in range(90):
    tf = tfs[i % 20]
    x = rng.normal(0, .5, len(genes))
    reg = ct[ct.source == tf]
    for g, w in zip(reg.target, reg.weight):
        if g in true[tf]:
            x[genes.index(g)] -= 1.5 * w
    X.append(x)
    obs.append({"source": tf, "type_p": -1, "Tissue.Type": "Prostate" if i % 3 == 0 else "Breast", "logFC": -2.0})
a = ad.AnnData(X=np.array(X), obs=pd.DataFrame(obs, index=[f"E{i}" for i in range(90)]), var=pd.DataFrame(index=genes))
a.write_h5ad(d + "/knocktf_fake.h5ad")
print("fake data in", d)
