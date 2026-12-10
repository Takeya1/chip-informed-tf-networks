"""Data stages: inventory -> download -> features."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import atlas as A
from . import config as C
from . import features as F
from . import scoring as S


def collectri():
    return pd.read_csv(C.BASE / "collectri.csv")


def refgene_path():
    return C.CACHE / "refGene.txt.gz"


def annotated_genes(ct):
    tss = F.load_tss(refgene_path(), set(ct.target))
    return {g for _, genes in tss.values() for g in genes}


def study_experiments(exps, ct):
    """Experiments in the compared cell lines on CollecTRI TFs, labelled by line."""
    parts = []
    for line, label in C.CELL_LINES.items():
        d = A.of_cell_line(exps, label)
        parts.append(d[d.antigen.isin(set(ct.source))].assign(line=line))
    return pd.concat(parts, ignore_index=True)


def inventory():
    out = C.OUT / "inventory"
    out.mkdir(parents=True, exist_ok=True)
    exps = A.experiments()
    ct = collectri()
    study = study_experiments(exps, ct)
    rows = []
    for line, label in C.CELL_LINES.items():
        every = A.of_cell_line(exps, label)
        mine = study[study.line == line]
        good = S.qc_pass(mine)
        rows.append({"network": line, "chipatlas_label": label, "experiments": len(every),
                     "antigens": every.antigen.nunique(), "on_collectri_tfs": len(mine),
                     "pass_qc": len(good), "collectri_tfs": mine.antigen.nunique(),
                     "collectri_tfs_pass_qc": good.antigen.nunique()})
    table = pd.DataFrame(rows)
    table.to_csv(out / "cell_lines.csv", index=False)
    print(table.to_string(index=False))
    study.to_csv(out / "experiments_used.csv", index=False)
    n = S.qc_pass(study).groupby(["antigen", "line"]).size().unstack(fill_value=0)
    n = n.reindex(columns=list(C.CELL_LINES), fill_value=0)
    n.to_csv(out / "tf_experiments_by_line.csv")
    print(f"TFs with a QC-passing experiment in all {len(C.CELL_LINES)} lines: {int((n > 0).all(axis=1).sum())}")
    three = [x for x in C.CELL_LINES if x != "VCaP"]
    print(f"TFs shared by {', '.join(three)}: {int((n[three] > 0).all(axis=1).sum())}")
    # other spellings that might be the same cell line (listed, never merged)
    near = exps[exps.cell_type.str.contains("lncap|vcap|mcf|k-?562", case=False, regex=True)]
    near.cell_type.value_counts().rename_axis("cell_type").reset_index(name="experiments") \
        .to_csv(out / "related_cell_type_labels.csv", index=False)


def download():
    exps = A.experiments()
    ct = collectri()
    study = study_experiments(exps, ct)
    tfs = sorted(set(study.antigen))
    (C.CACHE / "bed05").mkdir(parents=True, exist_ok=True)
    status = []
    for kind, names, job in [("target table", tfs, A.table_job), ("peak file", sorted(study.srx), A.bed_job)]:
        result = A.fetch_many([job(x) for x in names], label=f"{kind}s")
        status += [{"kind": kind, "name": n, "status": s} for n, s in zip(names, result)]
    status.append({"kind": "annotation", "name": "refGene.txt.gz",
                   "status": A.fetch(C.REFGENE_URL, refgene_path())})
    status = pd.DataFrame(status)
    (C.OUT / "inventory").mkdir(parents=True, exist_ok=True)
    status.to_csv(C.OUT / "inventory" / "download_status.csv", index=False)
    print(status.groupby(["kind", "status"]).size().to_string())
    if (status.status == "failed").any():
        raise SystemExit("Some downloads failed. Run this stage again; finished files are kept.")


_TSS = None


def _init(tss):
    global _TSS
    _TSS = tss


def _one(srx):
    return srx, F.experiment_features(A.bed_path(srx), _TSS)


def features():
    out = C.OUT / "features"
    out.mkdir(parents=True, exist_ok=True)
    exps = A.experiments()
    ct = collectri()
    study = study_experiments(exps, ct)
    have = study[[A.bed_path(s).exists() for s in study.srx]]
    print(f"peak files available: {len(have)} of {len(study)} experiments")
    tss = F.load_tss(refgene_path(), set(ct.target))
    with ProcessPoolExecutor(initializer=_init, initargs=(tss,)) as pool:
        per = dict(pool.map(_one, sorted(set(have.srx)), chunksize=8))
    for line in C.CELL_LINES:
        for tag, d in [("", S.qc_pass(have[have.line == line])), ("_noqc", have[have.line == line])]:
            parts = [F.aggregate(tf, [per[s] for s in g.srx]) for tf, g in d.groupby("antigen")]
            parts = [p for p in parts if len(p)]
            table = pd.concat(parts, ignore_index=True) if parts else F.aggregate("", [])
            table.to_csv(out / f"features_{line}{tag}.csv.gz", index=False)
            d.to_csv(out / f"experiments_{line}{tag}.csv", index=False)
            print(f"  {line}{tag or ' (QC)'}: {d.antigen.nunique()} TFs, {len(d)} experiments, {len(table)} TF-gene pairs")
    presence(ct, sorted(set(have.antigen)))


def presence(ct, tfs):
    """From the target tables: which experiments (any cell type) bind which CollecTRI target."""
    out = C.CACHE / "presence"
    out.mkdir(parents=True, exist_ok=True)
    targets = ct.groupby("source").target.apply(list)
    done = 0
    for tf in tfs:
        path = A.table_path(tf)
        if not path.exists():
            continue
        t = pd.read_csv(path, sep="\t")
        genes = targets[tf]
        cols = [c for c in t.columns[1:] if "|" in c and not c.endswith("|Average")]
        t = t.drop_duplicates(t.columns[0]).set_index(t.columns[0])
        m = t.reindex(genes)[cols].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy() >= 1
        np.savez_compressed(out / f"{tf}.npz", genes=np.array(genes, dtype=str),
                            srx=np.array([c.split("|")[0] for c in cols], dtype=str), bound=m)
        done += 1
    print(f"  binding presence matrices: {done} TFs")


def load_presence(tf):
    path = C.CACHE / "presence" / f"{tf}.npz"
    if not path.exists():
        return None
    z = np.load(path, allow_pickle=False)
    return z["genes"], z["srx"], z["bound"]
