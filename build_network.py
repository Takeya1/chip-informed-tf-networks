"""Build the LNCaP proof-of-concept network (outline steps 1-4).

CollecTRI edges are kept only where ChIP-Atlas shows the TF bound within
+/- N kb of the target's TSS in at least one LNCaP experiment.

Run:  python build_network.py --out results/
Outputs: collectri.csv, lncap_net.csv, table1_network_properties.csv,
         tf_coverage.csv, lncap_experiments.csv
"""
import argparse
import io
import os
import sys
import time

import pandas as pd
import requests

CHIPATLAS = "https://chip-atlas.dbcls.jp/data"
EXPERIMENT_LIST = f"{CHIPATLAS}/metadata/experimentList.tab"


def check_decoupler():
    """The scripts use the decoupler 2.x API (dc.op, dc.ds, dc.bm)."""
    import decoupler as dc
    if int(dc.__version__.split(".")[0]) < 2:
        sys.exit(f"decoupler {dc.__version__} is too old. Run: pip install -U \"decoupler>=2.1\"")
    return dc


def get(url, retries=3, **kw):
    """requests.get with a few retries; a 404 is returned, not raised."""
    for i in range(retries):
        try:
            r = requests.get(url, **kw)
            if r.status_code != 404:
                r.raise_for_status()
            return r
        except requests.RequestException as e:
            if i == retries - 1:
                raise
            print(f"  download failed ({type(e).__name__}), retrying in {10 * (i + 1)} s")
            time.sleep(10 * (i + 1))


def load_collectri(path=None):
    """CollecTRI as a source/target/weight table."""
    if path:
        return pd.read_csv(path)
    dc = check_decoupler()
    net = dc.op.collectri(organism="human")
    return net[["source", "target", "weight"]].copy()


def lncap_experiments(genome="hg38", cell_match="lncap", cache=None):
    """ChIP-seq experiments in LNCaP from ChIP-Atlas's experimentList.tab.

    The file is large, so it's streamed and filtered line by line.
    Columns used: 0 SRX, 1 genome, 2 antigen class, 3 antigen, 5 cell type.
    """
    if cache and os.path.exists(cache):
        return pd.read_csv(cache)
    print("Reading the ChIP-Atlas experiment list (a large file, this can take several minutes)...")
    for attempt in range(3):
        rows = []
        try:
            with get(EXPERIMENT_LIST, stream=True, timeout=120) as r:
                for raw in r.iter_lines():
                    f = raw.decode("utf-8", "replace").split("\t")
                    if len(f) < 6 or f[1] != genome:
                        continue
                    if f[2] != "TFs and others":
                        continue
                    if cell_match in f[5].lower():
                        rows.append({"srx": f[0], "antigen": f[3], "cell_type": f[5]})
            break
        except requests.RequestException as e:  # connection dropped mid-file
            if attempt == 2:
                raise
            print(f"  experiment list cut off ({type(e).__name__}), starting it again")
    df = pd.DataFrame(rows, columns=["srx", "antigen", "cell_type"])
    print(f"  {len(df)} {genome} LNCaP experiments on {df.antigen.nunique()} TFs")
    if cache:
        os.makedirs(os.path.dirname(cache) or ".", exist_ok=True)
        df.to_csv(cache, index=False)
    return df


def target_table(tf, genome="hg38", dist=5, cache_dir="chipatlas_cache"):
    """ChIP-Atlas Target Genes table for one TF, cached on disk."""
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"{tf}.{dist}.tsv")
    if not os.path.exists(path):
        url = f"{CHIPATLAS}/{genome}/target/{tf}.{dist}.tsv"
        r = get(url, timeout=300)
        if r.status_code == 404:
            return None
        with open(path + ".part", "wb") as fh:  # renamed only once complete
            fh.write(r.content)
        os.replace(path + ".part", path)
        time.sleep(0.5)  # be polite to the server
    return pd.read_csv(path, sep="\t")


def lncap_bound_targets(table, cell_match="lncap", min_score=1):
    """Genes with a peak in at least one LNCaP experiment column.

    Experiment columns are labelled with an SRX id and the cell type;
    the average and STRING columns are skipped.
    """
    gene_col = table.columns[0]
    exp_cols = [
        c for c in table.columns[1:]
        if cell_match in c.lower()
        and "average" not in c.lower()
        and "string" not in c.lower()
    ]
    if not exp_cols:
        return set(), 0
    scores = table[exp_cols].apply(pd.to_numeric, errors="coerce").fillna(0)
    bound = table.loc[(scores >= min_score).any(axis=1), gene_col]
    return set(bound.astype(str)), len(exp_cols)


def prune(collectri, bound, expressed=None, min_size=5):
    """Keep CollecTRI edges with LNCaP binding (and expression, if given)."""
    keep = [t in bound.get(s, ()) for s, t in zip(collectri.source, collectri.target)]
    net = collectri[keep].copy()
    if expressed is not None:
        net = net[net.target.isin(expressed)]
    return filter_min_size(net, min_size)


def filter_min_size(net, min_size=5):
    sizes = net.groupby("source").target.transform("size")
    return net[sizes >= min_size].copy()


def properties(nets, reference):
    """Table 1: size of each network next to the reference."""
    rows = []
    for name, net in nets.items():
        sizes = net.groupby("source").size()
        rows.append({
            "network": name,
            "TFs": net.source.nunique(),
            "edges": len(net),
            "median_regulon_size": float(sizes.median()) if len(sizes) else 0,
            "share_of_collectri_edges": round(len(net) / len(reference), 4),
        })
    return pd.DataFrame(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="results")
    p.add_argument("--collectri", help="local CollecTRI csv (else download)")
    p.add_argument("--tf-list", help="file of TFs to fetch (else from experimentList.tab)")
    p.add_argument("--expressed", help="file of genes LNCaP expresses, one per line (optional)")
    p.add_argument("--dist", type=int, default=5, choices=[1, 5, 10], help="TSS window in kb")
    p.add_argument("--min-size", type=int, default=5)
    p.add_argument("--cache", default="chipatlas_cache")
    a = p.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)

    ct = filter_min_size(load_collectri(a.collectri), a.min_size)
    ct.to_csv(os.path.join(a.out, "collectri.csv"), index=False)
    print(f"CollecTRI: {ct.source.nunique()} TFs, {len(ct)} edges")

    if a.tf_list:
        tfs = [l.strip() for l in open(a.tf_list) if l.strip()]
    else:
        exps = lncap_experiments(cache=os.path.join(a.cache, "lncap_experiments.csv"))
        exps.to_csv(os.path.join(a.out, "lncap_experiments.csv"), index=False)
        tfs = sorted(set(exps.antigen))
    tfs = [t for t in tfs if t in set(ct.source)]
    print(f"TFs with LNCaP ChIP-seq that are also in CollecTRI: {len(tfs)}")

    bound, coverage = {}, []
    for i, tf in enumerate(tfs, 1):
        table = target_table(tf, dist=a.dist, cache_dir=a.cache)
        if table is None:
            coverage.append({"tf": tf, "lncap_experiments": 0, "bound_genes": 0, "note": "no table"})
            continue
        genes, n_exp = lncap_bound_targets(table)
        bound[tf] = genes
        coverage.append({"tf": tf, "lncap_experiments": n_exp, "bound_genes": len(genes), "note": ""})
        print(f"[{i}/{len(tfs)}] {tf}: {n_exp} LNCaP experiments, {len(genes)} bound genes")
    pd.DataFrame(coverage).to_csv(os.path.join(a.out, "tf_coverage.csv"), index=False)

    expressed = None
    if a.expressed:
        expressed = {l.strip() for l in open(a.expressed) if l.strip()}

    poc = prune(ct, bound, expressed, a.min_size)
    poc.to_csv(os.path.join(a.out, "lncap_net.csv"), index=False)
    t1 = properties({"CollecTRI": ct, "LNCaP network": poc}, ct)
    t1.to_csv(os.path.join(a.out, "table1_network_properties.csv"), index=False)
    print(t1.to_string(index=False))
    if poc.empty:
        sys.exit("The LNCaP network is empty: check the column labels in one cached table.")


if __name__ == "__main__":
    main()
