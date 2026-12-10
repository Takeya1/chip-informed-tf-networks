"""ChIP-Atlas access, with on-disk caching (reruns skip finished files)."""
import os
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

from . import config as C

LIST_COLS = ["srx", "antigen", "cell_class", "cell_type", "reads", "pct_mapped", "pct_duplicate", "peaks"]


def parse_experiment_line(line, genome=C.GENOME):
    """experimentList.tab: 0 SRX, 1 genome, 2 antigen class, 3 antigen,
    4 cell type class, 5 cell type, 7 'reads,%mapped,%duplicate,peaks'."""
    f = line.split("\t")
    if len(f) < 8 or f[1] != genome or f[2] != "TFs and others":
        return None
    qc = (f[7].split(",") + ["", "", "", ""])[:4]
    return [f[0], f[3], f[4], f[5]] + qc


def experiments(cache_dir=None):
    """Every hg38 TF ChIP-seq experiment in ChIP-Atlas (all cell types)."""
    cache_dir = cache_dir or C.CACHE
    path = cache_dir / "experiments_hg38_tf.csv"
    if not path.exists():
        print("Streaming the ChIP-Atlas experiment list (about 390 MB)...", flush=True)
        for attempt in range(3):
            rows = []
            try:
                with requests.get(f"{C.CHIPATLAS}/metadata/experimentList.tab", stream=True, timeout=120) as r:
                    r.raise_for_status()
                    for raw in r.iter_lines():
                        row = parse_experiment_line(raw.decode("utf-8", "replace"))
                        if row:
                            rows.append(row)
                break
            except requests.RequestException:
                if attempt == 2:
                    raise
        cache_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows, columns=LIST_COLS).to_csv(path, index=False)
    df = pd.read_csv(path)
    for col in ["reads", "pct_mapped", "pct_duplicate", "peaks"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def of_cell_line(exps, label):
    return exps[exps.cell_type.str.lower() == label.lower()]


def fetch(url, path, retries=4):
    """Download once. Returns 'cached', 'ok' or 'missing' (404)."""
    path = str(path)
    if os.path.exists(path):
        return "cached"
    for i in range(retries):
        try:
            r = requests.get(url, timeout=600)
            if r.status_code == 404:
                return "missing"
            r.raise_for_status()
            with open(path + ".part", "wb") as fh:
                fh.write(r.content)
            os.replace(path + ".part", path)
            return "ok"
        except requests.RequestException:
            if i == retries - 1:
                return "failed"
            time.sleep(5 * (i + 1))


def fetch_many(jobs, workers=4, label=""):
    """jobs: [(url, path)]. A few parallel requests, to stay polite."""
    results = []
    with ThreadPoolExecutor(workers) as pool:
        for n, status in enumerate(pool.map(lambda j: fetch(*j), jobs), 1):
            results.append(status)
            if n % 100 == 0 or n == len(jobs):
                print(f"  {label}: {n}/{len(jobs)}", flush=True)
    return results


def bed_path(srx):
    return C.CACHE / "bed05" / f"{srx}.05.bed"


def table_path(tf):
    # same naming as build_network.py, so tables it cached are reused
    return C.CACHE / f"{tf}.{C.WINDOW // 1000}.tsv"


def bed_job(srx):
    return f"{C.CHIPATLAS}/{C.GENOME}/eachData/bed05/{srx}.05.bed", bed_path(srx)


def table_job(tf):
    return f"{C.CHIPATLAS}/{C.GENOME}/target/{tf}.{C.WINDOW // 1000}.tsv", table_path(tf)
