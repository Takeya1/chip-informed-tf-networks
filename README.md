# ChIP-seq evidence for transcription factor activity inference

BIOT E-104 final project. Does cell-line ChIP-seq evidence improve the CollecTRI
transcription factor network, and is it better used to **delete** unsupported
interactions or to **down-weight** them?

Networks are built from ChIP-Atlas binding data for LNCaP, VCaP, MCF-7 and K562,
scored with the univariate linear model (ULM) in decoupler 2.x, and benchmarked
on KnockTF knockdown experiments.

| Path | Contents |
|---|---|
| `build_network.py`, `benchmark.py` | first analysis: LNCaP hard-pruned network and its benchmark |
| `ext/` | soft weighting, controls, feature ablation and cross-tissue comparison |
| `EXTENSION.md` | definitions, assumptions, limitations and results for `ext/` |
| `paper/figures.py` | the figures used in the paper |
| `make_fake_data.py`, `ext/selftest.py` | offline checks on synthetic data |

No data are stored here: the scripts download them.

## Setup

Use Python 3.10 or newer. A fresh environment avoids an older decoupler 1.x install:

```
python3 -m venv biot-env
source biot-env/bin/activate
pip install -r requirements.txt
```

The reported results used Python 3.14.4, decoupler 2.3.1, pandas 3.1.2,
NumPy 2.5.5 and SciPy 1.18.1.

## Run

```
python build_network.py --out results     # LNCaP network
python benchmark.py --out results         # benchmark on KnockTF
python -m ext.run all                     # extension, written to results_ext/
python -m paper.figures                   # paper figures
```

Run them in this order: each step reads the previous one's output.

- `build_network.py` first reads ChIP-Atlas's experiment list (a large file, several minutes),
  then downloads one table per TF into `chipatlas_cache/`. If it stops partway, run it again:
  finished tables are kept and skipped.
- `benchmark.py` downloads KnockTF once and saves it as `results/knocktf.h5ad` for reruns.
- `ext.run` also downloads one peak file per ChIP-seq experiment. Single stages:
  `python -m ext.run <stage>` (see `EXTENSION.md`).

Options for `build_network.py`:
- `--dist 10` for a +/-10 kb window (default 5)
- `--expressed genes.txt` to keep only targets LNCaP expresses (one gene per line)
- `--tf-list tfs.txt` to skip the experiment list and name the TFs yourself

## Outputs of the first analysis (in `results/`)

| File | Contents |
|---|---|
| `table1_network_properties.csv` | size of each network |
| `tf_coverage.csv` | LNCaP experiments and bound genes per TF |
| `lncap_experiments.csv` | LNCaP ChIP-seq experiments used |
| `knocktf_tissues.csv` | KnockTF experiments per tissue |
| `benchmark_summary.csv`, `fig2_benchmark.png` | benchmark scores |
| `fig3_tradeoff.csv`, `fig3_tradeoff.png` | regulon shrinkage against change in rank |

Full CollecTRI ranks each TF against about 1,000 others, a pruned network against far fewer.
The fair comparisons are against **CollecTRI, same TFs** and the **size-matched random**
control. The shuffled network should sit near AUROC 0.5.

## Check without downloads

```
python make_fake_data.py testdata
python build_network.py --out testdata/results --collectri testdata/collectri_fake.csv --tf-list testdata/tfs.txt --cache testdata/cache
python benchmark.py --out testdata/results --knocktf testdata/knocktf_fake.h5ad
python -m ext.selftest testdata/ext
```

## If something breaks

| What you see | What to do |
|---|---|
| "decoupler ... is too old" or `module 'decoupler' has no attribute 'op'` | `pip install -U "decoupler>=2.1"` |
| "download failed ... retrying", then a ConnectionError or timeout | Run the same command again; cached files are skipped |
| CollecTRI download fails (omnipathdb.org) | Run again later; nothing else depends on it until it works |
| "TFs with LNCaP ChIP-seq ... : 0" | Open `chipatlas_cache/lncap_experiments.csv`. If it's empty, the experiment list's columns differ from what the script reads (SRX, genome, antigen class, antigen, cell type in columns 1, 2, 3, 4 and 6). Or pass `--tf-list` |
| "The LNCaP network is empty" | Open one file in `chipatlas_cache/` and check that LNCaP experiment column headers contain "lncap" |
| A wrong or partial table after a crash | Delete that one file in `chipatlas_cache/` and rerun |

## Data sources

CollecTRI and KnockTF (both loaded through [decoupler](https://decoupler.readthedocs.io)),
[ChIP-Atlas](https://chip-atlas.org) and the
[UCSC refGene table](https://hgdownload.soe.ucsc.edu/goldenPath/hg38/database/) (hg38).

## AI use

The code and notes were written with the help of Claude (Anthropic).
