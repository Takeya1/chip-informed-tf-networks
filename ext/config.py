"""All fixed choices in one place. None of these are tuned on the benchmark,
except alpha, which is selected by leave-one-TF-out cross-validation."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# the environment variables exist so the self-test can run on synthetic data
BASE = Path(os.environ.get("BIOT_BASE", ROOT / "results"))        # original outputs: read only
OUT = Path(os.environ.get("BIOT_OUT", ROOT / "results_ext"))
CACHE = Path(os.environ.get("BIOT_CACHE", ROOT / "chipatlas_cache"))
FAST = os.environ.get("BIOT_FAST") == "1"                          # self-test only

CHIPATLAS = "https://chip-atlas.dbcls.jp/data"
REFGENE_URL = "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/database/refGene.txt.gz"
GENOME = "hg38"

# network name -> ChIP-Atlas cell type label (matched exactly, case-insensitive)
CELL_LINES = {"LNCaP": "LNCaP", "VCaP": "VCaP", "MCF-7": "MCF-7", "K562": "K-562"}
PAN = "Pan"
# KnockTF Tissue.Type values that count as "matched" for each network
CONTEXT = {
    "LNCaP": "Prostate",
    "VCaP": "Prostate",
    "MCF-7": "Mammary_gland",
    "K562": "Haematopoietic_and_lymphoid_tissue",
}

WINDOW = 5000            # bp each side of the TSS, same as the baseline network
DIST_SCALE = 2000        # bp, proximity = exp(-distance / DIST_SCALE)
PEAK_CAP = 3             # peak-count feature saturates here
MIN_PEAKS = 500          # QC: an experiment with fewer peaks is not "adequately assayed"
ALPHAS = [0, 0.05, 0.1, 0.25, 0.5, 0.75, 1]
TMIN = 5                 # minimum targets per regulon, as in the baseline
N_BOOT = 200 if FAST else 2000   # bootstrap replicates (resampling perturbed TFs)
N_CONTROL = 5 if FAST else 100   # shuffled / random-pruning draws
N_MATCH = 3 if FAST else 20      # draws for coverage- and size-matched cross-tissue networks
SEED = 0
