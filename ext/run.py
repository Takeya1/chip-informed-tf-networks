"""Run the extension, one stage at a time or all of it.

    python -m ext.run all
    python -m ext.run inventory | download | features | controls | crosstissue | weighted | figures

Needs results/ (collectri.csv, lncap_net.csv, knocktf.h5ad) from the original scripts.
"""
import argparse
import platform
from importlib.metadata import version

from . import config as C
from . import controls, crosstissue, figures, prepare, weighted

STAGES = {"inventory": prepare.inventory, "download": prepare.download, "features": prepare.features,
          "controls": controls.main, "crosstissue": crosstissue.run, "weighted": weighted.run,
          "figures": figures.run}


def record():
    C.OUT.mkdir(parents=True, exist_ok=True)
    lines = [f"python {platform.python_version()}"]
    lines += [f"{p} {version(p)}" for p in ["decoupler", "anndata", "numpy", "pandas", "scipy", "numba", "matplotlib"]]
    keys = ["CELL_LINES", "WINDOW", "DIST_SCALE", "PEAK_CAP", "MIN_PEAKS", "ALPHAS", "TMIN",
            "N_BOOT", "N_CONTROL", "N_MATCH", "SEED"]
    lines += [f"{k} = {getattr(C, k)}" for k in keys]
    (C.OUT / "run_info.txt").write_text("\n".join(lines) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=list(STAGES) + ["all"])
    stage = p.parse_args().stage
    record()
    for name in (STAGES if stage == "all" else [stage]):
        print(f"\n=== {name} ===", flush=True)
        STAGES[name]()


if __name__ == "__main__":
    main()
