"""Evidence classes and the confidence score.

c = mean of three groups, so correlated features are not counted twice:
    strength    : strength
    location    : mean(proximity, peaks)
    consistency : mean(fraction, reproducibility)
"""
import numpy as np
import pandas as pd

from . import config as C
from .features import FEATURES

GROUPS = {"strength": ["strength"], "location": ["proximity", "peaks"],
          "consistency": ["fraction", "reproducibility"]}

VARIANTS = {"full score": FEATURES}
VARIANTS.update({f"without {f}": [x for x in FEATURES if x != f] for f in FEATURES})
VARIANTS.update({f"only {f}": [f] for f in FEATURES})
VARIANTS["binary (bound = 1)"] = []


def evidence_table(ct, feats, assayed, annotated):
    """One row per CollecTRI edge with status and features.

    assayed   : TFs with at least one QC-passing experiment
    annotated : genes with a TSS, i.e. binding can be judged
    """
    ev = ct[["source", "target", "weight"]].merge(feats, on=["source", "target"], how="left")
    ev["status"] = np.select(
        [~ev.source.isin(assayed), ~ev.target.isin(annotated), ev.k.fillna(0) > 0],
        ["missing_tf", "missing_target", "positive"], default="negative")
    ev["c"] = confidence(ev)
    return ev


def confidence(ev, features=FEATURES):
    """Confidence in [0, 1] for positive edges, 0 otherwise.

    A feature that can't be computed (reproducibility with one experiment) is
    left out of the mean rather than counted as zero. If nothing is left, the
    edge counts as fully supported (c = 1), the same as binary evidence.
    """
    groups = []
    for members in GROUPS.values():
        use = [f for f in members if f in features]
        if use:
            groups.append(ev[use].astype(float).mean(axis=1))
    if groups:
        c = pd.concat(groups, axis=1).mean(axis=1).fillna(1.0).to_numpy()
    else:
        c = np.ones(len(ev))
    return np.where(ev.status.to_numpy() == "positive", np.clip(c, 0, 1), 0.0)


def qc_pass(exps, min_peaks=C.MIN_PEAKS):
    """Experiments that count as adequately assayed."""
    return exps[exps.peaks >= min_peaks]
