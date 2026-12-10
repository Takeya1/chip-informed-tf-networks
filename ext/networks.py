"""Network variants. An evidence table has one row per CollecTRI edge:

source, target, weight (signed CollecTRI weight), status, c

status: positive       TF adequately assayed, binding detected at this target
        negative       TF adequately assayed, no binding detected
        missing_tf     no suitable experiment for the TF
        missing_target the target has no TSS annotation, so binding can't be judged
c:      confidence in [0, 1] for positive edges, 0 otherwise
"""
import numpy as np
import pandas as pd

from . import config as C

COLS = ["source", "target", "weight"]


def min_size(net, tmin=C.TMIN):
    """Drop zero-weight edges, then TFs with fewer than tmin targets."""
    net = net[net.weight != 0]
    n = net.groupby("source").target.transform("size")
    return net.loc[n >= tmin, COLS].reset_index(drop=True)


def hard(ev):
    """Keep only edges with detected binding, original weights (assayed TFs only)."""
    return min_size(ev[ev.status == "positive"])


def soft(ev, alpha, coverage_aware, c=None):
    """w = s * (alpha + (1 - alpha) * c).

    coverage_aware=True keeps the CollecTRI weight of unassayed TFs.
    coverage_aware=False treats them like negative evidence (c = 0).
    Targets that can't be judged always keep their CollecTRI weight.

    Note: ULM is unchanged by multiplying a whole regulon by a positive
    constant, so for alpha > 0 the two settings give the same activities for
    unassayed TFs. They differ at alpha = 0.
    """
    c = ev.c.to_numpy(float) if c is None else np.asarray(c, float)
    factor = alpha + (1 - alpha) * c
    status = ev.status.to_numpy()
    keep = status == "missing_target"
    if coverage_aware:
        keep |= status == "missing_tf"
    out = ev[COLS].copy()
    out["weight"] = ev.weight.to_numpy(float) * np.where(keep, 1.0, factor)
    return min_size(out)


def permute_confidence(ev, seed):
    """Control for soft weighting: shuffle (status, c) among each TF's judged edges."""
    rng = np.random.default_rng(seed)
    c = ev.c.to_numpy(float).copy()
    judged = ev.status.isin(["positive", "negative"]).to_numpy()
    for _, idx in ev.groupby("source", sort=True).indices.items():
        idx = idx[judged[idx]]
        c[idx] = c[rng.permutation(idx)]
    return c


def shuffled(net, seed):
    """Permute targets across the whole network (as dc.pp.shuffle_net does)."""
    out = net[COLS].copy()
    t = net.target.to_numpy(dtype=object).copy()
    np.random.default_rng(seed).shuffle(t)
    out["target"] = t
    return out.drop_duplicates(["source", "target"]).reset_index(drop=True)


def random_pruned(pruned, full, seed):
    """Per TF, as many edges as `pruned`, drawn at random from its full regulon."""
    rng = np.random.default_rng(seed)
    sizes = pruned.groupby("source").size()
    groups = full.groupby("source").indices
    take = np.concatenate([rng.choice(groups[tf], size=min(n, len(groups[tf])), replace=False)
                           for tf, n in sizes.items()])
    return full.iloc[take][COLS].reset_index(drop=True)
