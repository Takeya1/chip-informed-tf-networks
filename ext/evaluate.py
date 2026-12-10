"""ULM activities, AUROC, TF-grouped bootstrap and leave-one-TF-out selection.

Pooled AUROC matches decoupler's benchmark: expression is sign-flipped for
knockdowns, scores are divided by the largest |score| in each experiment, and
all experiment x TF pairs are ranked together.

It is computed from a matrix M[i, j] = number of negatives in experiment j that
score below the positive of experiment i (ties count 1/2), so that any
re-weighting of experiments (bootstrap, hold-out) is a cheap w' M w.
"""
from dataclasses import dataclass

import anndata as ad
import decoupler as dc
import numpy as np
import pandas as pd

from . import config as C


def load_knocktf(path):
    """Sign-adjusted expression (perturbed TF should score HIGH) and metadata."""
    a = ad.read_h5ad(path)
    x = np.asarray(a.X, dtype=float) * a.obs["type_p"].to_numpy()[:, None]
    expr = pd.DataFrame(x, index=a.obs_names, columns=a.var_names)
    obs = a.obs.copy()
    obs["source"] = obs["source"].astype(str)
    return expr, obs


def activities(expr, net, tmin=C.TMIN):
    """Experiments x TFs ULM scores. Zero-weight edges are removed first."""
    net = net.loc[net.weight != 0, ["source", "target", "weight"]]
    es, _ = dc.mt.ulm(expr, net, tmin=tmin, verbose=False)
    return es


@dataclass
class Scored:
    """One network evaluated on a fixed TF pool and experiment list."""
    M: np.ndarray        # experiments x experiments, see module docstring
    n_neg: np.ndarray    # negatives per experiment
    per_exp: np.ndarray  # per-experiment AUROC (1 = perturbed TF ranked first)
    exps: list
    tfs: np.ndarray      # perturbed TF of each experiment
    s: np.ndarray = None        # normalised experiments x pool scores
    pos_col: np.ndarray = None  # pool column of the perturbed TF

    def pooled(self, w=None):
        w = np.ones(len(self.exps)) if w is None else w
        den = w.sum() * (w @ self.n_neg)
        return float(w @ self.M @ w / den) if den > 0 else np.nan

    def mean_per_exp(self, w=None):
        w = np.ones(len(self.exps)) if w is None else w
        return float(w @ self.per_exp / w.sum()) if w.sum() > 0 else np.nan


def from_matrix(s, pos_col, exps, tfs):
    """Build a Scored from an already normalised experiments x pool matrix."""
    n = len(exps)
    pos = s[np.arange(n), pos_col]
    M = np.zeros((n, n))
    n_neg = np.full(n, s.shape[1] - 1, dtype=float)
    per_exp = np.zeros(n)
    for j in range(n):
        neg = np.sort(np.delete(s[j], pos_col[j]))
        below = np.searchsorted(neg, pos, side="left")
        upto = np.searchsorted(neg, pos, side="right")
        M[:, j] = (below + upto) / 2
        per_exp[j] = M[j, j] / n_neg[j]
    return Scored(M, n_neg, per_exp, list(exps), tfs, s, pos_col)


def score(acts, source, pool, exps):
    """Evaluate activities on experiments `exps`, ranking among the TFs in `pool`."""
    pool = list(pool)
    missing = set(pool) - set(acts.columns)
    if missing:
        raise ValueError(f"{len(missing)} pool TFs have no activity, e.g. {sorted(missing)[:3]}")
    col = {t: i for i, t in enumerate(pool)}
    tfs = source.loc[exps].to_numpy()
    s = acts.loc[exps, pool].to_numpy(float)
    norm = np.nanmax(np.abs(s), axis=1)
    norm[norm == 0] = 1.0
    return from_matrix(s / norm[:, None], np.array([col[t] for t in tfs]), exps, tfs)


def average(scored):
    """Mean over repeated draws of the same experiments (AUROCs are averaged)."""
    first = scored[0]
    return Scored(np.mean([s.M for s in scored], axis=0), first.n_neg,
                  np.mean([s.per_exp for s in scored], axis=0), first.exps, first.tfs)


def tf_weights(tfs, n_boot=C.N_BOOT, seed=C.SEED):
    """Bootstrap weights that resample whole TFs (experiments on a TF move together)."""
    uniq, inv = np.unique(tfs, return_inverse=True)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    counts = np.stack([np.bincount(d, minlength=len(uniq)) for d in draws])
    return counts[:, inv].astype(float)


def interval(values):
    values = np.asarray(values)
    values = values[~np.isnan(values)]
    return (float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))) if len(values) else (np.nan, np.nan)


def summarise(sc, mask=None, W=None):
    """Pooled and per-experiment AUROC with 95% TF-bootstrap intervals."""
    mask = np.ones(len(sc.exps), bool) if mask is None else np.asarray(mask, bool)
    W = tf_weights(sc.tfs[mask]) if W is None else W
    base = mask.astype(float)
    full = np.zeros((len(W), len(mask)))
    full[:, mask] = W
    lo, hi = interval([sc.pooled(w) for w in full])
    lo2, hi2 = interval([sc.mean_per_exp(w) for w in full])
    return {"auroc": sc.pooled(base), "auroc_lo": lo, "auroc_hi": hi,
            "per_exp_auroc": sc.mean_per_exp(base), "per_exp_lo": lo2, "per_exp_hi": hi2,
            "experiments": int(mask.sum()), "tfs": int(len(set(sc.tfs[mask])))}


def difference(a, b, mask=None):
    """Paired a - b pooled AUROC on the same experiments, with a 95% interval."""
    assert a.exps == b.exps, "networks must be scored on the same experiments"
    mask = np.ones(len(a.exps), bool) if mask is None else np.asarray(mask, bool)
    W = tf_weights(a.tfs[mask])
    full = np.zeros((len(W), len(mask)))
    full[:, mask] = W
    lo, hi = interval([a.pooled(w) - b.pooled(w) for w in full])
    base = mask.astype(float)
    return {"diff": a.pooled(base) - b.pooled(base), "diff_lo": lo, "diff_hi": hi}


def leave_one_tf_out(candidates):
    """Choose a candidate on all other TFs, score it on the held-out TF.

    candidates: {label: Scored}, listed with the preferred tie-break first.
    Returns the Scored built from held-out rows only, and the label per fold.
    """
    labels = list(candidates)
    first = candidates[labels[0]]
    s = np.zeros_like(first.s)
    chosen = {}
    for tf in np.unique(first.tfs):
        train = (first.tfs != tf).astype(float)
        best = max(labels, key=lambda k: candidates[k].pooled(train))  # first wins ties
        chosen[str(tf)] = best
        held = first.tfs == tf
        s[held] = candidates[best].s[held]
    return from_matrix(s, first.pos_col, first.exps, first.tfs), chosen
