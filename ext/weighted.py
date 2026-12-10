"""Hard, soft and coverage-aware networks per cell line.

Two TF pools, never mixed:
  assayed pool  TFs the cell line assayed (and that survive hard pruning):
                every network ranks the same TFs on the same experiments
  all-TF pool   all CollecTRI TFs: used for coverage, where unassayed TFs matter
"""
import numpy as np
import pandas as pd

from . import config as C
from . import evaluate as E
from . import networks as N
from . import prepare as P
from . import scoring as S
from .crosstissue import context_mask


def inputs(line, tag=""):
    ct = P.collectri()
    feats = pd.read_csv(C.OUT / "features" / f"features_{line}{tag}.csv.gz")
    used = pd.read_csv(C.OUT / "features" / f"experiments_{line}{tag}.csv")
    ev = S.evidence_table(ct, feats, set(used.antigen), P.annotated_genes(ct))
    return ct, ev


def contexts_for(line, obs, exps):
    tissue = obs.loc[exps, "Tissue.Type"].to_numpy()
    out = {"All": np.ones(len(exps), bool)}
    out[f"Matched ({C.CONTEXT[line]})"] = context_mask(tissue, C.CONTEXT[line])
    out["Mismatched tissues"] = ~out[f"Matched ({C.CONTEXT[line]})"]
    return {k: v for k, v in out.items() if v.sum() > 0}


def run_line(line, expr, obs, out):
    ct, ev = inputs(line)
    hard = N.hard(ev)
    if hard.empty:
        print(f"{line}: no TF survives hard pruning, skipped")
        return
    acts = {"full": E.activities(expr, ct), "hard": E.activities(expr, hard)}
    for a in C.ALPHAS:
        acts[a] = E.activities(expr, N.soft(ev, a, coverage_aware=True))

    pool = sorted(set.intersection(*[set(x.columns) for x in acts.values()]))
    exps = [x for x in obs.index if obs.source[x] in pool]
    if len(pool) < 3 or len({obs.source[x] for x in exps}) < 3:
        print(f"{line}: too few TFs with knockdowns, skipped")
        return
    print(f"{line}: assayed pool {len(pool)} TFs, {len(exps)} experiments", flush=True)

    def sc(a):
        return E.score(a, obs.source, pool, exps)

    def sc_net(net):
        return sc(E.activities(expr, net[net.source.isin(pool)]))

    scored = {"Full CollecTRI": sc(acts["full"]), "Hard pruned": sc(acts["hard"])}
    soft = {a: sc(acts[a]) for a in C.ALPHAS}
    # sanity check: alpha = 1 must be CollecTRI itself
    assert np.allclose(soft[1].M, scored["Full CollecTRI"].M), "alpha=1 differs from full CollecTRI"

    ct_pool, hard_pool, ev_pool = ct[ct.source.isin(pool)], hard[hard.source.isin(pool)], ev[ev.source.isin(pool)]
    ev_pool = ev_pool.reset_index(drop=True)

    def sc_safe(net):  # a random draw can lose a TF to genes absent from the data
        a = E.activities(expr, net)
        return sc(a.reindex(columns=pool, fill_value=0.0))

    scored["Random pruned"] = E.average(
        [sc_safe(N.random_pruned(hard_pool, ct_pool, C.SEED + i)) for i in range(C.N_CONTROL)])
    permuted = {}
    for a in C.ALPHAS:
        permuted[a] = E.average([
            sc_safe(N.soft(ev_pool, a, True, c=N.permute_confidence(ev_pool, C.SEED + i)))
            for i in range(C.N_MATCH)])

    # alpha by leave-one-TF-out; ties go to the larger alpha (closer to CollecTRI)
    held, chosen = E.leave_one_tf_out({a: soft[a] for a in sorted(C.ALPHAS, reverse=True)})
    scored["Soft weighted (CV alpha)"] = held
    counts = pd.Series(list(chosen.values())).value_counts()
    final_alpha = counts.index[0]
    pd.DataFrame({"held_out_tf": list(chosen), "alpha": list(chosen.values())}) \
        .to_csv(out / f"{line}_cv_alpha.csv", index=False)

    masks = contexts_for(line, obs, exps)
    curve, compare = [], []
    for context, mask in masks.items():
        for a in C.ALPHAS:
            curve.append({"context": context, "alpha": a, "kind": "soft", **E.summarise(soft[a], mask)})
            curve.append({"context": context, "alpha": a, "kind": "permuted confidence",
                          **E.summarise(permuted[a], mask)})
        for name, s in scored.items():
            row = {"context": context, "network": name, **E.summarise(s, mask)}
            for ref in ["Full CollecTRI", "Hard pruned"]:
                d = E.difference(s, scored[ref], mask)
                key = "full" if ref == "Full CollecTRI" else "hard"
                row.update({f"minus_{key}": d["diff"], f"minus_{key}_lo": d["diff_lo"], f"minus_{key}_hi": d["diff_hi"]})
            compare.append(row)
    pd.DataFrame(curve).to_csv(out / f"{line}_alpha_curve.csv", index=False)
    compare = pd.DataFrame(compare)
    compare.to_csv(out / f"{line}_comparison.csv", index=False)
    print(compare[["context", "network", "auroc", "auroc_lo", "auroc_hi", "experiments"]].round(3).to_string(index=False))

    # TF-level: mean per-experiment AUROC for each knocked-down TF
    tf = pd.DataFrame({name: s.per_exp for name, s in scored.items()}, index=pd.Index(scored["Hard pruned"].tfs, name="tf"))
    level = tf.groupby("tf").mean()
    level["experiments"] = tf.groupby("tf").size()
    kept = hard.groupby("source").size()
    level["kept_fraction"] = kept.reindex(level.index) / ct.groupby("source").size().reindex(level.index)
    n_exp = ev.dropna(subset=["n_exp"]).groupby("source").n_exp.first()
    level["chip_experiments"] = n_exp.reindex(level.index)
    level.to_csv(out / f"{line}_tf_level.csv")

    # ablation, paired against the full score
    ablation = []
    for a in [0, 0.1]:
        variants = {name: sc(E.activities(expr, N.soft(ev, a, True, c=S.confidence(ev, feats)))
                             .reindex(columns=pool, fill_value=0.0))
                    for name, feats in S.VARIANTS.items()}
        for name, s in variants.items():
            ablation.append({"alpha": a, "variant": name, **E.summarise(s),
                             **E.difference(s, variants["full score"])})
        if a == 0:
            joint = variants
    pd.DataFrame(ablation).to_csv(out / f"{line}_ablation.csv", index=False)

    # secondary: choose feature set and alpha together, still by held-out TF
    grid = {}
    for a in sorted(C.ALPHAS, reverse=True):
        for name, feats in S.VARIANTS.items():
            grid[(a, name)] = joint[name] if a == 0 else sc(
                E.activities(expr, N.soft(ev, a, True, c=S.confidence(ev, feats))).reindex(columns=pool, fill_value=0.0))
    held_joint, chosen_joint = E.leave_one_tf_out(grid)
    pd.DataFrame([{"held_out_tf": t, "alpha": a, "variant": v} for t, (a, v) in chosen_joint.items()]) \
        .to_csv(out / f"{line}_cv_joint.csv", index=False)
    pd.DataFrame([{"selection": "alpha only", **E.summarise(held)},
                  {"selection": "alpha and feature set", **E.summarise(held_joint)}]) \
        .to_csv(out / f"{line}_cv_summary.csv", index=False)

    coverage(line, expr, obs, ct, ev, hard, float(final_alpha), out)


def coverage(line, expr, obs, ct, ev, hard, alpha, out):
    """All CollecTRI TFs: how much of the benchmark each strategy can score, and how well."""
    full_acts = E.activities(expr, ct)
    every = [x for x in obs.index if obs.source[x] in full_acts.columns]
    assayed = set(ev.source[ev.status != "missing_tf"])
    random_kept = pd.concat([N.random_pruned(hard, ct, C.SEED), ct[~ct.source.isin(assayed)][N.COLS]])
    nets = {"Full CollecTRI": ct, "Hard pruned": hard, "Random pruned + unassayed kept": random_kept}
    for a in sorted({0.0, alpha, 0.1}):
        nets[f"Soft weighted, alpha={a:g}"] = N.soft(ev, a, coverage_aware=False)
        nets[f"Coverage-aware, alpha={a:g}"] = N.soft(ev, a, coverage_aware=True)
    acts = {k: E.activities(expr, v) for k, v in nets.items()}
    common = sorted(set.intersection(*[set(a.columns) for a in acts.values()]))
    common_exps = [x for x in every if obs.source[x] in common]
    reference = E.score(full_acts, obs.source, sorted(full_acts.columns), every)
    rows = []
    for name, net in nets.items():
        a = acts[name]
        pool = sorted(a.columns)
        exps = [x for x in every if obs.source[x] in pool]
        s = E.score(a, obs.source, pool, exps)
        row = {"network": name, "tfs_in_network": len(pool), "edges": len(net),
               "edge_share_of_collectri": len(net) / len(ct), "benchmark_experiments": len(every),
               "experiment_coverage": len(exps) / len(every),
               # an experiment the network cannot score counts as a coin flip
               "coverage_adjusted_auroc": (s.per_exp.sum() + 0.5 * (len(every) - len(exps))) / len(every),
               **E.summarise(s)}
        both = E.score(a, obs.source, common, common_exps)
        row["auroc_common_tfs"] = both.pooled()
        if pool == sorted(full_acts.columns):  # same TFs and experiments: paired test
            d = E.difference(s, reference)
            row.update(minus_full=d["diff"], minus_full_lo=d["diff_lo"], minus_full_hi=d["diff_hi"])
        rows.append(row)
    table = pd.DataFrame(rows)
    table["common_tfs"] = len(common)
    table["common_experiments"] = len(common_exps)
    table.to_csv(out / f"{line}_coverage.csv", index=False)
    print(table[["network", "tfs_in_network", "experiment_coverage", "auroc", "coverage_adjusted_auroc",
                 "auroc_common_tfs"]].round(3).to_string(index=False))


def evidence_summary(expr_obs, out):
    obs = expr_obs
    rows, tf_rows, corr = [], [], []
    for line in C.CELL_LINES:
        ct, ev = inputs(line)
        perturbed = set(obs.source) & set(ct.source)
        for scope, d in [("all CollecTRI edges", ev), ("edges of KnockTF-perturbed TFs", ev[ev.source.isin(perturbed)])]:
            n = d.status.value_counts()
            rows.append({"network": line, "scope": scope, "edges": len(d),
                         **{k: int(n.get(k, 0)) for k in ["positive", "negative", "missing_tf", "missing_target"]}})
        used = pd.read_csv(C.OUT / "features" / f"experiments_{line}.csv")
        n_exp = used.groupby("antigen").size()
        assayed = set(n_exp.index) & set(ct.source)
        tf_rows.append({"network": line, "collectri_tfs": ct.source.nunique(), "assayed": len(assayed),
                        "assayed_with_one_experiment": int((n_exp.reindex(sorted(assayed)) == 1).sum()),
                        "perturbed_tfs": len(perturbed), "perturbed_and_assayed": len(perturbed & assayed)})
        pos = ev[ev.status == "positive"]
        if len(pos) > 2:
            m = pos[["strength", "proximity", "peaks", "fraction", "reproducibility"]].astype(float).corr("spearman")
            corr.append(m.rename_axis("feature").reset_index().assign(network=line))
    pd.DataFrame(rows).to_csv(out / "evidence_edges.csv", index=False)
    pd.DataFrame(tf_rows).to_csv(out / "evidence_tfs.csv", index=False)
    if corr:
        pd.concat(corr).to_csv(out / "feature_correlations.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print(pd.DataFrame(tf_rows).to_string(index=False))


def validation(expr, obs, out):
    """Checks that the peak-file route agrees with the original table-based network."""
    rows = []
    base = pd.read_csv(C.BASE / "lncap_net.csv")
    base_set = set(zip(base.source, base.target))
    for tag, label in [("_noqc", "all experiments (as baseline)"), ("", f"QC (>= {C.MIN_PEAKS} peaks)")]:
        ct, ev = inputs("LNCaP", tag)
        net = N.hard(ev)
        mine = set(zip(net.source, net.target))
        a, b = E.activities(expr, base), E.activities(expr, net)
        pool = sorted(set(a.columns) & set(b.columns))
        exps = [x for x in obs.index if obs.source[x] in pool]
        rows.append({"peak_file_network": label, "edges": len(mine), "baseline_edges": len(base_set),
                     "shared_edges": len(mine & base_set), "jaccard": len(mine & base_set) / len(mine | base_set),
                     "shared_tfs_in_pool": len(pool), "experiments": len(exps),
                     "auroc_peak_files": E.score(b, obs.source, pool, exps).pooled(),
                     "auroc_baseline": E.score(a, obs.source, pool, exps).pooled()})
    table = pd.DataFrame(rows)
    table.to_csv(out / "validation_peaks_vs_tables.csv", index=False)
    print(table.round(3).to_string(index=False))


def run():
    out = C.OUT / "weighted"
    out.mkdir(parents=True, exist_ok=True)
    expr, obs = E.load_knocktf(C.BASE / "knocktf.h5ad")
    evidence_summary(obs, out)
    validation(expr, obs, out)
    for line in C.CELL_LINES:
        run_line(line, expr, obs, out)
