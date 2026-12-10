"""Cross-tissue comparison of hard-pruned networks.

Every network is built from the same ChIP-Atlas target tables (+/- 5 kb), with
QC-passing experiments only. Fairness controls, per TF:
  TF identity     one shared TF set, same ranking pool and same experiments
  ChIP coverage   k experiments drawn from each network, k = the smallest
                  count among the compared cell lines
  regulon size    every network keeps m edges, m = the smallest bound set
                  among the compared networks
Draws are repeated N_MATCH times and AUROCs averaged. "Pan" draws its k
experiments from all cell types.
"""
import numpy as np
import pandas as pd

from . import config as C
from . import evaluate as E
from . import prepare as P
from . import scoring as S

BLOOD = "Haematopoietic_and_lymphoid_tissue"
CONTEXTS = ["All", "Prostate", "Mammary_gland", BLOOD, "Other"]
RANDOM, FULL = "Random pruned", "Full CollecTRI"


def context_mask(tissue, context):
    tissue = np.asarray(tissue)
    if context == "All":
        return np.ones(len(tissue), bool)
    if context == "Other":
        return ~np.isin(tissue, ["Prostate", "Mammary_gland", BLOOD])
    return tissue == context


def measured(expr):
    """Genes with data: ULM drops genes that are zero in every experiment."""
    return expr.columns[(expr != 0).any(axis=0).to_numpy()].to_numpy(str)


def load_columns(lines, genes_measured, exps):
    """{tf: (genes, bound matrix, {network: column indices})} for TFs every line has."""
    good = S.qc_pass(exps)
    label = dict(zip(good.srx, good.cell_type.str.lower()))
    out = {}
    for path in sorted((C.CACHE / "presence").glob("*.npz")):
        tf = path.stem
        genes, srx, bound = P.load_presence(tf)
        keep = np.isin(genes, genes_measured)
        cols = {line: np.array([i for i, s in enumerate(srx) if label.get(s) == C.CELL_LINES[line].lower()], int)
                for line in lines}
        cols[C.PAN] = np.array([i for i, s in enumerate(srx) if s in label], int)
        if all(len(cols[line]) for line in lines) and keep.sum() >= C.TMIN:
            out[tf] = (genes[keep], bound[keep], cols)
    return out


def matched_draw(data, ct_weight, nets, seed):
    """One coverage- and size-matched draw of every network."""
    rng = np.random.default_rng(seed)
    edges = {n: [] for n in nets + [RANDOM]}
    sizes = {}
    lines = [n for n in nets if n != C.PAN]
    for tf, (genes, bound, cols) in data.items():
        k = min(len(cols[line]) for line in lines)
        hits = {n: np.flatnonzero(bound[:, rng.choice(cols[n], size=min(k, len(cols[n])), replace=False)].any(axis=1))
                for n in nets}
        m = min(len(v) for v in hits.values())
        sizes[tf] = (k, m)
        chosen = {n: rng.choice(hits[n], size=m, replace=False) for n in nets}
        chosen[RANDOM] = rng.choice(len(genes), size=m, replace=False)
        for n, idx in chosen.items():
            edges[n] += [(tf, g, ct_weight[(tf, g)]) for g in genes[idx]]
    return {n: pd.DataFrame(v, columns=["source", "target", "weight"]) for n, v in edges.items()}, sizes


def evaluate_set(lines, tag, expr, obs, ct, exps, out):
    data = load_columns(lines, measured(expr), exps)
    nets = lines + [C.PAN]
    weight = {(s, t): w for s, t, w in zip(ct.source, ct.target, ct.weight)}
    draws = [matched_draw(data, weight, nets, C.SEED + r) for r in range(C.N_MATCH)]
    sizes = pd.DataFrame([{"tf": tf, "draw": r, "k_experiments": k, "m_edges": m}
                          for r, (_, s) in enumerate(draws) for tf, (k, m) in s.items()])
    size = sizes.groupby("tf").agg(k_experiments=("k_experiments", "first"),
                                   m_edges_min=("m_edges", "min"), m_edges_median=("m_edges", "median"))
    pool = sorted(size.index[size.m_edges_min >= C.TMIN])
    size["in_pool"] = size.index.isin(pool)
    size.to_csv(out / f"{tag}_matching.csv")
    chosen = [x for x in obs.index if obs.source[x] in pool]
    print(f"[{tag}] shared TFs with enough edges: {len(pool)}; experiments on them: {len(chosen)}", flush=True)
    if len(pool) < 3 or not chosen:
        print(f"[{tag}] too few shared TFs, skipped")
        return None

    def sc(net):
        acts = E.activities(expr, net[net.source.isin(pool)])
        return E.score(acts, obs.source, pool, chosen)

    matched = {n: E.average([sc(d[n]) for d, _ in draws]) for n in nets + [RANDOM]}
    matched[FULL] = sc(ct)

    unmatched = {}
    for n in nets:
        rows = []
        for tf in pool:
            genes, bound, cols = data[tf]
            rows += [(tf, g, weight[(tf, g)]) for g in genes[bound[:, cols[n]].any(axis=1)]]
        net = pd.DataFrame(rows, columns=["source", "target", "weight"])
        count = net.groupby("source").size().reindex(pool, fill_value=0)
        unmatched[n] = (net, set(count.index[count >= C.TMIN]))
    pool_u = sorted(set.intersection(*[v[1] for v in unmatched.values()]))
    chosen_u = [x for x in obs.index if obs.source[x] in pool_u]
    unmatched_sc = {}
    if len(pool_u) >= 3 and chosen_u:
        for n, (net, _) in list(unmatched.items()) + [(FULL, (ct, None))]:
            acts = E.activities(expr, net[net.source.isin(pool_u)])
            unmatched_sc[n] = E.score(acts, obs.source, pool_u, chosen_u)

    rows = []
    for design, scored in [("matched", matched), ("all data", unmatched_sc)]:
        for n, s in scored.items():
            tissue = obs.loc[s.exps, "Tissue.Type"].to_numpy()
            for context in CONTEXTS:
                mask = context_mask(tissue, context)
                if mask.sum() == 0:
                    continue
                rows.append({"design": design, "network": n, "context": context, **E.summarise(s, mask)})
    pd.DataFrame(rows).to_csv(out / f"{tag}_auroc.csv", index=False)

    tests = []
    for design, scored in [("matched", matched), ("all data", unmatched_sc)]:
        if scored:
            tests += [{"design": design, **row} for row in matched_vs_mismatched(scored, lines, obs)]
    tests = pd.DataFrame(tests)
    tests.to_csv(out / f"{tag}_matched_vs_mismatched.csv", index=False)
    print(tests.round(3).to_string(index=False))
    return matched


def matched_vs_mismatched(scored, lines, obs):
    """AUROC of tissue-matched minus tissue-mismatched cell-line networks on the same experiments."""
    first = scored[lines[0]]
    tissue = obs.loc[first.exps, "Tissue.Type"].to_numpy()
    contexts = sorted({C.CONTEXT[x] for x in lines})
    contexts = [c for c in contexts
                if (tissue == c).any() and any(C.CONTEXT[x] != c for x in lines)]
    used = np.isin(tissue, contexts)
    if not used.any():
        return []

    def diff(w, context):
        wm = w * (tissue == context)
        if wm.sum() == 0:
            return np.nan, 0.0
        match = np.mean([scored[x].pooled(wm) for x in lines if C.CONTEXT[x] == context])
        other = np.mean([scored[x].pooled(wm) for x in lines if C.CONTEXT[x] != context])
        return match - other, wm.sum()

    def combined(w):
        parts = [diff(w, c) for c in contexts]
        parts = [(d, n) for d, n in parts if n > 0]
        return np.average([d for d, _ in parts], weights=[n for _, n in parts]) if parts else np.nan

    W = np.zeros((C.N_BOOT, len(first.exps)))
    W[:, used] = E.tf_weights(first.tfs[used])
    rows = []
    for context in contexts + ["Combined"]:
        f = combined if context == "Combined" else (lambda w, c=context: diff(w, c)[0])
        mask = used if context == "Combined" else tissue == context
        lo, hi = E.interval([f(w) for w in W])
        rows.append({"context": context, "matched_minus_mismatched": f(mask.astype(float)), "lo": lo, "hi": hi,
                     "experiments": int(mask.sum()), "tfs": len(set(first.tfs[mask]))})
    return rows


def pairwise(expr, obs, ct, exps, out):
    """Tissue-matched network against ONE comparator at a time, on the TFs those two share.

    Added after the all-line shared set turned out too small to test anything.
    Same per-TF matching of ChIP experiments and regulon size; the experiments
    are the knockdowns in the matched network's tissue.
    """
    weight = {(s, t): w for s, t, w in zip(ct.source, ct.target, ct.weight)}
    genes = measured(expr)
    rows, scored = [], {}
    for line in C.CELL_LINES:
        context = C.CONTEXT[line]
        for other in [x for x in C.CELL_LINES if C.CONTEXT[x] != context] + [C.PAN]:
            data = load_columns([line] if other == C.PAN else [line, other], genes, exps)
            draws = [matched_draw(data, weight, [line, other], C.SEED + r) for r in range(C.N_MATCH)]
            pool = sorted(tf for tf in data if min(s[tf][1] for _, s in draws) >= C.TMIN)
            chosen = [x for x in obs.index if obs.source[x] in pool and obs.at[x, "Tissue.Type"] == context]
            row = {"context": context, "matched": line, "comparator": other, "shared_tfs": len(pool),
                   "experiments": len(chosen), "perturbed_tfs": len({obs.source[x] for x in chosen})}
            if len(pool) >= 3 and chosen:
                def sc(net):
                    return E.score(E.activities(expr, net[net.source.isin(pool)]),
                                   obs.source, pool, chosen)
                a = E.average([sc(d[line]) for d, _ in draws])
                b = E.average([sc(d[other]) for d, _ in draws])
                row.update(auroc_matched=a.pooled(), auroc_comparator=b.pooled(), **E.difference(a, b))
                scored[(context, line, other)] = (a, b)
            rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(out / "pairwise.csv", index=False)
    print(table.round(3).to_string(index=False))

    combined = []
    for kind, keep in [("other cell lines", lambda o: o != C.PAN), ("pan", lambda o: o == C.PAN)]:
        pairs = {k: v for k, v in scored.items() if keep(k[2])}
        if not pairs:
            continue
        tfs = sorted({t for a, _ in pairs.values() for t in a.tfs})
        where = {t: i for i, t in enumerate(tfs)}
        counts = E.tf_weights(np.array(tfs))          # replicates x TFs, shared by all pairs

        def value(count, contexts):
            vals, sizes = [], []
            for context in contexts:
                d, n = [], []
                for (c, _, _), (a, b) in pairs.items():
                    w = count[[where[t] for t in a.tfs]]
                    if c == context and w.sum() > 0:
                        d.append(a.pooled(w) - b.pooled(w))
                        n.append(w.sum())
                if d:
                    vals.append(np.mean(d))
                    sizes.append(np.mean(n))
            return np.average(vals, weights=sizes) if vals else np.nan

        every = sorted({k[0] for k in pairs})
        for name, contexts in [(c, [c]) for c in every] + [("Combined", every)]:
            lo, hi = E.interval([value(c, contexts) for c in counts])
            used = [a for k, (a, _) in pairs.items() if k[0] in contexts]
            combined.append({"comparator": kind, "context": name, "matched_minus_comparator":
                             value(np.ones(len(tfs)), contexts), "lo": lo, "hi": hi,
                             "pairs": len(used), "perturbed_tfs": len({t for a in used for t in a.tfs}),
                             "experiments": len({e for a in used for e in a.exps})})
    combined = pd.DataFrame(combined)
    combined.to_csv(out / "pairwise_combined.csv", index=False)
    print(combined.round(3).to_string(index=False))


def run():
    out = C.OUT / "crosstissue"
    out.mkdir(parents=True, exist_ok=True)
    expr, obs = E.load_knocktf(C.BASE / "knocktf.h5ad")
    ct = P.collectri()
    exps = pd.read_csv(C.CACHE / "experiments_hg38_tf.csv")
    every = list(C.CELL_LINES)
    evaluate_set(every, "four_lines", expr, obs, ct, exps, out)
    evaluate_set([x for x in every if x != "VCaP"], "three_lines", expr, obs, ct, exps, out)
    pairwise(expr, obs, ct, exps, out)
