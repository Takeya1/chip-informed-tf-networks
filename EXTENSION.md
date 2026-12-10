# Extension: cross-tissue and evidence-weighted networks

The original scripts and `results/` are unchanged and serve as baselines.
New code is in `ext/`, new outputs in `results_ext/`.

## Run

```
python -m ext.selftest /tmp/biot-selftest    # synthetic data, no downloads
python -m ext.run all                        # inventory, download, features, controls,
                                             # crosstissue, weighted, figures
```

Single stages: `python -m ext.run <stage>`. Downloads are cached in `chipatlas_cache/`
and skipped on rerun. `results_ext/run_info.txt` records versions and settings.
Fixed settings are in `ext/config.py`.

| Module | Does |
|---|---|
| `atlas.py` | ChIP-Atlas experiment list and cached downloads |
| `features.py` | peak files to per-(TF, target) ChIP features |
| `scoring.py` | evidence classes and confidence score |
| `networks.py` | hard, soft, coverage-aware and control networks |
| `evaluate.py` | ULM, AUROC, TF bootstrap, leave-one-TF-out |
| `prepare.py` | inventory, download and feature stages |
| `controls.py` | randomised-control rerun on the baseline networks |
| `crosstissue.py` | matched cell-line comparison |
| `weighted.py` | alpha curve, coverage, ablation, TF-level, evidence summary |
| `figures.py` | all figures, drawn from the CSVs |

## Data used

- CollecTRI and KnockTF: the copies saved by the original run (`results/`).
- ChIP-Atlas hg38, "TFs and others": experiment list, target-gene tables (+/- 5 kb),
  and per-experiment MACS2 peak files (q < 1e-5).
- UCSC `refGene.txt.gz` (hg38) for transcription start sites.
- Cell-type labels are matched exactly: LNCaP, VCaP, MCF-7, K-562. Related lines
  (MCF 10A, MCF-7-LTED and so on) are not merged.

## Definitions

**Adequately assayed experiment:** at least 500 peaks at q < 1e-5 (the count in the
experiment list).

**Evidence per CollecTRI edge and cell line**

| Status | Meaning |
|---|---|
| positive | TF has an adequate experiment and a peak overlaps TSS +/- 5 kb |
| negative | TF has an adequate experiment, no such peak |
| missing_tf | TF has no adequate experiment in that line |
| missing_target | target has no refGene TSS, so binding cannot be judged |

**Confidence** `c` (positive edges only, otherwise 0) is the mean of three groups, so that
correlated features are not counted twice:

| Group | Features |
|---|---|
| strength | percentile of the best peak's -log10 q within its experiment |
| location | mean of proximity `exp(-distance / 2 kb)` and peak count `min(n, 3) / 3` |
| consistency | mean of the fraction of the TF's experiments that bind, and `1 - 0.5^(k-1)` for k supporting experiments |

**Weights:** `w = s * (alpha + (1 - alpha) * c)`, with `s` the signed CollecTRI weight.

- Soft weighted: unassayed TFs are treated as `c = 0`.
- Coverage-aware: unassayed TFs keep `s`.
- Targets that cannot be judged keep `s` in both.

**ULM ignores a constant factor on a whole regulon.** So for alpha > 0, "soft" and
"coverage-aware" give the same activity for an unassayed TF. They differ at alpha = 0,
where soft weighting removes the TF.

## Evaluation

- Pooled AUROC computed as decoupler does it (checked against the original benchmark,
  `results_ext/controls/reproduces_baseline.csv`).
- Networks that are compared rank the same TFs on the same experiments.
- 95% intervals resample perturbed TFs, not experiments (2,000 replicates).
- Alpha is chosen leave-one-TF-out; the reported "CV alpha" score uses only held-out
  predictions. Choosing alpha and feature set together is reported separately.
- Cross-tissue networks are matched per TF for the number of ChIP experiments and for
  regulon size (20 draws).
- **Pairwise comparison (added after seeing the first results):** the planned all-line
  shared TF set was too small to test anything, so each tissue-matched network is also
  compared with one other network at a time, on the TFs those two share.

## Assumptions

- Experiments are pooled across treatments, antibodies and genetic backgrounds,
  because ChIP-Atlas records these only as free text. "Negative" therefore means
  "not detected in any condition assayed", not "not bound under the KnockTF condition".
- Window, distance scale, peak cap and QC threshold were fixed before looking at
  benchmark results and are not tuned.
- Regulation is not tested: a bound promoter-proximal peak is evidence of binding only.

## Not available, so not used

- **Independent studies:** the experiment list does not name the study of each
  experiment, so replicates from one study count as separate experiments.
- **Distal enhancers:** only peaks within 5 kb of a TSS count.
- **Condition-matched binding** for the knockdown experiments.
- **Complexes** such as AP1 and NFKB have no ChIP-Atlas antigen, so they are
  `missing_tf` and keep their CollecTRI weights in coverage-aware networks.

## Results (run of 10 December 2026, Linux, Python 3.14.4, decoupler 2.3.1)

Intervals are 95% TF bootstraps, not corrected for multiple comparisons. The four cell
lines share many knockdown experiments, so they are not independent replications.

**Data**

| Cell line | CollecTRI TFs assayed (QC) | of which one experiment | Experiments passing QC |
|---|---|---|---|
| LNCaP | 56 | 10 | 762 |
| VCaP | 28 | 5 | 355 |
| MCF-7 | 137 | 15 | 1,831 |
| K562 | 245 | 23 | 1,021 |

The peak-file route recovers all 3,440 edges of the original LNCaP network, plus 57.

**Randomised controls (original LNCaP network):** all experiments 0.816, shuffled
0.516 +/- 0.041, random pruned 0.706 +/- 0.033 (100 draws each). Prostate only
(9 experiments, 5 TFs): 0.590, 0.574 +/- 0.085, 0.584 +/- 0.044.

**Weighting, same TFs and experiments within each line**

| Line (experiments) | Full | Hard | Random | Soft, CV alpha | Soft minus full |
|---|---|---|---|---|---|
| LNCaP (56) | 0.797 | 0.815 | 0.701 | 0.838 | +0.041 [0.014, 0.072] |
| VCaP (20) | 0.702 | 0.741 | 0.606 | 0.753 | +0.051 [0.018, 0.084] |
| MCF-7 (87) | 0.721 | 0.724 | 0.691 | 0.746 | +0.025 [-0.003, 0.060] |
| K562 (113) | 0.774 | 0.762 | 0.689 | 0.770 | -0.004 [-0.030, 0.020] |

Leave-one-TF-out picks alpha 0.1 for most held-out TFs in LNCaP and K562, splits evenly
between 0.05 and 0.1 in VCaP, and picks 0 in MCF-7.

**Permuted-confidence control:** shuffling confidence among each TF's edges never beats
full CollecTRI, and is far below the real scores at low alpha (alpha 0: LNCaP 0.70 vs
0.84, VCaP 0.61 vs 0.75, MCF-7 0.68 vs 0.75, K562 0.68 vs 0.77). The result depends on
which edges ChIP supports, not on reweighting as such.

**Features:** a graded score beats "bound = 1" by 0.010 to 0.025 (interval excludes 0 in
LNCaP and MCF-7). Dropping any single feature changes AUROC by less than 0.02. The
fraction of experiments that bind does about as well alone as the full score;
proximity alone is weakest in three of four lines.

**Coverage (all 766 scorable CollecTRI TFs; 279 experiments on 155 perturbed TFs):** hard pruning can score only 7% to 41% of
experiments. Coverage-aware weighting at alpha 0.1 scores all of them, with a change
from full CollecTRI of +0.008 [0.001, 0.016] (LNCaP), +0.004 [0.001, 0.008] (VCaP),
-0.001 (MCF-7) and +0.001 (K562).

**Cross-tissue:** no evidence that tissue-matched networks do better.

| Matched minus comparator | Difference | Experiments (TFs) |
|---|---|---|
| other tissues' cell lines | -0.042 [-0.114, 0.026] | 22 (14) |
| pan-cell-line | -0.014 [-0.063, 0.052] | 33 (21) |

The planned shared-set design left 1 TF across four lines and 2 experiments per tissue
across three. Prostate and blood knockdowns score poorly even with full
CollecTRI (about 0.58 and 0.51), which limits any tissue-specific conclusion.

## AI use

The code and notes were written with the help of Claude (Anthropic).
