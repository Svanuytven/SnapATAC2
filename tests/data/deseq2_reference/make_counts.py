"""Simulate the pseudobulk count matrices that `make_reference.R` runs DESeq2 on.

Run from this directory with `python make_counts.py`. It writes `counts_nb.tsv.gz`,
14 samples (7 donors x 2 conditions) of overdispersed counts with donor effects,
1,000 features of which 120 of the more abundant differ and 6 carry one outlying
count, plus 1,500 features of low counts that do not differ, so that independent
filtering has something to cut, and
`counts_poisson.tsv.gz`, 8 samples of Poisson counts, on which DESeq2's parametric
dispersion trend cannot be fitted, and `counts_null.tsv.gz`, 8 samples of
overdispersed counts that no condition changes, with eight ways of splitting them
4 v 4 in `samples_null.tsv`. Each file has the feature, its true log2 fold
change (case over ctrl), then one column per sample; `samples_*.tsv` give each
sample's donor and condition.
"""
import itertools

import numpy as np
import pandas as pd

rng = np.random.default_rng(20261222)
# A seed for which DESeq2's parametric trend fails on the Poisson counts.
POISSON_SEED = 2
NULL_SEED = 3

# Overdispersed counts, 7 donors x (ctrl, case).
n, donors = 2500, 7
mu = np.concatenate([np.exp(rng.normal(np.log(20), 1.5, 1000)), rng.uniform(14, 30, 1500)])
disp = (0.03 + 0.8 / mu) * np.exp(rng.normal(0, 0.5, n))
lfc = np.zeros(n)
da = rng.choice(np.flatnonzero(mu[:1000] > 40), 120, replace=False)
lfc[da] = rng.choice([-1, 1], da.size) * rng.uniform(0.8, 2.0, da.size)
samples = pd.DataFrame(
    {
        "donor": [f"d{d + 1}" for d in range(donors) for _ in (0, 1)],
        "condition": ["ctrl", "case"] * donors,
    },
    index=[f"d{d + 1}_{c}" for d in range(donors) for c in ("ctrl", "case")],
)
donor_effect = rng.normal(0, 0.25, (donors, n))
size = rng.uniform(0.6, 1.6, len(samples))
mean = (
    size[:, None] * mu[None, :]
    * np.exp(donor_effect[samples["donor"].str[1:].astype(int) - 1])
    * 2.0 ** (lfc[None, :] * (samples["condition"] == "case").to_numpy()[:, None])
)
counts = rng.negative_binomial(1 / disp[None, :], 1 / (1 + mean * disp[None, :]))
strong = np.flatnonzero((mu > 50) & (lfc == 0))
for k, f in enumerate(rng.choice(strong, 6, replace=False)):
    counts[k % len(samples), f] *= 15
table = pd.DataFrame(counts.T, columns=samples.index)
table.insert(0, "true_log2fc", np.round(lfc, 6))
table.insert(0, "feature", [f"f{i}" for i in range(n)])
table.to_csv("counts_nb.tsv.gz", sep="\t", index=False)
samples.to_csv("samples_nb.tsv", sep="\t", index_label="sample")

# Poisson counts, 4 ctrl and 4 case, from a generator of their own.
rng = np.random.default_rng(POISSON_SEED)
n = 600
mu = np.exp(rng.normal(np.log(30), 1.0, n))
lfc = np.zeros(n)
da = rng.choice(n, 60, replace=False)
lfc[da] = rng.choice([-1.5, 1.5], da.size)
samples = pd.DataFrame(
    {"donor": [f"p{i + 1}" for i in range(8)], "condition": ["ctrl", "case"] * 4},
    index=[f"p{i + 1}" for i in range(8)],
)
case = (samples["condition"] == "case").to_numpy()
counts = rng.poisson(mu[None, :] * 2.0 ** (lfc[None, :] * case[:, None]))
table = pd.DataFrame(counts.T, columns=samples.index)
table.insert(0, "true_log2fc", lfc)
table.insert(0, "feature", [f"f{i}" for i in range(n)])
table.to_csv("counts_poisson.tsv.gz", sep="\t", index=False)
samples.to_csv("samples_poisson.tsv", sep="\t", index_label="sample")

# Null counts: features vary between samples, with dispersions scattered around a
# trend, but not with any condition. Eight 4 v 4 splits, sample n1 always in "case"
# so that no split is another's mirror image.
rng = np.random.default_rng(NULL_SEED)
n = 600
mean = rng.lognormal(np.log(36), 1.0, n)
alpha = (0.1 + 1.2 / mean) * np.exp(rng.normal(0, 0.5, n))
counts = rng.negative_binomial(1 / alpha, 1 / (1 + mean * alpha), size=(8, n))
names = [f"n{i + 1}" for i in range(8)]
splits = [c for c in itertools.combinations(range(8), 4) if 0 in c]
chosen = [splits[i] for i in sorted(rng.choice(len(splits), 8, replace=False))]
samples = pd.DataFrame({"donor": names}, index=names)
for k, split in enumerate(chosen):
    samples[f"split{k + 1}"] = ["case" if i in split else "ctrl" for i in range(8)]
table = pd.DataFrame(counts.T, columns=names)
table.insert(0, "true_log2fc", 0.0)
table.insert(0, "feature", [f"f{i}" for i in range(n)])
table.to_csv("counts_null.tsv.gz", sep="\t", index=False)
samples.to_csv("samples_null.tsv", sep="\t", index_label="sample")
