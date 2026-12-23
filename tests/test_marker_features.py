"""Tests of `tl.marker_features` and `tl.get_markers`.

The statistics are checked against SciPy and against ArchR's own output on its
PBSmall test data (`tests/data/archr_reference/markers`), computed on ArchR's own
matched cells, since R's random draws cannot be reproduced. The matching is
checked for the properties ArchR's has: the same pair counts per background
group, close bias quantiles, and the same cells for the same seed.
"""
import logging
from fractions import Fraction
from pathlib import Path

import anndata
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData
from scipy import stats
from scipy.io import mmread

import snapatac2 as snap
import snapatac2.tools._markers as markers_module
from snapatac2._snapatac2 import marker_test
from snapatac2.tools._markers import (
    _bh,
    _bias_quantiles,
    _fdr,
    _match,
    _norm_factors,
    _test_group,
)

REFERENCE = Path(__file__).parent / "data" / "archr_reference"
GROUPS = ["B", "M", "T"]


# ---------------------------------------------------------------------------
# ArchR's PBSmall peak matrix and marker tables
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def reference():
    """ArchR's peak matrix as an in-memory AnnData, with its cell table, its
    matched cells and its marker statistics, all in the matrix's order."""
    counts = sp.csr_matrix(mmread(REFERENCE / "peak_matrix" / "counts.mtx"))
    cells = pd.read_csv(REFERENCE / "peak_matrix" / "counts_cells.tsv", sep="\t")["cell"]
    peaks = pd.read_csv(REFERENCE / "peak_matrix" / "counts_peaks.tsv", sep="\t")["peak"]
    meta = pd.read_csv(REFERENCE / "cells.tsv", sep="\t").set_index("barcode").loc[cells]
    obs = pd.DataFrame(
        {
            "cell_type": meta["CellType"].to_numpy(),
            "n_tss_insertions": meta["ReadsInTSS"].to_numpy(),
            "TSSEnrichment": meta["TSSEnrichment"].to_numpy(),
            "nFrags": meta["nFrags"].to_numpy(),
            "log10_nFrags": meta["log10_nFrags"].to_numpy(),
        },
        index=pd.Index(cells.to_numpy()),
    )
    adata = AnnData(X=counts.astype(np.uint32), obs=obs, var=pd.DataFrame(index=peaks.to_numpy()))
    matched = pd.read_csv(REFERENCE / "markers" / "matched_cells.tsv", sep="\t")
    markers = pd.read_csv(REFERENCE / "markers" / "markers.tsv", sep="\t")
    markers["i"] = markers["peak"].map({p: i for i, p in enumerate(peaks)})
    markers = markers.sort_values(["test", "group", "i"])
    return adata, meta, matched, markers


def _archr_pairs(adata, matched, test, group):
    """ArchR's foreground and background cells of `group`, as rows, pair by pair."""
    rows = {c: i for i, c in enumerate(adata.obs_names)}
    m = matched[(matched["test"] == test) & (matched["group"] == group)]
    fg = m[m["role"] == "foreground"].sort_values("pair")["barcode"].map(rows)
    bg = m[m["role"] == "background"].sort_values("pair")["barcode"].map(rows)
    return fg.to_numpy(), bg.to_numpy()


def _archr_stats(markers, test, group):
    return markers[(markers["test"] == test) & (markers["group"] == group)]


def test_norm_factors_equal_archrs(reference):
    adata, meta, _, _ = reference
    totals = np.asarray(adata.X.sum(axis=1)).ravel()
    np.testing.assert_array_equal(totals, meta["peak_matrix_total"].to_numpy())
    np.testing.assert_allclose(
        _norm_factors(adata, "tss", 10_000), meta["peak_norm_factor"].to_numpy(), rtol=1e-13
    )


@pytest.mark.parametrize("group", GROUPS)
def test_ttest_equals_archrs(reference, group):
    """ArchR's t-test on ArchR's pairs: every statistic but its variance."""
    adata, meta, matched, markers = reference
    fg, bg = _archr_pairs(adata, matched, "ttest", group)
    ours = _test_group(adata, fg, bg, _norm_factors(adata, "tss", 10_000), "ttest")
    theirs = _archr_stats(markers, "ttest", group)
    for name, column, rtol in [
        ("log2fc", "Log2FC", 1e-12),
        ("mean", "Mean", 1e-12),
        ("mean_bg", "MeanBGD", 1e-12),
        ("var_bg", "VarianceBGD", 1e-12),
        ("pvalue", "Pval", 1e-10),
        ("fdr", "FDR", 1e-10),
    ]:
        np.testing.assert_allclose(ours[name], theirs[column], rtol=rtol, err_msg=name)
    # ArchR reports the background's variance under both names (line 534);
    # ours is the group's own.
    np.testing.assert_array_equal(theirs["Variance"], theirs["VarianceBGD"])
    group_values = _normalized(adata, fg)
    np.testing.assert_allclose(ours["var"], group_values.var(axis=0, ddof=1), rtol=1e-12)


def _normalized(adata, rows):
    factors = _norm_factors(adata, "tss", 10_000)
    return adata.X[rows].toarray() * factors[rows, None]


def _fragile_peaks(adata, fg, bg):
    """Peaks where two of these cells have values that are equal as numbers,
    count / n_tss_insertions, but reached by different arithmetic: different
    counts and factors. Whether such values come out bitwise equal, and so tie,
    depends on rounding, which ArchR's R code and this package do differently.
    """
    rows = np.concatenate([fg, bg])
    sub = sp.csc_matrix(adata.X[rows])
    n_tss = np.asarray(adata.obs["n_tss_insertions"])[rows]
    fragile = set()
    for j in range(sub.shape[1]):
        start, end = sub.indptr[j], sub.indptr[j + 1]
        ways = {}
        for r, count in zip(sub.indices[start:end], sub.data[start:end]):
            ways.setdefault(Fraction(int(count), int(n_tss[r])), set()).add((count, n_tss[r]))
        if any(len(w) > 1 for w in ways.values()):
            fragile.add(j)
    return fragile


@pytest.mark.parametrize("group", GROUPS)
def test_wilcoxon_equals_archrs(reference, group):
    """ArchR's Wilcoxon test on ArchR's pairs.

    Every peak matches but those with a tie that depends on rounding: values
    equal as numbers but computed from different counts and factors, such as
    3 x 10^4 / 87 and 2 x 10^4 / 58. On those, the p-value is checked against
    SciPy on the values this package computes. Fold changes, means and FDR
    from ArchR's p-values match everywhere.
    """
    adata, meta, matched, markers = reference
    fg, bg = _archr_pairs(adata, matched, "wilcoxon", group)
    ours = _test_group(adata, fg, bg, _norm_factors(adata, "tss", 10_000), "wilcoxon")
    theirs = _archr_stats(markers, "wilcoxon", group)
    for name, column in [("log2fc", "Log2FC"), ("mean", "Mean"), ("mean_bg", "MeanBGD")]:
        np.testing.assert_allclose(ours[name], theirs[column], rtol=1e-12, err_msg=name)

    fragile = _fragile_peaks(adata, fg, bg)
    robust = np.array([j not in fragile for j in range(adata.n_vars)])
    assert robust.sum() > 0.9 * adata.n_vars
    np.testing.assert_allclose(ours["pvalue"][robust], theirs["Pval"].to_numpy()[robust], rtol=1e-10)
    np.testing.assert_allclose(ours["auc"][robust], theirs["AUC"].to_numpy()[robust], rtol=1e-12)

    values = _normalized(adata, np.concatenate([fg, bg]))
    for j in sorted(fragile):
        x, y = values[: fg.size, j], values[fg.size :, j]
        expected = stats.mannwhitneyu(x, y, alternative="two-sided", method="asymptotic")
        assert ours["pvalue"][j] == pytest.approx(expected.pvalue, rel=1e-12)
        assert ours["auc"][j] == pytest.approx(expected.statistic / x.size / y.size, rel=1e-12)

    # ArchR's FDR, from ArchR's p-values and means.
    fdr = _fdr(theirs["Pval"].to_numpy(), theirs["Mean"].to_numpy(), theirs["MeanBGD"].to_numpy())
    np.testing.assert_allclose(fdr, theirs["FDR"], rtol=1e-12)


@pytest.mark.parametrize("group", GROUPS)
def test_fisher_counts_equal_archrs_binomial_input(reference, group):
    """Fisher's test takes what ArchR's binomial test takes, binarized and
    unnormalized counts, and reports the same fold changes and means."""
    adata, meta, matched, markers = reference
    fg, bg = _archr_pairs(adata, matched, "binomial", group)
    ours = _test_group(adata, fg, bg, None, "fisher")
    theirs = _archr_stats(markers, "binomial", group)
    for name, column in [("log2fc", "Log2FC"), ("mean", "Mean"), ("mean_bg", "MeanBGD")]:
        np.testing.assert_allclose(ours[name], theirs[column], rtol=1e-12, err_msg=name)
    s1 = np.asarray((adata.X[fg] > 0).sum(axis=0)).ravel()
    s2 = np.asarray((adata.X[bg] > 0).sum(axis=0)).ravel()
    for j in range(0, adata.n_vars, 97):
        table = [[s1[j], fg.size - s1[j]], [s2[j], bg.size - s2[j]]]
        assert ours["pvalue"][j] == pytest.approx(stats.fisher_exact(table).pvalue, rel=1e-12)


def test_bias_quantiles_equal_archrs(reference):
    adata, *_ = reference
    theirs = pd.read_csv(REFERENCE / "markers" / "bias_values.tsv", sep="\t")
    theirs = theirs.set_index("barcode").loc[adata.obs_names]
    ours = _bias_quantiles(adata, ["TSSEnrichment", "log10_nFrags"])
    np.testing.assert_allclose(
        ours, theirs[["quantile_TSSEnrichment", "quantile_log10(nFrags)"]], rtol=0, atol=1e-15
    )
    # Quantiles do not see a log: the fragment count matches the same cells.
    np.testing.assert_array_equal(ours, _bias_quantiles(adata, ["TSSEnrichment", "nFrags"]))


def test_matching_takes_archrs_numbers_from_each_background_group(reference):
    """The pair counts per background group follow from ArchR's quotas, so they
    must be ArchR's exactly, whatever the seed; the cells cannot be compared,
    but they must be about as close in bias as ArchR's."""
    adata, _, matched, _ = reference
    labels = np.asarray(adata.obs["cell_type"], dtype=object)
    sizes = pd.Series(labels).value_counts()
    prob = {g: sizes[g] / sizes.sum() for g in GROUPS}
    q = _bias_quantiles(adata, ["TSSEnrichment", "log10_nFrags"])
    for group in GROUPS:
        fa, ba = _archr_pairs(adata, matched, "wilcoxon", group)
        theirs = pd.Series(labels[ba]).value_counts().to_dict()
        their_distance = np.linalg.norm(q[fa] - q[ba], axis=1).mean()
        distances = []
        for seed in range(5):
            rng = np.random.default_rng([seed, 7])
            fg, bg, table = _match(q, labels, group, prob, k=100, max_cells=500,
                                   buffer_ratio=0.8, rng=rng)
            assert pd.Series(labels[bg]).value_counts().to_dict() == theirs
            assert dict(zip(table.index, table["drawn"])) == theirs
            assert dict(zip(table.index, table["target"])) == theirs
            assert np.unique(fg).size == fg.size and np.unique(bg).size == bg.size
            assert np.all(labels[fg] == group) and not np.any(labels[bg] == group)
            distances.append(np.linalg.norm(q[fg] - q[bg], axis=1).mean())
        rng = np.random.default_rng(1)
        own, other = np.flatnonzero(labels == group), np.flatnonzero(labels != group)
        random_distance = np.mean([
            np.linalg.norm(
                q[rng.choice(own, fa.size, replace=False)] - q[rng.choice(other, fa.size, replace=False)],
                axis=1,
            ).mean()
            for _ in range(20)
        ])
        assert np.mean(distances) < 1.2 * their_distance
        assert max(distances) < 0.5 * random_distance


# ---------------------------------------------------------------------------
# The statistics against SciPy
# ---------------------------------------------------------------------------


def _random_counts(seed, n_features=300, n1=40, n2=40):
    rng = np.random.default_rng(seed)
    rates = rng.gamma(0.3, 1.0, size=(n_features, 1)) * rng.uniform(0.2, 3.0, size=(1, n1 + n2))
    counts = rng.poisson(rates).astype(float)
    counts[:5] = 0  # features with no count
    return counts


@pytest.mark.parametrize("seed", [0, 1])
def test_statistics_equal_scipy(seed):
    counts = _random_counts(seed)
    counts[10] *= -1  # the rank test must also order negative values
    n1 = 40
    mat = sp.csr_matrix(counts)
    wil = marker_test(mat, n1, "wilcoxon")
    tt = marker_test(mat, n1, "ttest")
    fi = marker_test(mat, n1, "fisher")
    for j, row in enumerate(counts):
        x, y = row[:n1], row[n1:]
        np.testing.assert_allclose(wil["log2fc"][j], np.log2((x.sum() + 1) / (y.sum() + 1)))
        assert wil["mean"][j] == pytest.approx(x.mean(), rel=1e-12, abs=1e-300)
        if np.all(row == row[0]):
            assert wil["pvalue"][j] == 1.0 and wil["auc"][j] == 0.5
            assert np.isnan(tt["pvalue"][j])
        else:
            u = stats.mannwhitneyu(x, y, alternative="two-sided", method="asymptotic")
            assert wil["pvalue"][j] == pytest.approx(u.pvalue, rel=1e-12)
            assert wil["auc"][j] == pytest.approx(u.statistic / n1 / y.size, rel=1e-12)
            t = stats.ttest_ind(x, y, equal_var=True)
            assert tt["pvalue"][j] == pytest.approx(t.pvalue, rel=1e-9, abs=1e-300)
            assert tt["var"][j] == pytest.approx(x.var(ddof=1), rel=1e-12)
            assert tt["var_bg"][j] == pytest.approx(y.var(ddof=1), rel=1e-12)
        s1, s2 = int(np.sum(x > 0)), int(np.sum(y > 0))
        f = stats.fisher_exact([[s1, n1 - s1], [s2, y.size - s2]])
        assert fi["pvalue"][j] == pytest.approx(f.pvalue, rel=1e-12)
        assert fi["mean"][j] == s1 / n1
        assert fi["log2fc"][j] == pytest.approx(np.log2((s1 + 1) / (s2 + 1)), rel=1e-12)
    assert "auc" not in tt and "var" not in wil and "auc" not in fi and "var" not in fi


def test_marker_test_rejects_bad_input():
    mat = sp.csr_matrix(np.ones((3, 4)))
    with pytest.raises(ValueError, match="unknown test"):
        marker_test(mat, 2, "binomial")
    with pytest.raises(ValueError, match="n_group"):
        marker_test(mat, 5, "ttest")


def test_bh_equals_scipy_and_skips_what_archr_skips():
    rng = np.random.default_rng(3)
    p = np.concatenate([rng.uniform(size=200), rng.uniform(0, 1e-4, size=20), [0.5] * 10])
    np.testing.assert_allclose(_bh(p), stats.false_discovery_control(p, method="bh"), rtol=1e-14)
    mean = np.ones(p.size)
    mean_bg = np.ones(p.size)
    mean[:7] = mean_bg[:7] = 0  # no count on either side: left out, NaN
    pvalue = p.copy()
    pvalue[7:9] = np.nan  # a missing p-value is left out of the count, as in R
    fdr = _fdr(pvalue, mean, mean_bg)
    assert np.isnan(fdr[:9]).all()
    np.testing.assert_allclose(fdr[9:], stats.false_discovery_control(p[9:], method="bh"), rtol=1e-14)


# ---------------------------------------------------------------------------
# The whole function
# ---------------------------------------------------------------------------


def _with_bias(adata):
    adata.obs["tsse"] = adata.obs["TSSEnrichment"]
    adata.obs["n_fragment"] = adata.obs["nFrags"]
    return adata


def _pairs(result, group, key="cell"):
    """The barcodes of `group`'s pairs, its own cells or their background."""
    pairs = result.uns["matching"]["pairs"]
    return list(pairs.loc[pairs["group"] == group, key])


def _proportions(result, group):
    table = result.uns["matching"]["proportions"]
    return table[table["group"] == group].set_index("background_group")


def test_marker_features_output(reference):
    adata = _with_bias(reference[0].copy())
    result = snap.tl.marker_features(adata, "cell_type", seed=3)
    assert list(result.obs_names) == GROUPS
    assert list(result.var_names) == list(adata.var_names)
    assert sorted(result.layers) == sorted(["log2fc", "pvalue", "fdr", "mean", "mean_bg", "auc"])
    assert result.obs["n_matched"].tolist() == [35, 25, 38]
    assert result.obs["n_cells"].tolist() == [45, 33, 49]
    assert result.obs["background"].tolist() == ["M, T", "B, T", "B, M"]
    assert list(result.uns["matching"]["pairs"].columns) == ["group", "cell", "background"]
    assert list(result.uns["matching"]["proportions"].columns) == [
        "group", "background_group", "target", "drawn",
    ]
    for group, n in zip(GROUPS, [35, 25, 38]):
        cells, background = _pairs(result, group), _pairs(result, group, "background")
        assert len(cells) == len(background) == n
        assert set(adata.obs.loc[cells, "cell_type"]) == {group}
        assert group not in set(adata.obs.loc[background, "cell_type"])
        assert _proportions(result, group)["drawn"].sum() == n
        assert list(_proportions(result, group).index) == [g for g in GROUPS if g != group]
    # The same seed pairs the same cells, and so gives the same statistics;
    # testing fewer groups changes nothing for the others.
    again = snap.tl.marker_features(adata, "cell_type", groups=["M"], seed=3)
    assert _pairs(again, "M") == _pairs(result, "M")
    for name in result.layers:
        np.testing.assert_array_equal(again.layers[name][0], result.layers[name][1])
    other = snap.tl.marker_features(adata, "cell_type", groups=["M"], seed=4)
    assert _pairs(other, "M") != _pairs(again, "M")
    assert result.uns["params"]["test"] == "wilcoxon"

    ttest = snap.tl.marker_features(adata, "cell_type", test="ttest")
    assert sorted(ttest.layers) == sorted(["log2fc", "pvalue", "fdr", "mean", "mean_bg", "var", "var_bg"])
    fisher = snap.tl.marker_features(adata, "cell_type", test="fisher")
    assert sorted(fisher.layers) == sorted(["log2fc", "pvalue", "fdr", "mean", "mean_bg"])
    assert np.nanmax(fisher.layers["mean"]) <= 1


def test_marker_features_result_is_written_and_read(reference, tmp_path):
    adata = _with_bias(reference[0].copy())
    result = snap.tl.marker_features(adata, "cell_type", groups=["B"], background=["T"])
    result.write_h5ad(tmp_path / "markers.h5ad")
    back = snap.read(tmp_path / "markers.h5ad", backed=None)
    np.testing.assert_array_equal(back.layers["fdr"], result.layers["fdr"])
    assert _pairs(back, "B", "background") == _pairs(result, "B", "background")
    assert back.obs["background"].tolist() == ["T"]


def test_marker_features_normalizations(reference):
    adata = _with_bias(reference[0].copy())
    tss = snap.tl.marker_features(adata, "cell_type", groups=["B"], test="ttest")
    total = snap.tl.marker_features(adata, "cell_type", groups=["B"], test="ttest", normalize="total")
    raw = snap.tl.marker_features(adata, "cell_type", groups=["B"], test="ttest", normalize=None)
    fg = [adata.obs_names.get_loc(c) for c in _pairs(raw, "B")]
    np.testing.assert_allclose(raw.layers["mean"][0], adata.X[fg].toarray().mean(axis=0))
    totals = np.asarray(adata.X.sum(axis=1)).ravel()[fg]
    np.testing.assert_allclose(
        total.layers["mean"][0], (adata.X[fg].toarray() * (1e4 / totals)[:, None]).mean(axis=0)
    )
    assert not np.allclose(tss.layers["mean"], total.layers["mean"])

    no_tss = adata.copy()
    del no_tss.obs["n_tss_insertions"]
    with pytest.raises(KeyError, match="metrics.tsse"):
        snap.tl.marker_features(no_tss, "cell_type")
    snap.tl.marker_features(no_tss, "cell_type", normalize=None)
    snap.tl.marker_features(no_tss, "cell_type", test="fisher")
    zero = adata.copy()
    zero.obs.iloc[0, zero.obs.columns.get_loc("n_tss_insertions")] = 0
    with pytest.raises(ValueError, match="no insertion at a TSS"):
        snap.tl.marker_features(zero, "cell_type")


def test_marker_features_rejects_bad_arguments(reference):
    adata = _with_bias(reference[0].copy())
    with pytest.raises(ValueError, match="test must be"):
        snap.tl.marker_features(adata, "cell_type", test="binomial")
    with pytest.raises(ValueError, match="no cells"):
        snap.tl.marker_features(adata, "cell_type", groups=["X"])
    with pytest.raises(ValueError, match="no cells"):
        snap.tl.marker_features(adata, "cell_type", background=["X"])
    with pytest.raises(KeyError, match="bias column"):
        snap.tl.marker_features(adata, "cell_type", bias=["nope"])
    with pytest.raises(ValueError, match="buffer_ratio"):
        snap.tl.marker_features(adata, "cell_type", buffer_ratio=0)
    missing = adata.copy()
    missing.obs.iloc[3, missing.obs.columns.get_loc("tsse")] = np.nan
    with pytest.raises(ValueError, match="missing values"):
        snap.tl.marker_features(missing, "cell_type")


def test_a_group_that_is_its_own_background_is_left_out(reference, caplog):
    adata = _with_bias(reference[0].copy())
    with caplog.at_level(logging.WARNING):
        result = snap.tl.marker_features(adata, "cell_type", background=["T"])
    assert "Group T" in caplog.text
    assert np.isnan(result.layers["pvalue"][2]).all()
    assert result.obs["n_matched"].tolist()[2] == 0
    assert not np.isnan(result.layers["pvalue"][0]).all()


def test_a_small_group_draws_from_a_few_background_groups():
    """ArchR's branch for a group too small to take a cell from each
    background group: it takes one from each of `floor(n * buffer_ratio)`
    groups chosen at random (lines 679-684)."""
    rng = np.random.default_rng(0)
    labels = np.array([f"g{i}" for i in range(30) for _ in range(20)] + ["small"] * 5, dtype=object)
    q = rng.uniform(size=(labels.size, 2))
    sizes = pd.Series(labels).value_counts()
    prob = {g: sizes[g] / sizes.sum() for g in sizes.index}
    fg, bg, table = _match(q, labels, "small", prob, k=100, max_cells=500, buffer_ratio=0.8,
                           rng=np.random.default_rng(1))
    assert len(table) == 4 and table["target"].tolist() == [1] * 4
    assert table["drawn"].tolist() == [1] * 4 and fg.size == bg.size == 4
    assert set(labels[bg]) == set(table.index)


# ---------------------------------------------------------------------------
# Shuffled labels: the acceptance test
# ---------------------------------------------------------------------------


def _archr_binomial(s1, s2, n1, n2):
    """ArchR's `.sparseMatBinomTest` (`R/MarkerFeatures.R`, lines 542-585)."""
    p = np.where(
        s1 / n1 >= s2 / n2,
        stats.binom.sf(s1 - 1, n1, np.maximum(s2, 1) / n2),
        stats.binom.sf(s2 - 1, n2, np.maximum(s1, 1) / n1),
    )
    return np.minimum(2 * p, 1)


def test_shuffled_labels_give_no_more_markers_than_the_fdr_allows(reference):
    """With labels shuffled no feature marks any group, so by Benjamini-Hochberg
    at most 10% of the tests may report a marker at FDR 0.1. ArchR's binomial
    test, run on the same matched cells, finds markers in every one."""
    adata = _with_bias(reference[0].copy())
    counts = sp.csr_matrix(adata.X)
    rows = {c: i for i, c in enumerate(adata.obs_names)}
    with_hits = {"wilcoxon": 0, "ttest": 0, "fisher": 0, "archr_binomial": 0}
    small_p = {name: [] for name in with_hits}
    n_runs = 0
    for shuffle in range(20):
        adata.obs["shuffled"] = np.random.default_rng(shuffle).permutation(adata.obs["cell_type"])
        for test in ["wilcoxon", "ttest", "fisher"]:
            result = snap.tl.marker_features(adata, "shuffled", test=test, seed=shuffle)
            fdr, pvalue = result.layers["fdr"], result.layers["pvalue"]
            with_hits[test] += int(np.sum(np.nanmin(fdr, axis=1) <= 0.1))
            small_p[test].extend(pvalue[~np.isnan(fdr)] < 0.05)
            if test != "fisher":
                continue
            for group in result.obs_names:
                n_runs += 1
                fg = [rows[c] for c in _pairs(result, group)]
                bg = [rows[c] for c in _pairs(result, group, "background")]
                s1 = np.asarray((counts[fg] > 0).sum(axis=0)).ravel()
                s2 = np.asarray((counts[bg] > 0).sum(axis=0)).ravel()
                p = _archr_binomial(s1, s2, len(fg), len(bg))
                f = _fdr(p, s1 / len(fg), s2 / len(bg))
                with_hits["archr_binomial"] += int(np.nanmin(f) <= 0.1)
                small_p["archr_binomial"].extend(p[~np.isnan(f)] < 0.05)
    assert n_runs == 60
    for test in ["wilcoxon", "ttest", "fisher"]:
        assert with_hits[test] <= 0.1 * n_runs, test
        assert np.mean(small_p[test]) <= 0.05, test
    assert with_hits["archr_binomial"] >= 0.5 * n_runs
    assert np.mean(small_p["archr_binomial"]) > 0.08


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------


def _backed(adata, path):
    """`adata` written to a backed SnapATAC2 AnnData."""
    out = snap.AnnData(filename=str(path), X=sp.csr_matrix(adata.X))
    out.obs_names = list(adata.obs_names)
    out.var_names = list(adata.var_names)
    for key in adata.obs.columns:
        column = adata.obs[key]
        out.obs[key] = column.tolist() if column.dtype == object else column.to_numpy()
    return out


@pytest.mark.parametrize("test", ["wilcoxon", "ttest", "fisher"])
def test_backed_anndata_and_dataset_give_the_same_result(reference, tmp_path, test):
    adata = _with_bias(reference[0].copy())
    expected = snap.tl.marker_features(adata, "cell_type", test=test, seed=5)

    backed = _backed(adata, tmp_path / "backed.h5ad")
    result = snap.tl.marker_features(backed, "cell_type", test=test, seed=5)
    backed.close()
    _assert_same(result, expected)

    half = adata.n_obs // 2
    for name, part in [("one", adata[:half]), ("two", adata[half:])]:
        _backed(part.copy(), tmp_path / f"{name}.h5ad").close()
    dataset = snap.AnnDataSet(
        adatas=[("one", str(tmp_path / "one.h5ad")), ("two", str(tmp_path / "two.h5ad"))],
        filename=str(tmp_path / "set.h5ads"),
    )
    assert list(dataset.obs_names) == list(adata.obs_names)
    # A dataset's own obs lacks its members' columns, so the bias and
    # normalization columns and the groups are read from the members.
    assert "tsse" not in dataset.obs and "cell_type" not in dataset.obs
    result = snap.tl.marker_features(dataset, "cell_type", test=test, seed=5)
    dataset.close()
    _assert_same(result, expected)


def test_anndata_backed_mode_gives_the_same_result(reference, tmp_path):
    """An AnnData opened in anndata's own backed mode. h5py reads the rows of a
    dense X only in increasing order, and pairs come in random order."""
    adata = _with_bias(reference[0].copy())
    expected = snap.tl.marker_features(adata, "cell_type", seed=5)
    for name, X in [("csr", sp.csr_matrix(adata.X)), ("dense", sp.csr_matrix(adata.X).toarray())]:
        stored = adata.copy()
        stored.X = X
        stored.write_h5ad(tmp_path / f"{name}.h5ad")
        backed = anndata.read_h5ad(tmp_path / f"{name}.h5ad", backed="r")
        result = snap.tl.marker_features(backed, "cell_type", seed=5)
        backed.file.close()
        _assert_same(result, expected)


def test_group_names_with_a_slash_and_cells_with_no_label(reference, tmp_path):
    """A group named "NK/T" is saved to h5ad and read back whole: it is a
    value in the matching tables, never a key. Cells whose label is pandas'
    NA are neither a group nor background."""
    adata = _with_bias(reference[0].copy())
    labels = adata.obs["cell_type"].astype(str).replace({"T": "NK/T"}).astype("string")
    labels.iloc[:10] = pd.NA
    adata.obs["label"] = labels
    result = snap.tl.marker_features(adata, "label", seed=2)
    assert list(result.obs_names) == ["B", "M", "NK/T"]
    pairs = result.uns["matching"]["pairs"]
    assert not set(adata.obs_names[:10]) & (set(pairs["cell"]) | set(pairs["background"]))
    assert set(pairs["group"]) == {"B", "M", "NK/T"}

    result.write_h5ad(tmp_path / "slash.h5ad")
    back = anndata.read_h5ad(tmp_path / "slash.h5ad")
    assert list(back.obs_names) == ["B", "M", "NK/T"]
    for key in ["pairs", "proportions"]:
        pd.testing.assert_frame_equal(
            back.uns["matching"][key], result.uns["matching"][key], check_dtype=False,
        )


@pytest.mark.parametrize("test", ["wilcoxon", "ttest", "fisher"])
def test_blocks_of_features_and_chunks_of_cells_give_the_same_result(reference, monkeypatch, test):
    """Features are tested a block at a time and cell totals summed a chunk
    at a time; neither may change a number."""
    adata = _with_bias(reference[0].copy())
    whole = snap.tl.marker_features(adata, "cell_type", test=test, seed=1)
    monkeypatch.setattr(markers_module, "_FEATURE_BLOCK", 100)
    monkeypatch.setattr(markers_module, "_CHUNK", 10)
    _assert_same(snap.tl.marker_features(adata, "cell_type", test=test, seed=1), whole)


def _assert_same(result, expected):
    assert list(result.obs_names) == list(expected.obs_names)
    assert list(result.var_names) == list(expected.var_names)
    for name in expected.layers:
        np.testing.assert_allclose(result.layers[name], expected.layers[name], rtol=1e-14, err_msg=name)
    for key in ["pairs", "proportions"]:
        pd.testing.assert_frame_equal(result.uns["matching"][key], expected.uns["matching"][key])


# ---------------------------------------------------------------------------
# get_markers
# ---------------------------------------------------------------------------


def test_get_markers_applies_archrs_cutoffs():
    fdr = np.array([[0.05, 0.2, 0.01, np.nan, 0.05, 0.1], [0.5, 0.5, 0.5, 0.5, 0.5, 0.5]])
    log2fc = np.array([[1.0, 2.0, 0.6, 3.0, 0.4, 0.5], [1.0] * 6])
    result = AnnData(
        obs=pd.DataFrame(index=["A", "B"]),
        var=pd.DataFrame(index=[f"p{i}" for i in range(6)]),
        layers={"fdr": fdr, "log2fc": log2fc},
    )
    # p1 fails FDR, p3 has no FDR, p4 fails the fold change; ties keep their order.
    assert snap.tl.get_markers(result) == {"A": ["p2", "p0", "p5"], "B": []}
    assert snap.tl.get_markers(result, n=2) == {"A": ["p2", "p0"], "B": []}
    assert snap.tl.get_markers(result, max_fdr=0.05, min_log2fc=0) == {"A": ["p2", "p0", "p4"], "B": []}
