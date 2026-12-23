"""Tests for `tl.diff_pseudobulk`: the sums per sample, agreement with R's DESeq2,
chance calls on null data, and the input it refuses.

The references in `tests/data/deseq2_reference/` were made with R 4.5.3 and DESeq2
1.50.2 by `make_reference.R`, from the counts that `make_counts.py` simulates.
"""
from __future__ import annotations

import itertools
import logging
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import snapatac2 as snap
from snapatac2.tools import _diff_pseudobulk as dp

pytest.importorskip("pydeseq2")

REF = Path(__file__).parent / "data" / "deseq2_reference"
LAYERS = ("log2fc", "lfc_se", "stat", "pvalue", "fdr", "base_mean")
CONTRAST = ("case", "ctrl")

# The four reference runs: counts, covariates, samples left out.
RUNS = {
    "plain7": ("nb", (), ()),
    "paired": ("nb", ("donor",), ()),
    "plain6": ("nb", (), ("d7_ctrl", "d7_case")),
    "poisson": ("poisson", (), ()),
}


def _split(counts: np.ndarray, k: int) -> np.ndarray:
    """`k` rows that sum to `counts` exactly, each count dealt out evenly."""
    return np.stack([counts // k + (i < counts % k) for i in range(k)])


def _cells(counts, samples: pd.DataFrame, var_names, k: int = 12, sample_key="sample"):
    """A cell AnnData whose `k` cells per sample sum to `counts` (samples x features)."""
    X = sp.csr_matrix(np.vstack([_split(c, k) for c in counts]))
    obs = samples.loc[samples.index.repeat(k)].copy()
    obs.insert(0, sample_key, obs.index.to_numpy())
    obs.index = [f"c{i}" for i in range(X.shape[0])]
    return ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=np.asarray(var_names, dtype=str)))


def _reference(name: str, drop=()):
    tab = pd.read_csv(REF / f"counts_{name}.tsv.gz", sep="\t", index_col=0)
    samples = pd.read_csv(REF / f"samples_{name}.tsv", sep="\t", index_col=0).drop(list(drop))
    counts = tab[samples.index].to_numpy().T
    return _cells(counts, samples, tab.index), tab["true_log2fc"]


def _frame(result, row=0) -> pd.DataFrame:
    return pd.DataFrame({k: result.layers[k][row] for k in LAYERS}, index=result.var_names)


def _log10p_gap(ours, r) -> np.ndarray:
    """|difference of -log10 p| relative to max(1, -log10 p of R)."""
    lr = -np.log10(r)
    return np.abs(-np.log10(ours) - lr) / np.maximum(1.0, lr)


def _assert_same(result, expected):
    assert list(result.obs_names) == list(expected.obs_names)
    assert list(result.var_names) == list(expected.var_names)
    for name in LAYERS:
        np.testing.assert_array_equal(result.layers[name], expected.layers[name], err_msg=name)
    pd.testing.assert_frame_equal(result.obs, expected.obs)
    pd.testing.assert_frame_equal(result.uns["samples"], expected.uns["samples"])


def _samples(result, group):
    """The rows of `uns["samples"]` for one group, indexed by sample."""
    table = result.uns["samples"]
    return table[table["group"] == group].drop(columns="group").set_index("sample")


@pytest.fixture(scope="module")
def against_r():
    """Each reference run through `tl.diff_pseudobulk`, with R's results."""
    out = {}
    for run, (name, covariates, drop) in RUNS.items():
        adata, truth = _reference(name, drop)
        result = snap.tl.diff_pseudobulk(
            adata, "condition", CONTRAST, covariates=covariates, n_jobs=1,
        )
        r = pd.read_csv(REF / f"results_{run}.tsv.gz", sep="\t", index_col=0)
        out[run] = (result, r, truth)
    return out


# ---------------------------------------------------------------------------
# Against R's DESeq2
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("run", list(RUNS))
def test_tests_the_features_r_tests_and_withholds_the_same_p_values(against_r, run):
    """The pre-filter keeps R's features; Cook's distance removes the same
    p-values; independent filtering removes the same FDRs."""
    result, r, _ = against_r[run]
    ours = _frame(result)
    assert set(ours.index[ours["base_mean"].notna()]) == set(r.index)
    assert result.obs["n_features"].iloc[0] == len(r)
    ours = ours.loc[r.index]
    np.testing.assert_array_equal(ours["pvalue"].isna(), r["pvalue"].isna())
    np.testing.assert_array_equal(ours["fdr"].isna(), r["padj"].isna())
    # A Cook's outlier keeps its fold change and statistic, as in R.
    outlier = r["pvalue"].isna()
    assert ours.loc[outlier, ["log2fc", "lfc_se", "stat"]].notna().all().all()


@pytest.mark.parametrize("run", list(RUNS))
def test_size_factors_and_totals_equal_r(against_r, run):
    """DESeq2's median-of-ratios size factors of the summed counts are R's to
    rounding, so the sums reach the test whole."""
    result, _, _ = against_r[run]
    name, _, drop = RUNS[run]
    table = _samples(result, "all")
    sizes = pd.read_csv(REF / "size_factors.tsv", sep="\t")
    sizes = sizes[sizes["run"] == run].set_index("sample")["size_factor"]
    assert set(table.index) == set(sizes.index)
    np.testing.assert_allclose(table["size_factor"], sizes.loc[table.index], rtol=1e-12)
    tab = pd.read_csv(REF / f"counts_{name}.tsv.gz", sep="\t", index_col=0)
    np.testing.assert_array_equal(table["total_counts"], tab[table.index].sum(axis=0))
    assert table["used"].all() and (table["n_cells"] == 12).all()


@pytest.mark.parametrize("run", ["plain7", "paired", "plain6"])
def test_statistics_equal_r_deseq2(against_r, run):
    """Two conditions with Cook's outliers replaced (7 v 7) or removed (6 v 6),
    and a paired design. PyDESeq2 fits dispersions with its own optimizer, so
    the numbers agree to a fraction of a percent, not to rounding: observed
    at most 3.5e-4 in log2fc and 0.6% in the statistic."""
    result, r, _ = against_r[run]
    ours = _frame(result).loc[r.index]
    np.testing.assert_allclose(ours["base_mean"], r["baseMean"], rtol=1e-10)
    np.testing.assert_allclose(ours["log2fc"], r["log2FoldChange"], atol=1e-3)
    np.testing.assert_allclose(ours["lfc_se"], r["lfcSE"], rtol=1e-2)
    gap = np.abs(ours["stat"] - r["stat"]) / np.maximum(1.0, r["stat"])
    assert gap.max() < 1e-2
    assert np.nanmax(_log10p_gap(ours["pvalue"], r["pvalue"])) < 5e-3
    assert np.nanmax(_log10p_gap(ours["fdr"], r["padj"])) < 5e-3
    for level in (0.01, 0.05, 0.1):
        np.testing.assert_array_equal(ours["fdr"] <= level, r["padj"] <= level, err_msg=str(level))


def test_a_failed_parametric_trend_falls_back_on_a_local_regression_as_in_r(against_r, caplog):
    """On Poisson counts DESeq2's parametric trend cannot be fitted and R
    substitutes a local regression; PyDESeq2 alone would use a constant. The
    local regression is PyDESeq2's, which approximates R's locfit, so the
    p-values agree less closely, but the calls are R's."""
    summary = pd.read_csv(REF / "summary.tsv", sep="\t", index_col=0)
    assert summary.loc["poisson", "fit_type"] == "local"
    result, r, _ = against_r["poisson"]
    ours = _frame(result).loc[r.index]
    for level in (0.05, 0.1):
        np.testing.assert_array_equal(ours["fdr"] <= level, r["padj"] <= level)
    gap = _log10p_gap(ours["pvalue"], r["pvalue"])
    assert np.nanmedian(gap) < 1e-2
    assert np.nanmax(gap) < 0.1  # 6.7e-2 observed

    adata, _ = _reference("poisson")
    with caplog.at_level(logging.INFO):
        snap.tl.diff_pseudobulk(adata, "condition", CONTRAST, n_jobs=1)
    assert "local regression" in caplog.text


def test_equals_pydeseq2_called_directly_on_the_sums(against_r):
    """The cells are summed and handed over unchanged: PyDESeq2 run by hand on
    the reference matrix, with the samples in the same order and the condition
    coded the same way, gives the same numbers to rounding."""
    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.default_inference import DefaultInference
    from pydeseq2.ds import DeseqStats

    result = against_r["plain7"][0]
    order = _samples(result, "all").index
    tab = pd.read_csv(REF / "counts_nb.tsv.gz", sep="\t", index_col=0)
    samples = pd.read_csv(REF / "samples_nb.tsv", sep="\t", index_col=0).loc[order]
    counts = tab[order].T
    counts = counts.loc[:, (counts >= 10).sum(axis=0) >= 7]
    counts.index = [f"s{i}" for i in range(len(order))]
    meta = pd.DataFrame(
        {
            "condition": pd.Categorical(
                np.where(samples["condition"] == "case", "tested", "reference"),
                categories=["reference", "tested"],
            )
        },
        index=counts.index,
    )
    inference = DefaultInference(n_cpus=1)
    dds = DeseqDataSet(counts=counts, metadata=meta, design="~condition", inference=inference, quiet=True)
    dds.deseq2()
    stats = DeseqStats(
        dds, contrast=["condition", "tested", "reference"], reduced="~1",
        independent_filter=False, inference=inference, quiet=True,
    )
    stats.summary()
    expected = stats.results_df
    ours = _frame(result).loc[expected.index]
    for col, name in [("log2FoldChange", "log2fc"), ("lfcSE", "lfc_se"), ("stat", "stat"),
                      ("pvalue", "pvalue"), ("baseMean", "base_mean")]:
        np.testing.assert_allclose(ours[name], expected[col], rtol=1e-12, err_msg=name)
    np.testing.assert_allclose(
        _samples(result, "all")["size_factor"], dds.obs["size_factors"], rtol=1e-12,
    )


@pytest.mark.parametrize("run", list(RUNS))
def test_independent_filtering_equals_r_given_r_p_values(run):
    """Given R's means and p-values, the filtering picks R's cut and gives R's
    adjusted p-values to rounding, including the paired run, where R cuts."""
    r = pd.read_csv(REF / f"results_{run}.tsv.gz", sep="\t", index_col=0)
    summary = pd.read_csv(REF / "summary.tsv", sep="\t", index_col=0).loc[run]
    padj, threshold, theta = dp._independent_filtering(
        r["baseMean"].to_numpy(), r["pvalue"].to_numpy(), 0.1,
    )
    assert theta == pytest.approx(summary["filter_theta"], abs=1e-12)
    assert threshold == pytest.approx(summary["filter_threshold"], rel=1e-12)
    np.testing.assert_array_equal(np.isnan(padj), r["padj"].isna())
    np.testing.assert_allclose(padj, r["padj"], rtol=1e-12)
    assert (theta > 0) == (run == "paired")


def test_lowess_equals_r_lowess():
    """R's curves of rejections from the reference runs, and three more."""
    curves = pd.read_csv(REF / "lowess.tsv", sep="\t")
    assert curves["curve"].nunique() == 7
    for name, curve in curves.groupby("curve"):
        fit = dp._lowess(curve["x"].to_numpy(), curve["y"].to_numpy(dtype=float), frac=1 / 5)
        np.testing.assert_allclose(fit, curve["fit"], rtol=1e-10, atol=1e-9, err_msg=name)


def test_finds_the_planted_differences(against_r):
    """Of the 120 features made to differ, 7 v 7 finds nearly all, and few of
    its calls are false."""
    result, _, truth = against_r["plain7"]
    called = result.layers["fdr"][0] <= 0.1
    real = (truth != 0).to_numpy()
    assert (called & real).sum() >= 110
    assert (called & ~real).sum() / called.sum() < 0.05
    up = snap.tl.get_markers(result, min_log2fc=0, direction="up")["all"]
    assert all(truth[f] > 0 for f in up if truth[f] != 0)


# ---------------------------------------------------------------------------
# Chance calls on null data
# ---------------------------------------------------------------------------

def test_chance_calls_on_null_data_are_those_of_r_deseq2():
    """Eight 4 v 4 splits of samples that no condition separates. DESeq2's
    test, which treats the fitted dispersions as known, makes a chance call
    in some splits; ours makes exactly R's, so they come from DESeq2 itself."""
    tab = pd.read_csv(REF / "counts_null.tsv.gz", sep="\t", index_col=0)
    samples = pd.read_csv(REF / "samples_null.tsv", sep="\t", index_col=0)
    expected = pd.read_csv(REF / "null_calls.tsv", sep="\t")
    counts = tab[samples.index].to_numpy().T
    n_calls = 0
    for split in [c for c in samples.columns if c.startswith("split")]:
        adata = _cells(counts, samples[[split]].rename(columns={split: "condition"}), tab.index)
        result = snap.tl.diff_pseudobulk(adata, "condition", CONTRAST, n_jobs=1)
        ours = set(result.var_names[result.layers["fdr"][0] <= 0.1])
        assert ours == set(expected.loc[expected["split"] == split, "feature"]), split
        n_calls += len(ours)
    assert n_calls == len(expected) == 7  # of 8 x 551 features tested


def test_single_cell_tests_find_far_more_chance_differences():
    """Cells of 8 samples that vary between samples but not with condition,
    the samples split 4 v 4 three ways. Treating cells as replicates, as
    `marker_features` does, calls a large share of the features; the
    pseudobulk test calls at most a handful."""
    rng = np.random.default_rng(7)
    n_samples, n_cells, n_features = 8, 60, 600
    base = rng.lognormal(-0.5, 1.0, n_features)
    alpha = (0.1 + 0.02 / base) * np.exp(rng.normal(0, 0.5, n_features))
    level = base * rng.gamma(1 / alpha, alpha, (n_samples, n_features))
    X = sp.csr_matrix(rng.poisson(np.repeat(level, n_cells, axis=0)))
    sample = np.repeat([f"s{i}" for i in range(n_samples)], n_cells)
    splits = [c for c in itertools.combinations(range(n_samples), 4) if 0 in c][:3]
    for split in splits:
        case = {f"s{i}" for i in split}
        obs = pd.DataFrame(
            {
                "sample": sample,
                "condition": ["case" if s in case else "ctrl" for s in sample],
                "tsse": rng.uniform(5, 15, X.shape[0]),
                "n_fragment": rng.integers(1000, 5000, X.shape[0]),
            },
            index=[f"c{i}" for i in range(X.shape[0])],
        )
        adata = ad.AnnData(X=X, obs=obs)
        pseudobulk = snap.tl.diff_pseudobulk(adata, "condition", CONTRAST, n_jobs=1)
        single = snap.tl.marker_features(
            adata, "condition", groups=["case"], background=["ctrl"], normalize="total",
        )
        n_pseudobulk = np.sum(pseudobulk.layers["fdr"][0] <= 0.1)
        n_single = np.sum(single.layers["fdr"][0] <= 0.1)
        assert n_pseudobulk <= 6
        assert n_single >= 0.1 * n_features


# ---------------------------------------------------------------------------
# Sums, backends and groups
# ---------------------------------------------------------------------------

def _two_types(seed=0, n_per=4, n_features=300):
    """Cells of two cell types from `2 * n_per` samples, a few samples small in
    type B, with a donor-level covariate."""
    rng = np.random.default_rng(seed)
    rows, obs = [], []
    base = rng.lognormal(0.0, 1.0, n_features)
    alpha = 0.05 + 0.02 / base
    for i in range(2 * n_per):
        for cell_type, n_cells in (("A", 30), ("B", 8 if i == 1 else 20)):
            level = base * rng.gamma(1 / alpha, alpha) * (1.5 if cell_type == "B" else 1.0)
            rows.append(rng.poisson(level, size=(n_cells, n_features)))
            obs += [
                {
                    "specimen": f"s{i}",
                    "condition": "case" if i % 2 else "ctrl",
                    "cell_type": cell_type,
                    "age": 30.0 + 5 * (i // 2) + (i % 2),
                    "site": "x" if i < n_per else "y",
                }
            ] * n_cells
    X = sp.csr_matrix(np.vstack(rows))
    obs = pd.DataFrame(obs, index=[f"c{i}" for i in range(X.shape[0])])
    return ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=[f"f{j}" for j in range(n_features)]))


def _backed(adata, path):
    out = snap.AnnData(filename=str(path), X=sp.csr_matrix(adata.X))
    out.obs_names = list(adata.obs_names)
    out.var_names = list(adata.var_names)
    for key in adata.obs.columns:
        column = adata.obs[key]
        out.obs[key] = column.tolist() if column.dtype == object else column.to_numpy()
    return out


def _run(adata, **kwargs):
    kwargs = {"sample_key": "specimen", "groupby": "cell_type", "n_jobs": 1, **kwargs}
    return snap.tl.diff_pseudobulk(adata, "condition", CONTRAST, **kwargs)


def test_sums_are_each_samples_counts():
    adata = _two_types()
    result = _run(adata)
    X = adata.X.toarray()
    for group in result.obs_names:
        table = _samples(result, group)
        for sample, row in table.iterrows():
            cells = (adata.obs["cell_type"] == group) & (adata.obs["specimen"] == sample)
            assert row["n_cells"] == cells.sum()
            if row["used"]:
                assert row["total_counts"] == X[cells.to_numpy()].sum()
            else:
                assert np.isnan(row["total_counts"])


def test_backed_anndata_and_dataset_give_the_same_result(tmp_path):
    adata = _two_types()
    expected = _run(adata)

    backed = _backed(adata, tmp_path / "backed.h5ad")
    result = _run(backed)
    backed.close()
    _assert_same(result, expected)

    half = adata.n_obs // 2
    for name, part in [("one", adata[:half]), ("two", adata[half:])]:
        _backed(part.copy(), tmp_path / f"{name}.h5ad").close()
    dataset = snap.AnnDataSet(
        adatas=[("one", str(tmp_path / "one.h5ad")), ("two", str(tmp_path / "two.h5ad"))],
        filename=str(tmp_path / "set.h5ads"),
    )
    # A dataset's own obs lacks its members' columns: they are read from the members.
    assert "condition" not in dataset.obs and "specimen" not in dataset.obs
    result = _run(dataset)
    dataset.close()
    _assert_same(result, expected)


def test_a_dataset_of_one_anndata_per_sample_needs_no_sample_key(tmp_path):
    """`sample` is the column an AnnDataSet writes, naming each member."""
    adata = _two_types()
    expected = _run(adata)
    members = []
    for name in sorted(set(adata.obs["specimen"])):
        path = tmp_path / f"{name}.h5ad"
        _backed(adata[(adata.obs["specimen"] == name).to_numpy()].copy(), path).close()
        members.append((name, str(path)))
    dataset = snap.AnnDataSet(adatas=members, filename=str(tmp_path / "set.h5ads"))
    result = snap.tl.diff_pseudobulk(
        dataset, "condition", CONTRAST, groupby="cell_type", n_jobs=1,
    )
    dataset.close()
    _assert_same(result, expected)


@pytest.mark.parametrize("dense", [False, True])
def test_anndata_backed_mode_gives_the_same_result(tmp_path, monkeypatch, dense):
    """An AnnData opened in anndata's own backed mode, which the Rust reader
    cannot open, is summed in blocks of rows; a small block makes several."""
    adata = _two_types()
    expected = _run(adata)
    if dense:
        adata.X = adata.X.toarray()
    adata.write_h5ad(tmp_path / "x.h5ad")
    backed = ad.read_h5ad(tmp_path / "x.h5ad", backed="r")
    monkeypatch.setattr(dp, "_MAX_BLOCK", adata.n_vars * 50)
    result = _run(backed)
    backed.file.close()
    _assert_same(result, expected)


def test_cells_with_no_label_are_left_out():
    """Nullable columns hold pandas' NA. Cells with no sample or no group are
    left out. A sample whose cells have no condition is left out of the
    contrast, and one whose cells disagree about it is refused."""
    full = _two_types()
    first = full.obs_names[:10]  # cells of s0, type A
    expected = _run(full[10:].copy())
    for key in ["specimen", "cell_type"]:
        adata = _two_types()
        column = adata.obs[key].astype("string")
        column[first] = pd.NA
        adata.obs[key] = column
        _assert_same(_run(adata), expected)

    adata = _two_types()
    column = adata.obs["condition"].astype("string")
    column[adata.obs["specimen"] == "s0"] = pd.NA
    adata.obs["condition"] = column
    _assert_same(_run(adata), _run(full[(full.obs["specimen"] != "s0").to_numpy()].copy()))
    column[adata.obs["specimen"] == "s0"] = "ctrl"
    column[first] = pd.NA
    adata.obs["condition"] = column
    with pytest.raises(ValueError, match="one value per sample.*'s0'"):
        _run(adata)


def test_a_covariate_may_take_any_name_but_a_column_of_the_sample_table():
    """Covariates are fitted under internal names, so a covariate's name
    cannot overwrite the sample or condition labels of the cells."""
    adata = _two_types()
    expected = _run(adata, covariates=["age"])
    adata.obs["cov1"] = adata.obs["age"]
    renamed = _run(adata, covariates=["cov1"])
    for name in LAYERS:
        np.testing.assert_array_equal(renamed.layers[name], expected.layers[name])
    assert renamed.uns["params"]["design"] == "~ cov1 + condition"
    assert "cov1" in renamed.uns["samples"].columns
    adata.obs["sample"] = adata.obs["specimen"].map(lambda x: f"library_{x}")
    for name in ["sample", "group", "n_cells"]:
        with pytest.raises(ValueError, match="covariates must be distinct"):
            _run(adata, covariates=[name])


def test_a_group_name_with_a_slash_is_saved_and_read_back(tmp_path):
    """Group names are values of `uns["samples"]`, never keys, so h5ad, which
    refuses a key with a slash, stores them."""
    adata = _two_types()
    adata.obs["cell_type"] = adata.obs["cell_type"].map({"A": "NK/T", "B": "B"})
    result = _run(adata)
    assert list(result.obs_names) == ["B", "NK/T"]
    result.write_h5ad(tmp_path / "slash.h5ad")
    back = ad.read_h5ad(tmp_path / "slash.h5ad")
    assert list(back.obs_names) == ["B", "NK/T"]
    pd.testing.assert_frame_equal(back.uns["samples"], result.uns["samples"], check_dtype=False)


def test_the_order_of_the_cells_does_not_change_the_result():
    """Samples are fitted in natural order, whatever order their cells come in,
    and PyDESeq2's fit depends on the order of its samples in the last digits."""
    adata = _two_types()
    expected = _run(adata)
    shuffled = adata[np.random.default_rng(1).permutation(adata.n_obs)].copy()
    _assert_same(_run(shuffled), expected)
    assert list(_samples(expected, "A").index) == [f"s{i}" for i in range(8)]


def test_batches_of_groups_give_the_same_result(monkeypatch):
    """Groups are summed a batch at a time to bound memory; that may not change
    a number. A block of one sample's features puts each group in its own batch."""
    adata = _two_types()
    expected = _run(adata)
    monkeypatch.setattr(dp, "_MAX_BLOCK", adata.n_vars)
    _assert_same(_run(adata), expected)


def test_each_group_is_tested_as_if_alone():
    adata = _two_types()
    result = _run(adata)
    for group in ("A", "B"):
        alone = _run(adata[(adata.obs["cell_type"] == group).to_numpy()].copy(), groupby=None)
        row = list(result.obs_names).index(group)
        for name in LAYERS:
            np.testing.assert_array_equal(result.layers[name][row], alone.layers[name][0])


def test_a_sample_with_too_few_cells_is_left_out_of_that_group():
    adata = _two_types()  # s1 has 8 cells of type B
    result = _run(adata)
    table = _samples(result, "B")
    assert not table.loc["s1", "used"] and table.loc["s1", "n_cells"] == 8
    assert result.obs.loc["B", ["n_tested", "n_reference"]].tolist() == [3, 4]
    assert result.obs.loc["A", ["n_tested", "n_reference"]].tolist() == [4, 4]
    assert _samples(result, "A")["used"].all()
    lowered = _run(adata, min_cells=8)
    assert lowered.obs.loc["B", ["n_tested", "n_reference"]].tolist() == [4, 4]


def test_a_group_with_too_few_samples_gets_a_row_of_nan(caplog):
    adata = _two_types()
    with caplog.at_level(logging.WARNING):
        result = _run(adata, min_samples=4)
    assert "Group B" in caplog.text and "min_samples" in caplog.text
    row = list(result.obs_names).index("B")
    for name in LAYERS:
        assert np.isnan(result.layers[name][row]).all()
        assert not np.isnan(result.layers[name][1 - row]).all()
    assert result.obs.loc["B", "n_features"] == 0


def test_a_sample_with_no_counts_in_a_group_gets_its_group_a_row_of_nan(caplog):
    """Its size factor cannot be estimated: R's DESeq2 stops, and PyDESeq2's
    iterative fallback gives it a size factor of 0."""
    adata = _two_types()
    X = adata.X.toarray()
    X[((adata.obs["specimen"] == "s2") & (adata.obs["cell_type"] == "B")).to_numpy()] = 0
    adata.X = sp.csr_matrix(X)
    with caplog.at_level(logging.WARNING):
        result = _run(adata)
    assert "Group B" in caplog.text and "s2" in caplog.text
    row = list(result.obs_names).index("B")
    for name in LAYERS:
        assert np.isnan(result.layers[name][row]).all()
    alone = _run(adata[(adata.obs["cell_type"] == "A").to_numpy()].copy())
    for name in LAYERS:
        np.testing.assert_array_equal(result.layers[name][1 - row], alone.layers[name][0])


def test_a_group_whose_samples_confound_a_covariate_gets_a_row_of_nan(caplog):
    """Over all samples, site is balanced; in type B, after s1 is left out for
    too few cells, site and condition still differ, but a covariate taking one
    value per condition among the kept samples cannot be fitted."""
    adata = _two_types()
    # Within type B, give the kept case samples (s3, s5, s7) site "u" and the
    # rest "v": confounded there, but not over all samples, where s1 breaks it.
    adata.obs["site"] = np.where(adata.obs["specimen"].isin(["s3", "s5", "s7"]), "u", "v")
    with caplog.at_level(logging.WARNING):
        result = _run(adata, covariates=["site"])
    assert "Group B" in caplog.text and "full rank" in caplog.text
    assert np.isnan(result.layers["pvalue"][list(result.obs_names).index("B")]).all()
    assert not np.isnan(result.layers["pvalue"][list(result.obs_names).index("A")]).all()


def test_a_numeric_covariate_is_used_as_a_number_whatever_its_scale():
    adata = _two_types()
    adata.obs["age_months"] = adata.obs["age"] * 12 + 3
    years = _run(adata, covariates=["age"])
    months = _run(adata, covariates=["age_months"])
    for name in LAYERS:
        np.testing.assert_allclose(months.layers[name], years.layers[name], rtol=1e-8, atol=1e-12)
    assert years.uns["params"]["design"] == "~ age + condition"
    assert years.uns["params"]["reduced"] == "~ age"
    assert _samples(years, "A")["age"].dtype.kind == "f"


def test_the_same_call_gives_the_same_result_twice_and_with_more_processes():
    adata = _two_types()
    first = _run(adata)
    _assert_same(_run(adata), first)
    _assert_same(_run(adata, n_jobs=2), first)


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def test_output_layout(tmp_path):
    adata = _two_types()
    result = _run(adata, covariates=["age"])
    assert list(result.obs_names) == ["A", "B"]
    assert list(result.var_names) == list(adata.var_names)
    assert set(result.layers) == set(LAYERS) and result.X is None
    assert list(result.obs.columns) == ["n_tested", "n_reference", "n_cells", "n_features"]
    assert result.obs.loc["A", "n_cells"] == 8 * 30
    assert list(result.uns["samples"].columns) == [
        "group", "sample", "condition", "age", "n_cells", "total_counts", "size_factor", "used",
    ]
    table = _samples(result, "A")
    assert table["size_factor"].notna().all()
    assert len(result.uns["samples"]) == 16  # every sample has cells of both types
    params = result.uns["params"]
    assert params["tested"] == "case" and params["reference"] == "ctrl"
    assert params["test"] == "LRT" and params["alpha"] == 0.1
    assert params["groupby"] == "cell_type" and list(params["covariates"]) == ["age"]

    path = tmp_path / "result.h5ad"
    result.write(path)
    back = ad.read_h5ad(path)
    for name in LAYERS:
        np.testing.assert_array_equal(back.layers[name], result.layers[name])
    pd.testing.assert_frame_equal(back.obs, result.obs)
    pd.testing.assert_frame_equal(back.uns["samples"], result.uns["samples"], check_dtype=False)
    assert back.uns["params"]["design"] == params["design"]


def test_no_groupby_tests_all_cells_as_one_group():
    adata = _two_types()
    result = _run(adata, groupby=None)
    assert list(result.obs_names) == ["all"]
    assert result.obs.loc["all", "n_cells"] == adata.n_obs
    assert result.uns["params"]["groupby"] == ""


def test_get_markers_reads_both_directions(against_r):
    result = against_r["plain7"][0]
    fdr, log2fc = result.layers["fdr"][0], result.layers["log2fc"][0]
    up = snap.tl.get_markers(result)["all"]
    down = snap.tl.get_markers(result, direction="down")["all"]
    both = snap.tl.get_markers(result, direction="both")["all"]
    names = list(result.var_names)
    assert up and down
    assert all(fdr[names.index(f)] <= 0.1 and log2fc[names.index(f)] >= 0.5 for f in up)
    assert all(fdr[names.index(f)] <= 0.1 and log2fc[names.index(f)] <= -0.5 for f in down)
    assert set(both) == set(up) | set(down)
    assert [fdr[names.index(f)] for f in both] == sorted(fdr[names.index(f)] for f in both)
    with pytest.raises(ValueError, match="direction"):
        snap.tl.get_markers(result, direction="sideways")


def test_docstring_example():
    rng = np.random.default_rng(0)
    base = rng.lognormal(0.0, 1.0, size=300)
    alpha = 0.05 + 0.02 / base
    level = base * rng.gamma(1 / alpha, alpha, size=(8, 300))
    adata = ad.AnnData(
        X=sp.csr_matrix(rng.poisson(np.repeat(level, 100, axis=0))),
        obs={
            "sample": np.repeat([f"s{i}" for i in range(8)], 100),
            "condition": np.repeat(["case", "control"] * 4, 100),
        },
    )
    result = snap.tl.diff_pseudobulk(adata, "condition", ("case", "control"), n_jobs=1)
    assert result.obs[["n_tested", "n_reference"]].values.tolist() == [[4, 4]]
    assert snap.tl.get_markers(result, direction="both") == {"all": []}


# ---------------------------------------------------------------------------
# What it refuses
# ---------------------------------------------------------------------------

def test_refuses_a_condition_or_covariate_that_varies_within_a_sample():
    adata = _two_types()
    adata.obs.loc[adata.obs_names[0], "condition"] = "case"  # s0 is ctrl
    with pytest.raises(ValueError, match="one value per sample.*'s0'"):
        _run(adata)
    adata = _two_types()
    adata.obs.loc[adata.obs_names[0], "age"] = 99.0
    with pytest.raises(ValueError, match="covariate 'age'.*'s0'"):
        _run(adata, covariates=["age"])
    adata = _two_types()
    adata.obs["site"] = adata.obs["site"].astype(object)
    adata.obs.loc[adata.obs["specimen"] == "s2", "site"] = None
    with pytest.raises(ValueError, match="covariate 'site' is missing for sample 's2'"):
        _run(adata, covariates=["site"])


def test_refuses_a_covariate_confounded_with_the_condition():
    adata = _two_types()
    adata.obs["arm"] = adata.obs["condition"].map({"case": "treated", "ctrl": "untreated"})
    with pytest.raises(ValueError, match="not of full rank"):
        _run(adata, covariates=["arm"])


def test_refuses_values_that_are_not_counts():
    adata = _two_types()
    adata.X = adata.X * 0.5
    with pytest.raises(ValueError, match="raw counts"):
        _run(adata)
    adata = _two_types()
    adata.X = adata.X.tocsc()
    with pytest.raises(TypeError, match="CSR"):
        _run(adata)


def test_refuses_a_bad_contrast():
    adata = _two_types()
    with pytest.raises(ValueError, match="with itself"):
        snap.tl.diff_pseudobulk(adata, "condition", ("case", "case"), sample_key="specimen")
    with pytest.raises(ValueError, match="No sample has condition 'treated'"):
        snap.tl.diff_pseudobulk(adata, "condition", ("treated", "ctrl"), sample_key="specimen")
    with pytest.raises(ValueError, match="two levels"):
        snap.tl.diff_pseudobulk(adata, "condition", "case", sample_key="specimen")


def test_refuses_missing_columns_and_bad_arguments():
    adata = _two_types()
    with pytest.raises(KeyError, match="sample_key 'sample'"):
        snap.tl.diff_pseudobulk(adata, "condition", CONTRAST)
    with pytest.raises(KeyError, match="condition 'status'"):
        snap.tl.diff_pseudobulk(adata, "status", CONTRAST, sample_key="specimen")
    with pytest.raises(KeyError, match="groupby 'cluster'"):
        _run(adata, groupby="cluster")
    with pytest.raises(KeyError, match="covariate 'batch'"):
        _run(adata, covariates=["batch"])
    with pytest.raises(ValueError, match="groups names groups with no cells"):
        _run(adata, groups=["C"])
    with pytest.raises(ValueError, match="min_samples"):
        _run(adata, min_samples=1)
    with pytest.raises(ValueError, match="min_cells"):
        _run(adata, min_cells=0)
    with pytest.raises(ValueError, match="covariates must be distinct"):
        _run(adata, covariates=["condition"])


def test_says_how_to_install_pydeseq2(monkeypatch):
    for name in ["pydeseq2", "pydeseq2.dds", "pydeseq2.ds", "pydeseq2.default_inference"]:
        monkeypatch.setitem(sys.modules, name, None)
    with pytest.raises(ImportError, match=r"snapatac2\[deseq2\]"):
        _run(_two_types())
