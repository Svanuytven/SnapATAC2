"""tl.co_accessibility and tl.link_peaks_to_genes (checklist item 8), checked against
ArchR 1.0.3 on PBSmall.

tests/data/archr_reference/coaccessibility/ comes from
scripts/archr_reference/06_coaccessibility.R: ArchR's LSI embedding with each cell's
nFrags, ArchR's 500 seed cells with their 20 nearest cells and the groups it kept, and
ArchR's pairs with their correlations. R's draws cannot be reproduced, so the groups are
checked from ArchR's own seed cells and the pairs from ArchR's own groups. The false
discovery rates replace ArchR's t-test, so they are checked against a direct computation
and on synthetic data where the truth is known.
"""
from __future__ import annotations

import logging
from pathlib import Path

import anndata
import numpy as np
import pandas as pd
import polars as pl
import pytest
import scipy.io
import scipy.sparse as sp
from anndata import AnnData
from scipy.stats import t as t_dist

import snapatac2 as snap
from snapatac2.tools import _coaccessibility as coa
from snapatac2.tools._annotate_peaks import _annotate

REF = Path(__file__).parent / "data" / "archr_reference"
CO = REF / "coaccessibility"


@pytest.fixture(scope="module")
def ref():
    lsi = pd.read_csv(CO / "lsi.tsv", sep="\t")
    cells = lsi["barcode"].astype(str).tolist()
    counts = sp.csr_matrix(scipy.io.mmread(REF / "peak_matrix" / "counts.mtx")).astype(np.float64)
    matrix_cells = pd.read_csv(REF / "peak_matrix" / "counts_cells.tsv", sep="\t")["cell"].astype(str)
    peaks = pd.read_csv(REF / "peak_matrix" / "counts_peaks.tsv", sep="\t")["peak"].astype(str).tolist()
    # The cell numbers of groups.tsv are rows of ArchR's embedding, so cells go in its order.
    rows = pd.Index(matrix_cells).get_indexer(cells)
    assert (rows >= 0).all()
    embedding = lsi[[f"lsi{i}" for i in range(1, 31)]].to_numpy(dtype=np.float64)
    adata = AnnData(
        X=counts[rows],
        obs=pd.DataFrame({"n_fragment": lsi["nFrags"].to_numpy(dtype=np.float64)}, index=pd.Index(cells)),
        var=pd.DataFrame(index=pd.Index(peaks)),
        obsm={"X_lsi": embedding},
    )
    groups = pd.read_csv(CO / "groups.tsv", sep="\t")
    return {
        "adata": adata,
        "embedding": embedding,
        "depth": lsi["nFrags"].to_numpy(dtype=np.float64),
        "seeds": groups["seed"].to_numpy(dtype=np.int64),
        "kept": groups["kept"].to_numpy(dtype=bool),
        "neighbours": groups[[f"n{i}" for i in range(1, 21)]].to_numpy(dtype=np.int64),
        "pairs": pd.read_csv(CO / "pairs.tsv", sep="\t"),
    }


@pytest.fixture(scope="module")
def from_archr_groups(ref):
    """Our pairs, computed from ArchR's own kept groups."""
    adata = ref["adata"]
    chrom, centre, _ = coa._peak_positions(list(adata.var_names))
    groups = ref["neighbours"][ref["kept"]]
    pairs, n_constant = coa._pairs(adata, groups, chrom, centre, 100_000, 1, 2)
    return {"pairs": pairs, "n_constant": n_constant, "chrom": chrom, "groups": groups}


def _numpy_group_matrix(X, groups):
    """ArchR's group matrix (lines 825-853) in float64 numpy, groups x peaks, each peak
    centred and scaled to unit length (NaN where constant)."""
    member = sp.csr_matrix(
        (np.ones(groups.size), (np.repeat(np.arange(len(groups)), groups.shape[1]), groups.ravel())),
        shape=(len(groups), X.shape[0]),
    )
    sums = (member @ sp.csr_matrix(X)).toarray()
    logged = np.log2(sums / sums.sum(axis=1, keepdims=True) * 1e4 + 1)
    z = logged - logged.mean(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = z / np.sqrt((z**2).sum(axis=0))
    return z, logged.max(axis=0) == logged.min(axis=0)


def _frame(table) -> pd.DataFrame:
    """A pandas or polars table of pairs as pandas with text peak names."""
    if isinstance(table, pl.DataFrame):
        table = table.to_pandas()
    table = table.copy()
    table["peak1"] = table["peak1"].astype(str)
    table["peak2"] = table["peak2"].astype(str)
    return table.reset_index(drop=True)


# --- against ArchR ----------------------------------------------------------


def test_archrs_depth_filter_drops_the_first_lsi_dimension(ref):
    r = coa._depth_correlations(ref["embedding"], ref["depth"])
    assert np.flatnonzero(r > 0.75).tolist() == [0]
    assert r[0] > 0.95


def test_groups_from_archrs_seed_cells_equal_archrs(ref):
    """The same 20 nearest cells, in the same order, and the same 122 groups kept."""
    seeds, neighbours, kept = coa._groups(ref["embedding"][:, 1:], 20, 500, 0.8, 0, 2, seeds=ref["seeds"])
    np.testing.assert_array_equal(seeds, ref["seeds"])
    np.testing.assert_array_equal(neighbours, ref["neighbours"])
    np.testing.assert_array_equal(kept, ref["kept"])
    assert kept.sum() == 122


def test_pairs_and_correlations_from_archrs_groups_equal_archrs(ref, from_archr_groups):
    pairs = from_archr_groups["pairs"]
    names = np.asarray(ref["adata"].var_names)
    ours = pd.DataFrame(
        {"peak1": names[pairs["peak1"]], "peak2": names[pairs["peak2"]], "r": pairs["correlation"]}
    )
    theirs = ref["pairs"]
    assert len(ours) == len(theirs) == 5028
    merged = theirs.merge(ours, on=["peak1", "peak2"], how="outer", indicator=True)
    assert (merged["_merge"] == "both").all()
    # float32 values, so not ArchR's 1e-15
    assert np.abs(merged["r"] - merged["correlation"]).max() < 1e-6
    # One peak is constant across ArchR's groups, and ArchR drops its pairs (line 873).
    assert from_archr_groups["n_constant"] == 1


def _samples(pairs: dict, side: str) -> list[np.ndarray]:
    values, offsets = pairs[side + "_sample"], pairs[side + "_sample_offsets"]
    return [values[offsets[b]:offsets[b + 1]].astype(np.int64) for b in range(offsets.size - 1)]


def direct_fdr_bounds(r, first, second, x, y, x_chrom, y_chrom, pairs, two_sided, slack=2e-6, tie=1e-5):
    """The target-decoy FDR of each pair, from float64 decoys built from the
    returned design: bounds, since a decoy within `slack` of a cut-off may fall on
    either side of it in float32. A decoy within `tie` of a pair's correlation
    counts as at it, as in the kernel.

    `x` and `y` are groups x features, each feature centred and scaled to unit
    length; `first` and `second` index their features for each pair.
    """
    b = int(pairs["n_bins"])
    first_bin, second_bin = pairs["first_bin"], pairs["second_bin"]
    first_sample, second_sample = _samples(pairs, "first"), _samples(pairs, "second")
    stratum = first_bin[first] * b + second_bin[second]
    n_in = np.bincount(stratum, minlength=b * b)
    decoys = {}
    for s in np.flatnonzero(n_in):
        xs, ys = first_sample[s // b], second_sample[s % b]
        d = x[:, xs].T @ y[:, ys]
        decoys[s] = np.sort(d[x_chrom[xs][:, None] != y_chrom[ys][None, :]])

    def expected(t, up, shift):
        total = 0.0
        for s, d in decoys.items():
            if up:
                hits = d.size - np.searchsorted(d, t + shift, side="left")
            else:
                hits = np.searchsorted(d, t - shift, side="right")
            total += n_in[s] * hits / d.size
        return total

    positive = (r >= 0) if two_sided else np.ones(r.size, dtype=bool)
    order = np.argsort(r, kind="stable")
    bounds = []
    for shift in (slack, -slack):
        rate = np.empty(r.size)
        for i in range(r.size):
            if positive[i]:
                rate[i] = expected(r[i] - tie, True, shift) / (r >= r[i]).sum()
            else:
                rate[i] = expected(r[i] + tie, False, shift) / (r <= r[i]).sum()
        q = np.empty(r.size)
        up = order[positive[order]]
        q[up] = np.minimum.accumulate(rate[up])
        down = order[~positive[order]][::-1]
        q[down] = np.minimum.accumulate(rate[down])
        # Equal correlations share the lowest rate among them.
        for idx in (up, down):
            if idx.size:
                values = r[idx]
                for v in np.unique(values[np.r_[False, values[1:] == values[:-1]]]):
                    tied = idx[values == v]
                    q[tied] = q[tied].min()
        bounds.append(np.minimum(q, 1.0))
    return bounds[0], bounds[1]


def test_correlations_decoys_and_fdr_equal_a_direct_computation(ref, from_archr_groups):
    adata = ref["adata"]
    chrom, groups = from_archr_groups["chrom"], from_archr_groups["groups"]
    z, constant = _numpy_group_matrix(adata.X, groups)
    _, centre, _ = coa._peak_positions(list(adata.var_names))
    kernel, _ = coa._group_kernel(adata, groups, 2)
    variances = kernel.variances()
    member = sp.csr_matrix(
        (np.ones(groups.size), (np.repeat(np.arange(len(groups)), groups.shape[1]), groups.ravel())),
        shape=(len(groups), adata.n_obs),
    )
    sums = (member @ sp.csr_matrix(adata.X)).toarray()
    logged = np.log2(sums / sums.sum(axis=1, keepdims=True) * 1e4 + 1)
    np.testing.assert_allclose(variances, np.where(constant, 0, logged.var(axis=0, ddof=1)), rtol=1e-12, atol=1e-15)

    pairs = {k: np.asarray(v) for k, v in kernel.pairs(chrom, centre, 100_000, 1).items()}
    for key in ("peak1", "peak2", "distance", "correlation", "fdr"):
        np.testing.assert_array_equal(pairs[key], from_archr_groups["pairs"][key])
    p1, p2 = pairs["peak1"].astype(np.int64), pairs["peak2"].astype(np.int64)
    np.testing.assert_allclose(pairs["correlation"], (z[:, p1] * z[:, p2]).sum(axis=0), atol=1e-6)

    # Both ends share one set of bins: equal-count bins of the paired peaks by variance.
    b = int(pairs["n_bins"])
    assert b == 20
    np.testing.assert_array_equal(pairs["first_bin"], pairs["second_bin"])
    pool = np.unique(np.concatenate([p1, p2]))
    by_variance = pool[np.lexsort((pool, variances[pool]))]
    expected_bin = np.full(adata.n_vars, -1)
    expected_bin[by_variance] = np.arange(pool.size) * b // pool.size
    np.testing.assert_array_equal(pairs["first_bin"], expected_bin)
    # Samples come from their bin, distinct, 300 and 3,000 at most, the first a
    # prefix of the second.
    for first, second, bin_ in zip(_samples(pairs, "first"), _samples(pairs, "second"), range(b)):
        size = (expected_bin == bin_).sum()
        assert first.size == min(300, size) and second.size == min(3000, size)
        assert (expected_bin[second] == bin_).all() and np.unique(second).size == second.size
        np.testing.assert_array_equal(second[: first.size], first)
    stratum = pairs["first_bin"][p1] * b + pairs["second_bin"][p2]
    np.testing.assert_array_equal(pairs["stratum_pairs"], np.bincount(stratum, minlength=b * b))
    assert (pairs["stratum_decoys"][pairs["stratum_pairs"] > 0] >= 1000).all()

    low, high = direct_fdr_bounds(pairs["correlation"], p1, p2, z, z, chrom, chrom, pairs, False)
    fdr = pairs["fdr"]
    # Every rate lies between the bounds, and they are within 0.1% of each other.
    assert ((low - 1e-12 <= fdr) & (fdr <= high + 1e-12)).all()
    assert ((high - low) <= 1e-3 * high + 1e-12).all()


def test_own_groups_give_archrs_pairs(ref):
    """With groups of its own, the function finds every pair ArchR tests."""
    adata = ref["adata"].copy()
    snap.tl.co_accessibility(adata, use_rep="X_lsi", k=20, seed=0, n_jobs=2)
    table = _frame(adata.uns["co_accessibility"])
    params = adata.uns["co_accessibility_params"]
    assert params["dims"].tolist() == list(range(1, 30))
    assert params["k"] == 20 and params["n_groups"] >= 3
    theirs = ref["pairs"]
    keys = set(zip(table["peak1"], table["peak2"]))
    assert set(zip(theirs["peak1"], theirs["peak2"])) <= keys
    # The extra pairs are those of the peak constant across ArchR's groups.
    extra = keys - set(zip(theirs["peak1"], theirs["peak2"]))
    _, constant = _numpy_group_matrix(adata.X, ref["neighbours"][ref["kept"]])
    flat = set(np.asarray(adata.var_names)[constant])
    assert len(flat) == 1
    assert len(extra) == len(table) - len(theirs) > 0
    assert all(set(pair) & flat for pair in extra)
    assert (table["distance"] <= 100_000).all() and (table["distance"] >= 0).all()
    assert table["correlation"].between(-1, 1).all()
    assert table["fdr"].between(0, 1).all()
    assert params["decoy_bins"] >= 1 and params["decoys"] >= 1000
    assert params["fdr"] == "decoys on other chromosomes matched on variability"
    # One-sided: the more correlated pair never has the higher rate.
    by_r = table.sort_values("correlation")
    assert (np.diff(by_r["fdr"].to_numpy()) <= 1e-15).all()


# --- calibration and power ----------------------------------------------------


def _synthetic(seed, modules=0, n_per_type=500, n_null=3000, per_module=5):
    """Cells of three types, each with a state u in [0, 1) that the embedding holds.

    Null peaks sit at random places on three chromosomes and vary only with cell type,
    by a random fold change, so peaks of the same type pattern co-vary wherever they
    are. A module is `per_module` peaks within 20 kb that are open only in one cell
    type and one half of u: its pairs co-vary beyond cell type.
    """
    rng = np.random.default_rng(seed)
    n_types = 3
    cell_type = np.repeat(np.arange(n_types), n_per_type)
    n = cell_type.size
    u = rng.uniform(0, 1, n)
    centres = rng.normal(0, 4, (n_types, 4))
    embedding = np.column_stack([centres[cell_type] + rng.normal(0, 1, (n, 4)), 20 * u])
    depth = rng.lognormal(0, 0.3, n)
    base = rng.lognormal(np.log(0.05), 0.5, n_null)
    fold = rng.choice([0.25, 1, 1, 4], size=(n_types, n_null))
    rates = [depth[:, None] * base * fold[cell_type]]
    chrom = list(rng.integers(0, 3, n_null))
    pos = list(rng.integers(0, 10_000_000, n_null))
    module_peaks = []
    for m, (t, half) in enumerate([(t, h) for t in range(n_types) for h in range(2)][:modules]):
        active = (cell_type == t) & ((u < 0.5) if half == 0 else (u >= 0.5))
        rate = depth * np.where(active, 1.0, 0.002)
        p = 1_000_000 + 1_500_000 * m
        ids = []
        for _ in range(per_module):
            rates.append(rate[:, None])
            chrom.append(m % 3)
            pos.append(p)
            ids.append(len(pos) - 1)
            p += int(rng.integers(1000, 5000))
        module_peaks.append(ids)
    X = sp.csr_matrix(rng.poisson(np.hstack(rates)).astype(np.float64))
    names = [f"chr{c + 1}:{p}-{p + 500}" for c, p in zip(chrom, pos)]
    adata = AnnData(
        X=X,
        obs=pd.DataFrame(index=pd.Index([f"cell{i}" for i in range(n)])),
        var=pd.DataFrame(index=pd.Index(names)),
    )
    return adata, embedding, [[names[i] for i in ids] for ids in module_peaks]


def test_nothing_passes_the_fdr_when_only_cell_type_covaries():
    adata, embedding, _ = _synthetic(0)
    snap.tl.co_accessibility(adata, use_rep=embedding, k=50, max_depth_correlation=None, seed=0)
    table = adata.uns["co_accessibility"]
    n, n_groups = len(table), adata.uns["co_accessibility_params"]["n_groups"]
    assert n > 20_000
    # Every pair is a chance pair, and the decoys say so.
    assert (table["fdr"] < 0.05).sum() == 0
    assert (table["fdr"] < 0.25).sum() == 0
    # ArchR's t-test (lines 875-877) calls most of these pairs significant.
    r = table["correlation"].to_numpy()
    t = r / np.sqrt(np.maximum(1 - r**2, 1e-17) / (n_groups - 2))
    assert (2 * t_dist.sf(np.abs(t), n_groups - 2) < 0.05).mean() > 0.5


def test_planted_co_accessible_pairs_pass_the_fdr():
    adata, embedding, modules = _synthetic(0, modules=6)
    table = snap.tl.co_accessibility(
        adata, use_rep=embedding, k=50, max_depth_correlation=None, seed=0, inplace=False
    )
    module_of = {peak: m for m, peaks in enumerate(modules) for peak in peaks}
    planted = np.array(
        [module_of.get(a, -1) == module_of.get(b, -2) for a, b in zip(table["peak1"], table["peak2"])]
    )
    assert planted.sum() == 6 * 10
    found = (table["fdr"] < 0.05).to_numpy()
    assert found[planted].all()
    assert found[~planted].sum() <= 0.1 * found.sum()


# --- backends, threads, chunks, seeds -------------------------------------------


def _backed(adata, path):
    out = snap.AnnData(filename=str(path), X=sp.csr_matrix(adata.X))
    out.obs_names = list(adata.obs_names)
    out.var_names = list(adata.var_names)
    out.obs = pd.DataFrame({"n_fragment": adata.obs["n_fragment"].to_numpy()}, index=adata.obs_names)
    return out


def test_backends_threads_and_chunks_give_the_same_table(ref, tmp_path, monkeypatch):
    adata = ref["adata"]
    expected = snap.tl.co_accessibility(adata, use_rep="X_lsi", k=20, seed=3, inplace=False)
    assert isinstance(expected, pl.DataFrame)
    assert expected.columns == ["peak1", "peak2", "distance", "correlation", "fdr"]
    expected = _frame(expected)

    memory = adata.copy()
    snap.tl.co_accessibility(memory, use_rep="X_lsi", k=20, seed=3)
    stored = memory.uns["co_accessibility"]
    assert isinstance(stored, pd.DataFrame) and isinstance(stored["peak1"].dtype, pd.CategoricalDtype)
    pd.testing.assert_frame_equal(_frame(stored), expected)

    backed = _backed(adata, tmp_path / "backed.h5ad")
    backed.obsm["X_lsi"] = ref["embedding"]
    snap.tl.co_accessibility(backed, use_rep="X_lsi", k=20, seed=3)
    assert isinstance(backed.uns["co_accessibility"], pl.DataFrame)
    pd.testing.assert_frame_equal(_frame(backed.uns["co_accessibility"]), expected)
    assert backed.uns["co_accessibility_params"]["n_groups"] == memory.uns["co_accessibility_params"]["n_groups"]
    # link_peaks_to_genes reads the stored table back with every peak of the AnnData.
    table, peaks = coa._co_accessibility_table(backed, "co_accessibility")
    pd.testing.assert_frame_equal(_frame(table), expected)
    assert peaks == list(adata.var_names)
    backed.close()

    half = adata.n_obs // 2
    for name, part in [("one", adata[:half]), ("two", adata[half:])]:
        _backed(part.copy(), tmp_path / f"{name}.h5ad").close()
    dataset = snap.AnnDataSet(
        adatas=[("one", str(tmp_path / "one.h5ad")), ("two", str(tmp_path / "two.h5ad"))],
        filename=str(tmp_path / "set.h5ads"),
    )
    assert list(dataset.obs_names) == list(adata.obs_names)
    snap.tl.co_accessibility(dataset, use_rep=ref["embedding"], k=20, seed=3)
    pd.testing.assert_frame_equal(_frame(dataset.uns["co_accessibility"]), expected)
    dataset.close()

    monkeypatch.setattr(coa, "_CHUNK", 7)
    one_thread = snap.tl.co_accessibility(adata, use_rep="X_lsi", k=20, seed=3, inplace=False, n_jobs=1)
    pd.testing.assert_frame_equal(_frame(one_thread), expected)


def test_a_seed_gives_the_same_table_and_another_seed_other_groups(ref):
    adata = ref["adata"]
    first = snap.tl.co_accessibility(adata, use_rep="X_lsi", k=20, seed=5, inplace=False)
    again = snap.tl.co_accessibility(adata, use_rep="X_lsi", k=20, seed=5, inplace=False)
    assert first.equals(again)
    other = snap.tl.co_accessibility(adata, use_rep="X_lsi", k=20, seed=6, inplace=False)
    assert not np.allclose(first["correlation"].to_numpy(), other["correlation"].to_numpy())


def test_the_stored_table_survives_an_h5ad_round_trip(ref, tmp_path):
    adata = ref["adata"].copy()
    snap.tl.co_accessibility(adata, use_rep="X_lsi", k=20, seed=0)
    adata.write_h5ad(tmp_path / "pairs.h5ad")
    back = anndata.read_h5ad(tmp_path / "pairs.h5ad")
    pd.testing.assert_frame_equal(_frame(back.uns["co_accessibility"]), _frame(adata.uns["co_accessibility"]))
    assert back.uns["co_accessibility_params"]["n_groups"] == adata.uns["co_accessibility_params"]["n_groups"]


def test_use_dims_and_depth_from_the_matrix(ref):
    adata = ref["adata"]
    embedding, dims = coa._embedding(adata, "X_lsi", 10)
    assert embedding.shape == (adata.n_obs, 10) and dims.tolist() == list(range(10))
    embedding, dims = coa._embedding(adata, "X_lsi", [4, 2, 0])
    np.testing.assert_array_equal(embedding, ref["embedding"][:, [4, 2, 0]])
    # Without obs["n_fragment"], depth is each cell's total in the matrix.
    bare = AnnData(X=adata.X, obs=pd.DataFrame(index=adata.obs_names), var=adata.var)
    np.testing.assert_array_equal(coa._depth(bare), np.asarray(adata.X.sum(axis=1)).ravel())
    out = snap.tl.co_accessibility(bare, use_rep=ref["embedding"], k=20, seed=0, inplace=False)
    with_totals = coa._depth_correlations(ref["embedding"], coa._depth(bare))
    assert (with_totals > 0.75).sum() >= 1 and out.height > 0
    # max_depth_correlation=None keeps every dimension.
    kept = adata.copy()
    snap.tl.co_accessibility(kept, use_rep="X_lsi", k=20, max_depth_correlation=None, seed=0)
    assert kept.uns["co_accessibility_params"]["dims"].tolist() == list(range(30))
    assert "max_depth_correlation" not in kept.uns["co_accessibility_params"]


# --- errors ---------------------------------------------------------------------


def test_too_few_groups_raise_an_error_that_names_k(ref):
    # ArchR fails here: k = 100 of 127 cells leaves one group (line 791).
    with pytest.raises(ValueError, match="k = 100"):
        snap.tl.co_accessibility(ref["adata"], use_rep="X_lsi", k=100, inplace=False)


def test_a_missing_embedding_says_to_pass_it(ref):
    with pytest.raises(KeyError, match="make_peak_matrix"):
        snap.tl.co_accessibility(ref["adata"], use_rep="X_spectral", inplace=False)


def test_peaks_on_one_chromosome_have_no_fdr(ref, caplog):
    adata = ref["adata"]
    chr5 = adata[:, [n.startswith("chr5:") for n in adata.var_names]].copy()
    with caplog.at_level(logging.WARNING):
        table = snap.tl.co_accessibility(chr5, use_rep="X_lsi", k=20, seed=0, inplace=False)
    assert table.height > 0
    assert table["fdr"].is_null().all()
    assert "one chromosome" in caplog.text


def test_bad_input_is_refused(ref):
    adata = ref["adata"]
    bad = AnnData(X=adata.X, obs=adata.obs, var=pd.DataFrame(index=[f"peak{i}" for i in range(adata.n_vars)]))
    with pytest.raises(ValueError, match="chrom:start-end"):
        snap.tl.co_accessibility(bad, use_rep=ref["embedding"], k=20, inplace=False)
    with pytest.raises(ValueError, match="more than the 127 cells"):
        snap.tl.co_accessibility(adata, use_rep="X_lsi", k=200, inplace=False)
    with pytest.raises(ValueError, match="max_overlap"):
        snap.tl.co_accessibility(adata, use_rep="X_lsi", k=20, max_overlap=1.5, inplace=False)
    with pytest.raises(ValueError, match="rows"):
        snap.tl.co_accessibility(adata, use_rep=ref["embedding"][:10], k=20, inplace=False)
    negative = AnnData(X=-adata.X, obs=adata.obs, var=adata.var, obsm=dict(adata.obsm))
    with pytest.raises(ValueError, match="non-negative"):
        snap.tl.co_accessibility(negative, use_rep="X_lsi", k=20, inplace=False)


# --- link_peaks_to_genes ----------------------------------------------------------


def _peak(chrom: str, centre: int) -> str:
    """The name of a 501 bp peak whose centre is `centre`."""
    return f"{chrom}:{centre - 250}-{centre + 251}"


def test_promoter_peaks_are_annotate_peaks_promoter_calls_on_archrs_peaks():
    peak_set = pd.read_csv(REF / "peaks" / "peak_set.tsv", sep="\t")
    genes = pl.read_csv(REF / "annotation" / "genes.tsv", separator="\t").rename({"symbol": "gene_name"})
    exons = pl.read_csv(REF / "annotation" / "exons.tsv", separator="\t")
    tss = pl.read_csv(REF / "annotation" / "tss.tsv", separator="\t").rename(
        {"start": "position", "tx_name": "name"}
    )
    names = peak_set["peak"].astype(str).tolist()
    promoters = coa._promoter_peaks(coa._positions(names), genes, 2000, 100)
    ours = set(promoters["peak"])
    labelled = _annotate(
        pl.DataFrame(
            {
                "chrom": peak_set["chrom"].astype(str),
                "start": peak_set["start"].astype(np.uint64),
                "end": peak_set["end"].astype(np.uint64),
                "peak": np.full(len(peak_set), 250, dtype=np.uint64),
            }
        ),
        genes, exons, tss, None, 2000, 100,
    )
    assert ours == {n for n, t in zip(names, labelled["peak_type"]) if t == "Promoter"}
    assert ours == set(peak_set.loc[peak_set["peakType"] == "Promoter", "peak"])
    assert len(ours) > 100


@pytest.fixture
def toy():
    """Three genes on chr1 and a table of pairs.

    G1 (+, start 10,000) and G2 (-, its start at 9,000) share a bidirectional promoter
    peak, P0. G3 (+, start 80,000) has two promoter peaks, P3 and P4. P1 and P2 are
    distal; P5 is a promoter peak of G4 on chr2 without any pair.
    """
    genes = pl.DataFrame(
        {
            "chrom": ["chr1", "chr1", "chr1", "chr2"],
            "start": [10_000, 5_000, 80_000, 50_000],
            "end": [20_000, 9_001, 90_000, 60_000],
            "strand": ["+", "-", "+", "+"],
            "gene_name": ["G1", "G2", "G3", "G4"],
        }
    )
    peaks = {
        "P0": _peak("chr1", 9_500),
        "P1": _peak("chr1", 30_000),
        "P2": _peak("chr1", 50_000),
        "P3": _peak("chr1", 80_050),
        "P4": _peak("chr1", 79_000),
        "P5": _peak("chr2", 49_000),
    }
    rows = [
        ("P0", "P1", 0.8, 0.01),
        ("P0", "P2", 0.4, 0.02),
        ("P1", "P3", 0.6, 0.20),
        ("P1", "P4", 0.95, 0.01),
        ("P2", "P3", 0.9, 0.01),
        ("P0", "P3", 0.7, 0.30),
        ("P4", "P3", 0.99, 0.01),
    ]
    table = pl.DataFrame(
        {
            "peak1": [peaks[a] for a, _, _, _ in rows],
            "peak2": [peaks[b] for _, b, _, _ in rows],
            "distance": [0] * len(rows),
            "correlation": [r for _, _, r, _ in rows],
            "fdr": [q for _, _, _, q in rows],
        }
    )
    return genes, peaks, table


def _as_sets(links, peaks):
    names = {v: k for k, v in peaks.items()}
    return {
        (names[p], g, l, names[v], None if r is None else round(r, 6))
        for p, g, l, v, r in zip(links["peak"], links["gene"], links["link"], links["via"], links["correlation"])
    }


def test_links_follow_the_promoter_rule(toy):
    genes, peaks, table = toy
    links = coa._link(table, list(peaks.values()), genes, 0.5, None, 2000, 100)
    assert links.columns == ["peak", "gene", "tss", "link", "via", "correlation", "fdr", "distance"]
    assert _as_sets(links, peaks) == {
        # promoter peaks; P0 serves both genes of its bidirectional promoter
        ("P0", "G1", "promoter", "P0", None),
        ("P0", "G2", "promoter", "P0", None),
        ("P3", "G3", "promoter", "P3", None),
        ("P4", "G3", "promoter", "P4", None),
        ("P5", "G4", "promoter", "P5", None),
        # co-accessible with a promoter peak at r >= 0.5; P0-P2 (0.4) is too weak
        ("P1", "G1", "co-accessible", "P0", 0.8),
        ("P1", "G2", "co-accessible", "P0", 0.8),
        ("P1", "G3", "co-accessible", "P4", 0.95),  # beats P1-P3 at 0.6
        ("P2", "G3", "co-accessible", "P3", 0.9),
        ("P0", "G3", "co-accessible", "P3", 0.7),
        ("P3", "G1", "co-accessible", "P0", 0.7),
        ("P3", "G2", "co-accessible", "P0", 0.7),
        # P3-P4 at 0.99 adds nothing: both are already G3's promoter peaks
    }
    row = links.filter((pl.col("peak") == peaks["P1"]) & (pl.col("gene") == "G3")).row(0, named=True)
    assert row["tss"] == 80_000 and row["distance"] == 50_000 and row["fdr"] == 0.01
    assert links.filter(pl.col("gene") == "G2")["tss"].unique().to_list() == [9_000]
    # ordered by gene, promoter rows first, then by correlation
    assert links["gene"].to_list() == sorted(links["gene"].to_list())
    g3 = links.filter(pl.col("gene") == "G3")
    assert g3["link"].to_list()[:2] == ["promoter", "promoter"]
    assert g3["correlation"].to_list()[2:] == [0.95, 0.9, 0.7]

    strict = coa._link(table, list(peaks.values()), genes, 0.5, 0.05, 2000, 100)
    assert {(p, g) for p, g, l, _, _ in _as_sets(strict, peaks) if l == "co-accessible"} == {
        ("P1", "G1"), ("P1", "G2"), ("P1", "G3"), ("P2", "G3")
    }


def test_link_peaks_to_genes_reads_the_genome_and_the_anndata(toy, tmp_path):
    genes, peaks, table = toy
    gtf = tmp_path / "genes.gtf"
    lines = []
    for chrom, start, end, strand, name in genes.iter_rows():
        attributes = f'gene_id "{name}"; gene_name "{name}"; transcript_id "{name}.1";'
        lines.append(f"{chrom}\tt\ttranscript\t{start + 1}\t{end}\t.\t{strand}\t.\t{attributes}")
    gtf.write_text("\n".join(lines) + "\n")
    fasta = tmp_path / "genome.fa"
    fasta.write_text(">chr1\nACGT\n")
    genome = snap.genome.Genome(fasta=fasta, annotation=gtf, chrom_sizes={"chr1": 200_000, "chr2": 200_000})

    adata = AnnData(
        X=sp.csr_matrix((1, len(peaks))),
        var=pd.DataFrame(index=pd.Index(list(peaks.values()))),
        uns={"co_accessibility": table.to_pandas()},
    )
    from_adata = snap.tl.link_peaks_to_genes(adata, genome)
    assert _as_sets(from_adata, peaks) == _as_sets(
        coa._link(table, list(peaks.values()), genes, 0.5, None, 2000, 100), peaks
    )
    # From the table alone, P5, which has no pair, is unknown.
    from_table = snap.tl.link_peaks_to_genes(table, genome)
    assert set(from_table["gene"]) == {"G1", "G2", "G3"}
    with pytest.raises(KeyError, match="co_accessibility"):
        snap.tl.link_peaks_to_genes(AnnData(X=sp.csr_matrix((1, 1))), genome)
    with pytest.raises(ValueError, match="lacks column"):
        snap.tl.link_peaks_to_genes(table.drop("fdr"), genome)
    with pytest.raises(ValueError, match="min_correlation"):
        snap.tl.link_peaks_to_genes(table, genome, min_correlation=2)


def test_links_from_a_real_run_match_its_pairs(ref):
    """End to end on PBSmall: every co-accessible link is a pair at r >= 0.5 with a
    promoter peak of its gene."""
    adata = ref["adata"].copy()
    snap.tl.co_accessibility(adata, use_rep="X_lsi", k=20, seed=0)
    genes = pl.read_csv(REF / "annotation" / "genes.tsv", separator="\t").rename({"symbol": "gene_name"})
    table, peaks = coa._co_accessibility_table(adata, "co_accessibility")
    links = coa._link(table, peaks, genes, 0.5, None, 2000, 100)
    promoters = coa._promoter_peaks(coa._positions(peaks), genes, 2000, 100)
    promoter_of = set(zip(promoters["peak"], promoters["gene"]))
    pairs = {
        frozenset((a, b)): r
        for a, b, r in zip(table["peak1"], table["peak2"], table["correlation"])
    }
    co = links.filter(pl.col("link") == "co-accessible")
    assert co.height > 0
    for peak, gene, via, r in zip(co["peak"], co["gene"], co["via"], co["correlation"]):
        assert (via, gene) in promoter_of and (peak, gene) not in promoter_of
        assert r >= 0.5 and pairs[frozenset((peak, via))] == r
