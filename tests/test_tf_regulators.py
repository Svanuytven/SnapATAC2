"""tl.tf_regulators (checklist item 9), checked against ArchR 1.0.3 on PBSmall.

tests/data/archr_reference/tf_regulators/ comes from scripts/archr_reference/08_tf_regulators.R:
ArchR's `correlateMatrices` between the synthetic GeneExpressionMatrix of
07_peak_to_gene.R (peak_to_gene/expression.mtx.gz) and the MotifMatrix z-scores of 02
(chromvar/z.tsv), from the groups in peak_to_gene/groups.tsv, and the ArchR book's maxDelta
and TFRegulator. R's draws cannot be reproduced, so the table is checked from ArchR's own
groups; the public function is checked against that path.
"""
from __future__ import annotations

import logging
import warnings
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.io
import scipy.sparse as sp
from anndata import AnnData
from polars.testing import assert_frame_equal

import snapatac2 as snap
from snapatac2.tools import _regulators as reg

REF = Path(__file__).parent / "data" / "archr_reference"
P2G = REF / "peak_to_gene"
TF = REF / "tf_regulators"
COLUMNS = ["motif", "name", "gene", "correlation", "rank", "max_delta", "regulator"]
ANTISENSE = ["NR2F1-AS1", "PAX6-AS1", "PGR-AS1", "SMAD5-AS1", "WT1-AS"]


@pytest.fixture(scope="module")
def ref():
    lsi = pd.read_csv(P2G / "lsi.tsv", sep="\t")
    cells = lsi["barcode"].astype(str).tolist()
    z = pd.read_csv(REF / "chromvar" / "z.tsv", sep="\t", index_col=0)
    z.index = z.index.astype(str)
    z = z.loc[cells]
    motifs = [str(m) for m in z.columns]
    obs = pd.DataFrame(
        {
            "n_fragment": lsi["nFrags"].to_numpy(dtype=np.float64),
            "cell_type": [c.split(".")[0] for c in cells],
        },
        index=pd.Index(cells),
    )
    deviations = AnnData(
        X=z.to_numpy(dtype=np.float64),
        obs=obs,
        var=pd.DataFrame({"name": [m.rsplit("_", 1)[0] for m in motifs]}, index=pd.Index(motifs)),
    )
    genes = pd.read_csv(P2G / "genes.tsv", sep="\t")["gene"].astype(str).tolist()
    expression = sp.csr_matrix(scipy.io.mmread(P2G / "expression.mtx.gz")).astype(np.float64)
    gene_mat = AnnData(X=expression, obs=obs.copy(), var=pd.DataFrame(index=pd.Index(genes)))
    groups = pd.read_csv(P2G / "groups.tsv", sep="\t")
    return {
        "deviations": deviations,
        "gene_mat": gene_mat,
        "embedding": lsi[[f"lsi{i}" for i in range(1, 31)]].to_numpy(dtype=np.float64),
        "groups": groups[[f"n{i}" for i in range(1, 21)]].to_numpy(dtype=np.int64)[
            groups["kept"].to_numpy(dtype=bool)
        ],
        "labels": obs["cell_type"].to_numpy(dtype=object),
        "correlations": pd.read_csv(TF / "correlations.tsv", sep="\t"),
        "max_delta": pd.read_csv(TF / "max_delta.tsv", sep="\t").set_index("motif")["maxDelta"],
        "book": pd.read_csv(TF / "regulators.tsv", sep="\t"),
    }


@pytest.fixture(scope="module")
def table(ref):
    return reg._regulators(ref["deviations"], ref["gene_mat"], ref["groups"], ref["labels"], 0.5)


def _group_values(ref, z=None) -> tuple[np.ndarray, np.ndarray]:
    """Groups x genes and groups x motifs, as 08_tf_regulators.R computes them: each
    cell's counts x 10^4 / its total, log2 of the group mean + 1, and the group's mean z
    over the cells with a value."""
    counts = ref["gene_mat"].X.toarray()
    normalized = counts / counts.sum(axis=1, keepdims=True) * 1e4
    genes = np.log2(np.stack([normalized[g].mean(axis=0) for g in ref["groups"]]) + 1)
    z = ref["deviations"].X if z is None else z
    with _quiet():
        motifs = np.stack([np.nanmean(z[g], axis=0) for g in ref["groups"]])
    return genes, motifs


@contextmanager
def _quiet():
    """numpy warns for the mean of an all-NaN slice, which is NaN as meant."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        yield


def _correlations(genes: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Pearson r of every gene with one motif over the groups where the motif has a value;
    NaN for a gene constant over them."""
    rows = ~np.isnan(z)
    x, y = genes[rows], z[rows]
    x = x - x.mean(axis=0)
    y = y - y.mean()
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (x * y[:, None]).sum(axis=0) / np.sqrt((x**2).sum(axis=0) * (y**2).sum())
    r[genes[rows].max(axis=0) == genes[rows].min(axis=0)] = np.nan
    return r


def _cluster_range(z: np.ndarray, labels: np.ndarray) -> np.ndarray:
    with _quiet():
        means = np.stack([np.nanmean(z[labels == c], axis=0) for c in np.unique(labels)])
        return np.nanmax(means, axis=0) - np.nanmin(means, axis=0)


# --- against ArchR -------------------------------------------------------------


def test_correlations_equal_archrs_from_its_groups(ref, table):
    """ArchR's 61 pairs of a motif with its factor's own gene, to 1e-12. Its other 5 pairs
    join a motif to an antisense gene, from names cut at "-"; they have no row here."""
    assert list(table.columns) == COLUMNS
    archr = ref["correlations"]
    own = archr[
        [m.rsplit("_", 1)[0].upper() == g.upper() for g, m in zip(archr["gene"], archr["motif"])]
    ]
    assert len(archr) == 66 and len(own) == 61
    ours = table.to_pandas()
    assert sorted(ours["motif"]) == sorted(own["motif"])
    merged = own.merge(ours, on="motif", suffixes=("_archr", ""))
    assert (merged["gene_archr"] == merged["gene"]).all()
    np.testing.assert_allclose(merged["correlation"], merged["cor"], rtol=0, atol=1e-12)
    assert sorted(archr.drop(own.index)["gene"]) == ANTISENSE
    assert not set(ANTISENSE) & set(ours["gene"])
    assert table["correlation"].is_sorted(descending=True)


def test_max_delta_and_regulators_equal_the_books(ref, table):
    """maxDelta for every motif, the book's 75th percentile, and its TFRegulator call for
    the 59 motifs whose row in the book is their factor's own gene: MYOD1 and ALX4."""
    ours = table.to_pandas().set_index("motif")
    np.testing.assert_allclose(
        ours["max_delta"], ref["max_delta"].loc[ours.index], rtol=0, atol=1e-12
    )
    book = ref["book"].set_index("motif")
    assert sorted(book.index) == sorted(ours.index)
    assert np.quantile(ours["max_delta"], 0.75) == pytest.approx(
        np.quantile(book["maxDelta"], 0.75), abs=1e-12
    )
    same = [m for m in book.index if book.loc[m, "gene"].upper() == m.rsplit("_", 1)[0].upper()]
    assert len(same) == 59
    assert (ours.loc[same, "regulator"] == (book.loc[same, "TFRegulator"] == "YES")).all()
    assert sorted(ours.index[ours["regulator"]]) == ["ALX4_401", "MYOD1_48"]


def test_archrs_adjusted_p_value_never_decides(ref):
    """On ArchR's own table, cor > 0.5 and maxDelta above its 75th percentile give the
    book's calls without padj < 0.01, which is why the port drops it."""
    book = ref["book"]
    without = (book["cor"] > 0.5) & (book["maxDelta"] > np.quantile(book["maxDelta"], 0.75))
    assert ((book["TFRegulator"] == "YES") == without).all()
    assert without.sum() == 2


def test_rank_counts_the_genes_that_correlate_better(ref, table):
    """Each factor's r with its motif, and 1 + the number of genes with an r higher by
    more than 1e-12, genes constant across the groups left out, from a direct
    computation."""
    genes, motifs = _group_values(ref)
    constant = genes.max(axis=0) == genes.min(axis=0)
    assert constant.any()
    ids = list(ref["deviations"].var_names)
    names = list(ref["gene_mat"].var_names)
    for row in table.iter_rows(named=True):
        r = _correlations(genes, motifs[:, ids.index(row["motif"])])
        j = names.index(row["gene"])
        assert row["correlation"] == pytest.approx(r[j], abs=1e-12)
        assert row["rank"] == 1 + int(np.sum(r > r[j] + 1e-12))


def test_missing_z_scores_are_left_out(ref):
    """chromVAR leaves z out where a cell's expected count is below 1. Group and cluster
    means are over the cells with a value; a motif is correlated over the groups that have
    one, and without 3 such groups it has no correlation or rank."""
    z = ref["deviations"].X.copy()
    ids = list(ref["deviations"].var_names)
    rng = np.random.default_rng(5)
    some, first_group, one_cell, none = (
        ids.index(m) for m in ["MYOD1_48", "ALX4_401", "PITX1_404", "TCF7_750"]
    )
    z[rng.random(z.shape[0]) < 0.3, some] = np.nan
    z[ref["groups"][0], first_group] = np.nan
    in_groups = np.bincount(ref["groups"].ravel(), minlength=z.shape[0])
    keep = int(np.flatnonzero(in_groups == 1)[0])
    z[np.arange(z.shape[0]) != keep, one_cell] = np.nan
    z[:, none] = np.nan
    deviations = ref["deviations"].copy()
    deviations.X = z
    result = reg._regulators(deviations, ref["gene_mat"], ref["groups"], ref["labels"], 0.5)
    rows = {r["motif"]: r for r in result.iter_rows(named=True)}

    genes, motifs = _group_values(ref, z)
    assert np.isnan(motifs[:, first_group]).sum() == 1
    names = list(ref["gene_mat"].var_names)
    deltas = _cluster_range(z, ref["labels"])
    for column in (some, first_group):
        row = rows[ids[column]]
        r = _correlations(genes, motifs[:, column])
        j = names.index(row["gene"])
        assert row["correlation"] == pytest.approx(r[j], abs=1e-12)
        assert row["rank"] == 1 + int(np.sum(r > r[j] + 1e-12))
        assert row["max_delta"] == pytest.approx(deltas[column], abs=1e-12)
    assert rows["PITX1_404"]["correlation"] is None and rows["PITX1_404"]["rank"] is None
    assert rows["PITX1_404"]["max_delta"] == 0
    assert rows["TCF7_750"]["correlation"] is None and rows["TCF7_750"]["max_delta"] is None
    assert not rows["TCF7_750"]["regulator"]
    assert result["correlation"].null_count() == 2
    assert result["correlation"].tail(2).null_count() == 2


def test_chromvars_own_output_goes_in_directly(ref, tmp_path):
    """tl.chromvar's float32 z, in memory and written to a file, from ArchR's peak matrix,
    matches and background: equal to ArchR's to 1e-6 where both have every value, and to a
    direct computation for the motif chromVAR leaves out in some cells."""
    counts = sp.csr_matrix(scipy.io.mmread(REF / "peak_matrix" / "counts.mtx")).astype(np.float64)
    matrix_cells = pd.read_csv(REF / "peak_matrix" / "counts_cells.tsv", sep="\t")["cell"]
    peaks = pd.read_csv(REF / "peak_matrix" / "counts_peaks.tsv", sep="\t").iloc[:, 0].astype(str)
    matches = sp.csr_matrix(scipy.io.mmread(REF / "motifs" / "matches.mtx")).astype(bool)
    motifs = pd.read_csv(REF / "motifs" / "matches_motifs.tsv", sep="\t")["motif"].astype(str)
    background = pd.read_csv(REF / "chromvar" / "background_peaks.tsv", sep="\t", index_col=0)
    cells = list(ref["deviations"].obs_names)
    rows = pd.Index(matrix_cells).get_indexer(cells)
    peak_mat = AnnData(
        X=counts[rows],
        obs=ref["deviations"].obs.copy(),
        var=pd.DataFrame(index=pd.Index(peaks.tolist())),
    )
    annotations = AnnData(
        X=matches,
        obs=pd.DataFrame(index=pd.Index(peaks.tolist())),
        var=pd.DataFrame(
            {"name": [m.rsplit("_", 1)[0] for m in motifs]}, index=pd.Index(motifs.tolist())
        ),
    )
    bg = background.to_numpy(dtype=np.int64)
    z = snap.tl.chromvar(peak_mat, annotations, background=bg)
    assert z.X.dtype == np.float32
    in_memory = reg._regulators(z, ref["gene_mat"], ref["groups"], ref["labels"], 0.5)
    backed = snap.tl.chromvar(peak_mat, annotations, background=bg, file=tmp_path / "z.h5ad")
    assert_frame_equal(
        reg._regulators(backed, ref["gene_mat"], ref["groups"], ref["labels"], 0.5), in_memory
    )
    backed.close()

    archr = reg._regulators(ref["deviations"], ref["gene_mat"], ref["groups"], ref["labels"], 0.5)
    ids = list(z.var_names)
    gaps = {ids[j] for j in np.flatnonzero(np.isnan(z.X).any(axis=0))}
    ours = in_memory.to_pandas().set_index("motif")
    theirs = archr.to_pandas().set_index("motif").loc[ours.index]
    full = [m for m in ours.index if m not in gaps]
    for column in ("correlation", "max_delta"):
        np.testing.assert_allclose(ours.loc[full, column], theirs.loc[full, column], atol=1e-6)
    genes, values = _group_values(ref, np.asarray(z.X, dtype=np.float64))
    names = list(ref["gene_mat"].var_names)
    for motif in set(ours.index) & gaps:
        r = _correlations(genes, values[:, ids.index(motif)])
        expected = r[names.index(ours.loc[motif, "gene"])]
        assert ours.loc[motif, "correlation"] == pytest.approx(expected, abs=1e-12)


# --- the public function -------------------------------------------------------


def test_public_function_groups_cells_as_co_accessibility_does(ref):
    """The groups of tl.tf_regulators are those of the link functions: the table equals
    the one computed from them, and the depth filter drops LSI dimension 1 (r = 0.97 with
    log10 depth), as passing the other 29 does."""
    from snapatac2.tools._coaccessibility import _cell_groups

    kwargs = dict(groupby="cell_type", k=20, seed=1)
    result = snap.tl.tf_regulators(
        ref["deviations"], ref["gene_mat"], use_rep=ref["embedding"], **kwargs
    )
    groups, dims = _cell_groups(
        ref["deviations"], ref["embedding"], None, 0.75, 20, 500, 0.8, 1, 1,
        depth=ref["deviations"].obs["n_fragment"].to_numpy(),
    )
    assert dims.tolist() == list(range(1, 30)) and len(groups) >= 3
    assert_frame_equal(
        result, reg._regulators(ref["deviations"], ref["gene_mat"], groups, ref["labels"], 0.5)
    )
    without = snap.tl.tf_regulators(
        ref["deviations"], ref["gene_mat"], use_rep=ref["embedding"][:, 1:],
        max_depth_correlation=None, **kwargs,
    )
    assert_frame_equal(result, without)


def test_seed_threads_and_chunks(ref, monkeypatch):
    kwargs = dict(groupby="cell_type", use_rep=ref["embedding"], k=20, seed=4)
    first = snap.tl.tf_regulators(ref["deviations"], ref["gene_mat"], **kwargs)
    assert_frame_equal(snap.tl.tf_regulators(ref["deviations"], ref["gene_mat"], **kwargs), first)
    assert_frame_equal(
        snap.tl.tf_regulators(ref["deviations"], ref["gene_mat"], n_jobs=1, **kwargs), first
    )
    monkeypatch.setattr(reg, "_CHUNK", 17)
    monkeypatch.setattr(reg, "_GENE_BLOCK", 100)
    assert_frame_equal(snap.tl.tf_regulators(ref["deviations"], ref["gene_mat"], **kwargs), first)
    kwargs["seed"] = 5
    other = snap.tl.tf_regulators(ref["deviations"], ref["gene_mat"], **kwargs)
    assert not np.allclose(
        other["correlation"].sort().to_numpy(), first["correlation"].sort().to_numpy()
    )


def _backed(adata, path):
    adata.write_h5ad(path)
    return snap.read(path, backed="r")


def _dataset(adata, path):
    half = adata.n_obs // 2
    files = []
    for part, rows in [("one", slice(None, half)), ("two", slice(half, None))]:
        file = path / f"genes_{part}.h5ad"
        adata[rows].copy().write_h5ad(file)
        files.append((part, str(file)))
    return snap.AnnDataSet(adatas=files, filename=str(path / "genes.h5ads"))


def test_backed_anndata_and_dataset_give_the_same_table(ref, tmp_path):
    """Deviations in memory or backed, genes in memory, backed or in an AnnDataSet; the
    embedding and clusters found in either object."""
    kwargs = dict(k=20, seed=2)
    deviations = ref["deviations"].copy()
    gene_mat = ref["gene_mat"].copy()
    expected = snap.tl.tf_regulators(
        deviations, gene_mat, groupby="cell_type", use_rep=ref["embedding"], **kwargs
    )
    deviations.obsm["X_lsi"] = ref["embedding"]
    gene_mat.obsm["X_genes_lsi"] = ref["embedding"]
    gene_mat.obs["cluster"] = gene_mat.obs.pop("cell_type")
    backed_deviations = _backed(deviations, tmp_path / "deviations.h5ad")
    backed_genes = _backed(gene_mat, tmp_path / "genes.h5ad")
    dataset = _dataset(gene_mat, tmp_path)
    try:
        for dev, genes, rep, groupby in [
            (deviations, gene_mat, "X_lsi", "cell_type"),
            (deviations, gene_mat, "X_genes_lsi", "cluster"),
            (backed_deviations, backed_genes, "X_lsi", "cell_type"),
            (backed_deviations, dataset, "X_lsi", ref["labels"].tolist()),
        ]:
            assert_frame_equal(
                snap.tl.tf_regulators(dev, genes, groupby=groupby, use_rep=rep, **kwargs), expected
            )
    finally:
        backed_deviations.close()
        backed_genes.close()
        dataset.close()


@pytest.mark.filterwarnings("ignore:Variable names are not unique")
def test_motifs_pair_with_their_factors_gene_exactly_or_case_aside(caplog):
    """WT1 pairs with WT1, not WT1-AS; a case difference is allowed; a dimer, a family
    or a missing name pairs with nothing; of two genes of one name the first is used."""
    genes = ["WT1-AS", "WT1", "TBR1", "Tcf7", "DUP", "DUP", "FOS", "JUN"]
    motifs = ["WT1", "tbr1", "FOS::JUN", "TCF7", "DUP", None, "SOX"]
    deviations = AnnData(
        X=np.zeros((3, len(motifs))),
        var=pd.DataFrame({"name": motifs}, index=pd.Index([f"m{i}" for i in range(len(motifs))])),
    )
    gene_mat = AnnData(X=sp.csr_matrix((3, len(genes))), var=pd.DataFrame(index=pd.Index(genes)))
    with caplog.at_level(logging.WARNING):
        rows, cols = reg._tf_pairs(deviations, gene_mat)
    assert rows.tolist() == [0, 1, 3, 4]
    assert [genes[c] for c in cols] == ["WT1", "TBR1", "Tcf7", "DUP"] and cols[-1] == 4
    assert "1 motif(s) match more than one gene" in caplog.text


def _refusals(ref):
    dev, genes, rep = ref["deviations"], ref["gene_mat"], ref["embedding"]
    base = dict(groupby="cell_type", use_rep=rep, k=20)

    def call(d=dev, g=genes, **changes):
        return lambda: snap.tl.tf_regulators(d, g, **{**base, **changes})

    unnamed = dev.copy()
    del unnamed.var["name"]
    renamed = dev.copy()
    renamed.var["name"] = [f"X{i}" for i in range(dev.n_vars)]
    no_depth = dev.copy()
    del no_depth.obs["n_fragment"]
    negative = genes.copy()
    negative.X = negative.X.copy()
    negative.X[0, negative.X[0].indices[0]] = -1
    return [
        (call(d=unnamed), KeyError, "no 'name' column"),
        (call(d=renamed), ValueError, "no motif's factor"),
        (call(g=genes[::-1].copy()), ValueError, "same cells in the same order"),
        (call(groupby="nothing"), KeyError, "neither deviations.obs nor gene_mat.obs"),
        (call(groupby=["A"] * dev.n_obs), ValueError, "at least 2 clusters"),
        (call(groupby=["A", "B"]), ValueError, "labels but adata has"),
        (call(use_rep="X_nothing"), KeyError, "use_rep=peak_mat.obsm"),
        (call(use_rep=rep[:10]), ValueError, "cells x dimensions"),
        (call(d=no_depth), KeyError, "max_depth_correlation=None"),
        (call(g=negative), ValueError, "finite and non-negative"),
        (call(min_correlation=1.5), ValueError, "min_correlation"),
        (call(max_overlap=-0.1), ValueError, "max_overlap"),
        (call(max_depth_correlation=2), ValueError, "max_depth_correlation"),
        (call(k=1000), ValueError, "k = 1000 is more than"),
        (call(k=127, max_groups=3), ValueError, "at least 3 are needed"),
        (call(seed=-1), ValueError, "seed"),
    ]


def test_bad_inputs_are_refused_with_what_to_do(ref):
    for make, error, message in _refusals(ref):
        with pytest.raises(error, match=message):
            make()


def test_inputs_are_left_unchanged(ref):
    deviations, gene_mat = ref["deviations"].copy(), ref["gene_mat"].copy()
    reg._regulators(deviations, gene_mat, ref["groups"], ref["labels"], 0.5)
    np.testing.assert_array_equal(deviations.X, ref["deviations"].X)
    assert (gene_mat.X != ref["gene_mat"].X).nnz == 0


def test_genes_with_the_same_values_share_a_rank(ref):
    """A factor found in one cell has the same values across the groups as every gene
    found only in that cell. Such genes share the best rank, whatever the rounding of
    their correlations."""
    gene_mat = ref["gene_mat"].copy()
    counts = gene_mat.X.tolil()
    names = list(gene_mat.var_names)
    cell = int(np.flatnonzero(np.bincount(ref["groups"].ravel(), minlength=gene_mat.n_obs) > 3)[0])
    factor = names.index("MYOD1")
    twins = [j for j in range(len(names)) if j != factor][:5]
    for j in [factor, *twins]:
        counts[:, j] = 0
        counts[cell, j] = 2
    gene_mat.X = counts.tocsr()
    table = reg._regulators(ref["deviations"], gene_mat, ref["groups"], ref["labels"], 0.5)
    genes, motifs = _group_values({**ref, "gene_mat": gene_mat})
    row = table.filter(table["gene"] == "MYOD1").row(0, named=True)
    r = _correlations(genes, motifs[:, list(ref["deviations"].var_names).index(row["motif"])])
    assert np.abs(r[twins] - r[factor]).max() < 1e-12
    assert row["rank"] == 1 + int(np.sum(r > r[factor] + 1e-12))
    for twin in twins:
        assert int(np.sum(r > r[twin] + 1e-12)) == row["rank"] - 1
