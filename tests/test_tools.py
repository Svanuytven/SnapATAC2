import snapatac2 as snap
import snapatac2._snapatac2 as sa

import numpy as np
import anndata as ad
from pathlib import Path
from collections import defaultdict
import pytest
from hypothesis import given, settings, HealthCheck, strategies as st
from hypothesis.extra.numpy import *
from scipy.sparse import csr_matrix
import scipy.sparse as ss
import polars as pl
import gzip

from pytest import fixture
import os
import shutil

@fixture
def datadir(tmpdir, request):
    """
    Fixture responsible for searching a folder with the same name of test
    module and, if available, moving all contents to a temporary directory so
    tests can use them freely.
    """
    filename = request.module.__file__
    test_dir, _ = os.path.splitext(filename)

    if os.path.isdir(test_dir):
        for item in os.listdir(test_dir):
            src = os.path.join(test_dir, item)
            dst = os.path.join(tmpdir, item)
            if os.path.isdir(src):
                shutil.copytree(src, dst)
            else:
                shutil.copy2(src, dst)
    return tmpdir


def h5ad(dir=Path("./")):
    import uuid
    dir.mkdir(exist_ok=True)
    return str(dir / Path(str(uuid.uuid4()) + ".h5ad"))

def test_aggregation1():
    x = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=np.float64)
    x = np.concat([x] * 3333, axis=0)

    groups = np.random.choice(["A", "B", "C", "D", "E"], size=x.shape[0])
    var_names_len = np.random.randint(1000, 5000, size=x.shape[1])
    var_names = [f"chr1:0-{i}" for i in var_names_len]

    adata = ad.AnnData(
        X=x,
        obs=dict(groups=groups),
    )
    adata.var_names = var_names

    expected = defaultdict(list)
    for g, v in zip(groups, list(x)):
        expected[g].append(v)
    for k in expected.keys():
        expected[k] = np.array(expected[k], dtype="float64").sum(axis=0)

    actual = snap.tl.aggregate_X(adata, groupby=groups)
    actual = {actual.obs_names[i]: np.ravel(actual.X[i, :]) for i in range(actual.n_obs)}
    for k, v in expected.items():
        np.testing.assert_array_almost_equal_nulp(v, actual[k])

    actual = snap.tl.aggregate_X(adata, groupby=groups, normalize='RPM')
    actual = {actual.obs_names[i]: np.ravel(actual.X[i, :]) for i in range(actual.n_obs)}
    for k, v in expected.items():
        v /= v.sum() / 1e6
        np.testing.assert_array_almost_equal_nulp(v, actual[k])

    actual = snap.tl.aggregate_X(adata, groupby=groups, normalize='RPKM')
    actual = {actual.obs_names[i]: np.ravel(actual.X[i, :]) for i in range(actual.n_obs)}
    for k, v in expected.items():
        v /= v.sum() / 1e6
        v /= (var_names_len / 1000.0)
        np.testing.assert_array_almost_equal_nulp(v, actual[k], nulp=3)

def test_aggregation2():
    x = np.random.poisson(1.0, (10_000, 50)).astype(np.float64)
    groups = np.random.choice(["A", "B", "C", "D", "E"], size=x.shape[0])
    obs_names = [str(i) for i in range(len(groups))]
    var_names = [str(i) for i in range(x.shape[1])]

    adata = ad.AnnData(
        X=x,
        obs=dict(ident=obs_names, groups=groups),
        var=dict(ident=var_names),
    )

    expected = defaultdict(list)
    for g, v in zip(groups, list(x)):
        expected[g].append(v)
    for k in expected.keys():
        expected[k] = np.array(expected[k], dtype="float64").sum(axis=0)
    expected = dict(expected.items())

    np.testing.assert_array_almost_equal_nulp(
        x.sum(axis=0),
        np.ravel(snap.tl.aggregate_X(adata).X),
    )

    np.testing.assert_array_almost_equal_nulp(
        np.array(list(expected.values())),
        snap.tl.aggregate_X(adata, groupby=groups).X,
    )

    adata.X = csr_matrix(adata.X[:])
    np.testing.assert_array_almost_equal_nulp(
        np.array(list(expected.values())),
        snap.tl.aggregate_X(adata, groupby=groups).X,
    )

def test_make_fragment(datadir, tmp_path):
    bam = str(datadir.join('test.bam'))
    bed = str(datadir.join('test.bed.gz'))
    output = str(tmp_path) + "/out.bed.gz"
    snap.pp.make_fragment_file(bam, output, True, barcode_regex="(^[ATCG]+):", chunk_size=5000)

    with gzip.open(bed, 'rt') as fl:
        expected = sorted(fl.readlines())

    with gzip.open(output, 'rt') as fl:
        actual = sorted(fl.readlines())
    
    assert expected == actual

@given(
    mat = arrays(
        np.float64, (50, 100),
        elements = {"allow_subnormal": False, "allow_nan": False, "allow_infinity": False, "min_value": 1, "max_value": 100},
    ),
)
@settings(deadline = None, max_examples=5, suppress_health_check = [HealthCheck.function_scoped_fixture])
def test_reproducibility(mat):
    adata = ad.AnnData(X=csr_matrix(mat))
    embeddings = []
    for _ in range(3):
        embeddings.append(snap.tl.spectral(adata, features=None, random_state=0, inplace=False)[1])
    for x in embeddings:
        np.testing.assert_array_equal(x, embeddings[0])

    snap.tl.spectral(adata, features=None, random_state=0)
    knn = []
    for _ in range(3):
        knn.append(snap.pp.knn(adata, random_state=0, n_neighbors=25, inplace=False).todense())
    for x in knn:
        np.testing.assert_array_equal(x, knn[0])

    snap.pp.knn(adata, random_state=0, n_neighbors=25)
    leiden = []
    for _ in range(3):
        leiden.append(snap.tl.leiden(adata, random_state=0, resolution=1, n_iterations=10, inplace=False))
    for x in leiden:
        np.testing.assert_array_equal(x, leiden[0])

def read_bed(bed_file):
    content = []
    with gzip.open(bed_file, 'rt') as f:
        for line in f:
            if line.startswith('chr'):
                items = line.strip().split('\t')
                items.pop(4)
                content.append(items)
        return sorted(content)

def test_import(datadir):
    test_files = [
        (snap.datasets.pbmc500(downsample=True), True),
        (str(datadir.join('test_clean.tsv.gz')), True),
        (str(datadir.join('test_single.tsv.gz')), False),
    ]

    for fl, paired in test_files:
        data = snap.pp.import_fragments(
            fl,
            chrom_sizes=snap.genome.hg38,
            is_paired=paired,
            min_num_fragments=0,
            sorted_by_barcode=False,
        )

        data.obs['group'] = 'test_import'
        outputs = snap.ex.export_fragments(data, groupby="group", out_dir=str(datadir), suffix='.bed.gz')

        gold = read_bed(fl)
        test = read_bed(list(outputs.values())[0])
        for i, (g, t) in enumerate(zip(gold, test)):
            assert g == t, f"Line {i} mismatch: {g} != {t}"

def test_tile_matrix(datadir):
    def total_count(adata, bin_size):
        return snap.pp.add_tile_matrix(
            adata,
            bin_size=bin_size,
            inplace=False,
            counting_strategy='insertion',
            ).X.sum()

    data = snap.pp.import_fragments(
        snap.datasets.pbmc500(downsample=True),
        chrom_sizes=snap.genome.hg38,
        min_num_fragments=0,
        sorted_by_barcode=False,
    )

    counts = [total_count(data, i) for i in [500, 1000, 5000, 10000]]
    for i in range(1, len(counts)):
        assert counts[i] == counts[i - 1], f"Bin size {i} failed"

def test_spectral():
    fragment_file = snap.datasets.pbmc500(downsample=True)
    data = snap.pp.import_fragments(
        fragment_file,
        chrom_sizes=snap.genome.hg38,
        sorted_by_barcode=False,
    )
    snap.pp.add_tile_matrix(data)
    snap.metrics.tsse(data, snap.genome.hg38)
    snap.pp.filter_cells(data)
    snap.pp.select_features(data, n_features=4000)
    sp1 = snap.tl.spectral(data, random_state=0, inplace=False)[0]
    sp2 = snap.tl.spectral(data, random_state=0, inplace=False)[0]
    np.testing.assert_array_equal(sp1, sp2)
 
def _coverage_test_data(tmp_path, file=None):
    """Two cells, two chromosomes, fragments at identical coordinates on both.

    chr1 carries a 50 bp fragment in group A only; chr2 carries a 100 bp fragment
    in both groups, at the same coordinates as the chr1 one.
    """
    fragment_file = tmp_path / "coverage.tsv"
    fragment_file.write_text(
        "chr1\t1000\t1050\tAAACCC\t1\n"
        "chr2\t1000\t1100\tAAACCC\t1\n"
        "chr1\t2000\t2100\tCCCAAA\t1\n"
        "chr2\t1000\t1100\tCCCAAA\t1\n"
    )
    data = snap.pp.import_fragments(
        str(fragment_file),
        chrom_sizes={"chr1": 10000, "chr2": 10000},
        file=file,
        min_num_fragments=0,
        sorted_by_barcode=False,
    )
    groups = ["A" if b == "AAACCC" else "B" for b in data.obs_names]
    return data, groups

@pytest.mark.parametrize("backed", [False, True])
def test_coverage_ignores_other_chromosomes(tmp_path, backed):
    """get_coverage must count only fragments on the region's own chromosome.

    Without the chromosome check in `get_coverage_helper` every fragment of the
    dataset is counted into the window, so the same window on chr1 and chr2 gives
    the same track and group B gets signal where it has no chr1 fragment at all.
    """
    data, groups = _coverage_test_data(
        tmp_path, file=h5ad(Path(tmp_path)) if backed else None)

    cov = sa.get_coverage(data, "chr1:1000-1100", groups, 1, "cpm")

    # Insertions sit at both ends of a paired fragment, so group A's chr1
    # fragment puts one at 1000 and one at 1049. Each group has 4 insertions in
    # the whole dataset, which is the CPM denominator.
    expected_a = np.zeros(100)
    expected_a[[0, 49]] = 1.0 / (4 / 1e6)
    np.testing.assert_allclose(cov["A"], expected_a)
    np.testing.assert_allclose(cov["B"], np.zeros(100))

    # The defect's signature: the same window on another chromosome gave an
    # identical track. Group A's chr2 insertions are at 1000 and 1099.
    cov2 = sa.get_coverage(data, "chr2:1000-1100", groups, 1, "cpm")
    assert not np.allclose(cov["A"], cov2["A"])
    assert not np.allclose(cov["B"], cov2["B"])

    if backed:
        data.close()

def test_coverage_counts_insertions_in_bins(tmp_path):
    """Tracks count Tn5 insertions per bin, not the span of the fragment."""
    data, groups = _coverage_test_data(tmp_path)

    raw = sa.get_coverage(data, "chr1:1000-1100", groups, 50, None)
    # Both insertions of the 50 bp chr1 fragment, at 1000 and 1049, fall in the
    # first 50 bp bin. Counting the fragment's span would give 50 in that bin.
    np.testing.assert_allclose(raw["A"], [2.0, 0.0])
    np.testing.assert_allclose(raw["B"], [0.0, 0.0])

    cpm = sa.get_coverage(data, "chr1:1000-1100", groups, 50, "cpm")
    np.testing.assert_allclose(cpm["A"], [2.0 / (4 / 1e6), 0.0])

    # A region that is not a whole number of bins keeps the last, partial bin.
    assert len(sa.get_coverage(data, "chr1:1000-1120", groups, 50, None)["A"]) == 3

    with pytest.raises(Exception):
        sa.get_coverage(data, "chr1:1000-1100", groups, 50, "rpkm")

def _peak_calling_data(tmp_path, n_cells=40, per_locus=12):
    """Fragments piled at three loci per group, so MACS3 has something to call."""
    rng = np.random.default_rng(0)
    loci = {"A": [1_000_000, 2_000_000, 3_000_000], "B": [1_500_000, 2_500_000, 3_500_000]}
    lines = []
    for group, centres in loci.items():
        for cell in range(n_cells):
            barcode = f"{group}{cell:04d}"
            for centre in centres:
                for start in rng.normal(centre, 80, per_locus).astype(int):
                    lines.append(f"chr1\t{start}\t{start + 120}\t{barcode}\t1\n")
    fragment_file = tmp_path / "peaks.tsv"
    fragment_file.write_text("".join(lines))
    data = snap.pp.import_fragments(
        str(fragment_file),
        chrom_sizes={"chr1": 10_000_000},
        min_num_fragments=0,
        sorted_by_barcode=False,
    )
    data.obs["group"] = [b[0] for b in data.obs_names]
    return data

def test_macs3_restores_the_global_tempdir(tmp_path):
    """tl.macs3 must leave `tempfile.tempdir` as it found it (defect 7).

    With `n_jobs=1` the worker runs in this process and set `tempfile.tempdir`
    to the run's temporary directory, which is deleted when the call returns.
    Everything that asked for a temporary file afterwards, the next call to
    `tl.macs3` included, then failed with FileNotFoundError.
    """
    import tempfile

    data = _peak_calling_data(tmp_path)
    before = tempfile.tempdir

    first = snap.tl.macs3(data, groupby="group", n_jobs=1, inplace=False)
    assert tempfile.tempdir == before, f"tempdir left as {tempfile.tempdir!r}"
    assert set(first.keys()) == {"A", "B"}

    # A temporary file must still be creatable, and a second call must work.
    with tempfile.TemporaryDirectory():
        pass
    second = snap.tl.macs3(data, groupby="group", n_jobs=1, inplace=False)
    assert set(second.keys()) == {"A", "B"}
    assert tempfile.tempdir == before

def test_smooth_inplace_and_bare_matrix():
    """`inplace=True` writes `.X`, and a bare sparse matrix is smoothed as given."""
    from snapatac2.tools._smooth import make_diffuse_operator

    distances = _knn_distances()
    n = distances.shape[0]
    x = csr_matrix(np.random.default_rng(2).random((n, 3)))

    adata = ad.AnnData(X=x.copy())
    adata.obsp["distances"] = distances
    assert snap.tl.smooth(adata, inplace=True) is None
    expected = np.asarray((make_diffuse_operator(distances) @ x).todense())
    np.testing.assert_allclose(
        np.asarray(adata.X.todense() if ss.issparse(adata.X) else adata.X), expected)

    bare = snap.tl.smooth(x, distances, inplace=False)
    np.testing.assert_allclose(
        np.asarray(bare.todense() if ss.issparse(bare) else bare), expected)
# ---------------------------------------------------------------------------
# tl.pseudobulk and ex.pseudobulk_coverage
# ---------------------------------------------------------------------------

_PSEUDOBULK_RULES = Path(__file__).parent / "data" / "archr_reference" / "pseudobulk_rules"

def _labelled_adata(cells_per_sample: dict[str, int], group: str = "G"):
    """An in-memory AnnData with one group and the given cells per sample."""
    labels = [s for s, n in cells_per_sample.items() for _ in range(n)]
    n = len(labels)
    adata = ad.AnnData(X=np.zeros((n, 2), dtype=np.float32))
    adata.obs["sample"] = labels
    adata.obs["group"] = [group] * n
    return adata

def _archr_scenarios():
    """Every scenario ArchR's `.identifyGroupsForPseudoBulk` was run on."""
    import csv
    with open(_PSEUDOBULK_RULES / "scenarios.tsv") as f:
        scenarios = list(csv.DictReader(f, delimiter="\t"))
    sizes = defaultdict(list)
    with open(_PSEUDOBULK_RULES / "replicates.tsv") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            sizes[row["scenario"]].append(int(row["n_cells"]))
    return scenarios, sizes

# ArchR's replicate sizes that this implementation deliberately does not
# reproduce. Both are explained in `tl.pseudobulk`'s `Differences from ArchR`.
# Where the fork departs from ArchR, keyed by scenario: a list of sizes it must
# produce instead, `None` where only the replicate count is comparable, or
# ("balanced", n) where the sizes depend on the draw but must come out even.
_EXPECTED_DEVIATIONS = {
    # ArchR counts a sample with exactly min_cells as passing but does not keep
    # it as a replicate, so S2 and S3 are merged into one of 80 cells.
    "two_samples_at_min_cells": [40, 40, 100],
    # ArchR draws min_cells cells with replacement and then sets a 0/1 column
    # from the draw, so the duplicates collapse and each replicate keeps only
    # the cells drawn at least once: it got 26 and 27 of 45 where it asked for
    # 40. The fork draws without replacement, so each replicate holds the 40 it
    # was asked for; they still differ, each being an independent draw.
    "very_few_cells_with_replacement": [40, 40],
    # ArchR moves exactly min_cells cells out of the passing samples, so its
    # replicates come out lopsided: 300 cells as 260 and 40, 120 as 80 and 40.
    # The fork moves enough for them to come out even.
    "single_sample_large": [150, 150],
    "borrow_from_passing": [60, 60],
    # Same rule with two passing samples and a third replicate to fill. How much
    # each sample gives up depends on the draw, so only the balance is fixed.
    # ArchR got 81, 79 and 40.
    "min_replicates_3": ("balanced", 3),
    # ArchR draws min_cells cells per replicate however many the group holds, so
    # 300 unlabelled cells give two replicates of 40 and discard the other 220.
    # The fork deals the cells out: disjoint replicates that use every cell.
    "no_labels": [150, 150],
}

@pytest.mark.parametrize("scenario_name", [s["scenario"] for s in _archr_scenarios()[0]])
def test_pseudobulk_matches_the_archr_reference_scenarios(scenario_name):
    """Replicate sizes must match ArchR's, bar two documented deviations."""
    scenarios, archr_sizes = _archr_scenarios()
    scenario = next(s for s in scenarios if s["scenario"] == scenario_name)
    counts = dict(
        (part.split(":")[0], int(part.split(":")[1]))
        for part in scenario["cells_per_sample"].split(";")
    )
    adata = _labelled_adata(counts)
    table = snap.tl.pseudobulk(
        adata,
        groupby="group",
        sample_key=None if scenario["use_labels"] == "FALSE" else "sample",
        min_cells=int(scenario["min_cells"]),
        max_cells=int(scenario["max_cells"]),
        min_replicates=int(scenario["min_replicates"]),
        max_replicates=int(scenario["max_replicates"]),
        sample_ratio=float(scenario["sample_ratio"]),
        max_fragments=None,
        random_state=0,
        inplace=False,
    )
    ours = sorted(table["n_cells"])
    archr = sorted(archr_sizes[scenario_name])
    expected = _EXPECTED_DEVIATIONS.get(scenario_name, archr)
    if isinstance(expected, tuple):
        _, n_replicates = expected
        n_cells = int(scenario["n_cells"])
        assert len(ours) == n_replicates, f"ArchR: {archr}"
        assert sum(ours) == n_cells, f"ArchR: {archr}"
        target = n_cells / n_replicates
        assert max(abs(n - target) for n in ours) <= 0.15 * target, ours
    else:
        assert ours == expected, f"ArchR: {archr}"

def test_pseudobulk_same_seed_gives_the_same_replicates():
    counts = {"S1": 100, "S2": 30, "S3": 25}
    first = snap.tl.pseudobulk(_labelled_adata(counts), groupby="group",
                               max_fragments=None, random_state=7, inplace=False)
    again = snap.tl.pseudobulk(_labelled_adata(counts), groupby="group",
                               max_fragments=None, random_state=7, inplace=False)
    assert first.rows() == again.rows()

    adata = _labelled_adata(counts)
    snap.tl.pseudobulk(adata, groupby="group", max_fragments=None, random_state=7)
    other = _labelled_adata(counts)
    snap.tl.pseudobulk(other, groupby="group", max_fragments=None, random_state=7)
    assert (adata.obsm["pseudobulk"] != other.obsm["pseudobulk"]).nnz == 0

def test_pseudobulk_membership_matrix_matches_the_table():
    adata = _labelled_adata({"S1": 100, "S2": 60, "S3": 50})
    snap.tl.pseudobulk(adata, groupby="group", max_fragments=None)
    table, membership = adata.uns["pseudobulk"], adata.obsm["pseudobulk"]
    assert membership.shape == (adata.n_obs, len(table))
    assert list(np.ravel(membership.sum(axis=0))) == list(table["n_cells"])
    # Each sample replicate holds exactly the cells of that sample.
    samples = np.asarray(adata.obs["sample"], dtype=object)
    for j, row in enumerate(table.itertuples() if hasattr(table, "itertuples") else []):
        if row.kind == "sample":
            cells = membership[:, [j]].nonzero()[0]
            assert set(samples[cells]) == {row.sample}

def test_pseudobulk_caps_cells_and_fragments():
    adata = _labelled_adata({"S1": 800, "S2": 600})
    adata.obs["n_fragment"] = np.full(adata.n_obs, 1000, dtype=np.int64)
    snap.tl.pseudobulk(adata, groupby="group", max_cells=500, max_fragments=None)
    assert sorted(adata.uns["pseudobulk"]["n_cells"]) == [500, 500]

    adata = _labelled_adata({"S1": 800, "S2": 600})
    adata.obs["n_fragment"] = np.full(adata.n_obs, 1000, dtype=np.int64)
    # 500 cells of 1000 fragments is 500,000. The cap keeps the cells whose
    # running total stays *below* it, as ArchR does, so the 100th cell, which
    # would bring the total to exactly 100,000, is dropped.
    snap.tl.pseudobulk(adata, groupby="group", max_cells=500, max_fragments=100_000)
    table = adata.uns["pseudobulk"]
    assert sorted(table["n_cells"]) == [99, 99]
    assert all(n < 100_000 for n in table["n_fragments"])

def test_pseudobulk_skips_a_group_when_resampling_is_off():
    adata = _labelled_adata({"S1": 30})
    table = snap.tl.pseudobulk(adata, groupby="group", min_cells=40,
                               allow_resampling=False, max_fragments=None,
                               inplace=False)
    assert len(table) == 0

def test_pseudobulk_rejects_a_missing_sample_column():
    adata = _labelled_adata({"S1": 100})
    with pytest.raises(KeyError, match="not a column of adata.obs"):
        snap.tl.pseudobulk(adata, groupby="group", sample_key="library")

def _pseudobulk_fragments(tmp_path, file=None):
    """Four cells on two chromosomes, two cells per sample, one group."""
    fragment_file = tmp_path / "frag.tsv"
    fragment_file.write_text(
        "".join(
            f"chr1\t{1000 + 10 * i}\t{1050 + 10 * i}\t{bc}\t1\n"
            f"chr2\t{3000 + 10 * i}\t{3050 + 10 * i}\t{bc}\t1\n"
            for i, bc in enumerate(["AAACCC", "AAAGGG", "CCCAAA", "GGGAAA"])
        )
    )
    data = snap.pp.import_fragments(
        str(fragment_file),
        chrom_sizes={"chr1": 10000, "chr2": 10000},
        file=file,
        min_num_fragments=0,
        sorted_by_barcode=False,
    )
    data.obs["group"] = ["G"] * data.n_obs
    data.obs["sample"] = [
        "S1" if b.startswith("AAA") else "S2" for b in data.obs_names
    ]
    return data

@pytest.mark.parametrize("backed", [False, True])
def test_pseudobulk_coverage_writes_a_track_per_replicate_and_group(tmp_path, backed):
    data = _pseudobulk_fragments(tmp_path, file=str(tmp_path / "d.h5ad") if backed else None)
    snap.tl.pseudobulk(data, groupby="group", sample_key="sample", min_cells=2,
                       min_replicates=2, max_fragments=None)
    files = snap.ex.pseudobulk_coverage(data, groupby="group", out_dir=str(tmp_path / "tracks"))
    assert set(files) == {"G.S1", "G.S2", "G"}
    assert all(Path(p).exists() and Path(p).stat().st_size > 0 for p in files.values())
    table = data.uns["pseudobulk"]
    assert list(table["coverage_file"]) == [str(files[r]) for r in table["replicate"]]

def test_pseudobulk_coverage_stores_tn5_insertions(tmp_path):
    """The track must hold both ends of each fragment, unnormalized, at 1 bp."""
    data = _pseudobulk_fragments(tmp_path)
    snap.tl.pseudobulk(data, groupby="group", sample_key="sample", min_cells=2,
                       min_replicates=2, max_fragments=None)
    out = tmp_path / "bedgraph"
    files = snap.ex.pseudobulk_coverage(data, groupby="group", out_dir=str(out),
                                        suffix=".bedgraph.gz")
    positions = defaultdict(float)
    with gzip.open(files["G.S1"], "rt") as f:
        for line in f:
            chrom, start, end, value = line.split()
            for pos in range(int(start), int(end)):
                positions[(chrom, pos)] += float(value)
    # S1 is AAACCC and AAAGGG: chr1 1000-1050 and 1010-1060, chr2 3000-3050 and
    # 3010-3060. Tn5 cuts at `start` and at `end - 1`.
    expected = {
        ("chr1", 1000), ("chr1", 1049), ("chr1", 1010), ("chr1", 1059),
        ("chr2", 3000), ("chr2", 3049), ("chr2", 3010), ("chr2", 3059),
    }
    assert {k for k, v in positions.items() if v > 0} == expected
    assert set(positions[k] for k in expected) == {1.0}

def test_pseudobulk_coverage_group_track_covers_every_cell(tmp_path):
    """A group track is not the sum of its replicates: cells can be dropped."""
    data = _pseudobulk_fragments(tmp_path)
    snap.tl.pseudobulk(data, groupby="group", sample_key="sample", min_cells=2,
                       min_replicates=2, max_cells=1, max_fragments=None)
    assert sorted(data.uns["pseudobulk"]["n_cells"]) == [1, 1]
    files = snap.ex.pseudobulk_coverage(data, groupby="group", out_dir=str(tmp_path / "t"),
                                        suffix=".bedgraph.gz")
    def total(path):
        with gzip.open(path, "rt") as f:
            return sum(
                (int(p[2]) - int(p[1])) * float(p[3])
                for p in (line.split() for line in f)
            )
    # Two cells of two insertions per chromosome each, so eight for the group
    # and two for each one-cell replicate.
    assert total(files["G"]) == 16
    assert total(files["G.S1"]) == 4

def test_read_coverage_region_matches_a_count_from_fragments(tmp_path):
    """A stored track must answer a region query with the same counts.

    This is the point of storing coverage: `get_coverage` reads every fragment
    of the dataset for each query, while the track reads only the region.
    """
    data = _pseudobulk_fragments(tmp_path)
    snap.tl.pseudobulk(data, groupby="group", sample_key="sample", min_cells=2,
                       min_replicates=2, max_fragments=None)
    files = snap.ex.pseudobulk_coverage(data, groupby="group", out_dir=str(tmp_path / "t"))
    labels = [str(x) for x in data.obs["group"]]
    for bin_size in (1, 10, 100):
        region = "chr1:1000-1100"
        from_fragments = sa.get_coverage(data, region, labels, bin_size, None)["G"]
        from_track = sa.read_coverage_region([str(files["G"])], region, bin_size)[0]
        assert np.allclose(np.asarray(from_fragments), np.asarray(from_track)), bin_size

def test_read_coverage_region_bins_insertions(tmp_path):
    data = _pseudobulk_fragments(tmp_path)
    snap.tl.pseudobulk(data, groupby="group", sample_key="sample", min_cells=2,
                       min_replicates=2, max_fragments=None)
    files = snap.ex.pseudobulk_coverage(data, groupby="group", out_dir=str(tmp_path / "t"))
    track = str(files["G"])
    # Four cells, fragments chr1 1000-1050, 1010-1060, 1020-1070, 1030-1080, so
    # insertions at 1000, 1049, 1010, 1059, 1020, 1069, 1030, 1079.
    assert sa.read_coverage_region([track], "chr1:1000-1100", 10)[0] == [
        1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0
    ]
    assert sa.read_coverage_region([track], "chr1:1000-1005", 1)[0] == [1.0, 0, 0, 0, 0]
    # A region that does not divide by the bin size gets a last, shorter bin.
    assert len(sa.read_coverage_region([track], "chr1:1000-1095", 10)[0]) == 10

def test_read_coverage_region_reads_several_tracks_in_order(tmp_path):
    data = _pseudobulk_fragments(tmp_path)
    snap.tl.pseudobulk(data, groupby="group", sample_key="sample", min_cells=2,
                       min_replicates=2, max_fragments=None)
    files = snap.ex.pseudobulk_coverage(data, groupby="group", out_dir=str(tmp_path / "t"))
    order = ["G.S1", "G.S2", "G"]
    values = sa.read_coverage_region([str(files[name]) for name in order], "chr1:1000-1100", 100)
    assert [v[0] for v in values] == [4.0, 4.0, 8.0]

def test_read_coverage_region_handles_a_chromosome_the_track_lacks(tmp_path):
    """A group's track need not reach every chromosome; that is not an error."""
    data = _pseudobulk_fragments(tmp_path)
    snap.tl.pseudobulk(data, groupby="group", sample_key="sample", min_cells=2,
                       min_replicates=2, max_fragments=None)
    files = snap.ex.pseudobulk_coverage(data, groupby="group", out_dir=str(tmp_path / "t"))
    assert sa.read_coverage_region([str(files["G"])], "chr3:0-50", 10)[0] == [0.0] * 5

@pytest.mark.parametrize("region,bin_size,message", [
    # `chr1-1000-2000` is not in this list: bed_utils reads it as chr1:1000-2000,
    # the same tolerance `pl.coverage` already has.
    ("nonsense", 100, "chrom:start-end"),
    ("chr1:1000", 100, "chrom:start-end"),
    ("chr1:1000-1000", 100, "empty"),
    ("chr1:1000-2000", 0, "bin_size"),
])
def test_read_coverage_region_rejects_bad_input(tmp_path, region, bin_size, message):
    data = _pseudobulk_fragments(tmp_path)
    snap.tl.pseudobulk(data, groupby="group", sample_key="sample", min_cells=2,
                       min_replicates=2, max_fragments=None)
    files = snap.ex.pseudobulk_coverage(data, groupby="group", out_dir=str(tmp_path / "t"))
    with pytest.raises(Exception, match=message):
        sa.read_coverage_region([str(files["G"])], region, bin_size)

def test_read_coverage_region_reports_a_missing_file(tmp_path):
    with pytest.raises(Exception, match="could not open"):
        sa.read_coverage_region([str(tmp_path / "nope.bw")], "chr1:0-100", 10)

def _knn_distances(n=12, k=4, seed=0):
    """A symmetric k-nearest-neighbour distance graph over points on a line."""
    rng = np.random.default_rng(seed)
    x = np.sort(rng.uniform(0, 10, n))
    d = np.abs(x[:, None] - x[None, :])
    rows = []
    for i in range(n):
        order = np.argsort(d[i])
        keep = [j for j in order if j != i][:k]
        row = np.zeros(n)
        row[keep] = d[i, keep]
        rows.append(row)
    return csr_matrix(np.array(rows))

@pytest.mark.parametrize("as_key", [False, True])
def test_smooth_diffuses_features_over_cells(as_key):
    """tl.smooth must run, and must apply the operator to the cells, not the features.

    The `isinstance` arguments were swapped, so every call raised TypeError, and
    the product was `data * operator`, which is the wrong way round.
    """
    from snapatac2.tools._smooth import make_diffuse_operator

    distances = _knn_distances()
    n = distances.shape[0]
    rng = np.random.default_rng(1)
    x = csr_matrix(rng.random((n, 5)))

    adata = ad.AnnData(X=x.copy())
    adata.obsp["distances"] = distances

    out = snap.tl.smooth(adata, "distances" if as_key else distances, inplace=False)
    out = np.asarray(out.todense() if ss.issparse(out) else out)

    assert out.shape == (n, 5)
    expected = make_diffuse_operator(distances) @ x
    np.testing.assert_allclose(out, np.asarray(expected.todense()))

    # The operator is row-stochastic, so cells that all carry the same values
    # must come out unchanged. `data * operator` does not have this property.
    same = np.tile(np.array([1.0, 2.0, 3.0, 4.0, 5.0]), (n, 1))
    flat = ad.AnnData(X=csr_matrix(same))
    flat.obsp["distances"] = distances
    flat_out = snap.tl.smooth(flat, inplace=False)
    flat_out = np.asarray(
        flat_out.todense() if ss.issparse(flat_out) else flat_out)
    np.testing.assert_allclose(flat_out, same)

_TEST_MEME = """MEME version 4

ALPHABET= ACGT

strands: + -

Background letter frequencies
A 0.25 C 0.25 G 0.25 T 0.25

MOTIF ACGTACGT_test
letter-probability matrix: alength= 4 w= 8 nsites= 20 E= 0
 0.97 0.01 0.01 0.01
 0.01 0.97 0.01 0.01
 0.01 0.01 0.97 0.01
 0.01 0.01 0.01 0.97
 0.97 0.01 0.01 0.01
 0.01 0.97 0.01 0.01
 0.01 0.01 0.97 0.01
 0.01 0.01 0.01 0.97
"""

def test_motif_test_pvalue_includes_the_observed_count(tmp_path):
    """The enrichment p-value must be P(X >= k), not P(X > k) (defect 4).

    `statrs`' `sf(x)` is P(X > x), so the reported p-value left out the observed
    count itself and was too small by one term of the binomial.
    """
    from scipy.stats import binom

    meme = tmp_path / "test.meme"
    meme.write_text(_TEST_MEME)
    scanner = snap.read_motifs(str(meme))[0].with_nucl_prob()

    hit = "TTTTACGTACGTTTTT"
    miss = "TTTTTTTTTTTTTTTT"
    assert scanner.exist(hit, 1e-4, True) and not scanner.exist(miss, 1e-4, True)

    # 2 of 10 background sequences carry the motif, so p = 0.2.
    test = scanner.with_background([hit] * 2 + [miss] * 8, 1e-4)

    log_fc, pval = test.test([hit] * 5 + [miss] * 5)
    assert log_fc == pytest.approx(np.log2((5 / 10) / 0.2))
    assert pval == pytest.approx(binom.sf(4, 10, 0.2))      # P(X >= 5) = 0.032793
    assert pval != pytest.approx(binom.sf(5, 10, 0.2))      # P(X > 5)  = 0.006369

    # Depletion keeps the lower tail, which was already P(X <= k).
    log_fc, pval = test.test([miss] * 10)
    assert log_fc == -np.inf
    assert pval == pytest.approx(binom.cdf(0, 10, 0.2))

    # Every sequence carrying the motif must give the smallest possible p-value,
    # P(X >= n), not P(X > n), which is 0.
    log_fc, pval = test.test([hit] * 10)
    assert pval == pytest.approx(binom.sf(9, 10, 0.2))
    assert pval > 0

_MEME_BODY = " 0.7 0.1 0.1 0.1\n 0.1 0.7 0.1 0.1\n"

def _meme_file(path, header, body=_MEME_BODY):
    """Write a minimal MEME file with one motif whose matrix line is `header`."""
    path.write_text(
        "MEME version 4\n\nALPHABET= ACGT\n\n"
        "Background letter frequencies\nA 0.25 C 0.25 G 0.25 T 0.25\n\n"
        f"{header}\n{body}"
    )
    return str(path)

@pytest.mark.parametrize("name,fields", [
    # Only `w=` is required on the matrix line; every other field is optional,
    # so each line below belongs to a valid file.
    ("plain", "alength= 4 w= 2 nsites= 20 E= 0"),
    ("no_nsites", "alength= 4 w= 2"),
    ("no_nsites_but_an_e", "alength= 4 w= 2 E= 1e-9"),
    ("only_a_width", "w=2"),
    # A motif is started by the token MOTIF, not by those letters anywhere in a line.
    ("A_MOTIF_IN_THE_NAME", "alength= 4 w= 2 nsites= 20 E= 0"),
])
def test_read_motifs_accepts_valid_meme_files(tmp_path, name, fields):
    header = f"MOTIF {name}\nletter-probability matrix: {fields}"
    motifs = snap.read_motifs(_meme_file(tmp_path / "m.meme", header))
    assert len(motifs) == 1
    assert motifs[0].id == name
    # The matrix itself was read, so the motif has information content.
    assert motifs[0].info_content() > 0

def test_read_motifs_reads_the_optional_second_name(tmp_path):
    header = "MOTIF primary_id alternate_name\nletter-probability matrix: alength= 4 w= 2"
    motif = snap.read_motifs(_meme_file(tmp_path / "m.meme", header))[0]
    assert motif.id == "primary_id"
    assert motif.name == "alternate_name"

@pytest.mark.parametrize("header,body,expected", [
    ("MOTIF truncated\nletter-probability matrix: alength= 4 w= 3", _MEME_BODY, "2 rows"),
    ("MOTIF no_width\nletter-probability matrix: alength= 4 nsites= 20", _MEME_BODY, "w="),
    ("MOTIF three_columns\nletter-probability matrix: alength= 4 w= 1", " 0.7 0.1 0.2\n", "found 3"),
    ("MOTIF no_matrix", "", "no letter-probability matrix"),
])
def test_read_motifs_raises_instead_of_panicking(tmp_path, header, body, expected):
    """A file this parser cannot read must raise, not abort the interpreter."""
    with pytest.raises(Exception) as excinfo:
        snap.read_motifs(_meme_file(tmp_path / "m.meme", header, body))
    message = str(excinfo.value)
    assert expected in message, message
    assert type(excinfo.value).__name__ != "PanicException", message

def test_read_motifs_reports_a_missing_file(tmp_path):
    with pytest.raises(Exception) as excinfo:
        snap.read_motifs(str(tmp_path / "does_not_exist.meme"))
    assert "could not read motif file" in str(excinfo.value)

def _distance_graph(neighbors: dict[int, dict[int, float]], n: int):
    """Build an n x n CSR distance graph from {cell: {neighbor: distance}}.

    Zero distances are kept as explicit entries, as `pp.knn` stores them for
    cells that share an embedding.
    """
    data, indices, indptr = [], [], [0]
    for i in range(n):
        for j, d in sorted(neighbors.get(i, {}).items()):
            indices.append(j)
            data.append(d)
        indptr.append(len(indices))
    return csr_matrix(
        (np.array(data, dtype=np.float64), np.array(indices), np.array(indptr)),
        shape=(n, n),
    )

def test_markov_matrix_kernel_width_follows_the_nearest_neighbors():
    """A row with two neighbors must take its width from the near one.

    `ka` was `int(nnz / 3)`, which is 0 below three neighbors, and
    `sort(row)[ka - 1]` then wrapped round to the farthest neighbor.
    """
    from snapatac2.tools._smooth import make_markov_matrix
    graph = _distance_graph({0: {1: 1.0, 2: 4.0}, 1: {0: 1.0, 2: 3.0}, 2: {1: 3.0}}, 3)
    m = np.asarray(make_markov_matrix(graph).todense())
    # With sigma at the near neighbor, the far one weighs exp(-16); with sigma
    # at the far neighbor it weighs exp(-1), which survives normalization.
    assert m[0, 2] < 1e-5, m[0, 2]
    assert np.allclose(m.sum(axis=1), 1.0)

def test_markov_matrix_survives_cells_that_share_an_embedding():
    """Neighbors at distance 0 made sigma 0, and 0 / 0 put nan in the row."""
    from snapatac2.tools._smooth import make_markov_matrix
    # Cell 0 has six neighbors, so ka is 2 and the 2nd nearest is at distance 0.
    neighbors = {0: {1: 0.0, 2: 0.0, 3: 1.0, 4: 2.0, 5: 3.0, 6: 4.0}}
    for i in range(1, 7):
        neighbors[i] = {0: neighbors[0][i], (i % 6) + 1: 1.0 + i}
    m = make_markov_matrix(_distance_graph(neighbors, 7))
    assert np.isfinite(m.data).all(), "nan or inf in the operator"
    assert np.allclose(np.ravel(m.sum(axis=1)), 1.0)
    # The two neighbors sitting on top of cell 0 must not be weighed below the
    # ones a whole unit away.
    row = np.asarray(m[0].todense()).ravel()
    assert row[1] > row[3] and row[2] > row[3], row

def test_markov_matrix_gives_equal_weights_when_every_neighbor_coincides(caplog):
    from snapatac2.tools._smooth import make_markov_matrix
    graph = _distance_graph({0: {1: 0.0, 2: 0.0}, 1: {0: 0.0, 2: 1.0}, 2: {1: 1.0}}, 3)
    with caplog.at_level("WARNING"):
        m = np.asarray(make_markov_matrix(graph).todense())
    assert "distance 0" in caplog.text
    assert np.isfinite(m).all()
    assert np.allclose(m.sum(axis=1), 1.0)

def test_markov_matrix_rejects_an_isolated_cell():
    from snapatac2.tools._smooth import make_markov_matrix
    graph = _distance_graph({0: {2: 1.0}, 2: {0: 1.0}}, 3)
    with pytest.raises(ValueError, match="cell 1 has no neighbors"):
        make_markov_matrix(graph)

def test_markov_matrix_rejects_a_ka_below_one():
    from snapatac2.tools._smooth import make_markov_matrix
    graph = _distance_graph({0: {1: 1.0}, 1: {0: 1.0}}, 2)
    with pytest.raises(ValueError, match="ka must be at least 1"):
        make_markov_matrix(graph, ka=0)

def test_pseudobulk_uses_every_cell_when_samples_are_ignored():
    """With no usable samples, replicates must be disjoint and cover the group.

    ArchR draws `min_cells` cells per replicate however many the group holds
    (`R/GroupCoverages.R` line 557), so most of a large cluster is discarded.
    """
    adata = _labelled_adata({"S1": 1000})
    table = snap.tl.pseudobulk(adata, groupby="group", sample_key=None,
                               min_cells=40, min_replicates=2, max_cells=10_000,
                               max_fragments=None, inplace=False)
    assert sorted(table["n_cells"]) == [500, 500]

    adata = _labelled_adata({"S1": 1000})
    snap.tl.pseudobulk(adata, groupby="group", sample_key=None, min_cells=40,
                       min_replicates=3, max_cells=10_000, max_fragments=None)
    membership = adata.obsm["pseudobulk"]
    # Disjoint: no cell in two replicates. Complete: no cell in none.
    assert list(np.ravel(membership.sum(axis=1))) == [1] * adata.n_obs
    assert sorted(adata.uns["pseudobulk"]["n_cells"]) == [333, 333, 334]

def test_pseudobulk_still_overlaps_when_the_cells_run_out():
    """Below min_cells * min_replicates the replicates have to share cells."""
    adata = _labelled_adata({"S1": 60})
    snap.tl.pseudobulk(adata, groupby="group", sample_key=None, min_cells=40,
                       min_replicates=2, max_fragments=None)
    table, membership = adata.uns["pseudobulk"], adata.obsm["pseudobulk"]
    assert sorted(table["n_cells"]) == [40, 40]
    assert membership.sum() == 80 and membership.shape[0] == 60

def _replicate_peak_data(tmp_path, n_cells=45, per_locus=12):
    """Three replicates in one group, with one locus missing from the third.

    Loci 1 and 2 are piled in every cell, so all three replicates call them.
    Locus 3 is only in the cells of R0 and R1, so it is reproducible in two
    replicates and not in three.
    """
    rng = np.random.default_rng(0)
    shared = [1_000_000, 2_000_000]
    partial = 3_000_000
    lines = []
    for cell in range(n_cells):
        barcode = f"C{cell:04d}"
        replicate = cell % 3
        centres = shared if replicate == 2 else shared + [partial]
        for centre in centres:
            for start in rng.normal(centre, 80, per_locus).astype(int):
                lines.append(f"chr1\t{start}\t{start + 120}\t{barcode}\t1\n")
    fragment_file = tmp_path / "reps.tsv"
    fragment_file.write_text("".join(lines))
    data = snap.pp.import_fragments(
        str(fragment_file),
        chrom_sizes={"chr1": 10_000_000},
        min_num_fragments=0,
        sorted_by_barcode=False,
    )
    data.obs["group"] = ["G"] * data.n_obs
    data.obs["replicate"] = [f"R{int(b[1:]) % 3}" for b in data.obs_names]
    return data, partial

def _covers(peaks, position):
    return any(
        row["start"] <= position < row["end"] for row in peaks.iter_rows(named=True)
    )

@pytest.mark.parametrize("reproducibility,expected", [
    (2, True),          # ArchR's default: two of the three replicates is enough
    (0.5, True),        # a fraction: ceil(0.5 * 3) = 2
    ("majority", True), # 3 // 2 + 1 = 2
    (3, False),
    ("all", False),     # what this function did before, for every replicate count
])
def test_macs3_keeps_a_peak_in_enough_replicates(tmp_path, reproducibility, expected):
    """Requiring every replicate drops a peak two of three agree on."""
    data, partial = _replicate_peak_data(tmp_path)
    peaks = snap.tl.macs3(
        data, groupby="group", replicate="replicate",
        reproducibility=reproducibility, inplace=False, n_jobs=1,
        tempdir=str(tmp_path),
    )["G"]
    assert _covers(peaks, 1_000_000), "a locus every replicate carries must survive"
    assert _covers(peaks, partial) is expected

def test_macs3_reports_how_many_replicates_called_each_peak(tmp_path):
    data, partial = _replicate_peak_data(tmp_path)
    peaks = snap.tl.macs3(
        data, groupby="group", replicate="replicate", reproducibility=1,
        inplace=False, n_jobs=1, tempdir=str(tmp_path),
    )["G"]
    assert "n_replicates" in peaks.columns
    counts = {
        row["start"]: row["n_replicates"] for row in peaks.iter_rows(named=True)
    }
    shared = [n for s, n in counts.items() if s <= 1_000_000 + 1000 and s >= 1_000_000 - 1000]
    partial_counts = [
        n for s, n in counts.items() if abs(s - partial) < 1000
    ]
    assert shared and all(n == 3 for n in shared), counts
    assert partial_counts and all(n == 2 for n in partial_counts), counts

@pytest.mark.parametrize("value,n,expected", [
    (2, 3, 2), (1, 3, 1), (3, 3, 3),
    (0.5, 3, 2), (1.0, 4, 4), (0.34, 3, 2),
    ("all", 4, 4), ("majority", 4, 3), ("majority", 5, 3),
    (2, 0, 0),      # no replicates at all: nothing to require
    (5, 3, 3),      # more than there are: clamp, as ArchR's expression would
    (2, 1, 1),      # ArchR skips the filter with one replicate
])
def test_resolve_reproducibility(value, n, expected):
    from snapatac2.tools._call_peaks import _resolve_reproducibility
    assert _resolve_reproducibility(value, n) == expected

@pytest.mark.parametrize("value,error,message", [
    ("most", ValueError, "count, a fraction"),
    (0, ValueError, "at least 1 replicate"),
    (-1, ValueError, "at least 1 replicate"),
    (0.0, ValueError, "in \\(0, 1\\]"),
    (1.5, ValueError, "in \\(0, 1\\]"),
    (True, ValueError, "must be a number"),
    (None, TypeError, "int, a float or a str"),
])
def test_resolve_reproducibility_rejects_bad_input(value, error, message):
    from snapatac2.tools._call_peaks import _resolve_reproducibility
    with pytest.raises(error, match=message):
        _resolve_reproducibility(value, 3)

def _reproducible_fragments(tmp_path, file=None, n_cells=60, per_locus=14):
    """Two groups of two samples, plus a locus only S1 carries, plus chrM.

    Loci at 1 Mb and 2 Mb are in every cell, so both replicates of a group call
    them. The locus at 3 Mb is only in S1's cells, so it is reproducible in one
    replicate. chrM carries a pile in every cell, which is what `exclude_chroms`
    is for.
    """
    rng = np.random.default_rng(0)
    lines = []
    for group in ("G1", "G2"):
        for sample in ("S1", "S2"):
            for cell in range(n_cells):
                barcode = f"{group}{sample}{cell:04d}"
                centres = [1_000_000, 2_000_000]
                if sample == "S1":
                    centres.append(3_000_000)
                for centre in centres:
                    for start in rng.normal(centre, 80, per_locus).astype(int):
                        lines.append(f"chr1\t{start}\t{start + 120}\t{barcode}\t1\n")
                for start in rng.normal(500_000, 80, per_locus).astype(int):
                    lines.append(f"chrM\t{start}\t{start + 120}\t{barcode}\t1\n")
    fragment_file = tmp_path / "repro.tsv"
    fragment_file.write_text("".join(lines))
    data = snap.pp.import_fragments(
        str(fragment_file),
        chrom_sizes={"chr1": 10_000_000, "chrM": 1_000_000},
        file=file,
        min_num_fragments=0,
        sorted_by_barcode=False,
    )
    data.obs["group"] = [b[:2] for b in data.obs_names]
    data.obs["sample"] = [b[2:4] for b in data.obs_names]
    snap.tl.pseudobulk(
        data, groupby="group", sample_key="sample", min_cells=20, max_fragments=None
    )
    return data

@pytest.mark.parametrize("reproducibility,expected", [
    (1, 3),            # every locus, including the one only S1 carries
    (2, 2),            # ArchR's default: both replicates must agree
    ("all", 2),
    ("majority", 2),   # 2 // 2 + 1 = 2
    (0.5, 3),          # ceil(0.5 * 2) = 1, so one replicate is enough
])
def test_reproducible_peaks_keeps_what_enough_replicates_agree_on(
    tmp_path, reproducibility, expected
):
    data = _reproducible_fragments(tmp_path)
    peaks = snap.tl.reproducible_peaks(
        data, reproducibility=reproducibility, inplace=False, n_jobs=1,
        tempdir=str(tmp_path),
    )
    assert sorted(peaks) == ["G1", "G2"]
    for group, table in peaks.items():
        assert table.height == expected, group
        assert all(n >= (2 if expected == 2 else 1) for n in table["n_replicates"])

@pytest.mark.parametrize("half_width,width", [(250, 501), (100, 201)])
def test_reproducible_peaks_gives_fixed_width_peaks(tmp_path, half_width, width):
    data = _reproducible_fragments(tmp_path)
    table = snap.tl.reproducible_peaks(
        data, half_width=half_width, inplace=False, n_jobs=1, tempdir=str(tmp_path),
    )["G1"]
    assert set((table["end"] - table["start"]).to_list()) == {width}
    # And no two peaks of a group may overlap.
    bounds = sorted(zip(table["start"], table["end"]))
    assert all(a[1] <= b[0] for a, b in zip(bounds, bounds[1:]))

def test_reproducible_peaks_leaves_out_the_excluded_chromosomes(tmp_path):
    data = _reproducible_fragments(tmp_path)
    default = snap.tl.reproducible_peaks(
        data, reproducibility=1, inplace=False, n_jobs=1, tempdir=str(tmp_path),
    )["G1"]
    assert set(default["chrom"]) == {"chr1"}
    kept = snap.tl.reproducible_peaks(
        data, reproducibility=1, exclude_chroms=None, inplace=False, n_jobs=1,
        tempdir=str(tmp_path),
    )["G1"]
    assert "chrM" in set(kept["chrom"])

def test_reproducible_peaks_caps_each_group(tmp_path):
    data = _reproducible_fragments(tmp_path)
    assert snap.tl.reproducible_peaks(
        data, reproducibility=1, max_peaks=2, inplace=False, n_jobs=1,
        tempdir=str(tmp_path),
    )["G1"].height == 2
    # 120 cells in a group at 0.01 peaks per cell is a cap of 1.
    assert snap.tl.reproducible_peaks(
        data, reproducibility=1, peaks_per_cell=0.01, inplace=False, n_jobs=1,
        tempdir=str(tmp_path),
    )["G1"].height == 1

def test_reproducible_peaks_skips_replicates_with_too_few_cells(tmp_path, caplog):
    data = _reproducible_fragments(tmp_path)
    with caplog.at_level("WARNING"):
        with pytest.raises(ValueError, match="min_cells"):
            snap.tl.reproducible_peaks(
                data, min_cells=1000, inplace=False, n_jobs=1, tempdir=str(tmp_path),
            )
    assert "fewer than min_cells" in caplog.text

def test_reproducible_peaks_writes_to_uns(tmp_path):
    data = _reproducible_fragments(tmp_path)
    assert snap.tl.reproducible_peaks(
        data, reproducibility=1, n_jobs=1, tempdir=str(tmp_path)
    ) is None
    stored = data.uns["reproducible_peaks"]
    assert sorted(stored) == ["G1", "G2"]
    assert stored["G1"].shape[0] == 3

def test_reproducible_peaks_needs_a_pseudobulk_result(tmp_path):
    data = _pseudobulk_fragments(tmp_path)
    with pytest.raises(KeyError, match="Run tl.pseudobulk first"):
        snap.tl.reproducible_peaks(data, n_jobs=1, tempdir=str(tmp_path))

@pytest.mark.parametrize("values,expected", [
    # ArchR's .getQuantiles: trunc(rank(v)) / length(v), R/HiddenUtils.R:136.
    ([10.0, 20.0, 30.0, 40.0], [0.25, 0.5, 0.75, 1.0]),
    ([1.0, 2.0, 2.0, 3.0], [0.25, 0.5, 0.5, 1.0]),   # ties average, then truncate
    ([5.0], [1.0]),
    ([3.0, 1.0, 2.0], [1.0, 0.333, 0.667]),
])
def test_quantiles_match_archr(values, expected):
    from snapatac2.tools._reproducible_peaks import _quantiles
    np.testing.assert_allclose(_quantiles(np.array(values)), expected, atol=5e-4)

@pytest.mark.parametrize("rank_by,expected", [
    ("p_value", [1, 3, 4]),
    ("quantile", [0, 3, 4]),
])
def test_nonoverlapping_peak_indices_ranks_by_the_named_column(rank_by, expected):
    """The second pass ranks by quantile, which can pick the other peak."""
    peaks = pl.DataFrame({
        "chrom": ["chr1"] * 4 + ["chr2"],
        "start": [1000, 1100, 5000, 5400, 1000],
        "end": [1001, 1101, 5001, 5401, 1001],
        "peak": [0] * 5,
        "p_value": [5.0, 9.0, 3.0, 4.0, 1.0],
        "quantile": [0.9, 0.1, 0.2, 0.8, 0.5],
    })
    assert sa.nonoverlapping_peak_indices(peaks, 250, rank_by) == expected
    # Too narrow to overlap: everything survives, chromosomes kept apart.
    assert sa.nonoverlapping_peak_indices(peaks, 10, rank_by) == [0, 1, 2, 3, 4]

def test_nonoverlapping_peak_indices_reports_a_missing_column():
    peaks = pl.DataFrame({"chrom": ["chr1"], "start": [1], "end": [2], "peak": [0]})
    with pytest.raises(Exception, match="no column 'score'"):
        sa.nonoverlapping_peak_indices(peaks, 250, "score")

def test_merge_peaks_can_rank_by_a_quantile(tmp_path):
    data = _reproducible_fragments(tmp_path)
    peaks = snap.tl.reproducible_peaks(
        data, reproducibility=1, inplace=False, n_jobs=1, tempdir=str(tmp_path),
    )
    chrom_sizes = {"chr1": 10_000_000, "chrM": 1_000_000}
    merged = snap.tl.merge_peaks(peaks, chrom_sizes, rank_by="group_score_quantile")
    assert list(merged.columns) == ["Peaks", "G1", "G2"]
    # The three loci, each held by both groups except the S1-only one.
    assert merged.height == 3
    assert merged["G1"].sum() + merged["G2"].sum() >= 3
    # The default path is untouched and still ranks by p-value.
    assert snap.tl.merge_peaks(peaks, chrom_sizes).height == 3

def test_macs3_selections_picks_the_named_groups(tmp_path):
    """`selections` names groups, but was compared against label indices."""
    data = _peak_calling_data(tmp_path)
    peaks = snap.tl.macs3(
        data, groupby="group", selections={"A"}, inplace=False, n_jobs=1,
        tempdir=str(tmp_path),
    )
    assert sorted(peaks) == ["A"]
    with pytest.raises(ValueError, match="no group that is in groupby"):
        snap.tl.macs3(
            data, groupby="group", selections={"nope"}, inplace=False, n_jobs=1,
            tempdir=str(tmp_path),
        )

def test_macs3_drops_excluded_chromosomes_before_calling(tmp_path):
    """The excluded reads must not count toward the background rate either."""
    data = _reproducible_fragments(tmp_path)
    # `nolambda` so the genome-wide background is what MACS3 uses: with the
    # local lambda on, a dense peak's own neighbourhood sets the rate and the
    # genome-wide one never comes into it.
    kwargs = dict(
        groupby="group", nolambda=True, inplace=False, n_jobs=1,
        tempdir=str(tmp_path),
    )
    with_chrm = snap.tl.macs3(data, **kwargs)["G1"]
    without = snap.tl.macs3(data, exclude_chroms=["chrM"], **kwargs)["G1"]
    assert "chrM" in set(with_chrm["chrom"])
    assert set(without["chrom"]) == {"chr1"}
    # chrM holds a large share of the fragments, so dropping it changes the
    # background and therefore the significance of the chr1 peaks. If the
    # chromosome were filtered after calling, these would be identical.
    before = sorted(with_chrm.filter(pl.col("chrom") == "chr1")["p_value"])
    after = sorted(without["p_value"])
    assert before != after

@pytest.mark.parametrize("backed", [False, True])
def test_reproducible_peaks_supports_backed_data(tmp_path, backed):
    data = _reproducible_fragments(
        tmp_path, file=str(tmp_path / "d.h5ad") if backed else None, n_cells=20
    )
    snap.tl.reproducible_peaks(
        data, reproducibility=2, min_cells=10, n_jobs=1, tempdir=str(tmp_path)
    )
    stored = data.uns["reproducible_peaks"]
    assert sorted(stored) == ["G1", "G2"]
    # polars when backed, pandas in memory, as the rest of the package does.
    assert all(v.shape[0] == 2 for v in stored.values())

def test_reproducible_peaks_works_on_an_anndataset(tmp_path):
    parts = []
    for i, group in enumerate(["G1", "G2"]):
        rng = np.random.default_rng(i)
        lines = []
        for cell in range(20):
            for centre in (1_000_000, 2_000_000):
                for start in rng.normal(centre, 80, 14).astype(int):
                    lines.append(
                        f"chr1\t{start}\t{start + 120}\t{group}{cell:04d}\t1\n"
                    )
        fragment_file = tmp_path / f"{group}.tsv"
        fragment_file.write_text("".join(lines))
        parts.append((
            group,
            snap.pp.import_fragments(
                str(fragment_file), chrom_sizes={"chr1": 10_000_000},
                file=str(tmp_path / f"{group}.h5ad"), min_num_fragments=0,
                sorted_by_barcode=False,
            ),
        ))
    data = snap.AnnDataSet(parts, filename=str(tmp_path / "ds.h5ads"))
    data.obs["group"] = [b[:2] for b in data.obs_names]
    # `sample` is the key AnnDataSet adds, so each part is one replicate.
    snap.tl.pseudobulk(data, groupby="group", min_cells=10, max_fragments=None)
    snap.tl.reproducible_peaks(
        data, reproducibility=1, min_cells=5, n_jobs=1, tempdir=str(tmp_path)
    )
    assert sorted(data.uns["reproducible_peaks"]) == ["G1", "G2"]

def _annotation_genome(tmp_path):
    """A two-gene annotation and a sequence with a GC half and an AT half.

    AAA is on the forward strand at 1000-5000 with exons at its two ends, BBB on
    the reverse strand at 20000-25000 with one exon at its start, which is its
    right end. chr1 is GC for its first 10 kb and AT after, so GC content is
    exactly 1 or 0 and a peak's value says which half it came from.
    """
    gtf = tmp_path / "anno.gtf"
    gtf.write_text(
        'chr1\tt\ttranscript\t1001\t5000\t.\t+\t.\tgene_id "G1"; gene_name "AAA"; transcript_id "T1";\n'
        'chr1\tt\texon\t1001\t1200\t.\t+\t.\tgene_id "G1"; gene_name "AAA"; transcript_id "T1";\n'
        'chr1\tt\texon\t4801\t5000\t.\t+\t.\tgene_id "G1"; gene_name "AAA"; transcript_id "T1";\n'
        'chr1\tt\ttranscript\t20001\t25000\t.\t-\t.\tgene_id "G2"; gene_name "BBB"; transcript_id "T2";\n'
        'chr1\tt\texon\t24801\t25000\t.\t-\t.\tgene_id "G2"; gene_name "BBB"; transcript_id "T2";\n'
    )
    fasta = tmp_path / "anno.fa"
    fasta.write_text(">chr1\n" + "GC" * 5000 + "AT" * 10000 + "\n")
    return snap.genome.Genome(
        fasta=fasta, annotation=gtf, chrom_sizes={"chr1": 30000}
    )

def _peaks_at(summits, half_width=250):
    return pl.DataFrame({
        "chrom": ["chr1"] * len(summits),
        "start": [s - half_width for s in summits],
        "end": [s + half_width + 1 for s in summits],
        "peak": [half_width] * len(summits),
        "p_value": [10.0] * len(summits),
    })

def test_read_gene_annotation_reads_genes_exons_and_tss(tmp_path):
    genome = _annotation_genome(tmp_path)
    genes, exons, tss = sa.read_gene_annotation(str(genome.annotation))
    # 0-based and half-open, where the GTF is 1-based and inclusive.
    assert sorted(zip(genes["gene_name"], genes["start"], genes["end"])) == [
        ("AAA", 1000, 5000), ("BBB", 20000, 25000)
    ]
    assert exons.height == 3
    # A transcript's start is its left end going forward, its right end going back.
    assert sorted(zip(tss["name"], tss["position"])) == [("AAA", 1000), ("BBB", 24999)]

@pytest.mark.parametrize("summit,peak_type,nearest,gc", [
    # The promoter of AAA runs to 1000 + 100, so this summit is in it even
    # though it is also in an exon: promoter wins, as in ArchR.
    (1100, "Promoter", "AAA", 1.0),
    (1500, "Intronic", "AAA", 1.0),      # in the gene, past the promoter, no exon
    (4900, "Exonic", "AAA", 1.0),        # the gene's far exon
    (10000, "Distal", "AAA", None),      # outside both genes
    (24000, "Intronic", "BBB", 0.0),     # in BBB, outside its promoter and exon
    (24950, "Promoter", "BBB", 0.0),     # BBB's promoter runs back from 24999
])
def test_annotate_peaks_labels_the_summit(tmp_path, summit, peak_type, nearest, gc):
    genome = _annotation_genome(tmp_path)
    out = snap.tl.annotate_peaks(_peaks_at([summit]), genome)
    row = out.row(0, named=True)
    assert row["peak_type"] == peak_type
    assert row["nearest_gene"] == nearest
    if gc is not None:
        assert row["gc"] == pytest.approx(gc)

def test_annotate_peaks_measures_to_the_nearest_gene_and_tss(tmp_path):
    genome = _annotation_genome(tmp_path)
    out = snap.tl.annotate_peaks(_peaks_at([10000, 24000]), genome)
    # AAA starts at 1000 and BBB's TSS is 24999, so 10000 is nearer AAA. BBB
    # runs backwards, so its start is its right end: the summit at 24000 is 999
    # from it, not the 4000 its left end would give. ArchR's
    # `resize(genes, 1, "start")` is strand-aware in the same way.
    assert list(out["dist_to_gene_start"]) == [9000, 999]
    assert list(out["nearest_tss"]) == ["AAA", "BBB"]
    assert list(out["dist_to_tss"]) == [9000, 999]

def test_annotate_peaks_takes_a_dict_and_gives_one_back(tmp_path):
    genome = _annotation_genome(tmp_path)
    out = snap.tl.annotate_peaks(
        {"G1": _peaks_at([1100]), "G2": _peaks_at([24000])}, genome
    )
    assert sorted(out) == ["G1", "G2"]
    assert out["G1"].row(0, named=True)["peak_type"] == "Promoter"
    assert out["G2"].row(0, named=True)["peak_type"] == "Intronic"

def test_annotate_peaks_warns_about_a_chromosome_the_annotation_lacks(tmp_path, caplog):
    genome = _annotation_genome(tmp_path)
    peaks = _peaks_at([1100]).with_columns(pl.Series("chrom", ["chr9"]))
    with caplog.at_level("WARNING"):
        out = snap.tl.annotate_peaks(peaks, genome)
    assert "no genes on chr9" in caplog.text
    assert out.row(0, named=True)["peak_type"] == "Distal"
    # Null, not "" and not -1: there is nothing to measure to.
    assert out.row(0, named=True)["nearest_gene"] is None
    assert out.row(0, named=True)["dist_to_gene_start"] is None

def test_annotate_peaks_runs_on_a_reproducible_peak_set(tmp_path):
    """The two functions have to compose: real columns, real coordinates."""
    data = _reproducible_fragments(tmp_path)
    peaks = snap.tl.reproducible_peaks(
        data, reproducibility=2, inplace=False, n_jobs=1, tempdir=str(tmp_path)
    )
    genome = snap.genome.Genome(
        fasta=tmp_path / "big.fa",
        annotation=tmp_path / "anno.gtf",
        chrom_sizes={"chr1": 10_000_000},
    )
    (tmp_path / "big.fa").write_text(">chr1\n" + "ACGT" * 1_000_000 + "\n")
    (tmp_path / "anno.gtf").write_text(
        'chr1\tt\ttranscript\t999001\t1001000\t.\t+\t.\tgene_id "G"; gene_name "HIT"; transcript_id "T";\n'
        'chr1\tt\texon\t999001\t1001000\t.\t+\t.\tgene_id "G"; gene_name "HIT"; transcript_id "T";\n'
    )
    out = snap.tl.annotate_peaks(peaks, genome)
    for table in out.values():
        assert set(table["peak_type"]) <= {"Promoter", "Exonic", "Intronic", "Distal"}
        assert all(0.0 <= g <= 1.0 for g in table["gc"])
        # The peak at the 1 Mb locus sits inside the gene; the one at 2 Mb does not.
        kinds = dict(zip(table["start"], table["peak_type"]))
        near, far = sorted(kinds)
        assert kinds[near] == "Exonic" and kinds[far] == "Distal"

_ARCHR_PEAKS = Path(__file__).parent / "data" / "archr_reference" / "peaks"
_ARCHR_ANNO = Path(__file__).parent / "data" / "archr_reference" / "annotation"

@pytest.mark.skipif(
    not (_ARCHR_PEAKS / "replicate_summits.tsv").exists(),
    reason="the ArchR reference export is not present",
)
def test_reproducible_peaks_reproduces_archrs_peak_set():
    """ArchR's own summits must give ArchR's own peaks, exactly.

    Feeding ArchR's exported per-replicate summits through the fork's method
    takes MACS out of the comparison: what is left is the two overlap passes,
    the quantiles and the reproducibility filter. ArchR ran this on its hg19
    test data (`tests/data/archr_reference/PROVENANCE.md`).
    """
    from snapatac2.tools._reproducible_peaks import resolve_replicate_peaks

    summits = pl.read_csv(_ARCHR_PEAKS / "replicate_summits.tsv", separator="\t")
    expected = pl.read_csv(_ARCHR_PEAKS / "group_peaks.tsv", separator="\t")
    chrom_sizes = dict(
        pl.read_csv(_ARCHR_ANNO / "chrom_sizes.tsv", separator="\t").iter_rows()
    )

    for group in sorted(set(expected["group"])):
        called = {}
        for name in sorted(set(summits["replicate"])):
            if not name.startswith(group + "."):
                continue
            rows = summits.filter(pl.col("replicate") == name)
            called[name] = rows.with_columns(
                pl.col("start").cast(pl.UInt64),
                (pl.col("start") + 1).cast(pl.UInt64).alias("end"),
                pl.lit(0).cast(pl.UInt64).alias("peak"),
                pl.col("score").alias("p_value"),
            )
        assert len(called) == 2, group
        peaks = resolve_replicate_peaks(
            called, half_width=250, reproducibility=2, chrom_sizes=chrom_sizes,
            group=group,
        )
        theirs = expected.filter(pl.col("group") == group)
        assert set(zip(peaks["chrom"], peaks["start"])) == set(
            zip(theirs["chrom"], theirs["start"])
        ), group
        assert peaks.height == theirs.height, group

@pytest.mark.skipif(
    not (_ARCHR_ANNO / "genes.tsv").exists(),
    reason="the ArchR reference export is not present",
)
def test_annotate_peaks_reproduces_archrs_annotation():
    """ArchR's peaks and its own gene tables must give ArchR's own labels.

    GC is left out: it needs the hg19 sequence, which is too large to keep in
    the repository. Checked by hand against real chr5 and chr11 on
    22 Dec 2026 — 3,274 of 3,274 peaks agreed to ArchR's four decimals.
    """
    from snapatac2.tools._annotate_peaks import _annotate

    expected = pl.read_csv(_ARCHR_PEAKS / "group_peaks.tsv", separator="\t")
    genes = pl.read_csv(_ARCHR_ANNO / "genes.tsv", separator="\t").rename(
        {"symbol": "gene_name"}
    )
    exons = pl.read_csv(_ARCHR_ANNO / "exons.tsv", separator="\t")
    tss = pl.read_csv(_ARCHR_ANNO / "tss.tsv", separator="\t").rename(
        {"start": "position", "tx_name": "name"}
    )
    peaks = expected.select(
        pl.col("chrom"),
        pl.col("start").cast(pl.UInt64),
        pl.col("end").cast(pl.UInt64),
        pl.lit(250).cast(pl.UInt64).alias("peak"),
    )
    out = _annotate(peaks, genes, exons, tss, None, 2000, 100)

    assert list(out["peak_type"]) == list(expected["peakType"])
    assert list(out["nearest_tss"]) == list(expected["nearestTSS"])
    # GenomicRanges counts the positions *between* two ranges, so ArchR's
    # distance is this one minus 1 wherever the summit is not on the feature.
    for mine, theirs in (
        ("dist_to_gene_start", "distToGeneStart"),
        ("dist_to_tss", "distToTSS"),
    ):
        gap = np.abs(
            np.asarray(out[mine], dtype=np.int64)
            - np.asarray(expected[theirs], dtype=np.int64)
        )
        assert gap.max() <= 1, mine
    # One peak sits 1 bp from two genes that share a start, ANKHD1 and
    # ANKHD1-EIF4EBP3, and the tie goes the other way. Everything else matches.
    same = np.asarray(out["nearest_gene"]) == np.asarray(expected["nearestGene"])
    assert same.sum() >= expected.height - 1

# --- Fixes from the review of the merged ArchR work, 22 Dec 2026 ---

def test_read_gene_annotation_has_a_public_name(tmp_path):
    """The changelog advertises it, so it must exist outside the private module."""
    gtf = tmp_path / "a.gtf"
    gtf.write_text(
        'chr1\tt\ttranscript\t1001\t5000\t.\t+\t.\tgene_id "G1"; gene_name "AAA";\n'
    )
    assert hasattr(snap, "read_gene_annotation")
    genes, _, _ = snap.read_gene_annotation(str(gtf))
    assert list(genes["gene_name"]) == ["AAA"]

def test_merge_peaks_marks_every_group_that_held_a_peak():
    """Both `rank_by` paths have to agree on the group columns.

    The Rust path marks every group with a peak overlapping the survivor. If
    the other path marked only the group whose row won the contest, then
    `merged.filter(pl.col("B"))` would quietly drop peaks B called.
    """
    def narrow(summits, scores):
        return _peaks_at(summits).with_columns(
            pl.col("start").cast(pl.UInt64),
            pl.col("end").cast(pl.UInt64),
            pl.col("peak").cast(pl.UInt64),
            pl.Series("name", [f"p{i}" for i in range(len(summits))]),
            pl.Series("score", [100] * len(summits), dtype=pl.UInt16),
            pl.Series("strand", ["."] * len(summits)),
            pl.Series("signal_value", [1.0] * len(summits)),
            pl.Series("q_value", scores),
        )

    shared, only_b = 5_000, 50_000
    groups = {"A": narrow([shared], [9.0]), "B": narrow([shared + 20, only_b], [8.0, 7.0])}
    sizes = {"chr1": 100_000}
    for rank_by in ("p_value", "q_value"):
        merged = snap.tl.merge_peaks(groups, sizes, rank_by=rank_by)
        rows = {
            row["Peaks"]: (row["A"], row["B"])
            for row in merged.iter_rows(named=True)
        }
        assert len(rows) == 2, rank_by
        held = sorted(rows.values())
        # The shared locus is held by both; the B-only locus by B alone.
        assert held == [(False, True), (True, True)], (rank_by, rows)

def test_overlapping_replicates_fill_min_cells():
    """A replicate asked for `min_cells` cells must hold that many.

    ArchR draws them with replacement and collapses the duplicates, so a group
    of 45 asked for two replicates of 40 came out with 23 and 27.
    """
    from snapatac2.tools._pseudobulk import _overlapping_replicates

    reps = _overlapping_replicates(
        np.arange(45), min_cells=40, min_replicates=2, sample_ratio=0.8,
        allow_resampling=True, group="G", rng=np.random.default_rng(0),
    )
    assert [m.size for _, _, m in reps] == [40, 40]
    # Independent draws from the same 45 cells, so they still differ.
    assert set(reps[0][2]) != set(reps[1][2])

def test_overlapping_replicates_give_one_replicate_when_cells_run_short():
    """At or below `min_cells` every draw is the whole group, so one will do."""
    from snapatac2.tools._pseudobulk import _overlapping_replicates

    reps = _overlapping_replicates(
        np.arange(30), min_cells=40, min_replicates=2, sample_ratio=0.8,
        allow_resampling=True, group="G", rng=np.random.default_rng(0),
    )
    assert len(reps) == 1
    assert list(reps[0][2]) == list(range(30))

def test_annotate_peaks_leaves_the_distance_null_where_it_cannot_measure(tmp_path):
    """Not -1, which reads as 1 bp from the gene and passes a `< 2000` filter."""
    genome = _annotation_genome(tmp_path)
    peaks = _peaks_at([2000]).with_columns(
        pl.Series("chrom", ["chr9"])  # no genes there
    )
    out = snap.tl.annotate_peaks(peaks, genome)
    assert out["dist_to_gene_start"][0] is None
    assert out["dist_to_tss"][0] is None
    assert out["nearest_gene"][0] is None
    assert out["peak_type"][0] == "Distal"

def test_resolve_replicate_peaks_keeps_the_summit_at_the_chromosome_edge():
    """`start + peak` must still name the summit once the start is clamped."""
    from snapatac2.tools._reproducible_peaks import resolve_replicate_peaks

    summit = 100
    called = {
        name: _peaks_at([summit], half_width=0).with_columns(
            pl.col("start").cast(pl.UInt64),
            pl.col("end").cast(pl.UInt64),
            pl.col("peak").cast(pl.UInt64),
        )
        for name in ("R1", "R2")
    }
    peaks = resolve_replicate_peaks(called, half_width=250, reproducibility=2)
    assert peaks.height == 1
    assert int(peaks["start"][0]) == 0
    assert int(peaks["start"][0]) + int(peaks["peak"][0]) == summit

def test_distinct_cells_counts_a_shared_cell_once():
    """ArchR's cap is on the group's distinct cells, not the sum of replicates."""
    from snapatac2.tools._reproducible_peaks import _distinct_cells

    # Three cells; replicate 0 holds cells 0 and 1, replicate 1 holds 1 and 2.
    membership = ss.csc_matrix(
        np.array([[1, 0], [1, 1], [0, 1]], dtype=np.float64)
    )
    assert _distinct_cells(membership, [0]) == 2
    assert _distinct_cells(membership, [0, 1]) == 3  # not 4
    assert _distinct_cells(membership, []) == 0

def test_reproducible_peaks_caps_on_the_groups_distinct_cells(tmp_path):
    """The cap follows the distinct count, so a shared cell does not raise it."""
    from snapatac2.tools._reproducible_peaks import _distinct_cells

    data = _reproducible_fragments(tmp_path, n_cells=30)
    snap.tl.pseudobulk(
        data, groupby="group", min_cells=50, min_replicates=2, max_cells=1000,
    )
    membership = data.obsm["pseudobulk"]
    groups = list(data.uns["pseudobulk"]["group"])
    columns = [j for j, g in enumerate(groups) if g == "G1"]
    distinct = _distinct_cells(membership, columns)
    summed = sum(int(membership[:, [j]].getnnz()) for j in columns)
    assert summed > distinct, "the fixture no longer overlaps its replicates"

    # Chosen so the cap is 2 on the summed count and 1 on the distinct one.
    peaks_per_cell = 2 / summed
    out = snap.tl.reproducible_peaks(
        data, groupby="group", min_cells=5, peaks_per_cell=peaks_per_cell,
        n_jobs=1, exclude_chroms=("chrM",), inplace=False,
    )
    assert int(distinct * peaks_per_cell) == 1
    assert out["G1"].height == 1

def test_nonoverlapping_peak_indices_drops_a_nan_rank():
    """A NaN rank compares equal to every other, so it must lose outright."""
    peaks = pl.DataFrame({
        "chrom": ["chr1", "chr1"],
        "start": pl.Series([1000, 1100], dtype=pl.UInt64),
        "end": pl.Series([1501, 1601], dtype=pl.UInt64),
        "peak": pl.Series([250, 250], dtype=pl.UInt64),
        "rank": [float("nan"), 5.0],
    })
    assert sa.nonoverlapping_peak_indices(peaks, 250, "rank") == [1]

def test_read_gene_annotation_reports_a_missing_file(tmp_path):
    """A typo in the path must raise, not abort the interpreter."""
    with pytest.raises(Exception, match="no such annotation file"):
        snap.read_gene_annotation(str(tmp_path / "nope.gtf"))

def test_read_gene_annotation_reads_an_mrna_feature(tmp_path):
    """Ensembl's GFF3 calls a protein-coding transcript `mRNA`, not `transcript`."""
    gff = tmp_path / "ensembl.gff3"
    gff.write_text(
        "chr1\te\tmRNA\t1001\t5000\t.\t+\t.\tgene_id=G1;gene_name=AAA\n"
        "chr1\te\texon\t1001\t1200\t.\t+\t.\tgene_id=G1;gene_name=AAA\n"
    )
    genes, exons, tss = snap.read_gene_annotation(str(gff))
    assert list(genes["gene_name"]) == ["AAA"]
    assert exons.height == 1
    assert list(tss["position"]) == [1000]

def test_read_gene_annotation_keeps_one_gene_id_per_chromosome(tmp_path):
    """A gene id on two sequences is two genes, not one spanning both."""
    gtf = tmp_path / "dup.gtf"
    gtf.write_text(
        'chr1\tt\ttranscript\t1001\t2000\t.\t+\t.\tgene_id "G1"; gene_name "AAA";\n'
        'chr2\tt\ttranscript\t90001\t91000\t.\t+\t.\tgene_id "G1"; gene_name "AAA";\n'
    )
    genes, _, _ = snap.read_gene_annotation(str(gtf))
    assert genes.height == 2
    spans = sorted(
        (c, int(s), int(e))
        for c, s, e in zip(genes["chrom"], genes["start"], genes["end"])
    )
    assert spans == [("chr1", 1000, 2000), ("chr2", 90000, 91000)]

def test_merge_peaks_reports_a_column_it_needs(tmp_path):
    """A peak table missing a narrowPeak column must raise, not panic."""
    peaks = {"A": pl.DataFrame({
        "chrom": ["chr1"],
        "start": pl.Series([1000], dtype=pl.UInt64),
        "end": pl.Series([1501], dtype=pl.UInt64),
        "peak": pl.Series([250], dtype=pl.UInt64),
        "p_value": [5.0],
    })}
    with pytest.raises(Exception, match="name"):
        snap.tl.merge_peaks(peaks, {"chr1": 100_000})
