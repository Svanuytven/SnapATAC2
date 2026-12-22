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
