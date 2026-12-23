"""Tests of `pl.browser_tracks` and the pieces under it.

Every number on a browser track comes from `_track_values`, tiles for ArchR's
look, or from `_window_values` on top of it, a sliding window for Signac's, so
most of these check those against an independent count of insertions from the
fragment file. The figure tests need Matplotlib, which is not a dependency, and
skip without it. The ArchR tests need ArchR's `PBSmall.tsv.gz`, which is GPL and so is not in
this repository; set `ARCHR_PBSMALL` to its path, or keep an ArchR checkout
beside this one.
"""
import hashlib
import logging
import os
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import snapatac2 as snap
import snapatac2._snapatac2 as sa
from snapatac2.plotting._browser import (
    _axis_top,
    _cell_draw,
    _gene_region,
    _group_labels,
    _hue_pal,
    _pack_rows,
    _parse_region,
    _read_genes,
    _signif,
    _track_values,
    _window_values,
)

REFERENCE = Path(__file__).parent / "data" / "archr_reference"
HUE_PAL = Path(__file__).parent / "data" / "ggplot2_hue_pal.txt"
CHROM_SIZES = {"chr1": 10_000, "chr2": 10_000}


# ---------------------------------------------------------------------------
# Synthetic data and an independent count
# ---------------------------------------------------------------------------


def _write_fragments(path: Path, n_cells=12, n_frags=40, seed=0, prefix="CELL"):
    """Random fragments, mostly on chr1, no two identical within a cell."""
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(n_cells):
        barcode = f"{prefix}{c:02d}"
        seen = set()
        while len(seen) < n_frags:
            chrom = "chr1" if rng.random() < 0.8 else "chr2"
            start = int(rng.integers(500, 4000))
            seen.add((chrom, start, start + int(rng.integers(20, 400))))
        rows += [(chrom, s, e, barcode) for chrom, s, e in sorted(seen)]
    path.write_text("".join(f"{c}\t{s}\t{e}\t{b}\t1\n" for c, s, e, b in rows))
    return rows


def _import(path: Path, file=None):
    return snap.pp.import_fragments(
        str(path),
        chrom_sizes=CHROM_SIZES,
        file=str(file) if file is not None else None,
        min_num_fragments=0,
        sorted_by_barcode=False,
    )


def _group_of(barcode: str) -> str:
    """Three groups of unequal size: A gets half the cells, B and C a quarter."""
    i = int(barcode[-2:])
    return "A" if i % 2 == 0 else ("B" if i % 4 == 1 else "C")


def _data(tmp_path, file=None, seed=0, prefix="CELL"):
    rows = _write_fragments(tmp_path / f"{prefix}{seed}.tsv", seed=seed, prefix=prefix)
    adata = _import(tmp_path / f"{prefix}{seed}.tsv", file=file)
    adata.obs["grp"] = [_group_of(b) for b in adata.obs_names]
    return adata, rows


def _count(rows, barcodes, chrom, start, end, bin_size):
    """Tn5 insertions per bin, both ends of each fragment, counted directly."""
    barcodes = set(barcodes)
    counts = np.zeros(-(-(end - start) // bin_size))
    for c, s, e, b in rows:
        if c != chrom or b not in barcodes:
            continue
        for pos in (s, e - 1):
            if start <= pos < end:
                counts[(pos - start) // bin_size] += 1
    return counts


def _window_count(rows, barcodes, chrom, start, end, window):
    """Insertions in the window centred on each base, as Signac's `roll_sum`.

    RcppRoll's `align = "center"` reaches `(n - 1) // 2` bases left of a base
    and `n // 2` right of it (`getLeftOffset` and `getRightOffset` in
    `src/RcppRoll.cpp`), so 49 and 50 for Signac's window of 100. Positions
    before the chromosome start count nothing, as there are none.
    """
    left, right = (window - 1) // 2, window // 2
    per_base = _count(rows, barcodes, chrom, start - left, end + right, 1)
    return np.lib.stride_tricks.sliding_window_view(per_base, window).sum(axis=1)


def _thinned(sums, x0, max_points):
    """Each stretch's centre and largest value, the plain way: the region is cut
    into at most `max_points` stretches of equal length, the last cut short."""
    width = sums.shape[1]
    step = max(1, -(-width // max_points))
    lo = np.arange(0, width, step)
    hi = np.minimum(lo + step, width)
    return x0 + (lo + hi) / 2, np.array([[r[a:b].max() for a, b in zip(lo, hi)] for r in sums])


def _total(rows, barcodes):
    """A group's insertions over the whole genome, the CPM denominator."""
    barcodes = set(barcodes)
    return 2.0 * sum(b in barcodes for *_, b in rows)


def _members(adata, labels, group):
    names = np.asarray(adata.obs_names, dtype=object)
    return list(names[labels == group])


def _backend(tmp_path, kind):
    """The synthetic data as in-memory AnnData, backed AnnData or AnnDataSet."""
    if kind == "dataset":
        one, rows_one = _data(tmp_path, file=tmp_path / "one.h5ad", seed=0, prefix="ONE")
        two, rows_two = _data(tmp_path, file=tmp_path / "two.h5ad", seed=1, prefix="TWO")
        one.close()
        two.close()
        adata = snap.AnnDataSet(
            adatas=[("one", str(tmp_path / "one.h5ad")), ("two", str(tmp_path / "two.h5ad"))],
            filename=str(tmp_path / "set.h5ads"),
        )
        adata.obs["grp"] = [_group_of(b) for b in adata.obs_names]
        return adata, rows_one + rows_two
    return _data(tmp_path, file=tmp_path / "d.h5ad" if kind == "backed" else None)


# ---------------------------------------------------------------------------
# Rust plumbing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("region,message", [
    ("nonsense", "could not read"),
    ("chr1:1000", "could not read"),
    ("chr1:2000-1000", "empty"),
    ("chr1:1000-1000", "empty"),
])
def test_get_coverage_reports_a_malformed_region(tmp_path, region, message):
    """It used to unwrap the parse, which aborted the whole Python session."""
    adata, _ = _data(tmp_path)
    labels = list(_group_labels(adata, "grp"))
    with pytest.raises(RuntimeError, match=message):
        sa.get_coverage(adata, region, labels, 100, None)


def test_get_coverage_reads_signacs_region_form(tmp_path):
    """`chr1-1000-2000` is how Signac writes a region, and bed_utils reads it."""
    adata, _ = _data(tmp_path)
    labels = list(_group_labels(adata, "grp"))
    dash = sa.get_coverage(adata, "chr1-1000-2000", labels, 100, None)
    colon = sa.get_coverage(adata, "chr1:1000-2000", labels, 100, None)
    assert {g: list(v) for g, v in dash.items()} == {g: list(v) for g, v in colon.items()}


def _tss_annotation(path: Path):
    """Two one-base transcripts: chr1:1000 on the plus strand, chr1:3000 on minus.

    GTF is 1-based, so 0-based position p is written as p + 1.
    """
    path.write_text(
        'chr1\tt\ttranscript\t1001\t1500\t.\t+\t.\tgene_id "g1"; transcript_id "t1";\n'
        'chr1\tt\ttranscript\t2501\t3001\t.\t-\t.\tgene_id "g2"; transcript_id "t2";\n'
    )
    return path


def test_tsse_counts_insertions_within_50_bp_of_each_tss(tmp_path):
    """ArchR's ReadsInTSS: insertions in the 101 bp centred on each TSS.

    `.fastTSSEnrichment` (`R/CreateArrow.R`, lines 851-916) resizes each TSS to
    101 bp and counts both ends of every fragment in it, whatever the strand.
    The TSSs are at 0-based 1000 (plus) and 3000 (minus, the transcript's end).
    """
    # Insertions at TSS - 50 and TSS + 50 are in the window; - 51 and + 51 are not.
    frags = {
        "CELL00": [(950, 1300), (1051, 1400)],   # 950 in, 1299 out; 1051 out, 1399 out
        "CELL01": [(949, 1051)],                 # 949 out; 1050 in
        "CELL02": [(2950, 3051), (2800, 3001)],  # 2950 in, 3050 in; 2800 out, 3000 in
        "CELL03": [(2949, 3052)],                # 2949 out, 3051 out
    }
    expected = {"CELL00": 1, "CELL01": 1, "CELL02": 3, "CELL03": 0}
    path = tmp_path / "tss_frags.tsv"
    path.write_text("".join(
        f"chr1\t{s}\t{e}\t{bc}\t1\n" for bc, fs in frags.items() for s, e in fs
    ))
    adata = _import(path)
    snap.metrics.tsse(adata, str(_tss_annotation(tmp_path / "tss.gtf")), exclude_chroms=None)
    got = dict(zip(adata.obs_names, np.asarray(adata.obs["n_tss_insertions"])))
    assert got == expected
    assert adata.obs["n_tss_insertions"].dtype == np.int64


def test_read_coverage_totals_sums_a_stored_track(tmp_path):
    """A track's total is its insertions: the CPM denominator of stored tracks."""
    adata, rows = _data(tmp_path)
    snap.tl.pseudobulk(adata, groupby="grp", sample_key=None, min_cells=2)
    files = snap.ex.pseudobulk_coverage(adata, groupby="grp", out_dir=str(tmp_path / "t"))
    labels = _group_labels(adata, "grp")
    totals = sa.read_coverage_totals([str(files[g]) for g in "ABC"])
    assert totals == [_total(rows, _members(adata, labels, g)) for g in "ABC"]


def test_read_coverage_totals_reports_a_missing_file(tmp_path):
    with pytest.raises(RuntimeError, match="could not open"):
        sa.read_coverage_totals([str(tmp_path / "nope.bw")])


def test_read_gene_annotation_names_the_gene_of_each_exon(tmp_path):
    """The gene panel draws each gene's exons, so an exon must name its gene.

    A gene with no `gene_name` falls back to its id, in both tables alike.
    """
    gtf = tmp_path / "genes.gtf"
    gtf.write_text(
        'chr1\tt\ttranscript\t101\t900\t.\t+\t.\tgene_id "G1"; gene_name "ONE"; transcript_id "a";\n'
        'chr1\tt\texon\t101\t200\t.\t+\t.\tgene_id "G1"; gene_name "ONE"; transcript_id "a";\n'
        'chr1\tt\texon\t801\t900\t.\t+\t.\tgene_id "G1"; gene_name "ONE"; transcript_id "a";\n'
        'chr1\tt\ttranscript\t2001\t2500\t.\t-\t.\tgene_id "G2"; transcript_id "b";\n'
        'chr1\tt\texon\t2001\t2500\t.\t-\t.\tgene_id "G2"; transcript_id "b";\n'
    )
    genes, exons, _ = snap.read_gene_annotation(str(gtf))
    assert exons.columns == ["chrom", "start", "end", "gene_name"]
    assert exons.sort("start").rows() == [
        ("chr1", 100, 200, "ONE"), ("chr1", 800, 900, "ONE"), ("chr1", 2000, 2500, "G2"),
    ]
    assert set(genes["gene_name"]) == set(exons["gene_name"])


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("region", [
    "chr1:1000-2000", "chr1-1000-2000", "chr1:1,000-2,000", " chr1:1000-2000 ",
    ("chr1", 1000, 2000), ["chr1", "1000", "2000"],
])
def test_parse_region_reads_every_form(region):
    assert _parse_region(region) == ("chr1", 1000, 2000)


@pytest.mark.parametrize("region,message", [
    ("nonsense", "Could not read"),
    ("chr1:1000", "Could not read"),
    ("chr1:2000-1000", "empty"),
    ("chr1:1000-1000", "empty"),
    (("chr1", -5, 10), "empty"),
])
def test_parse_region_rejects_a_malformed_region(region, message):
    with pytest.raises(ValueError, match=message):
        _parse_region(region)


def test_gene_region_is_archrs_window():
    """ArchR's own CD3E and MS4A1 windows, from its gene annotation.

    `plotBrowserTrack` resizes the gene to its TSS, sets the strand to `*` and
    extends by `upstream` and `downstream` (`R/ArchRBrowser.R`), so the window
    is [TSS - 50 kb, TSS + 50 kb], 100,001 bp.
    """
    genes = pl.read_csv(REFERENCE / "annotation" / "genes.tsv", separator="\t")
    genes = genes.rename({"symbol": "gene_name"})
    regions = pl.read_csv(REFERENCE / "tracks" / "regions.tsv", separator="\t")
    for row in regions.iter_rows(named=True):
        assert _gene_region(genes, row["region"], 50_000, 50_000) == (
            row["chrom"], row["start"], row["end"]
        )


def test_gene_region_starts_a_minus_strand_gene_at_its_end():
    """A minus-strand gene's TSS is its last base; the window stays genomic.

    In ArchR, `resize(gene, 1, "start")` on a minus-strand gene keeps its end,
    1-based 2000, and `extendGR` with strand `*` then extends left by
    `upstream`: 1-based [1900, 2050], 0-based [1899, 2050).
    """
    genes = pl.DataFrame({
        "chrom": ["chr1"], "start": [1000], "end": [2000], "strand": ["-"],
        "gene_name": ["REV"],
    })
    assert _gene_region(genes, "rev", 100, 50) == ("chr1", 1899, 2050)
    with pytest.raises(ValueError, match="no gene named"):
        _gene_region(genes, "FWD", 100, 50)


def test_pack_rows_never_overlaps():
    rng = np.random.default_rng(1)
    lefts = rng.integers(0, 10_000, 200).astype(float)
    rights = lefts + rng.integers(10, 2_000, 200)
    gap = 50.0
    rows = _pack_rows(lefts, rights, gap)
    for r in np.unique(rows):
        idx = np.flatnonzero(rows == r)
        idx = idx[np.argsort(lefts[idx])]
        assert np.all(lefts[idx][1:] > rights[idx][:-1] + gap)
    # Greedy packing never uses more rows than the deepest pile-up needs.
    depth = max(np.sum((lefts <= x) & (rights + gap >= x)) for x in lefts)
    assert rows.max() + 1 <= depth


def test_axis_top_is_a_quantile_of_the_bins_with_signal():
    values = np.array([[0, 0, 1, 2, 3], [0, 10, 0, 0, 100]], dtype=float)
    signal = np.array([1, 2, 3, 10, 100], dtype=float)
    assert _axis_top(values, 0.5) == (0.0, float(np.quantile(signal, 0.5)))
    assert _axis_top(values, 1) == (0.0, 100.0)
    assert _axis_top(values, None) == (0.0, 100.0)
    assert _axis_top(values, (0, 7)) == (0.0, 7.0)
    assert _axis_top(np.zeros((2, 3)), 0.999) == (0.0, 1.0)
    for bad in (0, 1.5, (5, 1)):
        with pytest.raises(ValueError):
            _axis_top(values, bad)


def test_signif_writes_three_digits_without_an_exponent():
    """The range in a track's title, as R's `signif` and `as.character` give it."""
    got = [_signif(v) for v in (39573.2, 389.91, 3.456, 0.001234, 0.0, 2.5, 123456789)]
    assert got == ["39600", "390", "3.46", "0.00123", "0", "2.5", "123000000"]


def test_cell_draw_is_seeded_and_independent_of_other_groups():
    cells = np.arange(100)
    a = _cell_draw(7, "A", cells, 10)
    assert a.size == 10 and np.unique(a).size == 10
    assert np.array_equal(a, _cell_draw(7, "A", cells, 10))
    # Another group, or another seed, draws other cells.
    assert not np.array_equal(a, _cell_draw(7, "B", cells, 10))
    assert not np.array_equal(a, _cell_draw(8, "A", cells, 10))
    # A group no larger than max_cells keeps every cell.
    assert np.array_equal(_cell_draw(7, "A", cells[:5], 10), cells[:5])


# ---------------------------------------------------------------------------
# Track values
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["memory", "backed", "dataset"])
def test_track_values_equal_a_count_of_insertions(tmp_path, kind):
    """Raw and CPM values per group, against a count from the fragment file."""
    adata, rows = _backend(tmp_path, kind)
    labels = _group_labels(adata, "grp")
    show = ["C", "A", "B"]
    for chrom, start, end, bin_size in [("chr1", 1000, 3000, 100), ("chr2", 600, 1550, 37)]:
        raw, edges = _track_values(adata, chrom, start, end, labels, show,
                                   bin_size=bin_size, normalize=None)
        cpm, _ = _track_values(adata, chrom, start, end, labels, show,
                               bin_size=bin_size, normalize="cpm")
        assert edges[0] == start and edges[-1] == end
        assert np.all(np.diff(edges)[:-1] == bin_size)
        for i, g in enumerate(show):
            members = _members(adata, labels, g)
            expected = _count(rows, members, chrom, start, end, bin_size)
            np.testing.assert_array_equal(raw[i], expected)
            np.testing.assert_allclose(cpm[i], expected / _total(rows, members) * 1e6)
    if kind != "memory":
        adata.close()


def test_track_values_leave_out_cells_with_no_group(tmp_path):
    adata, rows = _data(tmp_path)
    labels = np.array([g if g != "C" else None for g in adata.obs["grp"]], dtype=object)
    raw, _ = _track_values(adata, "chr1", 1000, 3000, _group_labels(adata, labels),
                           ["A", "B"], normalize=None)
    for i, g in enumerate("AB"):
        np.testing.assert_array_equal(
            raw[i], _count(rows, _members(adata, labels, g), "chr1", 1000, 3000, 100)
        )


def test_track_values_from_stored_tracks_equal_the_fragments(tmp_path):
    """The stored tracks answer with the counts the fragments give, CPM included."""
    adata, rows = _data(tmp_path)
    snap.tl.pseudobulk(adata, groupby="grp", sample_key=None, min_cells=2)
    tracks = snap.ex.pseudobulk_coverage(adata, groupby="grp", out_dir=str(tmp_path / "t"))
    labels = _group_labels(adata, "grp")
    show = ["A", "B", "C"]
    for normalize in (None, "cpm"):
        stored, _ = _track_values(adata, "chr1", 1000, 3000, labels, show,
                                  tracks=tracks, normalize=normalize)
        counted, _ = _track_values(adata, "chr1", 1000, 3000, labels, show,
                                   normalize=normalize)
        np.testing.assert_allclose(stored, counted)
    raw, _ = _track_values(adata, "chr1", 1000, 3000, labels, show, tracks=tracks,
                           normalize=None)
    for i, g in enumerate(show):
        np.testing.assert_array_equal(
            raw[i], _count(rows, _members(adata, labels, g), "chr1", 1000, 3000, 100)
        )


def test_track_values_scale_by_tss_insertions_as_archr(tmp_path):
    """normalize='tss' is 10^4 / the group's summed TSS insertions."""
    adata, _ = _data(tmp_path)
    n_tss = np.arange(adata.n_obs, dtype=np.int64) * 3 + 1
    adata.obs["n_tss_insertions"] = n_tss
    labels = _group_labels(adata, "grp")
    show = ["A", "B", "C"]
    raw, _ = _track_values(adata, "chr1", 1000, 3000, labels, show, normalize=None)
    tss, _ = _track_values(adata, "chr1", 1000, 3000, labels, show, normalize="tss")
    for i, g in enumerate(show):
        np.testing.assert_allclose(tss[i], raw[i] * 1e4 / n_tss[labels == g].sum())


def test_track_values_take_an_anndatasets_tss_insertions_from_its_members(tmp_path):
    """`metrics.tsse` runs on each AnnData, so the dataset reads their column."""
    paths = []
    for seed, prefix in [(0, "ONE"), (1, "TWO")]:
        part, _ = _data(tmp_path, file=tmp_path / f"{prefix}.h5ad", seed=seed, prefix=prefix)
        part.obs["n_tss_insertions"] = np.arange(part.n_obs, dtype=np.int64) + seed * 100
        part.close()
        paths.append((prefix, str(tmp_path / f"{prefix}.h5ad")))
    data = snap.AnnDataSet(adatas=paths, filename=str(tmp_path / "set.h5ads"))
    data.obs["grp"] = [_group_of(b) for b in data.obs_names]
    labels = _group_labels(data, "grp")
    n_tss = np.concatenate([np.arange(12), np.arange(12) + 100]).astype(float)
    raw, _ = _track_values(data, "chr1", 1000, 3000, labels, ["A"], normalize=None)
    tss, _ = _track_values(data, "chr1", 1000, 3000, labels, ["A"], normalize="tss")
    np.testing.assert_allclose(tss[0], raw[0] * 1e4 / n_tss[labels == "A"].sum())
    data.close()


def test_track_values_max_cells_is_seeded_and_scaled_by_the_cells_drawn(tmp_path):
    """The same seed draws the same cells, whatever other groups are shown, and
    each group is normalized by the cells it drew, as ArchR's factors are."""
    adata, rows = _data(tmp_path)
    adata.obs["n_tss_insertions"] = np.arange(adata.n_obs, dtype=np.int64) + 5
    labels = _group_labels(adata, "grp")
    names = np.asarray(adata.obs_names, dtype=object)
    n_tss = np.asarray(adata.obs["n_tss_insertions"], dtype=float)

    kwargs = dict(max_cells=3, seed=11)
    raw, _ = _track_values(adata, "chr1", 1000, 3000, labels, ["A", "B"], normalize=None, **kwargs)
    again, _ = _track_values(adata, "chr1", 1000, 3000, labels, ["A", "B"], normalize=None, **kwargs)
    alone, _ = _track_values(adata, "chr1", 1000, 3000, labels, ["B"], normalize=None, **kwargs)
    np.testing.assert_array_equal(raw, again)
    np.testing.assert_array_equal(raw[1], alone[0])

    cpm, _ = _track_values(adata, "chr1", 1000, 3000, labels, ["A", "B"], normalize="cpm", **kwargs)
    tss, _ = _track_values(adata, "chr1", 1000, 3000, labels, ["A", "B"], normalize="tss", **kwargs)
    for i, g in enumerate("AB"):
        drawn = _cell_draw(11, g, np.flatnonzero(labels == g), 3)
        assert drawn.size == 3
        expected = _count(rows, names[drawn], "chr1", 1000, 3000, 100)
        np.testing.assert_array_equal(raw[i], expected)
        np.testing.assert_allclose(cpm[i], expected / _total(rows, names[drawn]) * 1e6)
        np.testing.assert_allclose(tss[i], expected * 1e4 / n_tss[drawn].sum())

    # Some seed draws other cells for group A.
    others = [_track_values(adata, "chr1", 1000, 3000, labels, ["A"], normalize=None,
                            max_cells=3, seed=s)[0] for s in range(12, 20)]
    assert any(not np.array_equal(o[0], raw[0]) for o in others)


def test_track_values_reject_what_they_cannot_honour(tmp_path):
    adata, _ = _data(tmp_path)
    labels = _group_labels(adata, "grp")
    snap.tl.pseudobulk(adata, groupby="grp", sample_key=None, min_cells=2)
    tracks = snap.ex.pseudobulk_coverage(adata, groupby="grp", out_dir=str(tmp_path / "t"))
    region = ("chr1", 1000, 3000, labels, ["A"])
    with pytest.raises(ValueError, match="max_cells needs the fragments"):
        _track_values(adata, *region, tracks=tracks, max_cells=3)
    with pytest.raises(ValueError, match="no track for D"):
        _track_values(adata, "chr1", 1000, 3000, labels, ["A", "D"], tracks=tracks)
    with pytest.raises(ValueError, match="snap.metrics.tsse"):
        _track_values(adata, *region, normalize="tss")
    with pytest.raises(ValueError, match="bin_size"):
        _track_values(adata, *region, bin_size=0)
    with pytest.raises(ValueError, match="normalize"):
        _track_values(adata, *region, normalize="rpkm")
    with pytest.raises(ValueError, match="max_cells"):
        _track_values(adata, *region, max_cells=0)
    with pytest.raises(KeyError, match="not a column"):
        _group_labels(adata, "nope")


# ---------------------------------------------------------------------------
# Signac's sliding window
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["memory", "backed", "dataset"])
def test_window_values_equal_a_windowed_count_of_insertions(tmp_path, kind):
    """Each base's insertions within the centred window, raw and CPM.

    `max_points` is the region's width, so nothing is thinned and each value
    is drawn at the middle of its base.
    """
    adata, rows = _backend(tmp_path, kind)
    labels = _group_labels(adata, "grp")
    show = ["C", "A", "B"]
    for chrom, start, end, window in [
        ("chr1", 1000, 3000, 100), ("chr2", 600, 1550, 37), ("chr1", 2000, 2300, 1),
    ]:
        x, raw = _window_values(adata, chrom, start, end, labels, show, window=window,
                                max_points=end - start, normalize=None)
        _, cpm = _window_values(adata, chrom, start, end, labels, show, window=window,
                                max_points=end - start, normalize="cpm")
        np.testing.assert_array_equal(x, np.arange(start, end) + 0.5)
        for i, g in enumerate(show):
            members = _members(adata, labels, g)
            expected = _window_count(rows, members, chrom, start, end, window)
            assert expected.sum() > 0
            np.testing.assert_array_equal(raw[i], expected)
            np.testing.assert_allclose(cpm[i], expected / _total(rows, members) * 1e6)
    if kind != "memory":
        adata.close()


def test_window_values_reach_both_ends_of_a_chromosome(tmp_path):
    """A window is read past the region, but nothing comes from before base 0
    or after the chromosome's last base, and the reads there do not fail."""
    frags = {
        "CELL00": [(0, 30), (5, 60), (70, 200), (9900, 9990)],
        "CELL01": [(2, 90), (10, 150), (9960, 9999)],
    }
    rows = [("chr1", s, e, bc) for bc, fs in frags.items() for s, e in fs]
    path = tmp_path / "ends.tsv"
    path.write_text("".join(f"{c}\t{s}\t{e}\t{b}\t1\n" for c, s, e, b in rows))
    adata = _import(path)
    adata.obs["grp"] = [_group_of(b) for b in adata.obs_names]
    labels = _group_labels(adata, "grp")
    for start, end, window in [(0, 150, 37), (20, 150, 100), (9900, 10_000, 100)]:
        x, raw = _window_values(adata, "chr1", start, end, labels, ["A", "B"],
                                window=window, normalize=None)
        assert x.size == end - start
        for i, g in enumerate("AB"):
            expected = _window_count(rows, _members(adata, labels, g), "chr1", start, end, window)
            assert expected.sum() > 0
            np.testing.assert_array_equal(raw[i], expected)


def test_window_values_from_stored_tracks_equal_the_fragments(tmp_path):
    """Stored 1 bp tracks give each base the insertions the fragments give."""
    adata, rows = _data(tmp_path)
    snap.tl.pseudobulk(adata, groupby="grp", sample_key=None, min_cells=2)
    tracks = snap.ex.pseudobulk_coverage(adata, groupby="grp", out_dir=str(tmp_path / "t"))
    labels = _group_labels(adata, "grp")
    show = ["A", "B", "C"]
    for normalize in (None, "cpm"):
        x, stored = _window_values(adata, "chr1", 1000, 3000, labels, show, window=100,
                                   tracks=tracks, normalize=normalize)
        _, counted = _window_values(adata, "chr1", 1000, 3000, labels, show, window=100,
                                    normalize=normalize)
        np.testing.assert_allclose(stored, counted)
    _, raw = _window_values(adata, "chr1", 1000, 3000, labels, show, window=100,
                            tracks=tracks, normalize=None)
    for i, g in enumerate(show):
        np.testing.assert_array_equal(
            raw[i], _window_count(rows, _members(adata, labels, g), "chr1", 1000, 3000, 100)
        )


def test_window_values_reject_an_empty_window(tmp_path):
    adata, _ = _data(tmp_path)
    labels = _group_labels(adata, "grp")
    with pytest.raises(ValueError, match="bin_size must be at least 1"):
        _window_values(adata, "chr1", 1000, 3000, labels, ["A"], window=0)


@pytest.mark.parametrize("stored", [False, True])
def test_window_values_keep_the_maximum_of_each_stretch(tmp_path, stored):
    """Signac draws 3,000 random positions, which can miss a 1 bp peak. The
    largest window sum of each stretch cannot: every peak survives at full
    height. Rust thins the sums; this checks it against every base's sum,
    from the fragments and from stored tracks, with stretches that divide the
    region evenly and a last one cut short."""
    adata, rows = _data(tmp_path)
    labels = _group_labels(adata, "grp")
    show = ["A", "B", "C"]
    tracks = None
    if stored:
        snap.tl.pseudobulk(adata, groupby="grp", sample_key=None, min_cells=2)
        tracks = snap.ex.pseudobulk_coverage(adata, groupby="grp", out_dir=str(tmp_path / "t"))
    start, end = 500, 4100
    every_base = np.array([
        _window_count(rows, _members(adata, labels, g), "chr1", start, end, 100) for g in show
    ])
    for max_points in (7, 100, 1200, 3599, 3600, 10_000):
        x, kept = _window_values(adata, "chr1", start, end, labels, show, window=100,
                                 max_points=max_points, tracks=tracks, normalize=None)
        expected_x, expected = _thinned(every_base, start, max_points)
        np.testing.assert_array_equal(x, expected_x)
        np.testing.assert_array_equal(kept, expected)
        assert kept.max() == every_base.max()


def test_window_values_cost_the_insertions_not_the_width(tmp_path):
    """A region 50 Mb wide, far past the 10 kb chromosome, is summed from the
    insertions near it. The whole-base arrays this used to build would take
    about 6 GB here; now it is the 4,000 points drawn."""
    adata, rows = _data(tmp_path)
    labels = _group_labels(adata, "grp")
    show = ["A", "B", "C"]
    snap.tl.pseudobulk(adata, groupby="grp", sample_key=None, min_cells=2)
    tracks = snap.ex.pseudobulk_coverage(adata, groupby="grp", out_dir=str(tmp_path / "t"))
    every_base = np.array([
        _window_count(rows, _members(adata, labels, g), "chr1", 0, 10_000, 100) for g in show
    ])
    for source in (None, tracks):
        x, kept = _window_values(adata, "chr1", 0, 50_000_000, labels, show, window=100,
                                 tracks=source, normalize=None)
        assert kept.shape == (3, 4000) and x[0] == 6250  # stretches of 12,500 bases
        # The first stretch holds the whole chromosome and its tallest window;
        # past it there is nothing.
        np.testing.assert_array_equal(kept[:, 0], every_base.max(axis=1))
        assert not kept[:, 1:].any()


def test_hue_pal_is_ggplot2s_default_palette():
    """Signac's colours, `scales::hue_pal()(n)`, hex code for hex code.

    The reference holds R's own output for n = 1 to 60, 1,830 colours, written
    by R 4.5.3 with scales 1.4.0 and farver 2.1.2:
    `Rscript -e 'for (n in 1:60) cat(scales::hue_pal()(n), "\\n")'`.
    """
    palettes = [line.split() for line in HUE_PAL.read_text().splitlines()]
    assert [len(p) for p in palettes] == list(range(1, 61))
    for n, palette in enumerate(palettes, 1):
        assert _hue_pal(n) == palette


# ---------------------------------------------------------------------------
# The figure
# ---------------------------------------------------------------------------


def _annotation_tables():
    genes = pl.DataFrame({
        "chrom": ["chr1", "chr1", "chr2"], "start": [1200, 2600, 100],
        "end": [2000, 3900, 900], "strand": ["+", "-", "+"],
        "gene_name": ["FWD", "REV", "ELSEWHERE"], "gene_id": ["g1", "g2", "g3"],
    })
    exons = pl.DataFrame({
        "chrom": ["chr1"] * 4, "start": [1200, 1800, 2600, 3700],
        "end": [1300, 2000, 2700, 3900], "gene_name": ["FWD", "FWD", "REV", "REV"],
    })
    return genes, exons


_PEAKS = pl.DataFrame({"chrom": ["chr1", "chr1"], "start": [1500, 2900], "end": [1700, 3100]})
_HIGHLIGHT = ["chr1:2000-2200", (3500, 3600)]


def _hex(colour):
    from matplotlib.colors import to_hex

    return to_hex(colour).upper()


@pytest.mark.parametrize("kind", ["memory", "backed", "dataset"])
def test_signac_style_draws_what_window_values_computed(tmp_path, kind):
    """The default: a sliding window in Signac's panels and colours, genes above peaks."""
    pytest.importorskip("matplotlib")
    adata, _ = _backend(tmp_path, kind)
    out = tmp_path / "tracks.pdf"
    fig = snap.pl.browser_tracks(
        adata, "chr1:1000-4000", groupby="grp", peaks=_PEAKS,
        genes=_annotation_tables(), highlight=_HIGHLIGHT, out_file=out,
    )
    assert out.read_bytes()[:4] == b"%PDF"
    axes = fig.axes
    assert len(axes) == 3 + 1 + 1  # A, B, C, then the genes, then the peaks
    coverage, gene_axis, peak_axis = axes[:3], axes[3], axes[4]
    # The coverage panels touch, as `facet_wrap` with `panel.spacing.y = 0`
    # draws them, and each group is named in a strip on its left.
    for upper, lower in zip(coverage, coverage[1:]):
        assert upper.get_position().y0 == pytest.approx(lower.get_position().y1)
    assert [[t.get_text() for t in ax.texts] for ax in coverage] == [["A"], ["B"], ["C"]]
    assert axes[-1].get_xlabel() == "chr1 position (Mb)"

    labels = _group_labels(adata, "grp")
    x, values = _window_values(adata, "chr1", 1000, 4000, labels, ["A", "B", "C"], window=100)
    y0, y1 = _axis_top(values, 0.999)
    titles = [t.get_text() for t in fig.texts]
    assert f"Insertions per million\n(range 0 - {_signif(y1)})" in titles
    assert {"Genes", "Peaks"} <= set(titles)
    for ax, row, colour in zip(coverage, values, _hue_pal(3)):
        # ggplot2 pads the axis by 5% at each end; its breaks stay inside.
        assert ax.get_ylim() == pytest.approx((y0 - 0.05 * y1, 1.05 * y1))
        assert ax.get_yticks().min() >= 0 and ax.get_yticks().max() <= y1
        area = ax.collections[0]
        assert _hex(area.get_facecolor()[0]) == colour
        drawn = {(round(a, 3), round(b, 6)) for a, b in area.get_paths()[0].vertices}
        assert all((round(a, 3), round(b, 6)) in drawn for a, b in zip(x, row))
        assert max(b for _, b in drawn) == pytest.approx(row.max())

    # Genes: exons, bodies, then an open arrowhead every 3,000 / 50 = 60 bp
    # and one at the end of each body, pointing the way the gene is read, in
    # Signac's strand colours. Each head is drawn arm, tip, arm.
    assert {t.get_text() for t in gene_axis.texts} == {"FWD", "REV"}
    exons, bodies, heads = gene_axis.collections
    assert sorted(tuple(s[:, 0]) for s in bodies.get_segments()) == [(1200, 2000), (2600, 3900)]
    assert sorted(tuple(s[:, 0]) for s in exons.get_segments()) == [
        (1200, 1300), (1800, 2000), (2600, 2700), (3700, 3900),
    ]
    strand = [_hex(c) for c in heads.get_colors()]
    plus = [s for s, c in zip(heads.get_segments(), strand) if c == "#00008B"]
    minus = [s for s, c in zip(heads.get_segments(), strand) if c == "#006400"]
    assert len(plus) == 14 + 1 and len(minus) == 22 + 1
    assert all(s[0, 0] < s[1, 0] > s[2, 0] and 1200 < s[1, 0] <= 2000 for s in plus)
    assert all(s[0, 0] > s[1, 0] < s[2, 0] and 2600 <= s[1, 0] < 3900 for s in minus)
    assert max(s[1, 0] for s in plus) == 2000 and min(s[1, 0] for s in minus) == 2600

    # One peak set, drawn dimgrey as `PeakPlot` does.
    (peak_lines,) = peak_axis.collections
    assert [_hex(c) for c in peak_lines.get_colors()] == ["#696969"]
    assert [tuple(s[:, 0]) for s in peak_lines.get_segments()] == [(1500, 1700), (2900, 3100)]
    # Both highlights shade the coverage, grey at alpha 0.2, as in Signac.
    for ax in coverage:
        assert len(ax.patches) == 2
        assert all(p.get_alpha() == 0.2 for p in ax.patches)
    assert not gene_axis.patches and not peak_axis.patches
    if kind != "memory":
        adata.close()


def test_palette_keeps_a_groups_colour_when_others_are_left_out(tmp_path):
    """ggplot2's palette is taken over every group, as Signac's `CoverageTrack`."""
    pytest.importorskip("matplotlib")
    adata, _ = _data(tmp_path)
    fig = snap.pl.browser_tracks(adata, "chr1:1000-4000", groupby="grp", groups=["C", "B"],
                                 peaks=None)
    colours = [_hex(ax.collections[0].get_facecolor()[0]) for ax in fig.axes]
    assert colours == ["#619CFF", "#00BA38"]  # C and B of hue_pal()(3)


def test_signac_style_thins_a_wide_region_without_losing_its_peak(tmp_path):
    """A region wider than 4,000 bp is drawn from each stretch's maximum."""
    pytest.importorskip("matplotlib")
    adata, _ = _data(tmp_path)
    fig = snap.pl.browser_tracks(adata, "chr1:0-9000", groupby="grp", peaks=None, ylim=None)
    labels = _group_labels(adata, "grp")
    _, full = _window_values(adata, "chr1", 0, 9000, labels, ["A", "B", "C"], window=100,
                             max_points=9000)
    for ax, row in zip(fig.axes, full):
        drawn = ax.collections[0].get_paths()[0].vertices
        assert len({round(a, 3) for a, _ in drawn}) <= 4000 + 2
        assert drawn[:, 1].max() == pytest.approx(row.max())
        # With ylim=None the shared range stops at the tallest base of any
        # group, and the axis 5% above it.
        assert ax.get_ylim()[1] == pytest.approx(1.05 * full.max())


@pytest.mark.parametrize("backed", [False, True])
def test_archr_style_draws_its_tiles_in_signacs_layout(tmp_path, backed):
    """ArchR's tiles, each value flat across its tile, in the same panels."""
    pytest.importorskip("matplotlib")
    adata, _ = _data(tmp_path, file=tmp_path / "d.h5ad" if backed else None)
    out = tmp_path / "tracks.pdf"
    fig = snap.pl.browser_tracks(
        adata, "chr1:1000-4000", groupby="grp", peaks=_PEAKS,
        genes=_annotation_tables(), highlight=_HIGHLIGHT, style="archr", out_file=out,
    )
    assert out.read_bytes()[:4] == b"%PDF"
    axes = fig.axes
    assert len(axes) == 3 + 1 + 1  # A, B, C, then the genes, then the peaks
    assert [[t.get_text() for t in ax.texts] for ax in axes[:3]] == [["A"], ["B"], ["C"]]

    labels = _group_labels(adata, "grp")
    values, edges = _track_values(adata, "chr1", 1000, 4000, labels, ["A", "B", "C"])
    y0, y1 = _axis_top(values, 0.999)
    assert f"Insertions per million\n(range 0 - {_signif(y1)})" in [t.get_text() for t in fig.texts]
    for ax, row, colour in zip(axes[:3], values, _hue_pal(3)):
        assert ax.get_ylim() == pytest.approx((y0 - 0.05 * y1, 1.05 * y1))
        area = ax.collections[0]
        assert _hex(area.get_facecolor()[0]) == colour
        drawn = {(round(a, 3), round(b, 6)) for a, b in area.get_paths()[0].vertices}
        for left, right, value in zip(edges[:-1], edges[1:], row):
            assert (left, round(value, 6)) in drawn and (right, round(value, 6)) in drawn
    if backed:
        adata.close()


def test_both_styles_draw_the_same_genes_peaks_and_axes(tmp_path):
    """Only the coverage differs between the styles: every panel sits in the
    same place, and genes, peaks, titles and the x axis are drawn alike."""
    pytest.importorskip("matplotlib")
    adata, _ = _data(tmp_path)
    figs = [snap.pl.browser_tracks(adata, "chr1:1000-4000", groupby="grp", peaks=_PEAKS,
                                   genes=_annotation_tables(), highlight=_HIGHLIGHT,
                                   style=style) for style in ("signac", "archr")]
    signac, archr = figs
    assert signac.get_size_inches() == pytest.approx(archr.get_size_inches())
    assert len(signac.axes) == len(archr.axes) == 5
    for a, b in zip(signac.axes, archr.axes):
        assert a.get_position().bounds == pytest.approx(b.get_position().bounds)
        assert a.get_xlim() == b.get_xlim()
        assert [t.get_text() for t in a.texts] == [t.get_text() for t in b.texts]
        assert len(a.patches) == len(b.patches)
    for a, b in zip(signac.axes[3:], archr.axes[3:]):  # genes and peaks
        for ca, cb in zip(a.collections, b.collections, strict=True):
            assert len(ca.get_segments()) == len(cb.get_segments())
            for sa, sb in zip(ca.get_segments(), cb.get_segments()):
                np.testing.assert_allclose(sa, sb)
            np.testing.assert_array_equal(ca.get_colors(), cb.get_colors())
    # The titles differ only in the range, which each style's sums set.
    first_lines = [[t.get_text().split("\n")[0] for t in f.texts] for f in figs]
    assert first_lines[0] == first_lines[1] == ["Insertions per million", "Genes", "Peaks"]
    assert signac.axes[-1].get_xlabel() == archr.axes[-1].get_xlabel() == "chr1 position (Mb)"
    assert list(signac.axes[-1].get_xticks()) == list(archr.axes[-1].get_xticks())


def test_gene_panel_draws_only_a_genes_own_exons(tmp_path):
    """GENCODE gives one name to more than one gene, sometimes close together.
    Exons are matched by name, so each row keeps to its own gene's span."""
    pytest.importorskip("matplotlib")
    adata, _ = _data(tmp_path)
    # The two overlap, so they are drawn on two rows.
    genes = pl.DataFrame({
        "chrom": ["chr1", "chr1"], "start": [1200, 2600], "end": [2700, 3900],
        "strand": ["+", "+"], "gene_name": ["U6", "U6"], "gene_id": ["g1", "g2"],
    })
    exons = pl.DataFrame({
        "chrom": ["chr1"] * 4, "start": [1200, 2400, 2800, 3700],
        "end": [1300, 2500, 2900, 3900], "gene_name": ["U6"] * 4,
    })
    fig = snap.pl.browser_tracks(adata, "chr1:1000-4000", groupby="grp", peaks=None,
                                 genes=(genes, exons))
    exon_lines, bodies, _ = fig.axes[3].collections
    rows = {round(s[0, 1]): (s[0, 0], s[1, 0]) for s in bodies.get_segments()}
    assert sorted(rows.values()) == [(1200, 2700), (2600, 3900)]
    drawn = sorted((s[0, 0], s[1, 0], round(s[0, 1])) for s in exon_lines.get_segments())
    # Each exon once, on the row of the gene that holds it.
    assert [(a, b) for a, b, _ in drawn] == [(1200, 1300), (2400, 2500), (2800, 2900), (3700, 3900)]
    for a, b, row in drawn:
        left, right = rows[row]
        assert left <= a and b <= right


def test_coverage_panel_grows_past_ten_groups(tmp_path):
    """Thirty groups get the room ten do, rather than strips that overlap."""
    pytest.importorskip("matplotlib")
    path = tmp_path / "many.tsv"
    _write_fragments(path, n_cells=40)
    adata = _import(path)
    facet_pt = {}
    for n in (3, 10, 30):
        labels = [f"C{int(b[-2:]) % n}" for b in adata.obs_names]
        fig = snap.pl.browser_tracks(adata, "chr1:1000-4000", groupby=labels, peaks=None)
        assert len(fig.axes) == n
        facet_pt[n] = fig.axes[0].get_position().height * fig.get_figheight() * 72
        if n <= 10:
            assert tuple(fig.get_size_inches()) == pytest.approx((7, 4.3))
    assert facet_pt[3] > facet_pt[10] > 24
    assert facet_pt[30] == pytest.approx(facet_pt[10], abs=2)


def test_browser_tracks_take_numbers_for_groups(tmp_path):
    """Labels are drawn as text, so groups and palette keys may be numbers."""
    pytest.importorskip("matplotlib")
    adata, _ = _data(tmp_path)
    numbers = [int(b[-2:]) % 3 for b in adata.obs_names]
    fig = snap.pl.browser_tracks(adata, "chr1:1000-4000", groupby=numbers, groups=[2, 0],
                                 palette={0: "red", 2: "blue"}, peaks=None)
    assert [ax.texts[0].get_text() for ax in fig.axes] == ["2", "0"]
    assert [_hex(ax.collections[0].get_facecolor()[0]) for ax in fig.axes] == [
        "#0000FF", "#FF0000",
    ]


def test_read_genes_parses_a_file_once_until_it_changes(tmp_path):
    """GENCODE's hg38 annotation takes seconds to parse, so it is kept between
    figures, and read again once the file is edited."""
    gtf = tmp_path / "genes.gtf"
    line = 'chr1\tt\t{}\t101\t900\t.\t+\t.\tgene_id "G1"; gene_name "{}"; transcript_id "a";\n'
    gtf.write_text(line.format("transcript", "ONE") + line.format("exon", "ONE"))
    first = _read_genes(gtf)
    assert _read_genes(str(gtf))[0] is first[0]
    gtf.write_text(line.format("transcript", "OTHER") + line.format("exon", "OTHER"))
    assert list(_read_genes(gtf)[0]["gene_name"]) == ["OTHER"]


def test_browser_tracks_finds_a_genes_window(tmp_path):
    pytest.importorskip("matplotlib")
    adata, _ = _data(tmp_path)
    fig = snap.pl.browser_tracks(adata, gene="rev", upstream=1000, downstream=500,
                                 groupby="grp", groups=["B", "A"], peaks=None,
                                 genes=_annotation_tables())
    # REV is on the minus strand, 0-based [2600, 3900), so its TSS is 3899.
    assert fig.axes[0].get_xlim() == (2899, 4400)
    assert len(fig.axes) == 2 + 1  # B, A and the genes; no peak row
    assert [ax.texts[0].get_text() for ax in fig.axes[:2]] == ["B", "A"]


def test_browser_tracks_draws_stored_peaks_per_group(tmp_path):
    pytest.importorskip("matplotlib")
    adata, _ = _data(tmp_path)
    adata.uns["reproducible_peaks"] = {
        "A": pl.DataFrame({"chrom": ["chr1"], "start": [1500], "end": [1700]}).to_pandas(),
        "B": pl.DataFrame({"chrom": ["chr1"], "start": [2500], "end": [2700]}).to_pandas(),
    }
    fig = snap.pl.browser_tracks(adata, "chr1:1000-4000", groupby="grp")
    peak_axis = fig.axes[3]
    # A row per group, the first on top, named in the strip column and drawn
    # in the group's colour.
    assert [t.get_text() for t in peak_axis.texts] == ["A", "B"]
    assert [t.xy[1] for t in peak_axis.texts] == [1, 0]
    rows = peak_axis.collections
    assert [[tuple(s[:, 0]) for s in r.get_segments()] for r in rows] == [
        [(1500, 1700)], [(2500, 2700)],
    ]
    assert [_hex(r.get_colors()[0]) for r in rows] == _hue_pal(3)[:2]


@pytest.mark.parametrize("style", ["signac", "archr"])
def test_browser_tracks_draws_no_peak_row_on_a_backed_object_without_peaks(tmp_path, style):
    """A backed uns raises RuntimeError, not KeyError, for a key it lacks."""
    pytest.importorskip("matplotlib")
    adata, _ = _data(tmp_path, file=tmp_path / "d.h5ad")
    fig = snap.pl.browser_tracks(adata, "chr1:1000-4000", groupby="grp", style=style)
    assert len(fig.axes) == 3
    adata.close()


def test_browser_tracks_rejects_contradictory_arguments(tmp_path):
    pytest.importorskip("matplotlib")
    adata, _ = _data(tmp_path)
    with pytest.raises(ValueError, match="exactly one of region and gene"):
        snap.pl.browser_tracks(adata, groupby="grp")
    with pytest.raises(ValueError, match="exactly one of region and gene"):
        snap.pl.browser_tracks(adata, "chr1:1-100", gene="FWD", groupby="grp")
    with pytest.raises(ValueError, match="needs genes"):
        snap.pl.browser_tracks(adata, gene="FWD", groupby="grp")
    with pytest.raises(ValueError, match="no group D"):
        snap.pl.browser_tracks(adata, "chr1:1000-4000", groupby="grp", groups=["A", "D"])
    with pytest.raises(ValueError, match="empty"):
        snap.pl.browser_tracks(adata, "chr1:4000-1000", groupby="grp")
    with pytest.raises(ValueError, match="style must be 'signac' or 'archr'"):
        snap.pl.browser_tracks(adata, "chr1:1000-4000", groupby="grp", style="ggplot")


# ---------------------------------------------------------------------------
# ArchR's own numbers on its test data
# ---------------------------------------------------------------------------

_PBSMALL_MD5 = "e8cc59dcb92c079dbfd9774447eb2065"


def _pbsmall_path():
    candidates = [
        os.environ.get("ARCHR_PBSMALL"),
        Path(__file__).resolve().parents[2] / "ArchR" / "inst" / "testdata" / "PBSmall.tsv.gz",
    ]
    for path in candidates:
        if path and Path(path).is_file():
            if hashlib.md5(Path(path).read_bytes()).hexdigest() == _PBSMALL_MD5:
                return Path(path)
    return None


_needs_pbsmall = pytest.mark.skipif(
    _pbsmall_path() is None,
    reason="needs ArchR's PBSmall.tsv.gz (GPL, so not in this repository): set ARCHR_PBSMALL",
)


@pytest.fixture(scope="module")
def pbsmall(tmp_path_factory):
    """The 127 cells that pass ArchR's QC, with ArchR's TSSs run through tsse."""
    logging.disable(logging.WARNING)
    try:
        cells = pl.read_csv(REFERENCE / "cells.tsv", separator="\t")
        adata = snap.pp.import_fragments(
            str(_pbsmall_path()),
            chrom_sizes={"chr5": 180_915_260, "chr11": 135_006_516},
            min_num_fragments=0,
            sorted_by_barcode=False,
            whitelist=list(cells["barcode"]),
        )
        cell_type = dict(zip(cells["barcode"], cells["CellType"]))
        adata.obs["cell_type"] = [cell_type[b] for b in adata.obs_names]
        # ArchR's TSSs, 0-based single bases, written as GTF (1-based).
        tss = pl.read_csv(REFERENCE / "annotation" / "tss.tsv", separator="\t")
        gtf = tmp_path_factory.mktemp("pbsmall") / "tss.gtf"
        gtf.write_text("".join(
            f'{c}\tarchr\ttranscript\t{p + 1}\t{p + 1}\t.\t{s}\t.\t'
            f'gene_id "{t}"; transcript_id "{t}";\n'
            for c, p, s, t in zip(tss["chrom"], tss["start"], tss["strand"], tss["tx_name"])
        ))
        snap.metrics.tsse(adata, str(gtf), exclude_chroms=None)
    finally:
        logging.disable(logging.NOTSET)
    return adata, cells


@_needs_pbsmall
def test_tss_insertions_equal_archrs_reads_in_tss(pbsmall):
    adata, cells = pbsmall
    assert adata.n_obs == cells.height == 127
    ours = dict(zip(adata.obs_names, np.asarray(adata.obs["n_tss_insertions"])))
    theirs = dict(zip(cells["barcode"], cells["ReadsInTSS"]))
    assert ours == theirs


@_needs_pbsmall
def test_track_values_equal_archrs_insertions_and_scale(pbsmall):
    """Every 100 bp tile of ArchR's CD3E and MS4A1 tracks, for B, M and T.

    ArchR's tile t holds 1-based t..t+99, 0-based [t - 1, t + 99). Its plotted
    value counts cells with a fragment start in the tile (README, "ArchR
    behaviour kept in the files", item 3); `insertions_both_ends` is the same
    tile counted as this package counts, which is what is compared, and
    `scale` is ArchR's 10^4 / ReadsInTSS of the group.
    """
    adata, _ = pbsmall
    labels = _group_labels(adata, "cell_type")
    regions = pl.read_csv(REFERENCE / "tracks" / "regions.tsv", separator="\t")
    bins = pl.read_csv(REFERENCE / "tracks" / "bins.tsv", separator="\t")
    n_tiles = 0
    for region in regions.iter_rows(named=True):
        ref = bins.filter(pl.col("region") == region["region"])
        tiles = np.array(sorted(set(ref["tile"])))
        assert np.all(np.diff(tiles) == 100)
        groups = sorted(set(ref["group"]))
        raw, _ = _track_values(adata, region["chrom"], int(tiles[0]) - 1, int(tiles[-1]) + 99,
                               labels, groups, bin_size=100, normalize=None)
        tss, _ = _track_values(adata, region["chrom"], int(tiles[0]) - 1, int(tiles[-1]) + 99,
                               labels, groups, bin_size=100, normalize="tss")
        for i, g in enumerate(groups):
            mine = ref.filter(pl.col("group") == g).sort("tile")
            assert list(mine["tile"]) == list(tiles)
            np.testing.assert_array_equal(raw[i], mine["insertions_both_ends"].to_numpy())
            np.testing.assert_allclose(tss[i], raw[i] * mine["scale"][0], rtol=1e-12)
            n_tiles += tiles.size
        # T cells have no insertion near MS4A1, but no region is empty.
        assert raw.sum() > 0
    assert n_tiles == bins.height
