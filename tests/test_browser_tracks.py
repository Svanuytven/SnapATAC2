"""Tests of `pl.browser_tracks` and the pieces under it.

Every number on a browser track comes from `_track_values`, so most of these
check it against an independent count of insertions from the fragment file.
The figure tests need Matplotlib, which is not a dependency, and skip without
it. The ArchR tests need ArchR's `PBSmall.tsv.gz`, which is GPL and so is not in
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
    _pack_rows,
    _parse_region,
    _track_values,
)

REFERENCE = Path(__file__).parent / "data" / "archr_reference"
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


def _total(rows, barcodes):
    """A group's insertions over the whole genome, the CPM denominator."""
    barcodes = set(barcodes)
    return 2.0 * sum(b in barcodes for *_, b in rows)


def _members(adata, labels, group):
    names = np.asarray(adata.obs_names, dtype=object)
    return list(names[labels == group])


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
        rows = rows_one + rows_two
    else:
        adata, rows = _data(tmp_path, file=tmp_path / "d.h5ad" if kind == "backed" else None)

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


@pytest.mark.parametrize("backed", [False, True])
def test_browser_tracks_draws_what_track_values_computed(tmp_path, backed):
    pytest.importorskip("matplotlib")
    adata, _ = _data(tmp_path, file=tmp_path / "d.h5ad" if backed else None)
    peaks = pl.DataFrame({"chrom": ["chr1", "chr1"], "start": [1500, 2900], "end": [1700, 3100]})
    out = tmp_path / "tracks.pdf"
    fig = snap.pl.browser_tracks(
        adata, "chr1:1000-4000", groupby="grp", peaks=peaks,
        genes=_annotation_tables(), highlight=["chr1:2000-2200", (3500, 3600)],
        out_file=out,
    )
    assert out.read_bytes()[:4] == b"%PDF"
    axes = fig.axes
    assert len(axes) == 3 + 1 + 1  # A, B, C, the peak row, the genes
    assert axes[0].get_title(loc="left") == "chr1:1000-4000"

    labels = _group_labels(adata, "grp")
    values, _ = _track_values(adata, "chr1", 1000, 4000, labels, ["A", "B", "C"])
    y0, y1 = _axis_top(values, 0.999)
    for ax, row in zip(axes[:3], values):
        assert ax.get_ylim() == pytest.approx((y0, y1))
        drawn = ax.collections[0].get_paths()[0].vertices[:, 1]
        assert np.all(np.isin(np.round(row, 6), np.round(drawn, 6)))
        assert drawn.max() == pytest.approx(row.max())
    # One peak row with two peaks in view, plus the two highlights every panel
    # carries; both genes of chr1 drawn by name (the arrows are empty texts).
    assert len(axes[3].patches) == 2 + 2
    names = {t.get_text() for t in axes[4].texts} - {""}
    assert names == {"FWD", "REV"}
    if backed:
        adata.close()


def test_browser_tracks_finds_a_genes_window(tmp_path):
    pytest.importorskip("matplotlib")
    adata, _ = _data(tmp_path)
    fig = snap.pl.browser_tracks(adata, gene="rev", upstream=1000, downstream=500,
                                 groupby="grp", groups=["B", "A"], peaks=None,
                                 genes=_annotation_tables())
    # REV is on the minus strand, 0-based [2600, 3900), so its TSS is 3899.
    assert fig.axes[0].get_title(loc="left") == "chr1:2899-4400"
    assert [t.get_text() for t in fig.axes[0].texts if t.get_text() in ("A", "B")] == ["B"]
    assert len(fig.axes) == 2 + 1  # B, A and the genes; no peak row


def test_browser_tracks_draws_stored_peaks_per_group(tmp_path):
    pytest.importorskip("matplotlib")
    adata, _ = _data(tmp_path)
    adata.uns["reproducible_peaks"] = {
        "A": pl.DataFrame({"chrom": ["chr1"], "start": [1500], "end": [1700]}).to_pandas(),
        "B": pl.DataFrame({"chrom": ["chr1"], "start": [2500], "end": [2700]}).to_pandas(),
    }
    fig = snap.pl.browser_tracks(adata, "chr1:1000-4000", groupby="grp")
    peak_axis = fig.axes[3]
    assert [t.get_text() for t in peak_axis.get_yticklabels()] == ["A", "B"]
    assert len(peak_axis.patches) == 2


def test_browser_tracks_draws_no_peak_row_on_a_backed_object_without_peaks(tmp_path):
    """A backed uns raises RuntimeError, not KeyError, for a key it lacks."""
    pytest.importorskip("matplotlib")
    adata, _ = _data(tmp_path, file=tmp_path / "d.h5ad")
    fig = snap.pl.browser_tracks(adata, "chr1:1000-4000", groupby="grp")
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
