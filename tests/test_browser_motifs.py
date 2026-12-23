"""The motif row of `pl.browser_tracks` (checklist item 6).

The figure tests need Matplotlib, which is not a dependency, and skip without it.
"""
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest

import snapatac2 as snap
from snapatac2.plotting._browser import _MOTIF_LIGHT, _short_float

CHROM_SIZES = {"chr1": 10_000, "chr2": 10_000}
REGION = "chr1:1000-4000"


def _data(tmp_path, file=None):
    """Random fragments of 12 cells in three groups, mostly on chr1."""
    rng = np.random.default_rng(0)
    rows = []
    for c in range(12):
        seen = set()
        while len(seen) < 40:
            chrom = "chr1" if rng.random() < 0.8 else "chr2"
            start = int(rng.integers(500, 4000))
            seen.add((chrom, start, start + int(rng.integers(20, 400))))
        rows += [(chrom, s, e, f"CELL{c:02d}") for chrom, s, e in sorted(seen)]
    path = tmp_path / "fragments.tsv"
    path.write_text("".join(f"{c}\t{s}\t{e}\t{b}\t1\n" for c, s, e, b in rows))
    adata = snap.pp.import_fragments(
        str(path), chrom_sizes=CHROM_SIZES, file=None if file is None else str(file),
        min_num_fragments=0, sorted_by_barcode=False,
    )
    adata.obs["grp"] = ["ABAC"[int(b[-2:]) % 4] for b in adata.obs_names]
    return adata


def _positions(rows):
    return pl.DataFrame(
        rows, schema=["chrom", "start", "end", "strand", "score", "motif", "peak"], orient="row"
    )


def _motif_axis(fig):
    """The motif panel: the axis whose row names include the note's panel."""
    axes = [ax for ax in fig.axes if any(t.get_text().startswith("Sequence matches") for t in ax.texts)]
    assert len(axes) == 1
    return axes[0]


def _row_names(ax):
    return [t.get_text() for t in ax.texts if not t.get_text().startswith("Sequence matches")]


def _triangles(ax):
    """(centre, row, marker) of every triangle drawn, in drawing order."""
    out = []
    for coll in ax.collections:
        # A triangle marker's path starts at its tip: right of the centre for ">".
        marker = ">" if coll.get_paths()[0].vertices[0, 0] > 0 else "<"
        out += [(float(x), float(y), marker) for x, y in coll.get_offsets()]
    return out


def _sharp(name, site):
    rows = []
    for b in site:
        row = np.full(4, 0.01)
        row["ACGT".index(b)] = 0.97
        rows.append(row)
    return snap.PyDNAMotif(name, np.array(rows))


@pytest.mark.parametrize("style", ["signac", "archr"])
def test_motif_row_from_a_list(tmp_path, style):
    pytest.importorskip("matplotlib")
    adata = _data(tmp_path)
    table = _positions([
        ("chr1", 1200, 1210, "+", 5.0, "m1", 0),
        ("chr1", 1500, 1510, "-", 7.0, "m1", 0),
        ("chr1", 1500, 1510, "-", 7.0, "m1", 1),   # the same hit in an overlapping peak
        ("chr1", 2000, 2008, "+", 3.0, "m2", 1),
        ("chr1", 5000, 5010, "+", 9.0, "m1", 2),   # outside the region
        ("chr2", 1200, 1210, "+", 9.0, "m1", 3),   # another chromosome
        ("chr1", 1300, 1310, "+", 9.0, "m3", 0),   # a motif not asked for
    ])
    plain = snap.pl.browser_tracks(adata, REGION, groupby="grp", style=style)
    fig = snap.pl.browser_tracks(adata, REGION, groupby="grp", style=style,
                                 motif_hits=table, motifs=["m1", "m2"])
    assert len(fig.axes) == len(plain.axes) + 1
    ax = _motif_axis(fig)
    assert ax is fig.axes[-1]
    assert _row_names(ax) == ["m1", "m2"]
    # m1 on top, each hit once, at its centre, pointing along its strand.
    assert sorted(_triangles(ax)) == [(1205.0, 1.0, ">"), (1505.0, 1.0, "<"), (2004.0, 0.0, ">")]
    # Without a cut-off, a table shades each motif from its lowest to its highest score.
    shades = {tuple(c.get_offsets()[0]): c.get_facecolors()[0] for c in ax.collections}
    import matplotlib
    greys = matplotlib.colormaps["Greys"]
    np.testing.assert_allclose(shades[(1205.0, 1.0)], greys(_MOTIF_LIGHT))
    np.testing.assert_allclose(shades[(1505.0, 1.0)], greys(1.0))
    np.testing.assert_allclose(shades[(2004.0, 0.0)], greys(1.0))
    assert "Motifs" in [t.get_text() for t in fig.texts]
    note = [t.get_text() for t in ax.texts if t.get_text().startswith("Sequence")]
    assert note == ["Sequence matches"]
    assert ax.get_xlim() == (1000, 4000)


def test_motif_row_from_match_motifs(tmp_path):
    """End to end: planted sites found by tl.match_motifs, read back from its file."""
    pytest.importorskip("matplotlib")
    adata = _data(tmp_path)
    rng = np.random.default_rng(1)
    chroms = {c: list("".join(rng.choice(list("ACGT"), n))) for c, n in CHROM_SIZES.items()}
    chroms["chr1"][2000:2007] = "GATTACA"
    chroms["chr1"][3000:3007] = "TGTAATC"   # its reverse complement
    fasta = tmp_path / "genome.fa"
    fasta.write_text("".join(f">{c}\n{''.join(s)}\n" for c, s in chroms.items()))
    motif = _sharp("gattaca_1", "GATTACA")
    motif.name = "GATTACA"
    # The second peak overlaps the first, so the site at 2000 is listed twice.
    peaks = ["chr1:1500-2500", "chr1:1900-2600", "chr1:2800-3300"]
    hits = snap.tl.match_motifs(peaks, [motif], fasta, pvalue=1e-4, background="uniform",
                                positions_file=tmp_path / "hits.parquet")
    found = pl.read_parquet(tmp_path / "hits.parquet")
    assert found.filter(pl.col("start") == 2000).height == 2
    fig = snap.pl.browser_tracks(adata, REGION, groupby="grp", motif_hits=hits, motifs="GATTACA")
    ax = _motif_axis(fig)
    assert _row_names(ax) == ["GATTACA"]
    assert sorted(_triangles(ax)) == [(2003.5, 0.0, ">"), (3003.5, 0.0, "<")]
    # A perfect match scores the motif's best, so it is drawn black.
    import matplotlib
    for c in ax.collections:
        np.testing.assert_allclose(c.get_facecolors()[0], matplotlib.colormaps["Greys"](1.0))
    assert [t.get_text() for t in ax.texts][-1] == "Sequence matches, p < 1e-4"

    # The file's path draws the same row, named by id.
    again = snap.pl.browser_tracks(adata, REGION, groupby="grp",
                                   motif_hits=tmp_path / "hits.parquet", motifs=["gattaca_1"])
    assert sorted(_triangles(_motif_axis(again))) == sorted(_triangles(ax))
    assert _row_names(_motif_axis(again)) == ["gattaca_1"]

    # The result written and read back, backed, works too.
    hits.write(tmp_path / "hits.h5ad")
    backed = snap.read(tmp_path / "hits.h5ad")
    fig = snap.pl.browser_tracks(adata, REGION, groupby="grp", motif_hits=backed, motifs="GATTACA")
    assert sorted(_triangles(_motif_axis(fig))) == sorted(_triangles(ax))
    backed.close()


def test_motif_row_from_enrichment_results(tmp_path, caplog):
    pytest.importorskip("matplotlib")
    adata = _data(tmp_path)
    table = _positions(
        [("chr1", 1200 + 100 * i, 1210 + 100 * i, "+", 5.0, f"m{i}", 0) for i in range(1, 7)]
        + [
            ("chr1", 5000, 5010, "+", 9.0, "m0", 1),   # m0 only outside the region,
            ("chr2", 1200, 1210, "+", 9.0, "m0", 2),   # and on another chromosome
            ("chr1", 3995, 4015, "+", 9.0, "m7", 3),   # m7 overlaps it, centre outside
        ]
    )

    def result(rows):
        return pl.DataFrame(rows, schema=["id", "p-value", "adjusted p-value"], orient="row")

    enrichment = {
        # Smallest p first, at most three, adjusted p at most 0.05, among the motifs
        # with a hit in the region: m0 and m7 have none there, so they give way.
        "A": result([("m1", 1e-4, 0.02), ("m2", 1e-3, 0.04), ("m3", 1e-5, 0.01),
                     ("m4", 1e-2, 0.06), ("m6", 2e-3, 0.045), ("m0", 1e-9, 1e-7),
                     ("m7", 1e-8, 1e-6)]),
        # m1 again, merged into its row.
        "B": result([("m1", 1e-6, 0.001), ("m5", 1e-4, 0.03)]),
        # Not shown, so not drawn.
        "D": result([("m6", 1e-9, 1e-7)]),
    }
    fig = snap.pl.browser_tracks(adata, REGION, groupby="grp", groups=["A", "B"],
                                 motif_hits=table, motifs=enrichment)
    assert _row_names(_motif_axis(fig)) == ["m3", "m1", "m2", "m5"]
    # n_motifs per group: A brings m3, B m1; with 5, A brings all four of its own at
    # adjusted p <= 0.05 with a hit (m4's is 0.06), B adds m5.
    for n, rows in [(1, ["m3", "m1"]), (5, ["m3", "m1", "m2", "m6", "m5"])]:
        fig = snap.pl.browser_tracks(adata, REGION, groupby="grp", groups=["A", "B"],
                                     motif_hits=table, motifs=enrichment, n_motifs=n)
        assert _row_names(_motif_axis(fig)) == rows
    # One table, as for a peak set of one's own: ranked by itself, whatever is shown.
    for one in (enrichment["A"], enrichment["A"].to_pandas()):
        for n, rows in [(3, ["m3", "m1", "m2"]), (2, ["m3", "m1"])]:
            fig = snap.pl.browser_tracks(adata, REGION, groupby="grp", groups=["C"],
                                         motif_hits=table, motifs=one, n_motifs=n)
            assert _row_names(_motif_axis(fig)) == rows
    # Group C has no results; without any shown group, no row and a warning.
    with caplog.at_level(logging.WARNING):
        fig = snap.pl.browser_tracks(adata, REGION, groupby="grp", groups=["C"],
                                     motif_hits=table, motifs=enrichment)
    assert "none of the groups shown" in caplog.text
    assert not any(t.get_text() == "Motifs" for t in fig.texts)
    # A shown group whose enriched motifs have no hit in the region: no row, a warning.
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        fig = snap.pl.browser_tracks(adata, REGION, groupby="grp", groups=["A"], motif_hits=table,
                                     motifs={"A": result([("m0", 1e-9, 1e-7), ("m7", 1e-8, 1e-6)])})
    assert "has a hit in the region" in caplog.text
    assert not any(t.get_text() == "Motifs" for t in fig.texts)


def test_a_named_motif_without_a_hit_keeps_its_row(tmp_path):
    """As ArchR keeps the row of an empty feature set: a motif asked for by name is
    drawn, empty, where it has no hit, so figures of several regions share their rows."""
    pytest.importorskip("matplotlib")
    adata = _data(tmp_path)
    table = _positions([
        ("chr1", 2000, 2008, "+", 3.0, "m2", 1),
        ("chr1", 5000, 5010, "+", 9.0, "m4", 2),   # outside the region
        ("chr1", 3995, 4015, "+", 9.0, "m4", 3),   # overlapping it, centre outside
    ])
    fig = snap.pl.browser_tracks(adata, REGION, groupby="grp", motif_hits=table,
                                 motifs=["m4", "m2"])
    ax = _motif_axis(fig)
    assert _row_names(ax) == ["m4", "m2"]
    assert _triangles(ax) == [(2004.0, 0.0, ">")]


def test_no_motif_row_without_motif_hits(tmp_path):
    pytest.importorskip("matplotlib")
    adata = _data(tmp_path)
    fig = snap.pl.browser_tracks(adata, REGION, groupby="grp")
    assert len(fig.axes) == 3
    assert "Motifs" not in [t.get_text() for t in fig.texts]


def test_motif_row_height_and_names(tmp_path):
    pytest.importorskip("matplotlib")
    adata = _data(tmp_path)
    table = _positions([("chr1", 1200, 1210, "+", 5.0, "m1", 0), ("chr1", 1300, 1310, "+", 5.0, "m2", 0)])
    figs = {
        h: snap.pl.browser_tracks(adata, REGION, groupby="grp", motif_hits=table,
                                  motifs=["m1", "m2"], height_ratios=h)
        for h in [(10, 3, 1), (10, 3, 1, 1), (10, 3, 1, 3)]
    }
    height = {h: _motif_axis(f).get_position().height * f.get_size_inches()[1] for h, f in figs.items()}
    assert height[(10, 3, 1)] == pytest.approx(height[(10, 3, 1, 1)])
    assert height[(10, 3, 1, 3)] > 2 * height[(10, 3, 1, 1)]
    with pytest.raises(ValueError, match="3 or 4 values"):
        snap.pl.browser_tracks(adata, REGION, groupby="grp", height_ratios=(10, 3))


@pytest.mark.parametrize(
    "kind", [list, tuple, np.array, pd.Series, pd.Index, pl.Series],
    ids=["list", "tuple", "numpy", "pandas-Series", "pandas-Index", "polars-Series"],
)
def test_motifs_as_any_sequence(tmp_path, kind):
    """A pandas Series has `keys`, like the dict of enrichment results, and was once
    read as one, drawing nothing."""
    pytest.importorskip("matplotlib")
    adata = _data(tmp_path)
    table = _positions([("chr1", 1200, 1210, "+", 5.0, "m1", 0), ("chr1", 2000, 2008, "+", 3.0, "m2", 1)])
    fig = snap.pl.browser_tracks(adata, REGION, groupby="grp", motif_hits=table,
                                 motifs=kind(["m2", "m1"]))
    assert _row_names(_motif_axis(fig)) == ["m2", "m1"]


def test_two_motifs_of_one_factor_are_named_by_id(tmp_path):
    pytest.importorskip("matplotlib")
    adata = _data(tmp_path)
    rng = np.random.default_rng(2)
    fasta = tmp_path / "genome.fa"
    fasta.write_text("".join(f">{c}\n{''.join(rng.choice(list('ACGT'), n))}\n" for c, n in CHROM_SIZES.items()))
    a, b, c = _sharp("GATA_1", "AGATAA"), _sharp("GATA_2", "TGATAA"), _sharp("SP1_3", "GGGCGG")
    a.name = b.name = "GATA"
    c.name = "SP1"
    hits = snap.tl.match_motifs(["chr1:1000-4000"], [a, b, c], fasta, positions_file=tmp_path / "h.parquet")
    fig = snap.pl.browser_tracks(adata, REGION, groupby="grp", motif_hits=hits, motifs=["GATA", "SP1"])
    assert _row_names(_motif_axis(fig)) == ["GATA_1", "GATA_2", "SP1"]


def test_motif_arguments_are_checked(tmp_path):
    pytest.importorskip("matplotlib")
    adata = _data(tmp_path)
    table = _positions([("chr1", 1200, 1210, "+", 5.0, "m1", 0)])
    with pytest.raises(ValueError, match="motifs needs motif_hits"):
        snap.pl.browser_tracks(adata, REGION, groupby="grp", motifs=["m1"])
    with pytest.raises(ValueError, match="motif_hits needs motifs"):
        snap.pl.browser_tracks(adata, REGION, groupby="grp", motif_hits=table)
    with pytest.raises(ValueError, match="no motif m9"):
        snap.pl.browser_tracks(adata, REGION, groupby="grp", motif_hits=table, motifs=["m9"])
    with pytest.raises(TypeError, match="motif_hits must be"):
        snap.pl.browser_tracks(adata, REGION, groupby="grp", motif_hits=3, motifs=["m1"])
    for frame in (pl.DataFrame({"id": ["m1"]}), pd.DataFrame({"id": ["m1"]})):
        with pytest.raises(ValueError, match="no p-value, adjusted p-value"):
            snap.pl.browser_tracks(adata, REGION, groupby="grp", motif_hits=table, motifs=frame)
    with pytest.raises(ValueError, match="n_motifs must be at least 1"):
        snap.pl.browser_tracks(adata, REGION, groupby="grp", motif_hits=table,
                               motifs={"A": pl.DataFrame({"id": ["m1"]})}, n_motifs=0)
    fasta = tmp_path / "genome.fa"
    fasta.write_text("".join(f">{c}\n{'ACGT' * (n // 4)}\n" for c, n in CHROM_SIZES.items()))
    no_file = snap.tl.match_motifs(["chr1:1000-1100"], [_sharp("x", "ACGTAC")], fasta)
    with pytest.raises(ValueError, match="no positions file"):
        snap.pl.browser_tracks(adata, REGION, groupby="grp", motif_hits=no_file, motifs=["x"])


def test_the_positions_file_is_found_from_another_folder(tmp_path, monkeypatch):
    """tl.match_motifs records the file's absolute path; a missing file says what to do."""
    pytest.importorskip("matplotlib")
    adata = _data(tmp_path)
    fasta = tmp_path / "genome.fa"
    fasta.write_text("".join(f">{c}\n{'ACGT' * (n // 4)}\n" for c, n in CHROM_SIZES.items()))
    (tmp_path / "work").mkdir()
    (tmp_path / "other").mkdir()
    monkeypatch.chdir(tmp_path / "work")
    hits = snap.tl.match_motifs(["chr1:1000-1100"], [_sharp("x", "ACGTAC")], fasta,
                                positions_file="p.parquet")
    monkeypatch.chdir(tmp_path / "other")
    fig = snap.pl.browser_tracks(adata, REGION, groupby="grp", motif_hits=hits, motifs=["x"])
    assert _row_names(_motif_axis(fig)) == ["x"]
    assert len(_triangles(_motif_axis(fig))) > 0
    Path(hits.uns["motif_matching"]["positions_file"]).unlink()
    with pytest.raises(FileNotFoundError, match="is missing"):
        snap.pl.browser_tracks(adata, REGION, groupby="grp", motif_hits=hits, motifs=["x"])
    with pytest.raises(FileNotFoundError, match="names no file"):
        snap.pl.browser_tracks(adata, REGION, groupby="grp", motif_hits=tmp_path / "none.parquet",
                               motifs=["x"])


def test_short_float_writes_exponents_as_people_do():
    values = (5e-5, 1e-4, 1.5e-10, 0.05, 2e5, 0.001)
    assert [_short_float(x) for x in values] == ["5e-5", "1e-4", "1.5e-10", "0.05", "2e5", "0.001"]
