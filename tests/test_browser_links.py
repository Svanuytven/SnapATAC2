"""The links row and `linked_to` of `pl.browser_tracks` (checklist item 8).

The figure tests need Matplotlib, which is not a dependency, and skip without it.
"""
import logging

import numpy as np
import pandas as pd
import polars as pl
import pytest
import scipy.sparse as sp
from anndata import AnnData

import snapatac2 as snap
from snapatac2.plotting._browser import _link_colours, _link_ticks, _merge_spans
from snapatac2.tools import _coaccessibility as coa

CHROM_SIZES = {"chr1": 10_000, "chr2": 10_000}
REGION = "chr1:1000-4000"
# FWD's TSS is at 1200, REV's, on the reverse strand, at 3899.
GENES = pl.DataFrame({
    "chrom": ["chr1", "chr1"], "start": [1200, 2600], "end": [2000, 3900],
    "strand": ["+", "-"], "gene_name": ["FWD", "REV"], "gene_id": ["g1", "g2"],
})
EXONS = pl.DataFrame({
    "chrom": ["chr1"] * 4, "start": [1200, 1800, 2600, 3700],
    "end": [1300, 2000, 2700, 3900], "gene_name": ["FWD", "FWD", "REV", "REV"],
})
PEAKS = ["chr1:1100-1300", "chr1:1500-1700", "chr1:2200-2400", "chr1:2900-3100",
         "chr1:3700-3900", "chr1:4500-4700", "chr2:1000-1200"]
# Each peak's centre, start + (width - 1) // 2, as tl.co_accessibility places it.
CENTRE = {p: int(p.split(":")[1].split("-")[0]) + 99 for p in PEAKS}
PAIRS = pl.DataFrame({
    "peak1": ["chr1:1100-1300", "chr1:1100-1300", "chr1:1500-1700", "chr1:2200-2400",
              "chr1:2900-3100", "chr1:1500-1700", "chr1:3700-3900"],
    "peak2": ["chr1:1500-1700", "chr1:2900-3100", "chr1:2200-2400", "chr1:3700-3900",
              "chr1:3700-3900", "chr1:4500-4700", "chr1:4500-4700"],
    "distance": [400, 1800, 700, 1500, 800, 3000, 800],
    "correlation": [0.9, 0.55, -0.3, 0.7, 0.45, 0.8, 0.6],
    "fdr": [0.05] * 7,
})
HITS = pl.DataFrame(
    [("chr1", 1150, 1160, "+", 9.0, "m1", 0),   # FWD's promoter peak
     ("chr1", 1550, 1560, "-", 7.0, "m1", 1),   # linked to FWD (0.9) and REV (0.8)
     ("chr1", 2250, 2260, "+", 8.0, "m2", 2),   # linked to REV only (0.7)
     ("chr1", 2950, 2960, "-", 7.0, "m2", 3),   # linked to FWD (0.55)
     ("chr1", 2700, 2710, "+", 8.0, "m3", 9)],  # in no peak of the table
    schema=["chrom", "start", "end", "strand", "score", "motif", "peak"], orient="row",
)


# Links in the format of tl.peak_to_gene_links: from expression, no promoter rows.
EXPRESSION = pl.DataFrame({
    "peak": ["chr1:2900-3100", "chr1:1500-1700", "chr1:2200-2400", "chr1:3700-3900"],
    "gene": ["FWD", "FWD", "REV", "FWD"],
    "tss": [1200, 1200, 3899, 1200],
    "link": ["expression"] * 4,
    "via": pl.Series([None] * 4, dtype=pl.String),
    "correlation": [0.6, 0.95, 0.7, 0.4],
    "fdr": [0.1, 0.01, 0.05, 0.5],
    "distance": [1799, 399, 1600, 2599],
    "variance_quantile_peak": [0.5] * 4,
    "variance_quantile_gene": [0.5] * 4,
})


def _gene_links(min_correlation=0.5):
    genes = GENES.select("chrom", "start", "end", "strand", "gene_name")
    return coa._link(coa._co_accessibility_table(PAIRS, "x")[0], PEAKS, genes,
                     min_correlation, None, 2000, 100)


@pytest.fixture(scope="module")
def adata(tmp_path_factory):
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
    path = tmp_path_factory.mktemp("links") / "fragments.tsv"
    path.write_text("".join(f"{c}\t{s}\t{e}\t{b}\t1\n" for c, s, e, b in rows))
    data = snap.pp.import_fragments(str(path), chrom_sizes=CHROM_SIZES, min_num_fragments=0,
                                    sorted_by_barcode=False)
    data.obs["grp"] = ["ABAC"[int(b[-2:]) % 4] for b in data.obs_names]
    return data


def _figure(adata, region=REGION, **kwargs):
    pytest.importorskip("matplotlib")
    return snap.pl.browser_tracks(adata, region, groupby="grp", genes=(GENES, EXONS),
                                  peaks=None, **kwargs)


def _links_axis(fig):
    """The links panel: the last axis, the one with the grey baseline."""
    ax = fig.axes[-1]
    assert [tuple(line.get_ydata()) for line in ax.lines] == [(0, 0)]
    return ax


def _arcs(fig):
    """(one end, other end, RGB) of each arc, in drawing order."""
    from matplotlib.collections import PathCollection

    ax = _links_axis(fig)
    out = []
    for coll in ax.collections:
        assert isinstance(coll, PathCollection)
        for path, colour in zip(coll.get_paths(), coll.get_edgecolors(), strict=True):
            (a, y0), (mid, depth), (b, y1) = path.vertices
            # Signac's quadratic Bezier: down to a control point at -1 halfway.
            assert (y0, depth, y1) == (0, -1, 0) and mid == pytest.approx((a + b) / 2)
            out.append((float(a), float(b), tuple(np.round(colour[:3], 6))))
    return out


def _colour(r):
    return tuple(np.round(_link_colours(np.array([r]))[0], 6))


def _motif_rows(fig):
    """{row name: hit centres} of the motif panel."""
    ax = next(a for a in fig.axes if any(t.get_text().startswith("Sequence matches") for t in a.texts))
    names = {round(t.xy[1]): t.get_text() for t in ax.texts
             if not t.get_text().startswith("Sequence matches")}
    rows = {name: [] for name in names.values()}
    for coll in ax.collections:
        for x, y in coll.get_offsets():
            rows[names[round(y)]].append(float(x))
    note = next(t.get_text() for t in ax.texts if t.get_text().startswith("Sequence matches"))
    return {k: sorted(v) for k, v in rows.items()}, note


def test_link_colours_equal_ggplot2s():
    """The scale is Signac's `scale_color_gradient2(low = "red", mid = "grey",
    high = "blue")` with limits -1 and 1. In R (scales 1.4.0, farver 2.1.2):
    `scales::div_gradient_pal("red", "grey", "blue", "Lab")(seq(0, 1, by = 0.125))`."""
    from matplotlib.colors import to_rgb

    r_colours = ["#FF0000", "#F95738", "#ED7F64", "#DBA090", "#BEBEBE", "#AC96D0",
                 "#926DE1", "#6C43F0", "#0000FF"]
    ours = _link_colours(np.linspace(-1, 1, 9))
    expected = np.array([to_rgb(c) for c in r_colours])
    # R writes each colour to the nearest of 256 levels.
    np.testing.assert_allclose(ours, expected, atol=1 / 255)
    np.testing.assert_allclose(_link_colours(np.array([-3.0, 3.0])), expected[[0, -1]], atol=1e-12)


def test_ticks_and_merged_spans():
    assert _link_ticks(0.0, 1.0).tolist() == [0.0, 0.5, 1.0]
    assert _link_ticks(-0.3, 1.0).tolist() == [0.0, 0.5, 1.0]
    assert _link_ticks(-1.0, 1.0).tolist() == [-1.0, 0.0, 1.0]
    assert _link_ticks(-0.62, 1.0).tolist() == [0.0, 1.0]
    starts, ends = _merge_spans(np.array([10, 15, 30, 40]), np.array([20, 25, 40, 45]))
    assert starts.tolist() == [10, 30] and ends.tolist() == [25, 45]
    assert _merge_spans(np.array([], dtype=np.int64), np.array([], dtype=np.int64))[0].size == 0


def test_co_accessible_pairs_run_between_peak_centres(adata):
    """Only pairs at r >= 0.5 with both centres in view are drawn, weakest first,
    each coloured by its correlation."""
    fig = _figure(adata, links=PAIRS)
    expected = [(CENTRE["chr1:1100-1300"], CENTRE["chr1:2900-3100"], 0.55),
                (CENTRE["chr1:2200-2400"], CENTRE["chr1:3700-3900"], 0.7),
                (CENTRE["chr1:1100-1300"], CENTRE["chr1:1500-1700"], 0.9)]
    assert _arcs(fig) == [(a, b, _colour(r)) for a, b, r in expected]
    # Any cut-off from -1 draws the negative pair too, and the one at 0.45.
    every = _arcs(_figure(adata, links=PAIRS, min_link_correlation=-1))
    assert [round(c[0], 4) for _, _, c in every] == [round(_colour(r)[0], 4)
                                                      for r in (-0.3, 0.45, 0.55, 0.7, 0.9)]
    # A pair with an end out of view is never drawn: 4500-4700 lies past 4000.
    assert all(CENTRE["chr1:4500-4700"] not in (a, b) for a, b, _ in every)


def test_the_colour_bar_shows_the_scale_from_zero_or_the_lowest_link(adata):
    fig = _figure(adata, links=PAIRS)
    (cax,) = _links_axis(fig).child_axes
    assert cax.get_ylim() == pytest.approx((0, 1))
    assert [t.get_text() for t in cax.get_yticklabels()] == ["0", "0.5", "1"]
    assert [t.get_text() for t in cax.texts] == ["r"]
    image = cax.images[0].get_array()
    np.testing.assert_allclose(image[0, 0, :3], _link_colours(np.array([0.0]))[0])
    np.testing.assert_allclose(image[-1, 0, :3], _link_colours(np.array([1.0]))[0])
    low = _links_axis(_figure(adata, links=PAIRS, min_link_correlation=-1)).child_axes[0]
    assert low.get_ylim() == pytest.approx((-0.3, 1))


def test_gene_links_run_from_the_peak_to_the_tss(adata):
    """Co-accessible gene links run from the peak's centre to the gene's TSS;
    promoter rows, which sit on the TSS, are not drawn."""
    links = _gene_links()
    fig = _figure(adata, links=links)
    expected = [(CENTRE["chr1:2900-3100"], 1200, 0.55),
                (CENTRE["chr1:2200-2400"], 3899, 0.7),
                (CENTRE["chr1:1500-1700"], 3899, 0.8),
                (CENTRE["chr1:1500-1700"], 1200, 0.9)]
    assert _arcs(fig) == [(a, b, _colour(r)) for a, b, r in expected]
    # pandas, as a user may convert it, draws the same.
    assert _arcs(_figure(adata, links=links.to_pandas())) == _arcs(fig)
    # Each arc spans the link's distance.
    co = links.filter(pl.col("link") == "co-accessible")
    assert sorted(abs(a - b) for a, b, _ in _arcs(fig)) == sorted(co["distance"].to_list())


def test_linked_to_keeps_the_genes_links_and_the_hits_in_its_linked_peaks(adata):
    links = _gene_links()
    fig = _figure(adata, links=links, linked_to="fwd", motif_hits=HITS, motifs=["m1", "m2", "m3"])
    assert [(a, b) for a, b, _ in _arcs(fig)] == [(CENTRE["chr1:2900-3100"], 1200),
                                                  (CENTRE["chr1:1500-1700"], 1200)]
    rows, note = _motif_rows(fig)
    # m1 in the promoter peak and in 1500-1700; m2 only in 2900-3100, since
    # 2200-2400 is REV's; m3, in no linked peak, keeps its empty row.
    assert rows == {"m1": [1155.0, 1555.0], "m2": [2955.0], "m3": []}
    assert note == "Sequence matches in peaks linked to FWD"
    # A higher cut-off drops 2900-3100's link and its hit with it.
    fig = _figure(adata, links=links, linked_to="FWD", motif_hits=HITS, motifs=["m1", "m2"],
                  min_link_correlation=0.6)
    assert [(a, b) for a, b, _ in _arcs(fig)] == [(CENTRE["chr1:1500-1700"], 1200)]
    assert _motif_rows(fig)[0] == {"m1": [1155.0, 1555.0], "m2": []}
    # With the TSS out of view no arc is drawn, but the linked peaks' hits are.
    fig = _figure(adata, "chr1:1400-3200", links=links, linked_to="FWD", motif_hits=HITS,
                  motifs=["m1", "m2"])
    assert _arcs(fig) == []
    assert _motif_rows(fig)[0] == {"m1": [1555.0], "m2": [2955.0]}


def test_expression_links_are_drawn_and_give_linked_to_its_peaks(adata):
    """tl.peak_to_gene_links' rows, link "expression", run from the peak's centre
    to the TSS like co-accessible gene links, and with `linked_to` its linked peaks
    alone hold the hits kept: that table has no promoter rows."""
    fig = _figure(adata, links=EXPRESSION)
    expected = [(CENTRE["chr1:2900-3100"], 1200, 0.6),
                (CENTRE["chr1:2200-2400"], 3899, 0.7),
                (CENTRE["chr1:1500-1700"], 1200, 0.95)]
    assert _arcs(fig) == [(a, b, _colour(r)) for a, b, r in expected]
    fig = _figure(adata, links=EXPRESSION, linked_to="FWD", motif_hits=HITS, motifs=["m1", "m2"])
    assert [(a, b) for a, b, _ in _arcs(fig)] == [(CENTRE["chr1:2900-3100"], 1200),
                                                  (CENTRE["chr1:1500-1700"], 1200)]
    # 1100-1300 is FWD's promoter peak, but not a linked peak of this table.
    assert _motif_rows(fig)[0] == {"m1": [1555.0], "m2": [2955.0]}
    # Joined to tl.link_peaks_to_genes' table, both kinds are drawn.
    both = pl.concat([_gene_links(), EXPRESSION], how="diagonal")
    fig = _figure(adata, links=both, linked_to="FWD")
    expected = [(CENTRE["chr1:2900-3100"], 1200, 0.55), (CENTRE["chr1:2900-3100"], 1200, 0.6),
                (CENTRE["chr1:1500-1700"], 1200, 0.9), (CENTRE["chr1:1500-1700"], 1200, 0.95)]
    assert _arcs(fig) == [(a, b, _colour(r)) for a, b, r in expected]


def test_linked_to_picks_enriched_motifs_by_their_hits_in_linked_peaks(adata, caplog):
    enrichment = pl.DataFrame({"id": ["m1", "m2", "m3"], "p-value": [1e-5, 1e-6, 1e-7],
                               "adjusted p-value": [0.01, 0.01, 0.01]})
    links = _gene_links()
    everywhere = _figure(adata, links=links, motif_hits=HITS, motifs=enrichment)
    assert list(_motif_rows(everywhere)[0]) == ["m3", "m2", "m1"]
    rev = _figure(adata, links=links, linked_to="REV", motif_hits=HITS, motifs=enrichment)
    rows = _motif_rows(rev)[0]
    assert list(rows) == ["m2", "m1"] and rows == {"m2": [2255.0], "m1": [1555.0]}
    only = enrichment.filter(pl.col("id") == "m3")
    with caplog.at_level(logging.WARNING):
        fig = _figure(adata, links=links, linked_to="REV", motif_hits=HITS, motifs=only)
    assert "has a hit in a peak linked to REV" in caplog.text
    assert not any(t.get_text().startswith("Sequence matches") for a in fig.axes for t in a.texts)


def test_links_from_a_real_run(adata, tmp_path):
    """The tables tl.co_accessibility and tl.link_peaks_to_genes write, in memory
    (pandas, categorical names) and backed (polars), draw the same arcs."""
    rng = np.random.default_rng(3)
    n = 300
    cell_type = np.repeat([0, 1, 2], n // 3)
    rate = np.full((n, len(PEAKS)), 0.5)
    rate[cell_type == 0, :2] = 4.0   # FWD's promoter peak and 1500-1700 open together
    rate[cell_type == 1, 2:5] = 4.0
    counts = rng.poisson(rate).astype(np.float32)
    embedding = np.eye(3)[cell_type] + rng.normal(0, 0.3, (n, 3))
    peak_mat = AnnData(X=sp.csr_matrix(counts),
                       var=pd.DataFrame(index=pd.Index(PEAKS)),
                       obsm={"X_emb": embedding})
    peak_mat.obs["n_fragment"] = counts.sum(axis=1)
    path = tmp_path / "peaks.h5ad"
    peak_mat.write_h5ad(path)
    snap.tl.co_accessibility(peak_mat, use_rep="X_emb", k=30, max_groups=60,
                             max_depth_correlation=None, seed=1)
    assert isinstance(peak_mat.uns["co_accessibility"]["peak1"].dtype, pd.CategoricalDtype)
    backed = snap.read(path)
    try:
        snap.tl.co_accessibility(backed, use_rep="X_emb", k=30, max_groups=60,
                                 max_depth_correlation=None, seed=1)
        backed_table = backed.uns["co_accessibility"]
    finally:
        backed.close()
    assert isinstance(backed_table, pl.DataFrame)
    in_memory = _arcs(_figure(adata, links=peak_mat.uns["co_accessibility"]))
    assert in_memory and in_memory == _arcs(_figure(adata, links=backed_table))
    strong = pl.from_pandas(peak_mat.uns["co_accessibility"]).filter(
        (pl.col("correlation") >= 0.5)
        & pl.col("peak1").cast(pl.String).is_in(PEAKS[:5])
        & pl.col("peak2").cast(pl.String).is_in(PEAKS[:5])
    )
    assert len(in_memory) == strong.height

    gtf = tmp_path / "genes.gtf"
    gtf.write_text("".join(
        f'{c}\tt\ttranscript\t{s + 1}\t{e}\t.\t{st}\t.\tgene_id "{g}"; gene_name "{g}"; '
        f'transcript_id "{g}.1";\n'
        for c, s, e, st, g in GENES.select("chrom", "start", "end", "strand", "gene_name").iter_rows()
    ))
    fasta = tmp_path / "genome.fa"
    fasta.write_text(">chr1\nACGT\n")
    genome = snap.genome.Genome(fasta=fasta, annotation=gtf, chrom_sizes=CHROM_SIZES)
    links = snap.tl.link_peaks_to_genes(peak_mat, genome)
    fig = _figure(adata, links=links, linked_to="FWD")
    co = links.filter((pl.col("gene") == "FWD") & (pl.col("link") == "co-accessible"))
    assert sorted((a, b) for a, b, _ in _arcs(fig)) == sorted(
        (CENTRE[p], 1200) for p in co["peak"].to_list()
    )
    assert CENTRE["chr1:1500-1700"] in {a for a, _, _ in _arcs(fig)}


def test_no_links_in_view_leaves_the_row_empty(adata):
    fig = snap.pl.browser_tracks(adata, "chr2:500-4000", groupby="grp", peaks=None, links=PAIRS)
    ax = _links_axis(fig)
    assert len(ax.collections) == 0 and len(ax.child_axes) == 0
    assert "Links" in [t.get_text() for t in fig.texts]
    # A missing correlation is never drawn.
    gap = PAIRS.with_columns(pl.when(pl.col("correlation") == 0.9).then(float("nan"))
                             .otherwise(pl.col("correlation")).alias("correlation"))
    assert len(_arcs(_figure(adata, links=gap))) == 2


def test_the_links_row_scales_and_its_colour_bar_stays_in_place(adata):
    """The colour bar's text and size, and the arcs' width, grow with
    `font_size`; the bar and its labels stay in the strip column beside the links,
    clear of the panel and of the side title, at any size."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    def parts(fig):
        ax = _links_axis(fig)
        (cax,) = ax.child_axes
        sizes = [t.get_fontsize() for t in cax.get_yticklabels()] + [cax.texts[0].get_fontsize()]
        bar = cax.get_position().bounds
        return ax, cax, sizes, (bar[2] * fig.get_figwidth(), bar[3] * fig.get_figheight())

    base = _figure(adata, links=PAIRS, motif_hits=HITS, motifs=["m1"])
    big = _figure(adata, links=PAIRS, motif_hits=HITS, motifs=["m1"], font_size=22)
    _, _, base_sizes, base_bar = parts(base)
    ax, _, big_sizes, big_bar = parts(big)
    assert base_sizes == pytest.approx([7, 7, 7, 8])
    np.testing.assert_allclose(big_sizes, 2 * np.array(base_sizes))
    np.testing.assert_allclose(big_bar, 2 * np.array(base_bar))
    assert big_bar[1] == pytest.approx(5 * big_bar[0])
    assert (ax.collections[0].get_linewidths()[0]
            == pytest.approx(2 * _links_axis(base).collections[0].get_linewidths()[0]))

    for font_size, figsize in ((11, (7, None)), (7, (3.5, None)), (18, (12, 8)), (22, (7, None))):
        fig = _figure(adata, links=PAIRS, motif_hits=HITS, motifs=["m1"],
                      font_size=font_size, figsize=figsize)
        renderer = FigureCanvasAgg(fig).get_renderer()
        ax, cax, _, _ = parts(fig)
        box = cax.get_tightbbox(renderer)
        panel = ax.get_window_extent(renderer)
        spine = ax.spines["left"].get_window_extent(renderer)
        title = next(t for t in fig.texts if t.get_text() == "Links").get_window_extent(renderer)
        assert spine.x1 <= box.x0 and box.x1 <= panel.x0, (font_size, figsize)
        assert panel.y0 <= box.y0 and box.y1 <= panel.y1, (font_size, figsize)
        assert title.x1 <= box.x0, (font_size, figsize)
        whole = fig.get_tightbbox(renderer)
        width, height = fig.get_size_inches()
        assert whole.x0 >= 0 and whole.y0 >= 0
        assert whole.x1 <= width + 1e-3 and whole.y1 <= height + 1e-3


def test_height_ratios_take_the_links_height(adata):
    def height(fig):
        return _links_axis(fig).get_position().height * fig.get_figheight()

    default = _figure(adata, links=PAIRS)
    assert height(_figure(adata, links=PAIRS, height_ratios=(10, 3, 1, 1, 3))) == pytest.approx(height(default))
    assert height(_figure(adata, links=PAIRS, height_ratios=(10, 3, 1, 1, 9))) > 2 * height(default)
    with pytest.raises(ValueError, match="3 to 5 values"):
        _figure(adata, links=PAIRS, height_ratios=(10, 3, 1, 1, 3, 1))


@pytest.mark.parametrize("kwargs, error, message", [
    ({"linked_to": "FWD"}, ValueError, "linked_to needs links"),
    ({"links": PAIRS, "linked_to": "FWD"}, ValueError, "tl.link_peaks_to_genes or tl.peak_to_gene_links as links"),
    ({"links": "gene_links", "linked_to": "NOPE"}, ValueError, "links has no gene 'NOPE'"),
    ({"links": PAIRS, "min_link_correlation": 2}, ValueError, "from -1 to 1"),
    ({"links": PAIRS, "min_link_correlation": -1.5}, ValueError, "from -1 to 1"),
    ({"links": PAIRS, "min_link_correlation": float("nan")}, ValueError, "from -1 to 1"),
    ({"links": PAIRS, "min_link_correlation": "0.5"}, ValueError, "from -1 to 1"),
    ({"links": PAIRS, "min_link_correlation": True}, ValueError, "from -1 to 1"),
    ({"links": [("chr1:1-2", "chr1:3-4", 0.9)]}, TypeError, "links must be the table"),
    ({"links": PAIRS.drop("peak2")}, ValueError, "peak1, peak2 and correlation"),
    ({"links": PAIRS.with_columns(pl.lit("bad").alias("peak1"))}, ValueError, "chrom:start-end"),
])
def test_bad_links_are_refused(adata, kwargs, error, message):
    if isinstance(kwargs.get("links"), str):
        kwargs = {**kwargs, "links": _gene_links()}
    with pytest.raises(error, match=message):
        _figure(adata, **kwargs)
