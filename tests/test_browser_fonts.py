"""Font and figure size of `pl.browser_tracks`, for a journal column or a slide.

The figure tests need Matplotlib, which is not a dependency, and skip without it.
"""
import numpy as np
import polars as pl
import pytest

import snapatac2 as snap
from snapatac2.plotting._browser import _mb_decimals, _panel_heights

CHROM_SIZES = {"chr1": 10_000, "chr2": 10_000}
REGION = "chr1:1000-4000"
GENES = pl.DataFrame({
    "chrom": ["chr1", "chr1"], "start": [1200, 2600], "end": [2000, 3900],
    "strand": ["+", "-"], "gene_name": ["FWD", "REV"], "gene_id": ["g1", "g2"],
})
EXONS = pl.DataFrame({
    "chrom": ["chr1"] * 4, "start": [1200, 1800, 2600, 3700],
    "end": [1300, 2000, 2700, 3900], "gene_name": ["FWD", "FWD", "REV", "REV"],
})
PEAKS = pl.DataFrame({"chrom": ["chr1", "chr1"], "start": [1500, 2900], "end": [1700, 3100]})
HITS = pl.DataFrame(
    [("chr1", 1500, 1510, "+", 9.0, "m1", 0), ("chr1", 2950, 2960, "-", 7.0, "m2", 1)],
    schema=["chrom", "start", "end", "strand", "score", "motif", "peak"], orient="row",
)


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
    path = tmp_path_factory.mktemp("fonts") / "fragments.tsv"
    path.write_text("".join(f"{c}\t{s}\t{e}\t{b}\t1\n" for c, s, e, b in rows))
    data = snap.pp.import_fragments(str(path), chrom_sizes=CHROM_SIZES, min_num_fragments=0,
                                    sorted_by_barcode=False)
    data.obs["grp"] = ["ABAC"[int(b[-2:]) % 4] for b in data.obs_names]
    return data


def _figure(adata, **kwargs):
    pytest.importorskip("matplotlib")
    return snap.pl.browser_tracks(adata, REGION, groupby="grp", genes=(GENES, EXONS), peaks=PEAKS,
                                  motif_hits=HITS, motifs=["m1", "m2"], **kwargs)


def _texts(fig):
    """Every piece of text, in drawing order, with its size."""
    out = [(t.get_text(), t.get_fontsize()) for t in fig.texts]
    for ax in fig.axes:
        out += [(t.get_text(), t.get_fontsize()) for t in ax.texts]
        if ax.xaxis.get_label().get_text():
            out.append((ax.xaxis.get_label().get_text(), ax.xaxis.get_label().get_fontsize()))
    last = fig.axes[-1]
    out += [("tick", last.xaxis.get_ticklabels()[0].get_fontsize())]
    return out


def _lines(fig):
    """Every line width drawn: axis lines, ticks, collections, triangle sizes."""
    from matplotlib.collections import PathCollection

    out = []
    for ax in fig.axes:
        out += [s.get_linewidth() for s in ax.spines.values() if s.get_visible()]
        out += [ln.get_linewidth() for ln in ax.lines]
        for coll in ax.collections:
            if isinstance(coll, PathCollection):  # motif triangles, by their side
                out += list(np.sqrt(coll.get_sizes()))
            else:
                out += list(coll.get_linewidths())
    last = fig.axes[-1].xaxis.get_major_ticks()[0].tick1line
    out += [last.get_markersize(), last.get_markeredgewidth()]
    return np.array(out, dtype=float)


def test_the_default_is_theme_classic_at_11_pt(adata):
    """Given nothing, the figure is drawn at Signac's sizes: 7 in wide, titles
    11 pt, axis and strip text 8.8 pt, gene labels 2.5 mm."""
    fig = _figure(adata)
    same = _figure(adata, font_size=11, figsize=(7, None))
    assert tuple(fig.get_size_inches()) == pytest.approx(tuple(same.get_size_inches()))
    assert fig.get_figwidth() == pytest.approx(7)
    assert _texts(fig) == _texts(same)
    np.testing.assert_allclose(_lines(fig), _lines(same))
    for a, b in zip(fig.axes, same.axes, strict=True):
        assert a.get_position().bounds == pytest.approx(b.get_position().bounds)
    sizes = dict(_texts(fig))
    assert sizes["Genes"] == sizes["Peaks"] == sizes["Motifs"] == pytest.approx(11)
    assert sizes["chr1 position (Mb)"] == pytest.approx(11)
    assert sizes["A"] == sizes["m1"] == sizes["tick"] == pytest.approx(8.8)
    assert sizes["FWD"] == pytest.approx(2.5 * 72.27 / 25.4)


def test_font_size_scales_text_lines_and_the_default_height(adata):
    """Twice the base size doubles every font, line and triangle, and the default
    height with them, so the panels keep their places top to bottom."""
    base, big = _figure(adata), _figure(adata, font_size=22)
    assert big.get_figwidth() == pytest.approx(base.get_figwidth())
    assert big.get_figheight() == pytest.approx(2 * base.get_figheight())
    texts, big_texts = _texts(base), _texts(big)
    assert [t for t, _ in texts] == [t for t, _ in big_texts]
    np.testing.assert_allclose([s for _, s in big_texts], [2 * s for _, s in texts])
    np.testing.assert_allclose(_lines(big), 2 * _lines(base))
    for a, b in zip(base.axes, big.axes, strict=True):
        assert (b.get_position().y0, b.get_position().height) == pytest.approx(
            (a.get_position().y0, a.get_position().height))
    # The text takes more of the width, so the tracks get less of it.
    assert big.axes[0].get_position().x0 > base.axes[0].get_position().x0


@pytest.mark.parametrize("font_size, figsize, expected", [
    (7, (3.5, None), (3.5, None)),  # a journal column; the height follows the font
    (18, (12, 6.5), (12, 6.5)),     # a 16:9 slide
    (11, (10, 8), (10, 8)),
])
def test_figsize_sets_the_figures_size(adata, font_size, figsize, expected):
    fig = _figure(adata, font_size=font_size, figsize=figsize)
    assert fig.get_figwidth() == pytest.approx(expected[0])
    if expected[1] is None:
        default = _figure(adata).get_figheight()
        assert fig.get_figheight() == pytest.approx(default * font_size / 11)
    else:
        assert fig.get_figheight() == pytest.approx(expected[1])


def test_a_short_figure_keeps_each_side_title_beside_its_panel(adata):
    """On a slide-sized figure the peak and motif panels are short for an 18 pt
    title; each panel keeps room for its title, which may reach half a margin
    into the gap on either side, so two titles stay a margin apart. The layout
    measures a title's ink; the box Matplotlib reports adds the side bearings
    of its first and last letters, hence a tenth of the size to spare at each end."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    for font_size, figsize in ((18, (10, 5.8)), (18, (12, 6.5)), (11, (7, 3.6)), (7, (3.5, None))):
        fig = _figure(adata, font_size=font_size, figsize=figsize)
        renderer = FigureCanvasAgg(fig).get_renderer()
        height_pt, margin = fig.get_figheight() * 72, 5.5 * font_size / 11
        spare = 0.1 * font_size
        titles = {t.get_text().split("\n")[0]: t for t in fig.texts}
        panels = {"Insertions per million": fig.axes[:3], "Genes": [fig.axes[3]],
                  "Peaks": [fig.axes[4]], "Motifs": [fig.axes[5]]}
        extents = []
        for name, axes in panels.items():
            box = titles[name].get_window_extent(renderer)
            low, high = box.y0 / renderer.dpi * 72, box.y1 / renderer.dpi * 72
            bottom = axes[-1].get_position().y0 * height_pt
            top = axes[0].get_position().y1 * height_pt
            reach = margin / 2 + spare
            assert bottom - reach <= low and high <= top + reach, (font_size, figsize, name)
            extents.append((low, high))
        extents.sort()
        for (_, high), (low, _) in zip(extents, extents[1:]):
            assert low - high >= margin - 2 * spare, (font_size, figsize)


def test_the_default_height_grows_to_keep_a_panel_readable(adata):
    """A height ratio too small for its panel's title holds the panel at the room
    the title needs and shares the rest by the ratios."""
    pytest.importorskip("matplotlib")
    fig = _figure(adata, height_ratios=(10, 3, 0.01, 0.01))
    height_pt = fig.get_figheight() * 72
    peaks, motifs = (fig.axes[i].get_position().height * height_pt for i in (4, 5))
    # "Peaks" at 11 pt is about 29 pt long, less the 11 pt of the gaps around it.
    assert peaks >= 17
    # Two motif rows need 1.25 lines of 8.8 pt each, more than their title needs.
    assert motifs >= 2 * 1.25 * 8.8 - 1e-6


def test_panel_heights_hold_a_short_panel_at_its_minimum():
    assert _panel_heights(140, [10, 3, 1], [0, 0, 0]) == pytest.approx([100, 30, 10])
    out = _panel_heights(140, [10, 3, 1], [0, 0, 30])
    assert out == pytest.approx([110 * 10 / 13, 110 * 3 / 13, 30])
    # Holding one panel can push another below its own minimum in turn.
    out = _panel_heights(100, [10, 3, 1], [0, 26, 20])
    assert out == pytest.approx([54, 26, 20])
    assert _panel_heights(46, [10, 3, 1], [0, 26, 20]) == pytest.approx([0, 26, 20])


def test_too_small_a_figure_says_what_it_needs(adata):
    pytest.importorskip("matplotlib")
    with pytest.raises(ValueError, match=r"it needs \d+\.\d\d in"):
        _figure(adata, font_size=18, figsize=(10, 2))
    with pytest.raises(ValueError, match="widen figsize or lower font_size"):
        _figure(adata, font_size=11, figsize=(1.5, None))


@pytest.mark.parametrize("kwargs, message", [
    ({"font_size": 0}, "font_size must be a positive"),
    ({"font_size": -3}, "font_size must be a positive"),
    ({"font_size": float("nan")}, "font_size must be a positive"),
    ({"font_size": float("inf")}, "font_size must be a positive"),
    ({"figsize": (0, None)}, "figsize must be"),
    ({"figsize": (7,)}, "figsize must be"),
    ({"figsize": (7, 0)}, "figsize must be"),
    ({"figsize": (7, -2)}, "figsize must be"),
    ({"figsize": (float("nan"), None)}, "figsize must be"),
])
def test_bad_sizes_are_refused(adata, kwargs, message):
    pytest.importorskip("matplotlib")
    with pytest.raises(ValueError, match=message):
        _figure(adata, **kwargs)


def test_an_image_is_written_at_300_dpi_and_the_figures_size(adata, tmp_path):
    """A 3.5 in figure is 3.5 in on the page, so its 7 pt text stays 7 pt."""
    Image = pytest.importorskip("PIL.Image")
    out = tmp_path / "tracks.png"
    fig = _figure(adata, font_size=7, figsize=(3.5, None), out_file=out)
    with Image.open(out) as image:
        assert image.info["dpi"] == pytest.approx((300, 300), abs=0.5)
        assert image.size == pytest.approx((3.5 * 300, fig.get_figheight() * 300), abs=1)


@pytest.fixture(scope="module")
def far(tmp_path_factory):
    """Fragments 118 Mb into a chromosome, where tick labels are long."""
    rng = np.random.default_rng(1)
    rows = []
    for c in range(6):
        starts = sorted(set(int(v) for v in rng.integers(118_167_000, 118_170_000, 30)))
        rows += [("chr1", s, s + int(rng.integers(50, 300)), f"CELL{c:02d}") for s in starts]
    path = tmp_path_factory.mktemp("far") / "fragments.tsv"
    path.write_text("".join(f"{c}\t{s}\t{e}\t{b}\t1\n" for c, s, e, b in rows))
    data = snap.pp.import_fragments(str(path), chrom_sizes={"chr1": 200_000_000},
                                    min_num_fragments=0, sorted_by_barcode=False)
    data.obs["grp"] = ["AB"[int(b[-2:]) % 2] for b in data.obs_names]
    return data


@pytest.mark.parametrize("font_size, figsize", [(11, (7, None)), (7, (3.5, None)),
                                                (18, (12, 6.5)), (11, (4, None))])
def test_nothing_is_drawn_outside_the_figure(far, font_size, figsize):
    """Saved at its size, a figure cuts nothing: the last tick's long label and
    a gene's label at the end of the view are kept inside."""
    pytest.importorskip("matplotlib")
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    genes = pl.DataFrame({
        "chrom": ["chr1", "chr1"], "start": [118_166_000, 118_169_950],
        "end": [118_167_050, 118_175_000], "strand": ["+", "-"],
        "gene_name": ["LEFTGENEWITHALONGNAME", "RIGHTGENEWITHALONGNAME"], "gene_id": ["g1", "g2"],
    })
    exons = genes.select("chrom", "start", "end", "gene_name")
    fig = snap.pl.browser_tracks(far, "chr1:118167000-118170000", groupby="grp",
                                 genes=(genes, exons), peaks=None,
                                 font_size=font_size, figsize=figsize)
    renderer = FigureCanvasAgg(fig).get_renderer()
    box = fig.get_tightbbox(renderer)
    width, height = fig.get_size_inches()
    assert box.x0 >= 0 and box.y0 >= 0
    assert box.x1 <= width + 1e-3 and box.y1 <= height + 1e-3
    # The labels' ink stays over the panel; their boxes may reach a side
    # bearing, under a point, beyond it.
    gene_axis = fig.axes[2]
    panel = gene_axis.get_window_extent(renderer)
    point = renderer.dpi / 72
    for label in gene_axis.texts:
        extent = label.get_window_extent(renderer)
        assert panel.x0 - point <= extent.x0 and extent.x1 <= panel.x1 + point, label.get_text()
    ticks = fig.axes[-1].get_xticks()
    assert len(ticks) >= 2 and np.all(np.diff(ticks) > 0)
    assert 118_167_000 <= ticks[0] and ticks[-1] <= 118_170_000


@pytest.mark.parametrize("font_size, figsize", [(11, (7, None)), (7, (3.5, None)),
                                                (18, (12, 6.5)), (22, (7, None))])
def test_tick_labels_are_in_mb_and_never_overlap(far, font_size, figsize):
    """A 20 kb window 118 Mb in: labels such as 118.170, all with the decimals
    their step needs, at least half a label height apart in any size."""
    pytest.importorskip("matplotlib")
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    fig = snap.pl.browser_tracks(far, "chr1:118165000-118185000", groupby="grp", peaks=None,
                                 font_size=font_size, figsize=figsize)
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    renderer = canvas.get_renderer()
    last = fig.axes[-1]
    assert last.get_xlabel() == "chr1 position (Mb)"
    labels = [t for t in last.get_xticklabels() if t.get_text()]
    texts = [t.get_text() for t in labels]
    assert len(texts) >= 2
    assert len({len(t.split(".")[1]) if "." in t else 0 for t in texts}) == 1
    np.testing.assert_allclose([float(t) * 1e6 for t in texts], last.get_xticks(), atol=0.5)
    boxes = sorted((b.x0, b.x1) for b in (t.get_window_extent(renderer) for t in labels))
    gap = 0.5 * 0.8 * font_size * renderer.dpi / 72
    for (_, right), (left, _) in zip(boxes, boxes[1:]):
        assert left - right >= gap, texts


def test_mb_decimals_write_each_tick_exactly():
    assert _mb_decimals(np.array([118_170_000, 118_175_000])) == 3
    assert _mb_decimals(np.array([118_170_000, 118_180_000])) == 2
    assert _mb_decimals(np.array([118_000_000, 120_000_000])) == 0
    assert _mb_decimals(np.array([1_000, 1_500])) == 4
    assert _mb_decimals(np.array([118_175_050])) == 5
