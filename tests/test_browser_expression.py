"""The expression column of `pl.browser_tracks` (checklist item 9, part 2).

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
from snapatac2._utils import _group_labels
from snapatac2.plotting import _browser as browser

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
# Cell c is in group "ABAC"[c % 4]: A has six cells, B and C three each.
SHOW = ["A", "B", "C"]
GENE_NAMES = ["FWD", "REV", "Cd3e", "OTHER"]
MARGIN = 5.5  # theme_classic's margin at 11 pt


def _group(cell: int) -> str:
    return "ABAC"[cell % 4]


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
    path = tmp_path_factory.mktemp("expression") / "fragments.tsv"
    path.write_text("".join(f"{c}\t{s}\t{e}\t{b}\t1\n" for c, s, e, b in rows))
    data = snap.pp.import_fragments(str(path), chrom_sizes=CHROM_SIZES, min_num_fragments=0,
                                    sorted_by_barcode=False)
    data.obs["grp"] = [_group(int(b[-2:])) for b in data.obs_names]
    return data


def _counts() -> np.ndarray:
    """Counts of the 12 cells, CELLnn in row nn, and four genes; CELL05 has none."""
    rng = np.random.default_rng(7)
    x = rng.poisson([4.0, 1.0, 0.5, 6.0], size=(12, 4)).astype(np.float32)
    x[5] = 0
    return x


def _rna(x=None, cells=None, genes=GENE_NAMES) -> AnnData:
    x = _counts() if x is None else x
    cells = [f"CELL{c:02d}" for c in range(x.shape[0])] if cells is None else cells
    return AnnData(X=sp.csr_matrix(x), obs=pd.DataFrame(index=cells),
                   var=pd.DataFrame(index=list(genes)))


def _log2_per_10k(x: np.ndarray, gene: int) -> np.ndarray:
    total = x.sum(axis=1, dtype=np.float64)
    per = np.divide(1e4 * x[:, gene].astype(np.float64), total, out=np.zeros(len(x)),
                    where=total > 0)
    return np.log2(per + 1)


def _values(adata, expression, expression_gene=None, gene=None):
    return browser._expression_values(expression, expression_gene, gene, adata,
                                      _group_labels(adata, "grp"), SHOW)


def _figure(adata, region=REGION, **kwargs):
    pytest.importorskip("matplotlib")
    kwargs.setdefault("genes", (GENES, EXONS))
    return snap.pl.browser_tracks(adata, region, groupby="grp", peaks=None, **kwargs)


def _violin(ax):
    """The violin beside a coverage facet: (its axes, its polygon or None)."""
    (vax,) = ax.child_axes
    return vax, (vax.patches[0] if vax.patches else None)


def _backed(adata, path):
    out = snap.AnnData(filename=str(path), X=sp.csr_matrix(adata.X))
    out.obs_names = list(adata.obs_names)
    out.var_names = list(adata.var_names)
    return out


def _dataset(adata, path, name):
    half = adata.n_obs // 2
    files = []
    for part, rows in [("one", slice(None, half)), ("two", slice(half, None))]:
        file = path / f"{name}_{part}.h5ad"
        _backed(adata[rows].copy(), file).close()
        files.append((part, str(file)))
    return snap.AnnDataSet(adatas=files, filename=str(path / f"{name}.h5ads"))


# --- values --------------------------------------------------------------------


def test_expression_is_log2_counts_per_10k_matched_to_cells_by_name(adata):
    """ArchR's log2(NormCounts + 1), each cell's total over every gene, and the
    cells found by name whatever their order: CELL03 is missing, ELSEWHERE is not
    in adata, and CELL05, with no counts, gets 0."""
    x = _counts()
    order = [11, 10, 9, 8, 7, 6, 5, 4, 2, 1, 0]
    rna = _rna(np.vstack([x[order], [[3, 0, 0, 1]]]),
               cells=[f"CELL{c:02d}" for c in order] + ["ELSEWHERE"])
    groups, name, italic = _values(adata, rna, gene="fwd")
    assert (name, italic) == ("FWD", True)
    expected = _log2_per_10k(x, 0)
    assert expected[5] == 0
    for g, got in zip(SHOW, groups):
        cells = [c for c in order if _group(c) == g]
        np.testing.assert_allclose(got, expected[cells], rtol=1e-12, atol=0)
    # expression_gene wins over gene, matched whatever its case.
    groups, name, _ = _values(adata, rna, expression_gene="CD3E", gene="FWD")
    assert name == "Cd3e"
    in_a = [c for c in order if _group(c) == "A"]
    np.testing.assert_allclose(groups[0], _log2_per_10k(x, 2)[in_a], rtol=1e-12)


def test_backends_and_chunks_give_the_same_values(adata, tmp_path, monkeypatch):
    rna = _rna()
    expected, _, _ = _values(adata, rna, "FWD")
    backed = _backed(rna, tmp_path / "rna.h5ad")
    try:
        got, name, _ = _values(adata, backed, "FWD")
    finally:
        backed.close()
    assert name == "FWD"
    assert all(np.array_equal(a, b) for a, b in zip(expected, got, strict=True))

    dataset = _dataset(rna, tmp_path, "rna")
    try:
        assert list(dataset.obs_names) == list(rna.obs_names)
        got, _, _ = _values(adata, dataset, "FWD")
        assert all(np.array_equal(a, b) for a, b in zip(expected, got, strict=True))
        # The whole figure from a dataset.
        fig = _figure(adata, expression=dataset, expression_gene="FWD")
        assert all(_violin(ax)[1] is not None for ax in fig.axes[:3])
    finally:
        dataset.close()

    monkeypatch.setattr(browser, "_EXPRESSION_CHUNK", 5)
    got, _, _ = _values(adata, rna, "FWD")
    assert all(np.array_equal(a, b) for a, b in zip(expected, got, strict=True))


def test_a_series_is_drawn_as_given(adata):
    """Values of any sign, a missing one left out, named by the Series upright
    or by `expression_gene` in italics."""
    values = pd.Series(np.linspace(-2, 3, 12), index=[f"CELL{c:02d}" for c in range(12)],
                       name="module score")
    values.iloc[0] = np.nan
    groups, name, italic = _values(adata, values)
    assert (name, italic) == ("module score", False)
    for g, got in zip(SHOW, groups):
        cells = [c for c in range(1, 12) if _group(c) == g]
        np.testing.assert_array_equal(got, values.to_numpy()[cells])
    assert _values(adata, values, "CD3E")[1:] == ("CD3E", True)
    assert _values(adata, values.rename(None))[1] is None

    fig = _figure(adata, expression=values)
    vax, _ = _violin(fig.axes[2])
    lo, hi = values.iloc[1], values.iloc[11]
    np.testing.assert_allclose(vax.get_xlim(), (lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo)))
    assert [t.get_text() for t in fig.texts if t.get_text() == "module score"] == ["module score"]


# --- the violins ----------------------------------------------------------------

# R 4.4's bw.nrd0 of each vector: the interquartile range, then the standard
# deviation where that range is 0, then |x[1]|, then 1.
R_BW_NRD0 = {
    (0, 0, 0, 0, 1, 2, 3.5, 0, 0, 5): 0.74161031160918234,
    (0, 0, 0, 0, 0, 0, 0, 0, 0, 3): 0.53872082504159746,
    (2, 2, 2): 1.4449348111684153,
    (0, 0, 0, 0): 0.68207245492967916,
    (-1.5, 0.25, 4, 2, -3, 7.125): 2.1414618331759678,
}
# R's density(x, bw = bw.nrd0(x), from = min(x), to = max(x), n = 512) of the first
# vector, divided by its maximum, at points 1, 52, 103, ..., 460 and 512.
R_DENSITY_AT = [0, 51, 102, 153, 204, 255, 306, 357, 408, 459, 511]
R_DENSITY = [0.994691, 0.883464, 0.592795, 0.371672, 0.262192, 0.209660, 0.194058,
             0.195312, 0.189852, 0.186180, 0.174774]


def test_the_violin_is_ggplot2s():
    """`geom_violin`'s outline: R's bandwidth, its density from the lowest value
    to the highest, scaled to 1 at the peak."""
    for values, bw in R_BW_NRD0.items():
        assert browser._bw_nrd0(np.array(values, dtype=float)) == pytest.approx(bw, rel=1e-14)
    first = np.array(next(iter(R_BW_NRD0)), dtype=float)
    grid, width = browser._violin_outline(first)
    np.testing.assert_allclose(grid, np.linspace(0, 5, 512))
    # R's density bins the data on a grid, which moves it by about 1e-4.
    np.testing.assert_allclose(width[R_DENSITY_AT], R_DENSITY, atol=1e-3)
    assert width.max() == 1

    # Exactly a Gaussian kernel density at that bandwidth, ties included.
    from scipy.stats import gaussian_kde

    rng = np.random.default_rng(3)
    values = np.log2(1 + rng.poisson(3, 500))
    grid, width = browser._violin_outline(values)
    bw = browser._bw_nrd0(values)
    density = gaussian_kde(values, bw_method=bw / values.std(ddof=1))(grid)
    np.testing.assert_allclose(width, density / density.max(), rtol=1e-10)


def test_violins_sit_beside_their_coverage_rows_in_their_colours(adata):
    """One violin per group, in the group's colour, centred on its coverage row,
    in a column an eighth as wide as the tracks, two margins right of them."""
    plain = _figure(adata)
    rna = _rna()
    fig = _figure(adata, expression=rna, expression_gene="FWD")
    assert len(fig.axes) == len(plain.axes)
    groups, _, _ = _values(adata, rna, "FWD")
    track = fig.axes[0].get_position()
    width_pt = fig.get_size_inches()[0] * 72
    for ax, g, values in zip(fig.axes[:3], SHOW, groups):
        vax, violin = _violin(ax)
        np.testing.assert_allclose(violin.get_facecolor(), ax.collections[0].get_facecolor()[0])
        assert violin.get_edgecolor()[:3] == pytest.approx((0.2, 0.2, 0.2))
        facet, column = ax.get_position(), vax.get_position()
        assert (column.y0, column.y1) == pytest.approx((facet.y0, facet.y1))
        assert column.width == pytest.approx(track.width / 8)
        assert (column.x0 - track.x1) * width_pt == pytest.approx(2 * MARGIN)
        grid, width = browser._violin_outline(values)
        vertices = violin.get_xy()
        np.testing.assert_allclose(vertices[:512, 0], grid)
        np.testing.assert_allclose(vertices[:512, 1], 0.45 * width)
        np.testing.assert_allclose(vertices[512:1024, 1], -0.45 * width[::-1])
        assert vax.get_ylim() == (-0.6, 0.6)
    # The tracks give up the room, from the right.
    before = plain.axes[0].get_position()
    assert track.x0 == pytest.approx(before.x0) and track.width < before.width
    assert (1 - column.x1) * width_pt == pytest.approx(3 * MARGIN)
    # Every cell found is drawn, whatever max_cells.
    sub = _figure(adata, expression=rna, expression_gene="FWD", max_cells=1)
    for a, b in zip(fig.axes[:3], sub.axes[:3]):
        np.testing.assert_array_equal(_violin(a)[1].get_xy(), _violin(b)[1].get_xy())


def test_the_axis_starts_at_zero_and_the_gene_is_named_over_the_column(adata):
    pytest.importorskip("matplotlib")
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    rna = _rna()
    fig = _figure(adata, expression=rna, expression_gene="fwd")
    top = max(v.max() for v in _values(adata, rna, "FWD")[0])
    axes = [_violin(ax)[0] for ax in fig.axes[:3]]
    for vax in axes:
        np.testing.assert_allclose(vax.get_xlim(), (-0.05 * top, 1.05 * top))
    # The axis under the last violin only, from 0.
    assert [vax.spines["bottom"].get_visible() for vax in axes] == [False, False, True]
    labels = [t.get_text() for t in axes[-1].get_xticklabels()]
    assert labels[0] == "0" and len(labels) >= 2
    assert all(0 <= t <= top for t in axes[-1].get_xticks())
    # The gene's name, in italics, centred over the column above the coverage.
    (name,) = [t for t in fig.texts if t.get_text() == "FWD"]
    assert name.get_fontstyle() == "italic" and name.get_fontsize() == pytest.approx(8.8)
    renderer = FigureCanvasAgg(fig).get_renderer()
    box = name.get_window_extent(renderer)
    column = axes[0].get_window_extent(renderer)
    assert (box.x0 + box.x1) / 2 == pytest.approx((column.x0 + column.x1) / 2, abs=1)
    assert box.y0 >= column.y1


def test_a_gene_without_counts_draws_lines_on_an_axis_around_0(adata):
    """ggplot2 widens a range of zero width to 1, and the violin of one value is a
    line across its row."""
    x = _counts()
    x[:, 2] = 0
    fig = _figure(adata, expression=_rna(x), expression_gene="Cd3e")
    for ax in fig.axes[:3]:
        vax, violin = _violin(ax)
        assert vax.get_xlim() == (-0.5, 0.5)
        xy = violin.get_xy()
        assert np.all(xy[:, 0] == 0) and np.abs(xy[:, 1]).max() == pytest.approx(0.45)
    assert [t.get_text() for t in vax.get_xticklabels()] == ["0"]


def test_fonts_and_lines_grow_with_font_size(adata):
    from snapatac2.plotting._browser import _GG_LINE

    rna = _rna()
    for k, kwargs in ((1, {}), (2, dict(font_size=22, figsize=(14, None)))):
        fig = _figure(adata, expression=rna, expression_gene="FWD", **kwargs)
        last, _ = _violin(fig.axes[2])
        assert last.get_xticklabels()[0].get_fontsize() == pytest.approx(8 * k)
        assert last.xaxis.get_major_ticks()[0].tick1line.get_markersize() == pytest.approx(2.75 * k)
        assert last.spines["bottom"].get_linewidth() == pytest.approx(0.5 * _GG_LINE * k)
        assert _violin(fig.axes[0])[1].get_linewidth() == pytest.approx(0.25 * _GG_LINE * k)
        (name,) = [t for t in fig.texts if t.get_text() == "FWD"]
        assert name.get_fontsize() == pytest.approx(8.8 * k)


def test_a_group_with_fewer_than_two_cells_gets_no_violin(adata, caplog):
    """As ggplot2 drops it; the other groups keep theirs and the axis."""
    x = _counts()
    keep = [c for c in range(12) if _group(c) != "B"] + [1]
    rna = _rna(x[keep], cells=[f"CELL{c:02d}" for c in keep])
    with caplog.at_level(logging.WARNING):
        fig = _figure(adata, expression=rna, expression_gene="FWD")
    assert "No violin for B" in caplog.text
    assert [_violin(ax)[1] is not None for ax in fig.axes[:3]] == [True, False, True]
    assert _violin(fig.axes[2])[0].spines["bottom"].get_visible()


def test_both_styles_draw_violins(adata):
    rna = _rna()
    signac = _figure(adata, expression=rna, expression_gene="FWD")
    archr = _figure(adata, expression=rna, expression_gene="FWD", style="archr")
    for a, b in zip(signac.axes[:3], archr.axes[:3]):
        np.testing.assert_array_equal(_violin(a)[1].get_xy(), _violin(b)[1].get_xy())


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
                                                (18, (12, 6.5))])
def test_nothing_overlaps_or_leaves_the_figure(far, font_size, figsize):
    """With the coverage alone, the tracks' x axis runs along the violins', and
    its labels, the longest at the end of the view, stop short of their column; a
    long name stays inside the figure."""
    pytest.importorskip("matplotlib")
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    values = pd.Series(np.arange(6, dtype=float) % 4, index=[f"CELL{c:02d}" for c in range(6)])
    fig = snap.pl.browser_tracks(far, "chr1:118167000-118170000", groupby="grp", peaks=None,
                                 expression=values, expression_gene="AVERYLONGGENENAME",
                                 font_size=font_size, figsize=figsize)
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    renderer = canvas.get_renderer()
    box = fig.get_tightbbox(renderer)
    width, height = fig.get_size_inches()
    assert box.x0 >= 0 and box.y0 >= 0
    assert box.x1 <= width + 1e-3 and box.y1 <= height + 1e-3
    column = _violin(fig.axes[-1])[0]
    left = column.get_window_extent(renderer).x0
    track_labels = [t for t in fig.axes[-1].get_xticklabels() if t.get_text()]
    assert track_labels
    assert max(t.get_window_extent(renderer).x1 for t in track_labels) <= left
    violin_labels = [t for t in column.get_xticklabels() if t.get_text()]
    assert min(t.get_window_extent(renderer).x0 for t in violin_labels) >= max(
        t.get_window_extent(renderer).x1 for t in track_labels)


# --- refusals -------------------------------------------------------------------


def _bad(name):
    x = _counts()
    cells = [f"CELL{c:02d}" for c in range(12)]
    return {
        "no gene": lambda: dict(region=REGION, expression=_rna()),
        "unknown gene": lambda: dict(expression=_rna(), expression_gene="NOPE"),
        "two genes": lambda: dict(expression=_rna(genes=["FWD", "FWD", "Cd3e", "OTHER"]),
                                  expression_gene="FWD"),
        "negative": lambda: dict(expression=_rna(x - 1), expression_gene="FWD"),
        "no cells": lambda: dict(expression=_rna(cells=[c.lower() for c in cells]),
                                 expression_gene="FWD"),
        "repeated cells": lambda: dict(expression=_rna(cells=["CELL00"] * 12),
                                       expression_gene="FWD"),
        "type": lambda: dict(expression=x, expression_gene="FWD"),
        "gene alone": lambda: dict(expression_gene="FWD"),
        "words": lambda: dict(expression=pd.Series(["a"] * 12, index=cells)),
        "infinite": lambda: dict(expression=pd.Series(np.inf, index=cells)),
        "empty": lambda: dict(expression=AnnData(obs=pd.DataFrame(index=cells),
                                                 var=pd.DataFrame(index=GENE_NAMES)),
                              expression_gene="FWD"),
    }[name]()


@pytest.mark.parametrize("name, error, message", [
    ("no gene", ValueError, "expression needs expression_gene, or gene"),
    ("unknown gene", ValueError, "no gene named 'NOPE'"),
    ("two genes", ValueError, "2 genes named 'FWD'"),
    ("negative", ValueError, "finite and non-negative"),
    ("no cells", ValueError, "No cell of expression is in adata"),
    ("repeated cells", ValueError, "expression repeats cell names"),
    ("type", TypeError, "expression must be an AnnData"),
    ("gene alone", ValueError, "expression_gene needs expression"),
    ("words", TypeError, "must hold numbers"),
    ("infinite", ValueError, "infinite"),
    ("empty", ValueError, "expression.X is empty"),
])
@pytest.mark.filterwarnings("ignore:(Variable|Observation) names are not unique")
def test_bad_expression_is_refused(adata, name, error, message):
    pytest.importorskip("matplotlib")
    kwargs = _bad(name)
    region = kwargs.pop("region", None)
    where = dict(region=region) if region else dict(region=None, gene="FWD")
    with pytest.raises(error, match=message):
        snap.pl.browser_tracks(adata, groupby="grp", genes=(GENES, EXONS), peaks=None,
                               **where, **kwargs)
