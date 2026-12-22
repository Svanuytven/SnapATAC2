"""Genome browser tracks, after ArchR's `plotBrowserTrack`."""
from __future__ import annotations

import logging
import re
import zlib
from pathlib import Path
from typing import Literal, Sequence

import numpy as np

# The label `get_coverage` is given for cells that are not drawn. It cannot be a
# group name: obs values are text, and no text label starts with a NUL byte.
_EXCLUDED = "\x00excluded"

# ArchR's colours for the two strands in its gene track (`R/ArchRBrowser.R`,
# `.geneTracks`, `colorMinus` and `colorPlus`).
_PLUS = "#ee2c2c"
_MINUS = "#1c86ee"
_HIGHLIGHT = "#cd2626"

# Signac's colours (`R/visualization.R`): `AnnotationPlot` maps the strand levels
# "+" and "-" to darkblue and darkgreen, `PeakPlot` draws dimgrey, and
# `CoverageTrack` highlights in grey at alpha 0.2.
_SIGNAC_PLUS = "#00008b"
_SIGNAC_MINUS = "#006400"
_SIGNAC_PEAK = "#696969"
_SIGNAC_HIGHLIGHT = "#bebebe"

# Heights of the coverage, peak and gene panels. ArchR's figure puts peaks above
# genes; Signac's `CombineTracks` call puts genes above peaks at 3 to 1.
_HEIGHTS = {"archr": (10, 1.5, 4), "signac": (10, 1, 3)}

# A smoothed track is drawn from at most this many points per group.
_MAX_POINTS = 4000

# ggplot2's sizes, to draw Signac's look at the size its figures come out. A
# font or text size in mm is multiplied by `.pt` (72.27 / 25.4) to give points,
# and so is a line width, but R draws a line width of 1 as 1/96 inch, so a
# linewidth of 1 mm comes out 2.13 pt wide.
_GG_PT = 72.27 / 25.4
_GG_LINE = _GG_PT * 72 / 96


def _parse_region(region) -> tuple[str, int, int]:
    """`chrom`, `start` and `end`, 0-based and half-open.

    Takes `"chr1:1000-2000"`, `"chr1-1000-2000"` (Signac's form), either with
    thousands separators, or a `(chrom, start, end)` tuple. The text forms split
    on the same characters as `bed_utils`, the parser the Rust side uses.
    """
    if isinstance(region, (tuple, list)) and len(region) == 3:
        chrom, start, end = region
    else:
        text = str(region).strip().replace(",", "")
        match = re.fullmatch(r"(.+?)[:\-\t](\d+)[\-\t](\d+)", text)
        if match is None:
            raise ValueError(
                f"Could not read {region!r} as a region: expected 'chrom:start-end'."
            )
        chrom, start, end = match.groups()
    start, end = int(start), int(end)
    if start < 0 or end <= start:
        raise ValueError(
            f"Region {chrom}:{start}-{end} is empty: its end must be after its start."
        )
    return str(chrom), start, end


def _natural_key(name: str):
    """Sort `C2` before `C10`, as ArchR's `gtools::mixedsort` does."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def _obs_column(adata, key: str):
    """`adata.obs[key]`, or an AnnDataSet's column stacked from its AnnData.

    :func:`~snapatac2.metrics.tsse` runs on each AnnData, not on the dataset,
    and a dataset's own obs does not show its members' columns, so the
    dataset falls back to `adata.adatas.obs`, which stacks them in cell order.
    """
    if key in adata.obs:
        return adata.obs[key]
    stacked = getattr(adata, "adatas", None)
    if stacked is not None:
        try:
            return stacked.obs[key]
        except Exception:  # the members lack it too
            pass
    raise KeyError(key)


def _group_labels(adata, groupby) -> np.ndarray:
    """One text label per cell, or None where the cell has no group."""
    if isinstance(groupby, str):
        try:
            values = _obs_column(adata, groupby)
        except KeyError:
            raise KeyError(f"groupby {groupby!r} is not a column of adata.obs.") from None
    else:
        values = groupby
    values = np.asarray(values, dtype=object)
    if values.size != adata.n_obs:
        raise ValueError(
            f"groupby has {values.size} labels but adata has {adata.n_obs} cells."
        )
    out = np.empty(values.size, dtype=object)
    for i, v in enumerate(values):
        missing = v is None or (isinstance(v, float) and np.isnan(v))
        out[i] = None if missing else str(v)
    return out


def _cell_draw(seed: int, group: str, cells: np.ndarray, max_cells: int) -> np.ndarray:
    """`max_cells` of a group's cells, the same ones for the same seed.

    Each group draws from its own generator, seeded by `seed` and the group's
    name, so which other groups are on the figure never changes a group's cells.
    """
    if cells.size <= max_cells:
        return cells
    rng = np.random.default_rng([seed, zlib.crc32(group.encode())])
    return np.sort(rng.choice(cells, size=max_cells, replace=False))


def _track_values(
    adata,
    chrom: str,
    start: int,
    end: int,
    labels: np.ndarray,
    show: Sequence[str],
    *,
    tracks: dict | None = None,
    bin_size: int = 100,
    normalize: Literal["cpm", "tss"] | None = "cpm",
    max_cells: int | None = None,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Binned, normalized Tn5 insertions of each group over one region.

    Returns the values, one row per group of `show` in that order, and the bin
    edges, `start` to `end` in steps of `bin_size` with the last bin cut at
    `end`. Every number on a browser track comes from here, so this is what the
    tests check against an independent count of insertions.
    """
    import snapatac2._snapatac2 as internal

    if bin_size < 1:
        raise ValueError(f"bin_size must be at least 1, got {bin_size}.")
    if normalize not in ("cpm", "tss", None):
        raise ValueError(f"normalize must be 'cpm', 'tss' or None, got {normalize!r}.")
    if max_cells is not None and max_cells < 1:
        raise ValueError(f"max_cells must be at least 1, got {max_cells}.")

    region = f"{chrom}:{start}-{end}"
    n_bins = -(-(end - start) // bin_size)
    edges = np.minimum(start + bin_size * np.arange(n_bins + 1), end)
    cells = {g: np.flatnonzero(labels == g) for g in show}

    if tracks is not None:
        if max_cells is not None:
            raise ValueError(
                "max_cells needs the fragments: a stored track has already summed "
                "its cells, so it cannot be subsampled. Pass tracks=None to draw "
                "a subsample, or drop max_cells to use the stored tracks."
            )
        missing = [g for g in show if g not in tracks]
        if missing:
            raise ValueError(
                f"tracks has no track for {', '.join(missing)}. Pass the dict "
                "ex.pseudobulk_coverage returned, with the same groupby."
            )
        files = [str(tracks[g]) for g in show]
        raw = np.asarray(internal.read_coverage_region(files, region, bin_size), dtype=float)
        if normalize == "cpm":
            # The group's library is the track's own total, so the scaling holds
            # whatever cells or blacklist the track was written with.
            totals = np.asarray(internal.read_coverage_totals(files), dtype=float)
            return _scale(raw, totals / 1e6, show), edges
    else:
        use = np.full(labels.size, _EXCLUDED, dtype=object)
        for g in show:
            if max_cells is not None:
                cells[g] = _cell_draw(seed, g, cells[g], max_cells)
            use[cells[g]] = g
        # `get_coverage` divides by each group's insertions over the whole
        # genome, counting only the cells it is given, so a subsample is scaled
        # by its own library, as ArchR scales by the cells it sampled.
        result = internal.get_coverage(
            adata, region, list(use), bin_size, "cpm" if normalize == "cpm" else None
        )
        raw = np.array(
            [np.asarray(result.get(g, np.zeros(n_bins)), dtype=float) for g in show]
        ).reshape(len(show), n_bins)
        if normalize == "cpm":
            return raw, edges

    if normalize == "tss":
        try:
            n_tss = np.asarray(_obs_column(adata, "n_tss_insertions"), dtype=float)
        except KeyError:
            raise ValueError(
                "normalize='tss' divides by each group's insertions near TSSs, "
                "which snap.metrics.tsse writes to obs['n_tss_insertions']. Run "
                "it first."
            ) from None
        # ArchR scales by 10^4 / the group's summed ReadsInTSS
        # (`R/ArchRBrowser.R`, lines 1281-1301).
        totals = np.array([n_tss[cells[g]].sum() for g in show])
        return _scale(raw, totals / 1e4, show), edges
    return raw, edges


def _scale(raw: np.ndarray, per: np.ndarray, show) -> np.ndarray:
    """Divide each group's row by its factor, warning about an empty group."""
    empty = [g for g, x in zip(show, per) if not x > 0]
    if empty:
        logging.warning(
            "Group %s has nothing to normalize by, so its track is drawn as 0.",
            ", ".join(empty),
        )
    safe = np.where(per > 0, per, np.inf)
    return raw / safe[:, None]


def _axis_top(values: np.ndarray, ylim) -> tuple[float, float]:
    """The shared y range. A float is a quantile of the bins with signal.

    ArchR clips the *data* to its 99.9th percentile (`R/ArchRBrowser.R`, line
    1092), so the tallest bins are drawn flattened. Here only the axis stops
    there and the values are left alone: a peak runs off the top of the panel
    instead of being silently shortened.
    """
    if ylim is None:
        top = float(values.max()) if values.size else 0.0
        return 0.0, top if top > 0 else 1.0
    if isinstance(ylim, (tuple, list)):
        lo, hi = (float(x) for x in ylim)
        if hi <= lo:
            raise ValueError(f"ylim's upper value must be above its lower one, got {ylim}.")
        return lo, hi
    q = float(ylim)
    if not 0 < q <= 1:
        raise ValueError(f"A ylim quantile must be in (0, 1], got {ylim}.")
    signal = values[values > 0]
    if signal.size == 0:
        return 0.0, 1.0
    # numpy's default is R's type 7, which ArchR's `quantile` call uses.
    return 0.0, float(np.quantile(signal, q))


def _read_genes(genes):
    """Genes and exons as polars frames, from a Genome, a path or a pair."""
    import snapatac2 as snap
    from snapatac2.genome import Genome

    if isinstance(genes, tuple) and len(genes) >= 2:
        return genes[0], genes[1]
    path = genes.annotation if isinstance(genes, Genome) else genes
    table, exons, _ = snap.read_gene_annotation(str(Path(path)))
    return table, exons


def _gene_region(table, gene: str, upstream: int, downstream: int):
    """ArchR's window around a gene: its TSS, then `upstream` left, `downstream` right.

    ArchR takes `resize(gene, 1, "start")`, which is strand-aware, then sets the
    strand to `*` before `extendGR`, so the window extends left by `upstream`
    and right by `downstream` in genome coordinates whatever the gene's strand
    (`R/ArchRBrowser.R`, `plotBrowserTrack`).
    """
    names = np.asarray(table["gene_name"], dtype=object)
    hits = np.flatnonzero(np.char.lower(names.astype(str)) == gene.lower())
    if hits.size == 0:
        raise ValueError(f"The annotation has no gene named {gene!r}.")
    if hits.size > 1:
        logging.warning(
            "The annotation has %d genes named %s; the first is drawn.", hits.size, gene
        )
    row = table.row(int(hits[0]), named=True)
    tss = row["start"] if row["strand"] != "-" else row["end"] - 1
    return row["chrom"], max(int(tss) - upstream, 0), int(tss) + downstream + 1


def _pack_rows(lefts: np.ndarray, rights: np.ndarray, gap: float) -> np.ndarray:
    """Put each interval on the lowest row where it clears what is there by `gap`.

    ArchR packs genes the same way (`.geneTracks`, the "collapse iteratively"
    loop), with the median gene width as the gap. Here the intervals already
    include the gene's label, so the gap only has to keep neighbours apart.
    """
    order = np.argsort(lefts, kind="stable")
    row_ends: list[float] = []
    rows = np.zeros(lefts.size, dtype=int)
    for i in order:
        for r, edge in enumerate(row_ends):
            if lefts[i] > edge + gap:
                rows[i] = r
                row_ends[r] = rights[i]
                break
        else:
            rows[i] = len(row_ends)
            row_ends.append(rights[i])
    return rows


def _peak_rows(adata, peaks, chrom: str, start: int, end: int, show):
    """The peak sets to draw, each as (name, starts, ends) inside the view."""
    import polars as pl

    if peaks is None:
        return []
    if isinstance(peaks, str):
        if peaks != "auto":
            raise ValueError(f"peaks must be 'auto', None, a table or a dict, got {peaks!r}.")
        # A backed uns raises RuntimeError, not KeyError, on a missing key,
        # but `in` works on every kind of uns.
        if "reproducible_peaks" not in adata.uns:
            return []
        found = adata.uns["reproducible_peaks"]
        sets = {g: found[g] for g in show if g in found}
    elif isinstance(peaks, dict):
        sets = dict(peaks)
    else:
        sets = {"Peaks": peaks}

    rows = []
    for name, table in sets.items():
        table = pl.from_pandas(table) if not isinstance(table, pl.DataFrame) else table
        if {"chrom", "start", "end"}.issubset(table.columns):
            chroms = np.asarray(table["chrom"], dtype=object)
            starts = np.asarray(table["start"], dtype=np.int64)
            ends = np.asarray(table["end"], dtype=np.int64)
        elif "Peaks" in table.columns:
            parsed = [_parse_region(x) for x in table["Peaks"]]
            chroms = np.array([p[0] for p in parsed], dtype=object)
            starts = np.array([p[1] for p in parsed], dtype=np.int64)
            ends = np.array([p[2] for p in parsed], dtype=np.int64)
        else:
            raise ValueError(
                f"Peak set {name!r} has neither chrom, start and end columns nor "
                "a Peaks column."
            )
        here = (chroms == chrom) & (starts < end) & (ends > start)
        rows.append((str(name), starts[here], ends[here]))
    return rows


def _hue_pal(n: int) -> list[str]:
    """ggplot2's default discrete colours, as `scales::hue_pal()(n)`.

    `n` hues evenly spaced from 15 degrees, at chroma 100 and luminance 65 in
    polar CIELUV. Signac colours its tracks with this palette (`CoverageTrack`).
    scales 1.4 converts with `farver::encode_colour(from = "hcl")`, which runs
    the ColorSpace library's Luv to XYZ to sRGB with a D65 white and rounds
    half to even; this follows it operation for operation, so the hex codes
    come out the same, and the hues follow R's `seq`, which steps from the
    first and ends on the last exactly.
    """
    import math

    first, last = 15.0, 375.0 - 360.0 / n
    if n == 1:
        hues = [first]
    else:
        step = (last - first) / (n - 1)
        hues = [first] + [first + i * step for i in range(1, n - 1)] + [last]
    # farver's "D65" is the chromaticity x = 0.31271, y = 0.32902, not the
    # rounded XYZ 95.047, 100, 108.883 that R's `hcl()` uses.
    white_x, white_y = 0.31271 / 0.32902 * 100, 100.0
    white_z = (1 - 0.31271 - 0.32902) / 0.32902 * 100
    eps, kappa = 216.0 / 24389.0, 24389.0 / 27.0
    out = []
    for hue in hues:
        hue = math.fmod(hue, 360.0)
        lum, chroma = 65.0, 100.0
        h = hue * math.pi / 180
        u, v = math.cos(h) * chroma, math.sin(h) * chroma
        y = ((lum + 16.0) / 116.0) ** 3 if lum > eps * kappa else lum / kappa
        tmp = white_x + 15 * white_y + 3 * white_z
        u_ref, v_ref = 4 * white_x / tmp, 9 * white_y / tmp
        a = (52 * lum / (u + 13 * lum * u_ref) - 1) / 3
        b = -5 * y
        c = -1.0 / 3
        d = y * (39 * lum / (v + 13 * lum * v_ref) - 5)
        x = (d - b) / (a - c)
        z = x * a + b
        x, y, z = (x * 100) / 100, (y * 100) / 100, (z * 100) / 100
        channels = (
            x * 3.2404542 + y * -1.5371385 + z * -0.4985314,
            x * -0.9692660 + y * 1.8760108 + z * 0.0415560,
            x * 0.0556434 + y * -0.2040259 + z * 1.0572252,
        )
        hex_code = "#"
        for value in channels:
            value = (1.055 * value ** (1 / 2.4) - 0.055) if value > 0.0031308 else 12.92 * value
            hex_code += f"{min(max(round(value * 255.0), 0), 255):02X}"
        out.append(hex_code)
    return out


def _palette(palette, every: list[str], show: list[str], style: str = "archr") -> dict:
    """A colour per drawn group, keyed on all groups so a colour never moves.

    Signac's look takes ggplot2's hue palette over all groups, as `CoverageTrack`
    does. ArchR's look takes Matplotlib's `tab10`, or past ten groups `tab20`
    with its strong colours before its pale ones, since `tab20` pairs each
    colour with a paler copy and neighbouring groups would otherwise look alike.
    """
    import matplotlib

    if isinstance(palette, dict):
        missing = [g for g in show if g not in palette]
        if missing:
            raise ValueError(f"palette has no colour for {', '.join(missing)}.")
        return {g: palette[g] for g in show}
    if palette is not None:
        cycle = list(palette)
    elif style == "signac":
        cycle = _hue_pal(len(every))
    elif len(every) <= 10:
        cycle = list(matplotlib.colormaps["tab10"].colors)
    else:
        colors = matplotlib.colormaps["tab20"].colors
        cycle = list(colors[0::2]) + list(colors[1::2])
    cycle = [matplotlib.colors.to_hex(c) for c in cycle]
    return {g: cycle[every.index(g) % len(cycle)] for g in show}


def _window_values(
    adata,
    chrom: str,
    start: int,
    end: int,
    labels: np.ndarray,
    show: Sequence[str],
    *,
    window: int,
    max_points: int = _MAX_POINTS,
    **kwargs,
) -> tuple[np.ndarray, np.ndarray]:
    """Insertions in a window of `window` bp centred on each base, thinned to draw.

    This is Signac's smoothing: `CoverageTrack` takes a per-base cut matrix and
    a centred `RcppRoll::roll_sum` over `window` bases, which for 100 reaches 49
    to the left and 50 to the right. Here the bases are read past both ends of
    the region, so the curve reaches its edges, where Signac drops the windows
    that run off them.

    Returns the drawn positions and the values, one row per group of `show`,
    after `_thin`. `kwargs` go to `_track_values`, which normalizes each base.
    """
    if window < 1:
        raise ValueError(f"bin_size must be at least 1, got {window}.")
    left = (window - 1) // 2
    right = window - 1 - left
    q_start = max(start - left, 0)
    per_base, _ = _track_values(
        adata, chrom, q_start, end + right, labels, show, bin_size=1, **kwargs
    )
    # Bases before the chromosome start hold nothing.
    per_base = np.pad(per_base, ((0, 0), (left - (start - q_start), 0)))
    csum = np.zeros((per_base.shape[0], per_base.shape[1] + 1))
    np.cumsum(per_base, axis=1, out=csum[:, 1:])
    # A window of zeros adds exact zeros to the running sum, so an empty window
    # comes out exactly 0, not as rounding noise.
    width = end - start
    sums = csum[:, window:window + width] - csum[:, :width]
    return _thin(start, sums, max_points)


def _thin(x0: int, sums: np.ndarray, max_points: int = _MAX_POINTS):
    """At most `max_points` points per row, each the maximum of its stretch of bases.

    Signac draws a random sample of 3,000 positions (`slice_sample` after
    `set.seed(1234)`), which can miss a peak narrower than the gaps between
    them. Keeping each stretch's maximum loses no peak, lowers none, and needs
    no seed. Returns the centre of each stretch and its maximum.
    """
    n, width = sums.shape
    step = max(1, -(-width // max_points))
    n_out = -(-width // step)
    # Values are never negative, so the zeros padding the last stretch cannot
    # become its maximum unless the stretch holds nothing.
    padded = np.zeros((n, n_out * step))
    padded[:, :width] = sums
    thinned = padded.reshape(n, n_out, step).max(axis=2)
    lo = x0 + step * np.arange(n_out)
    hi = np.minimum(lo + step, x0 + width)
    return (lo + hi) / 2, thinned


def _text_width(text: str, size: float, italic: bool = False) -> float:
    """Width of `text` in points, set in Matplotlib's default font."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath

    if not text.strip():
        return 0.0
    prop = FontProperties(size=size, style="italic" if italic else "normal")
    return float(TextPath((0, 0), text, prop=prop).get_extents().width)


def _gene_rows(table, chrom, start, end, axes_width_in: float, fontsize: float, italic: bool):
    """The genes in view and their rows, packed so neither bodies nor labels collide.

    Returns (name, left, right, strand, row) for each gene, clipped to the view,
    and the number of rows. Signac stacks only genes within 1 kb of each other
    (`record_overlapping`), so neighbouring labels can still overlap there.
    """
    if table is None:
        return [], 0
    g_chrom = np.asarray(table["chrom"], dtype=object)
    g_start = np.asarray(table["start"], dtype=np.int64)
    g_end = np.asarray(table["end"], dtype=np.int64)
    here = np.flatnonzero((g_chrom == chrom) & (g_start < end) & (g_end > start))
    if here.size == 0:
        return [], 0
    width = end - start
    bp_per_pt = width / (axes_width_in * 72)
    names = [str(table["gene_name"][int(i)]) for i in here]
    left = np.maximum(g_start[here], start)
    right = np.minimum(g_end[here], end)
    centre = (left + right) / 2
    half = np.array([_text_width(n, fontsize, italic) for n in names]) * bp_per_pt / 2
    rows = _pack_rows(
        np.minimum(left, centre - half), np.maximum(right, centre + half), gap=0.01 * width
    )
    strands = np.asarray(table["strand"], dtype=object)[here]
    return list(zip(names, left, right, strands, rows)), int(rows.max()) + 1


def _exons_in_view(exon_table, chrom, start, end):
    """Exon starts, ends and gene names inside the view."""
    e_chrom = np.asarray(exon_table["chrom"], dtype=object)
    e_start = np.asarray(exon_table["start"], dtype=np.int64)
    e_end = np.asarray(exon_table["end"], dtype=np.int64)
    e_name = (
        np.asarray(exon_table["gene_name"], dtype=object)
        if "gene_name" in exon_table.columns else np.full(e_chrom.size, None)
    )
    here = (e_chrom == chrom) & (e_start < end) & (e_end > start)
    return np.maximum(e_start[here], start), np.minimum(e_end[here], end), e_name[here]


def _highlights(highlight, chrom, start, end) -> list[tuple[int, int]]:
    """Highlighted stretches on the drawn chromosome, clipped to the view."""
    out = []
    for item in highlight or []:
        if isinstance(item, (tuple, list)) and len(item) == 2:
            a, b = item
        else:
            h_chrom, a, b = _parse_region(item)
            if h_chrom != chrom:
                continue
        if b > start and a < end:
            out.append((max(a, start), min(b, end)))
    return out


def _signif(value: float) -> str:
    """`value` to 3 significant digits, written out as R writes 39600, not 3.96e+04."""
    return np.format_float_positional(float(f"{value:.3g}"), trim="-")


_UNITS = {
    "cpm": "Insertions per million",
    "tss": "Insertions per 10$^4$ TSS insertions",
    None: "Insertions",
}


def browser_tracks(
    adata,
    region=None,
    *,
    gene: str | None = None,
    upstream: int = 50_000,
    downstream: int = 50_000,
    groupby: str | Sequence,
    groups: Sequence[str] | None = None,
    tracks: dict | None = None,
    peaks="auto",
    genes=None,
    highlight: Sequence | None = None,
    bin_size: int = 100,
    normalize: Literal["cpm", "tss"] | None = "cpm",
    ylim: float | tuple[float, float] | None = 0.999,
    max_cells: int | None = None,
    seed: int = 0,
    palette: dict | Sequence | None = None,
    height_ratios: tuple[float, float, float] | None = None,
    style: Literal["signac", "archr"] = "signac",
    out_file: Path | str | None = None,
):
    """Plot genome browser tracks of grouped cells over one region.

    Tn5 insertion coverage of each group on one shared scale, with called peaks
    and genes, as ArchR's `plotBrowserTrack` and Signac's `CoveragePlot` draw
    it. The figure is Matplotlib's, and a PDF keeps its text editable. Install
    ``matplotlib`` before calling it.

    Two looks, over the same insertion counts and normalization:

    - ``style="signac"`` (default) is Signac's: each base's insertions summed
      over a window of `bin_size` bp sliding along the region, drawn as filled
      areas in panels that touch, with group names in strips on the left,
      genes above peaks, gene bodies carrying strand arrows, and ggplot2's
      colours, fonts and line widths.
    - ``style="archr"`` is ArchR's: insertions in fixed tiles of `bin_size` bp,
      drawn as bars, with peaks above genes and the region as a title.

    Coverage counts insertions, both ends of a paired fragment and the 5' end of
    a single-end read, as :func:`~snapatac2.pl.coverage` does. With `tracks`
    from :func:`~snapatac2.ex.pseudobulk_coverage` a region is read from the
    stored tracks, which costs the size of the region rather than the depth of
    the data. Without them the fragments of every cell are read once.

    Differences from ArchR
    ----------------------
    - ArchR's track counts, per tile, the cells with at least one fragment
      *start* in it: its "ends" block re-reads `start(cellFragsRegion)`
      (`R/ArchRBrowser.R`, lines 1327-1332), so fragment ends are never counted,
      and a cell counts once however many insertions it has there. This counts
      insertions at both ends.
    - ArchR subsamples each group to `maxCells = 500` cells, unseeded, so the
      same project gives a different figure on each call. ArchR's own docs give
      the reason as speed: more cells give "increased resolution... at the
      expense of increased processing time". Stored tracks remove that cost, so
      every cell is used by default. `max_cells` draws a subsample when wanted,
      the same cells for the same `seed`.
    - ArchR clips the data to the 99.9th percentile of the bins with signal
      (line 1092). Here `ylim` sets where the axis stops and the values are left
      alone, so a tall peak runs off the panel instead of being flattened.
    - The default normalization is insertions per million insertions of the
      group. `normalize="tss"` is ArchR's default, `10^4 / ` the group's summed
      insertions near TSSs, and reproduces its scaling.

    Differences from Signac
    -----------------------
    - Signac divides each group by its cells times their mean count in the
      peak matrix (`nCount`), and multiplies by the median of that factor over
      every group of `group.by` (`ApplyMatrixByGroup`), so its unit depends on
      the other groups in the object. `normalize` applies here as in ArchR's
      look.
    - Signac draws 3,000 randomly sampled positions, which can miss a narrow
      peak in a wide region. Here each track is thinned to at most 4,000
      points by keeping the maximum of each stretch of bases, so no peak is lost
      or lowered and no seed is needed.
    - Signac clips the data at `ymax`, and its `"q95"` means 95% of the
      maximum. `ylim` here is a quantile and clips nothing.
    - Signac drops the first and last half window, where the window runs off
      the region. Here the window reads past both ends, so the curve reaches
      the edges, and the region fills the panel, where ggplot2 pads it by 5%
      on each side.
    - Signac's cut matrix places each insertion 2 or 3 bp left of its position:
      `SingleFileCutMatrix` subtracts `start + 1` of the 1-based region from the
      0-based fragment coordinates (`R/utilities.R`, lines 1696-1698). Here
      insertions sit where :func:`~snapatac2.pp.import_fragments` puts them.

    Anti-Patterns
    -------------
    - Do NOT pass `max_cells` together with `tracks`: a stored track has already
      summed its cells. The call raises rather than ignore one of them.
    - Do NOT use `normalize="tss"` before :func:`~snapatac2.metrics.tsse`, which
      writes the `obs["n_tss_insertions"]` it divides by.
    - Do NOT normalize stored `tracks` by TSS unless
      :func:`~snapatac2.ex.pseudobulk_coverage` was given the same `groupby` as
      here. The TSS insertions are summed over this `groupby`'s cells, while a
      track written with another `groupby`, or with None, which covers only the
      cells of the group's replicates, holds other cells.

    Parameters
    ----------
    adata
        AnnData, backed AnnData or AnnDataSet with fragments.
    region
        Region to draw, as ``"chrom:start-end"`` (0-based, half-open),
        ``"chrom-start-end"`` or a ``(chrom, start, end)`` tuple. Give this or
        `gene`.
    gene
        Draw the window around this gene's TSS instead, found in `genes`.
    upstream
        With `gene`, how far the window reaches left of the TSS.
    downstream
        With `gene`, how far the window reaches right of the TSS.
    groupby
        Group of each cell: a key of `adata.obs` or one label per cell.
    groups
        Groups to draw, in this order. Default: all of them, sorted so that
        `C2` comes before `C10`.
    tracks
        Stored group tracks, the dict :func:`~snapatac2.ex.pseudobulk_coverage`
        returns. If None, coverage is counted from the fragments.
    peaks
        Peak sets to draw with the coverage. ``"auto"`` draws one row per
        group from :func:`~snapatac2.tl.reproducible_peaks`'s result if there
        is one. A table, with `chrom`, `start` and `end` columns or a `Peaks`
        column of ``"chrom:start-end"`` as :func:`~snapatac2.tl.merge_peaks`
        writes, draws one row; a dict of tables draws one row per entry. None
        draws none.
    genes
        Gene annotation: a :class:`~snapatac2.genome.Genome`, a GTF or GFF
        path, or the first two frames of
        :func:`~snapatac2.read_gene_annotation`. None draws no gene panel.
    highlight
        Regions to shade, each as `region` is given, or as a ``(start, end)``
        pair on the drawn chromosome: across the coverage with
        ``style="signac"``, as Signac does, and across every panel with
        ``style="archr"``.
    bin_size
        Width in base pairs over which insertions are summed: a window sliding
        along the region with ``style="signac"`` (Signac's `window`), fixed
        tiles with ``style="archr"`` (ArchR's `tileSize`). Both default to 100.
    normalize
        ``"cpm"``: insertions per million insertions of the group.
        ``"tss"``: insertions per 10,000 of the group's insertions near TSSs,
        ArchR's scaling. None: raw insertions.
    ylim
        Where the shared y axis stops. A float in (0, 1] is a quantile of the
        drawn values with signal, a pair is the range itself, None is the
        maximum.
    max_cells
        Draw at most this many cells per group, from the fragments. None uses
        every cell.
    seed
        Seed for `max_cells`. The same seed draws the same cells, and each
        group draws its own, so adding a group to the figure changes no other.
    palette
        Colour of each group, as a dict or a sequence in the order of all
        groups. Default: ggplot2's hue palette with ``style="signac"``,
        Matplotlib's `tab10` (`tab20` past ten groups) with ``style="archr"``,
        keyed on every group in `groupby`, so a group keeps its colour when
        others are left out.
    height_ratios
        Heights of the coverage, peak and gene panels. None takes the style's
        own: 10, 1 and 3 for Signac's, 10, 1.5 and 4 for ArchR's.
    style
        ``"signac"`` or ``"archr"``, the look described above.
    out_file
        Save the figure here. A PDF or SVG keeps its text editable.

    Returns
    -------
    matplotlib.figure.Figure
        The figure, also saved to `out_file` if given.

    See Also
    --------
    snapatac2.ex.pseudobulk_coverage : Store the tracks this reads.
    snapatac2.metrics.tsse : Count the TSS insertions `normalize="tss"` needs.
    snapatac2.pl.coverage : A quicker plot of coverage alone.

    Examples
    --------
    >>> import snapatac2 as snap
    >>> adata = snap.read(snap.datasets.pbmc5k(type="annotated_h5ad"), backed=None)
    >>> snap.tl.pseudobulk(adata, groupby="cell_type", sample_key=None)
    >>> tracks = snap.ex.pseudobulk_coverage(adata, groupby="cell_type")
    >>> fig = snap.pl.browser_tracks(
    ...     adata, gene="CD3E", groupby="cell_type", tracks=tracks,
    ...     genes=snap.genome.hg38, out_file="CD3E.pdf",
    ... )
    """
    import matplotlib

    if style not in ("signac", "archr"):
        raise ValueError(f"style must be 'signac' or 'archr', got {style!r}.")
    if (region is None) == (gene is None):
        raise ValueError("Give exactly one of region and gene.")
    gene_table = exon_table = None
    if genes is not None:
        gene_table, exon_table = _read_genes(genes)
    if gene is not None:
        if gene_table is None:
            raise ValueError("gene needs genes, the annotation to find it in.")
        chrom, start, end = _gene_region(gene_table, gene, upstream, downstream)
    else:
        chrom, start, end = _parse_region(region)

    labels = _group_labels(adata, groupby)
    every = sorted({x for x in labels if x is not None}, key=_natural_key)
    show = list(groups) if groups is not None else every
    unknown = [g for g in show if g not in set(every)]
    if unknown:
        raise ValueError(f"groupby has no group {', '.join(map(str, unknown))}.")
    if not show:
        raise ValueError("There are no groups to draw.")

    counting = dict(tracks=tracks, normalize=normalize, max_cells=max_cells, seed=seed)
    if style == "signac":
        x, values = _window_values(
            adata, chrom, start, end, labels, show, window=bin_size, **counting
        )
    else:
        values, x = _track_values(
            adata, chrom, start, end, labels, show, bin_size=bin_size, **counting
        )

    view = dict(
        chrom=chrom, start=start, end=end, show=show, x=x, values=values,
        ylim=_axis_top(values, ylim), colours=_palette(palette, every, show, style),
        peak_sets=_peak_rows(adata, peaks, chrom, start, end, show),
        gene_table=gene_table, exon_table=exon_table, unit=_UNITS[normalize],
        heights=height_ratios if height_ratios is not None else _HEIGHTS[style],
        highlights=_highlights(highlight, chrom, start, end),
    )
    fig = _draw_signac(**view) if style == "signac" else _draw_archr(**view)

    if out_file is not None:
        with matplotlib.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42,
                                    "svg.fonttype": "none"}):
            fig.savefig(out_file, bbox_inches="tight")
    return fig


def _draw_archr(chrom, start, end, show, x, values, ylim, colours, peak_sets,
                gene_table, exon_table, unit, heights, highlights):
    """ArchR's layout: bars per tile, peaks above genes, the region as a title."""
    import matplotlib.ticker
    from matplotlib.figure import Figure
    from matplotlib.patches import Rectangle

    y0, y1 = ylim
    # Matplotlib's default margins leave the axes 0.775 of a 7 inch figure.
    gene_rows, n_gene_rows = _gene_rows(
        gene_table, chrom, start, end, 7 * 0.775, fontsize=6, italic=True
    )
    n = len(show)
    panels = [heights[0] / n] * n
    if peak_sets:
        panels.append(heights[1] * max(1, len(peak_sets)) / 2)
    if gene_rows:
        panels.append(heights[2] * max(1, n_gene_rows) / 3)
    fig = Figure(figsize=(7, max(3.0, 0.35 * sum(panels) + 0.8)))
    grid = fig.add_gridspec(len(panels), 1, height_ratios=panels, hspace=0.08)
    axes = [fig.add_subplot(grid[i, 0]) for i in range(len(panels))]
    for ax in axes[1:]:
        ax.sharex(axes[0])

    for ax, g, row in zip(axes, show, values):
        ax.fill_between(np.repeat(x, 2)[1:-1], np.repeat(row, 2), 0,
                        color=colours[g], linewidth=0)
        ax.set_ylim(y0, y1)
        ax.set_yticks([])
        ax.text(1.005, 0.5, g, transform=ax.transAxes, va="center", ha="left", fontsize=7)
        ax.text(0.002, 0.95, f"[{_signif(y0)}-{_signif(y1)}]", transform=ax.transAxes,
                va="top", ha="left", fontsize=5.5, color="0.35")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_title(f"{chrom}:{start}-{end}", fontsize=8, loc="left")
    fig.text(0.07, 1 - 0.5 * sum(panels[:n]) / sum(panels) * 0.9, unit,
             rotation=90, va="center", ha="right", fontsize=7)

    k = n
    if peak_sets:
        ax = axes[k]
        k += 1
        for r, (name, s, e) in enumerate(peak_sets):
            colour = colours.get(name, "0.25")
            for a, b in zip(s, e):
                ax.add_patch(Rectangle((max(a, start), r + 0.15), min(b, end) - max(a, start),
                                       0.7, color=colour, linewidth=0))
        ax.set_ylim(len(peak_sets), 0)
        ax.set_yticks(np.arange(len(peak_sets)) + 0.5)
        ax.set_yticklabels([p[0] for p in peak_sets], fontsize=6)
        ax.tick_params(axis="y", length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)

    if gene_rows:
        ax = axes[k]
        e_start, e_end, e_name = _exons_in_view(exon_table, chrom, start, end)
        for name, left, right, strand, row in gene_rows:
            colour = _MINUS if strand == "-" else _PLUS
            y = row + 0.5
            tail, head = (right, left) if strand == "-" else (left, right)
            ax.annotate("", xy=(head, y), xytext=(tail, y),
                        arrowprops=dict(arrowstyle="-|>", color=colour, lw=0.8,
                                        mutation_scale=6, shrinkA=0, shrinkB=0))
            for a, b in zip(e_start[e_name == name], e_end[e_name == name]):
                ax.add_patch(Rectangle((a, y - 0.22), b - a, 0.44, color=colour, linewidth=0))
            ax.text((left + right) / 2, y - 0.3, name, ha="center", va="bottom",
                    fontsize=6, style="italic")
        ax.set_ylim(n_gene_rows, -0.1)
        ax.set_yticks([])
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)

    for ax in axes:
        for a, b in highlights:
            ax.axvspan(a, b, color=_HIGHLIGHT, alpha=0.15, linewidth=0)
    axes[0].set_xlim(start, end)
    for ax in axes[:-1]:
        ax.tick_params(axis="x", labelbottom=False, length=0)
    axes[-1].tick_params(axis="x", labelsize=6)
    axes[-1].xaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1e6:,.3f}")
    )
    axes[-1].set_xlabel(f"{chrom} (Mb)", fontsize=7)
    return fig


def _draw_signac(chrom, start, end, show, x, values, ylim, colours, peak_sets,
                 gene_table, exon_table, unit, heights, highlights):
    """Signac's figure: `CoverageTrack`, `AnnotationPlot` and `PeakPlot` stacked
    by `CombineTracks`, in the `theme_classic` of ggplot2 they are drawn with.

    Filled coverage in facets that touch, each group named in a strip between
    the axis line and its panel; genes above peaks; gene bodies with an open
    arrowhead every 1/50 of the view; exons as thick bars. Sizes are ggplot2's
    at its base size of 11 pt, and positions are laid out in points as its
    panels are, so the figure keeps them at any height.
    """
    import matplotlib.ticker
    from matplotlib.collections import LineCollection
    from matplotlib.figure import Figure

    # theme_classic(base_size = 11): titles 11 pt, axis and strip text 8.8 pt,
    # lines 0.5 mm, ticks 2.75 pt, margins 5.5 pt. Text colours are ink,
    # grey10 for strips and grey30 for axis text.
    title_size, small_size, gene_size = 11.0, 8.8, 2.5 * _GG_PT
    axis_lw, tick_len, margin = 0.5 * _GG_LINE, 2.75, 5.5
    grey10, grey30 = "#1A1A1A", "#4D4D4D"

    y0, y1 = ylim
    width_in = 7.0
    width_pt = width_in * 72
    # Left to right: the margin, the axis titles (two lines for the coverage),
    # their 2.75 pt margin, the ticks, the axis line, the strip, the panel.
    title_pt = 2 * title_size
    axis_pt = margin + title_pt + 2.75 + tick_len
    names = list(show) + ([p[0] for p in peak_sets] if len(peak_sets) > 1 else [])
    strip_pt = 2 * 4.4 + max(_text_width(g, small_size) for g in names)
    left_pt = axis_pt + strip_pt
    panel_pt = width_pt - left_pt - 3 * margin
    gene_rows, n_gene_rows = _gene_rows(
        gene_table, chrom, start, end, panel_pt / 72, fontsize=gene_size, italic=False
    )

    # Top to bottom: the coverage, genes and peaks, 11 pt apart as patchwork
    # stacks plots, then the x axis under the last one.
    blocks = [heights[0]]
    if gene_rows:
        # Signac keeps the gene panel at 3 whatever the rows, which crowds a
        # label onto the exons of its gene by the third row. Past two rows the
        # panel grows to keep about 40 pt between rows.
        blocks.append(heights[2] * max(1.0, (n_gene_rows - 0.5) / 1.6))
    if peak_sets:
        blocks.append(heights[1] * len(peak_sets))
    height_in = max(3.0, 0.35 * sum(blocks) + 0.8)
    height_pt = height_in * 72
    below_pt = tick_len + 2.2 + 1.2 * small_size + 2.75 + 1.2 * title_size + margin
    free_pt = height_pt - margin - below_pt - 2 * margin * (len(blocks) - 1)
    spans, top = [], margin
    for b in blocks:
        spans.append((top, free_pt * b / sum(blocks)))
        top += spans[-1][1] + 2 * margin
    fig = Figure(figsize=(width_in, height_in))

    def add_axes(top, h):
        return fig.add_axes([left_pt / width_pt, 1 - (top + h) / height_pt,
                             panel_pt / width_pt, h / height_pt])

    facet = spans[0][1] / len(show)
    axes = [add_axes(spans[0][0] + i * facet, facet) for i in range(len(show))]
    axes += [add_axes(t, h) for t, h in spans[1:]]
    for ax in axes[1:]:
        ax.sharex(axes[0])
    for ax in axes:
        for side in ("top", "right", "bottom"):
            ax.spines[side].set_visible(False)
        # patchwork lines every plot's axis up with the coverage axis, which
        # its strips push out.
        ax.spines["left"].set_position(("outward", strip_pt))
        ax.spines["left"].set_linewidth(axis_lw)
        ax.tick_params(axis="x", bottom=False, labelbottom=False)
        ax.tick_params(axis="y", left=False, labelleft=False)

    def side_title(text, top, h):
        fig.text((margin + title_pt / 2) / width_pt, 1 - (top + h / 2) / height_pt, text,
                 rotation=90, ha="center", va="center", fontsize=title_size,
                 linespacing=0.95)

    def strip(ax, text, y=0.5, coords="axes fraction"):
        ax.annotate(text, xy=(0, y), xycoords=("axes fraction", coords),
                    xytext=(-strip_pt / 2, 0), textcoords="offset points",
                    ha="center", va="center", fontsize=small_size, color=grey10)

    # Coverage. ggplot2 pads a continuous axis by 5% of its range at each end,
    # so the zero line sits inside the panel, and its breaks, unlabelled here,
    # stay within the limits. The thinned points are stretch centres, so the
    # first and last values are carried to the edges of the view.
    pad = 0.05 * (y1 - y0)
    breaks = matplotlib.ticker.MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]).tick_values(y0, y1)
    breaks = breaks[(breaks >= y0 - 1e-9 * (y1 - y0)) & (breaks <= y1 + 1e-9 * (y1 - y0))]
    xs = np.concatenate([[start], x, [end]])
    for ax, g, row in zip(axes, show, values):
        ax.fill_between(xs, np.concatenate([[row[0]], row, [row[-1]]]), 0,
                        color=colours[g], linewidth=0)
        ax.axhline(0, color="black", linewidth=0.1 * _GG_LINE)  # geom_hline(size = 0.1)
        ax.set_ylim(y0 - pad, y1 + pad)
        ax.set_yticks(breaks)
        ax.tick_params(axis="y", left=True, length=tick_len, width=axis_lw)
        strip(ax, g)
        # Signac shades the coverage only (`CoverageTrack`'s `geom_rect`).
        for a, b in highlights:
            ax.axvspan(a, b, color=_SIGNAC_HIGHLIGHT, alpha=0.2, linewidth=0)
    side_title(f"{unit}\n(range {_signif(y0)} - {_signif(y1)})", spans[0][0], spans[0][1])

    k = len(show)
    if gene_rows:
        ax = axes[k]
        top, h = spans[1]
        k += 1
        side_title("Genes", top, h)
        # Rows count up from 1 at the bottom, each label 0.2 above its gene,
        # in the limits AnnotationPlot sets, padded by ggplot2's 5%.
        lo, hi = 0.9, n_gene_rows + 0.4
        ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
        e_start, e_end, e_name = _exons_in_view(exon_table, chrom, start, end)
        # An open arrowhead every 1/50 of the view (Signac's `split_body`) and
        # one at the end of each gene body, its arms 0.04 inch at 45 degrees.
        tick = (end - start) / 50
        arm = 0.04 * np.cos(np.radians(45))
        dx = arm * (end - start) / (panel_pt / 72)
        dy = arm * 1.1 * (hi - lo) / (h / 72)
        bodies, exons, heads, body_colours, exon_colours, head_colours = [], [], [], [], [], []
        for name, gl, gr, strand, row in gene_rows:
            colour = _SIGNAC_MINUS if strand == "-" else _SIGNAC_PLUS
            y = row + 1
            bodies.append([(gl, y), (gr, y)])
            body_colours.append(colour)
            for a, b in zip(e_start[e_name == name], e_end[e_name == name]):
                exons.append([(a, y), (b, y)])
                exon_colours.append(colour)
            ticks = list(gl + tick * np.arange(int((gr - gl) // tick) + 1)) if gr - gl > tick else [gr]
            if strand == "-":
                # `ends = "first"`: each 1 bp segment's head at its start, and
                # the body's at the gene's left end.
                heads += [[(at + dx, y - dy), (at, y), (at + dx, y + dy)] for at in ticks + [gl]]
            else:
                heads += [[(at - dx, y - dy), (at, y), (at - dx, y + dy)]
                          for at in [min(t + 1, gr) for t in ticks] + [gr]]
            head_colours += [colour] * (len(ticks) + 1)
            ax.text((gl + gr) / 2, y + 0.2, name, ha="center", va="center", fontsize=gene_size)
        ax.add_collection(LineCollection(exons, colors=exon_colours, linewidths=3 * _GG_LINE,
                                         capstyle="butt"))
        ax.add_collection(LineCollection(bodies, colors=body_colours,
                                         linewidths=0.5 * _GG_LINE, capstyle="butt"))
        ax.add_collection(LineCollection(heads, colors=head_colours, linewidths=0.5 * _GG_LINE,
                                         capstyle="butt", joinstyle="round"))

    if peak_sets:
        ax = axes[k]
        top, h = spans[-1]
        side_title("Peaks", top, h)
        n = len(peak_sets)
        # One row per set, the first on top. One set sits mid-panel, where
        # ggplot2 puts the single y value of `PeakPlot`.
        ax.set_ylim(-0.5, n - 0.5)
        for r, (name, s, e) in enumerate(peak_sets):
            y = n - 1 - r
            colour = colours.get(name, _SIGNAC_PEAK) if n > 1 else _SIGNAC_PEAK
            ax.add_collection(LineCollection(
                [[(a, y), (b, y)] for a, b in zip(np.maximum(s, start), np.minimum(e, end))],
                colors=colour, linewidths=2 * _GG_LINE, capstyle="butt"))
            if n > 1:
                strip(ax, name, y=y, coords="data")

    axes[0].set_xlim(start, end)
    last = axes[-1]
    last.spines["bottom"].set_visible(True)
    last.spines["bottom"].set_linewidth(axis_lw)
    last.tick_params(axis="x", bottom=True, labelbottom=True, length=tick_len, width=axis_lw,
                     labelsize=small_size, labelcolor=grey30, pad=2.2)
    last.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    last.set_xlabel(f"{chrom} position (bp)", fontsize=title_size, labelpad=2.75)
    return fig
