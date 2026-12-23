"""Genome browser tracks, after ArchR's `plotBrowserTrack`."""
from __future__ import annotations

import functools
import logging
import re
import zlib
from pathlib import Path
from typing import Literal, Sequence

import numpy as np

from snapatac2._utils import _group_labels, _natural_key, _obs_column

# The label `get_coverage` is given for cells that are not drawn. It cannot be a
# group name: obs values are text, and no text label starts with a NUL byte.
_EXCLUDED = "\x00excluded"

# Signac's colours (`R/visualization.R`): `AnnotationPlot` maps the strand levels
# "+" and "-" to darkblue and darkgreen, `PeakPlot` draws dimgrey, and
# `CoverageTrack` highlights in grey at alpha 0.2.
_PLUS = "#00008b"
_MINUS = "#006400"
_PEAK = "#696969"
_SHADE = "#bebebe"

# Heights of the coverage, gene, peak, motif and link panels, top to bottom: all
# but the motif panel's as Signac's `CoveragePlot` hands them to `CombineTracks`
# (`R/visualization.R`, line 1358). The peak and motif panels take theirs once
# per row.
_HEIGHTS = (10, 3, 1, 1, 3)

# A motif match is shaded from this share of Matplotlib's "Greys", at the motif's
# cut-off, to black, at its best possible score.
_MOTIF_LIGHT = 0.3

# With enrichment results, motifs are drawn at an adjusted p-value at most this,
# among those with a hit in the region.
_MOTIF_FDR = 0.05

# A smoothed track is drawn from at most this many points per group.
_MAX_POINTS = 4000

# The expression column's width, as a share of the tracks'. Signac's `CoveragePlot`
# gives it a tenth (`widths <- c(10, length(features))`).
_EXPRESSION_WIDTH = 1 / 8

# Cells of `expression` read at a time.
_EXPRESSION_CHUNK = 2000

# ggplot2's `geom_violin`: the density at 512 points, outlined in grey20.
_VIOLIN_POINTS = 512
_VIOLIN_LINE = "#333333"

# Signac's `LinkPlot` (`R/visualization.R`, line 2249) colours links with
# `scale_color_gradient2(low = "red", mid = "grey", high = "blue")` (line 2320)
# and draws them from a baseline in R's "grey".
_LINK_LOW, _LINK_MID, _LINK_HIGH = "#FF0000", "#BEBEBE", "#0000FF"

# sRGB to CIE XYZ, and the D65 white, as farver converts colours for ggplot2.
_SRGB_TO_XYZ = np.array([
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
])
_D65 = np.array([0.95047, 1.0, 1.08883])

# ggplot2's sizes, to draw Signac's layout at the size its figures come out. A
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
    window: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Binned, normalized Tn5 insertions of each group over one region.

    Returns the values, one row per group of `show` in that order, and the bin
    edges, `start` to `end` in steps of `bin_size` with the last bin cut at
    `end`. Every number on a browser track comes from here, so this is what the
    tests check against an independent count of insertions.

    With `window`, a bin's value is instead the largest sum of a window of
    `window` bases centred on one of its bases, as RcppRoll's centred
    `roll_sum` reaches: `(window - 1) // 2` bases left, the rest right. Rust
    sums those from the insertions within reach of the region, so memory
    grows with the insertions there, not with the region's width.
    """
    import snapatac2._snapatac2 as internal

    if bin_size < 1:
        raise ValueError(f"bin_size must be at least 1, got {bin_size}.")
    if normalize not in ("cpm", "tss", None):
        raise ValueError(f"normalize must be 'cpm', 'tss' or None, got {normalize!r}.")
    if max_cells is not None and max_cells < 1:
        raise ValueError(f"max_cells must be at least 1, got {max_cells}.")

    region = f"{chrom}:{start}-{end}"
    if window is not None:
        left = (window - 1) // 2
        right = window - 1 - left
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
        if window is None:
            raw = internal.read_coverage_region(files, region, bin_size)
        else:
            raw = internal.read_coverage_window(files, region, left, right, bin_size)
        raw = np.asarray(raw, dtype=float).reshape(len(show), n_bins)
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
        how = "cpm" if normalize == "cpm" else None
        if window is None:
            result = internal.get_coverage(adata, region, list(use), bin_size, how)
        else:
            result = internal.get_window_coverage(
                adata, region, list(use), left, right, bin_size, how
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
    """Genes and exons as polars frames, from a Genome, a path or a pair.

    A file is parsed once and kept until it changes: GENCODE's hg38 annotation,
    which `snap.genome.hg38` points to, takes about 5 s to read, and every
    figure of a session would pay that again.
    """
    from snapatac2.genome import Genome

    if isinstance(genes, tuple) and len(genes) >= 2:
        return genes[0], genes[1]
    path = Path(genes.annotation if isinstance(genes, Genome) else genes).resolve()
    stat = path.stat()
    return _read_annotation(str(path), stat.st_mtime_ns, stat.st_size)


@functools.lru_cache(maxsize=1)
def _read_annotation(path: str, mtime_ns: int, size: int):
    """`read_gene_annotation`'s genes and exons. The file's modification time
    and size are part of the cache key, so an edited file is read again."""
    import snapatac2 as snap

    table, exons, _ = snap.read_gene_annotation(path)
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


def _palette(palette, every: list[str], show: list[str]) -> dict:
    """A colour per drawn group, keyed on all groups so a colour never moves.

    The default is ggplot2's hue palette over every group, which is how Signac's
    `CoverageTrack` colours its tracks.
    """
    import matplotlib

    if isinstance(palette, dict):
        # Labels are text, so a palette keyed on cluster numbers still matches.
        palette = {str(k): v for k, v in palette.items()}
        missing = [g for g in show if g not in palette]
        if missing:
            raise ValueError(f"palette has no colour for {', '.join(missing)}.")
        return {g: palette[g] for g in show}
    cycle = list(palette) if palette is not None else _hue_pal(len(every))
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

    Signac then draws a random sample of 3,000 positions (`slice_sample` after
    `set.seed(1234)`), which can miss a peak narrower than the gaps between
    them. Here the region is cut into at most `max_points` stretches of equal
    length and each is drawn at its centre with its largest window sum, which
    loses no peak, lowers none, and needs no seed.

    Returns the drawn positions and the values, one row per group of `show`.
    `kwargs` go to `_track_values`, which sums and normalizes them.
    """
    if window < 1:
        raise ValueError(f"bin_size must be at least 1, got {window}.")
    step = max(1, -(-(end - start) // max_points))
    values, edges = _track_values(
        adata, chrom, start, end, labels, show, bin_size=step, window=window, **kwargs
    )
    return (edges[:-1] + edges[1:]) / 2, values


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

    Returns (name, left, right, strand, row, label centre) for each gene, clipped
    to the view, and the number of rows. Signac stacks only genes within 1 kb of
    each other (`record_overlapping`), so neighbouring labels can still overlap
    there. A label that would run off an end of the view is moved in, where
    ggplot2 would cut it at the panel's edge.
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
    half = np.array([_text_width(n, fontsize, italic) for n in names]) * bp_per_pt / 2
    centre = np.where(2 * half >= width, (start + end) / 2,
                      np.clip((left + right) / 2, start + half, end - half))
    rows = _pack_rows(
        np.minimum(left, centre - half), np.maximum(right, centre + half), gap=0.01 * width
    )
    strands = np.asarray(table["strand"], dtype=object)[here]
    return list(zip(names, left, right, strands, rows, centre)), int(rows.max()) + 1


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


def _short_float(value: float) -> str:
    """A p-value as people write it: 5e-5, not 5e-05 or 0.00005."""
    mantissa, _, exponent = (f"{value:.3g}" if value >= 1e-3 else f"{value:.2e}").partition("e")
    if not exponent:
        return mantissa
    if "." in mantissa:
        mantissa = mantissa.rstrip("0").rstrip(".")
    return f"{mantissa}e{int(exponent)}"


def _top_motifs(table, matched, n: int) -> list[str]:
    """A table of enrichment results' motifs at adjusted p <= 0.05 among those in
    `matched`, the motifs with a hit in the region, smallest p first, at most `n`."""
    import polars as pl

    if not isinstance(table, pl.DataFrame):
        table = pl.from_pandas(table)
    missing = [c for c in ("id", "p-value", "adjusted p-value") if c not in table.columns]
    if missing:
        raise ValueError(
            "A table of enrichment results needs the columns of tl.region_enrichment's; "
            f"this one has no {', '.join(missing)}."
        )
    top = (
        table.filter(
            (pl.col("adjusted p-value") <= _MOTIF_FDR)
            & pl.col("id").cast(pl.String).is_in(sorted(matched))
        )
        .sort(["p-value", "id"])
        .get_column("id")
        .head(n)
        .to_list()
    )
    return [str(m) for m in top]


def _enriched_motifs(enrichment, show, matched, n: int, where: str = "in the region") -> list[str]:
    """The top motifs of one table of enrichment results, or of each shown group's
    table in the dict of them, repeats merged in order of first appearance."""
    import pandas as pd
    import polars as pl

    if isinstance(enrichment, (pd.DataFrame, pl.DataFrame)):
        chosen = _top_motifs(enrichment, matched, n)
    else:
        present = [g for g in show if g in enrichment]
        if not present:
            logging.warning(
                "The enrichment results hold none of the groups shown, so no motif row "
                "is drawn."
            )
            return []
        chosen = [m for g in present for m in _top_motifs(enrichment[g], matched, n)]
    if not chosen:
        logging.warning(
            "No motif at an adjusted p-value of at most %s in the enrichment results "
            "has a hit %s, so no motif row is drawn.", _MOTIF_FDR, where,
        )
    return list(dict.fromkeys(chosen))


def _motif_table(motif_hits):
    """Where the hits are, the motifs' `var` table if known, and the p-value they were
    matched at if known."""
    import pandas as pd
    import polars as pl

    if hasattr(motif_hits, "uns") and hasattr(motif_hits, "var"):
        info = motif_hits.uns["motif_matching"] if "motif_matching" in motif_hits.uns else None
        if info is None or info.get("positions_file") is None:
            raise ValueError(
                "motif_hits holds no positions file: run tl.match_motifs with positions_file."
            )
        var = motif_hits.var
        if not isinstance(var, pd.DataFrame):
            var = var[:].to_pandas().set_index(pd.Index(list(motif_hits.var_names)))
        path = Path(str(info["positions_file"]))
        if not path.exists():
            raise FileNotFoundError(
                f"The positions file of motif_hits, {path}, is missing: pass its new path as "
                "motif_hits, or run tl.match_motifs again."
            )
        return path, var, float(info["pvalue"])
    if isinstance(motif_hits, (str, Path)):
        if not Path(motif_hits).exists():
            raise FileNotFoundError(f"motif_hits names no file: {motif_hits}")
        return Path(motif_hits), None, None
    if isinstance(motif_hits, pd.DataFrame):
        return pl.from_pandas(motif_hits), None, None
    if isinstance(motif_hits, pl.DataFrame):
        return motif_hits, None, None
    raise TypeError(
        "motif_hits must be the result of tl.match_motifs, the path of its positions "
        f"file, or a table of positions, not {type(motif_hits).__name__}."
    )


def _motif_rows(motif_hits, motifs, n_motifs: int, chrom: str, start: int, end: int, show,
                within=None, linked_to: str | None = None):
    """The motif rows to draw, top to bottom, as (label, hit centres, forward strand,
    shade from 0 at the cut-off to 1 at the best score), and the panel's note.

    With `within`, sorted stretches that do not overlap as `_link_arcs` gives
    them, only the hits centred in them count, as the hits in the peaks linked to
    the gene `linked_to`.
    """
    from collections.abc import Mapping

    import pandas as pd
    import polars as pl

    if motif_hits is None:
        if motifs is not None:
            raise ValueError("motifs needs motif_hits, the result of tl.match_motifs.")
        return [], None
    if motifs is None:
        raise ValueError(
            "motif_hits needs motifs: motif ids or names, or the result of "
            "tl.region_enrichment."
        )
    if n_motifs < 1:
        raise ValueError(f"n_motifs must be at least 1, not {n_motifs}.")
    source, var, pvalue = _motif_table(motif_hits)
    frame = pl.scan_parquet(source) if isinstance(source, Path) else source.lazy()
    in_view = (pl.col("chrom") == chrom) & (pl.col("start") < end) & (pl.col("end") > start)

    # A pandas Series of ids has `keys` too, but is a list of motifs.
    enriched = isinstance(motifs, (Mapping, pd.DataFrame, pl.DataFrame)) or (
        hasattr(motifs, "keys") and not isinstance(motifs, pd.Series)
    )
    if not enriched:
        wanted = [motifs] if isinstance(motifs, str) else [str(m) for m in motifs]
        if var is not None:
            ids = [str(i) for i in var.index]
            names = [str(n) for n in var["name"]] if "name" in var else ids
        else:
            ids = frame.select(pl.col("motif").unique()).collect().get_column("motif").to_list()
            names = ids
        known = set(ids)
        chosen, unknown = [], []
        for w in wanted:
            if w in known:
                chosen.append(w)
            elif w in names:
                chosen += [i for i, n in zip(ids, names) if n == w]
            else:
                unknown.append(w)
        if unknown:
            raise ValueError(f"motif_hits has no motif {', '.join(unknown)}.")
        chosen = list(dict.fromkeys(chosen))
        if not chosen:
            return [], None
        in_view = in_view & pl.col("motif").is_in(chosen)

    hits = (
        frame.filter(in_view)
        .select("motif", "start", "end", "strand", "score")
        # A hit inside two overlapping peaks is listed once for each.
        .unique(subset=["motif", "start", "strand"], keep="first", maintain_order=True)
        .collect()
    )
    # A hit is drawn, and counts as in the region, where its centre is.
    centre = (pl.col("start") + pl.col("end")) / 2
    hits = hits.filter((centre >= start) & (centre <= end))
    if within is not None:
        lo, hi = within
        centres = ((hits.get_column("start") + hits.get_column("end")) / 2).to_numpy()
        inside = np.zeros(centres.size, dtype=bool)
        if lo.size:
            at = np.searchsorted(lo, centres, side="right") - 1
            inside = (at >= 0) & (centres < hi[np.maximum(at, 0)])
        hits = hits.filter(pl.Series(inside))
    if enriched:
        where = f"in a peak linked to {linked_to}" if within is not None else "in the region"
        chosen = _enriched_motifs(
            motifs, show, set(hits.get_column("motif").to_list()), n_motifs, where
        )
        if not chosen:
            return [], None
    labels = {m: m for m in chosen}
    if var is not None and "name" in var:
        named = {m: str(var.loc[m, "name"]) for m in chosen}
        counts = {}
        for n in named.values():
            counts[n] = counts.get(n, 0) + 1
        # A factor with two motifs among the rows keeps their ids apart.
        labels = {m: (n if counts[n] == 1 else m) for m, n in named.items()}
    rows = []
    for m in chosen:
        mine = hits.filter(pl.col("motif") == m)
        centres = (mine.get_column("start").to_numpy() + mine.get_column("end").to_numpy()) / 2
        score = mine.get_column("score").to_numpy()
        forward = mine.get_column("strand").to_numpy() == "+"
        if var is not None and "max_score" in var:
            lo, hi = float(var.loc[m, "threshold"]), float(var.loc[m, "max_score"])
        elif score.size:
            lo, hi = float(score.min()), float(score.max())
        else:
            lo = hi = 0.0
        shade = np.clip((score - lo) / (hi - lo), 0.0, 1.0) if hi > lo else np.ones(score.size)
        rows.append((labels[m], centres, forward, shade))
    note = "Sequence matches"
    if within is not None:
        note += f" in peaks linked to {linked_to}"
    if pvalue is not None:
        note += f", p < {_short_float(pvalue)}"
    return rows, note


def _link_arcs(links, min_correlation, linked_to, chrom: str, start: int, end: int):
    """The links to draw, and with `linked_to` where that gene's linked peaks are.

    Returns the two ends and the correlation of each link with both ends in view
    and a correlation of at least `min_correlation`, weakest first so the
    strongest is drawn on top; with `linked_to`, the gene's promoter peaks and the
    peaks linked to it at that correlation on `chrom`, as sorted stretches merged
    where they overlap, and the gene's name as the table writes it. All three are
    None without `links`, and the last two without `linked_to`.

    A co-accessible pair runs between its peaks' centres, and a gene link, through
    a promoter peak or from expression, from its peak's centre to the gene's TSS,
    which is where ArchR draws its loops (`getCoAccessibility` and
    `getPeak2GeneLinks`, `R/IntegrativeAnalysis.R`).
    """
    import pandas as pd
    import polars as pl

    from snapatac2.tools._coaccessibility import _positions

    if links is None:
        if linked_to is not None:
            raise ValueError(
                "linked_to needs links, the table of tl.link_peaks_to_genes or of "
                "tl.peak_to_gene_links."
            )
        return None, None, None
    if (
        isinstance(min_correlation, bool)
        or not isinstance(min_correlation, (int, float, np.integer, np.floating))
        or not -1 <= min_correlation <= 1
    ):
        raise ValueError(
            f"min_link_correlation must be a number from -1 to 1, not {min_correlation!r}."
        )
    if isinstance(links, pd.DataFrame):
        links = pl.from_pandas(links)
    if not isinstance(links, pl.DataFrame):
        raise TypeError(
            "links must be the table of tl.co_accessibility, tl.link_peaks_to_genes or "
            f"tl.peak_to_gene_links, not {type(links).__name__}."
        )
    columns = set(links.columns)
    gene_links = {"peak", "gene", "tss", "link", "correlation"} <= columns
    if not gene_links and not {"peak1", "peak2", "correlation"} <= columns:
        raise ValueError(
            "links must be the table of tl.co_accessibility, with peak1, peak2 and "
            "correlation, or of tl.link_peaks_to_genes or tl.peak_to_gene_links, with "
            "peak, gene, tss, link and correlation."
        )
    # NaN compares above every number in polars, so it is made missing first.
    correlation = pl.col("correlation").cast(pl.Float64).fill_nan(None)
    strong = pl.col("correlation") >= min_correlation

    def in_view(column):
        return (pl.col(column) >= start) & (pl.col(column) < end)

    def weakest_first(arcs):
        arcs = arcs.sort(["correlation", "a", "b"])
        return (arcs.get_column("a").to_numpy().astype(float),
                arcs.get_column("b").to_numpy().astype(float),
                arcs.get_column("correlation").to_numpy())

    if not gene_links:
        if linked_to is not None:
            raise ValueError(
                "linked_to needs gene links: pass the table of tl.link_peaks_to_genes or "
                "tl.peak_to_gene_links as links, not a co-accessibility table."
            )
        kept = links.select(
            pl.col("peak1").cast(pl.String), pl.col("peak2").cast(pl.String),
            correlation.alias("correlation"),
        ).filter(strong)
        here = _positions(pl.concat([kept["peak1"], kept["peak2"]]).unique()).filter(
            (pl.col("chrom") == chrom) & in_view("centre")
        )
        arcs = kept.join(
            here.select(pl.col("peak").alias("peak1"), pl.col("centre").alias("a")), on="peak1"
        ).join(here.select(pl.col("peak").alias("peak2"), pl.col("centre").alias("b")), on="peak2")
        return weakest_first(arcs), None, None

    table = links.select(
        pl.col("peak").cast(pl.String), pl.col("gene").cast(pl.String),
        pl.col("tss").cast(pl.Int64), pl.col("link").cast(pl.String),
        correlation.alias("correlation"),
    )
    name = None
    if linked_to is not None:
        table = table.filter(pl.col("gene").str.to_lowercase() == str(linked_to).lower())
        if table.height == 0:
            raise ValueError(
                f"links has no gene {linked_to!r}: tl.link_peaks_to_genes links a gene only "
                "through a peak in its promoter, and tl.peak_to_gene_links only a gene of "
                "the expression matrix with a TSS in the genome's annotation."
            )
        name = str(table["gene"][0])
    # Every row but a promoter row links its peak to the gene by a correlation:
    # "co-accessible" through a promoter peak, "expression" from matched RNA.
    correlated = (pl.col("link") != "promoter") & strong
    on_chrom = _positions(table["peak"].unique()).filter(pl.col("chrom") == chrom)
    arcs = (
        table.filter(correlated)
        .join(on_chrom.select("peak", pl.col("centre").alias("a")), on="peak")
        .rename({"tss": "b"})
        .filter(in_view("a") & in_view("b"))
    )
    linked = None
    if linked_to is not None:
        spans = (
            table.filter((pl.col("link") == "promoter") | correlated)
            .join(on_chrom.select("peak", "start", "end"), on="peak")
            .sort("start")
        )
        linked = _merge_spans(spans["start"].to_numpy(), spans["end"].to_numpy())
    return weakest_first(arcs), linked, name


def _merge_spans(starts: np.ndarray, ends: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Stretches sorted by start, merged where they overlap or touch."""
    if starts.size == 0:
        return starts.astype(np.int64), ends.astype(np.int64)
    out_start, out_end = [int(starts[0])], [int(ends[0])]
    for a, b in zip(starts[1:], ends[1:]):
        if a <= out_end[-1]:
            out_end[-1] = max(out_end[-1], int(b))
        else:
            out_start.append(int(a))
            out_end.append(int(b))
    return np.array(out_start, dtype=np.int64), np.array(out_end, dtype=np.int64)


def _srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """CIELAB of sRGB colours in [0, 1], one per row."""
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    xyz = linear @ _SRGB_TO_XYZ.T / _D65
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])],
                    axis=1)


def _lab_to_srgb(lab: np.ndarray) -> np.ndarray:
    """sRGB in [0, 1] of CIELAB colours, one per row, clipped to the gamut."""
    fy = (lab[:, 0] + 16) / 116
    f = np.stack([fy + lab[:, 1] / 500, fy, fy - lab[:, 2] / 200], axis=1)
    xyz = np.where(f > 6 / 29, f ** 3, 3 * (6 / 29) ** 2 * (f - 4 / 29)) * _D65
    linear = np.clip(xyz @ np.linalg.inv(_SRGB_TO_XYZ).T, 0.0, 1.0)
    return np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)


def _link_colours(correlation: np.ndarray) -> np.ndarray:
    """RGB of each correlation on Signac's link scale: red at -1, grey at 0, blue at 1.

    ggplot2's `scale_color_gradient2` places a value at `rescale_mid`'s
    `(x - 0) / (2 * max(|limits|)) + 0.5` of a ramp that `scales`' `colour_ramp`
    interpolates linearly in CIELAB. Signac's limits are the links drawn, so a
    colour means another correlation in each figure; here they are -1 and 1.
    """
    from matplotlib.colors import to_rgb

    lab = _srgb_to_lab(np.array([to_rgb(c) for c in (_LINK_LOW, _LINK_MID, _LINK_HIGH)]))
    at = np.clip(np.asarray(correlation, dtype=float) / 2 + 0.5, 0.0, 1.0)
    ramp = np.stack([np.interp(at, [0.0, 0.5, 1.0], lab[:, i]) for i in range(3)], axis=1)
    return _lab_to_srgb(ramp)


def _link_ticks(lo: float, hi: float) -> np.ndarray:
    """At most three round correlations from `lo` to `hi`, as ggplot2 labels
    Signac's colour bar (`n.breaks = 3`); 0 is one of them whenever it is in range."""
    for step in (0.05, 0.1, 0.2, 0.25, 0.5, 1.0):
        ticks = np.arange(np.ceil(lo / step - 1e-9), np.floor(hi / step + 1e-9) + 1) * step
        if ticks.size <= 3:
            break
    return np.round(ticks, 10) + 0.0


def _correlation_label(value: float) -> str:
    return f"{value:g}".replace("-", "\u2212")


def _expression_values(expression, expression_gene, gene, adata, labels, show):
    """The values of each group in `show`, in its order, for the violins, and the
    name drawn over them with whether it names a gene; None without `expression`.

    Cells are matched to `adata` by name. Those with no group, or in no group
    drawn, and a Series' missing values are left out.
    """
    import pandas as pd

    if expression is None:
        if expression_gene is not None:
            raise ValueError("expression_gene needs expression, the cells to draw it from.")
        return None
    if isinstance(expression, pd.Series):
        try:
            values = np.asarray(expression, dtype=np.float64)
        except (TypeError, ValueError):
            raise TypeError("A Series given as expression must hold numbers.") from None
        if np.isinf(values).any():
            raise ValueError("expression holds infinite values.")
        cells = expression.index
        if expression_gene is not None:
            title, italic = str(expression_gene), True
        else:
            title, italic = (None if expression.name is None else str(expression.name)), False
    elif hasattr(expression, "chunked_X") and hasattr(expression, "var_names"):
        target = expression_gene if expression_gene is not None else gene
        if target is None:
            raise ValueError(
                "expression needs expression_gene, or gene, to choose the gene to draw."
            )
        column, title = _var_column(expression.var_names, str(target))
        values, italic = _log2_normalized(expression, column), True
        cells = expression.obs_names
    else:
        raise TypeError(
            "expression must be an AnnData, backed AnnData or AnnDataSet of counts, or a "
            f"pandas Series of one value per cell, not {type(expression).__name__}."
        )

    names = pd.Index(np.asarray(adata.obs_names, dtype=object))
    cells = pd.Index(np.asarray(cells, dtype=object))
    for what, index in (("adata", names), ("expression", cells)):
        if not index.is_unique:
            raise ValueError(f"{what} repeats cell names, so expression cannot be matched to "
                             "the cells of adata, which is done by name.")
    where = names.get_indexer(cells)
    if not (where >= 0).any():
        raise ValueError(
            "No cell of expression is in adata: they are matched by name, such as "
            f"{names[0]!r} in adata and {cells[0]!r} in expression."
        )
    keep = (where >= 0) & ~np.isnan(values)
    group = labels[where[keep]]
    values = values[keep]
    return [values[group == g] for g in show], title, italic


def _var_column(var_names, gene: str) -> tuple[int, str]:
    """The column of `gene` among `var_names`, and its name there: matched as given,
    or else whatever its case, as `gene` is matched in the annotation."""
    names = np.asarray(var_names, dtype=object).astype(str)
    hits = np.flatnonzero(names == gene)
    if hits.size == 0:
        hits = np.flatnonzero(np.char.lower(names) == gene.lower())
    if hits.size == 0:
        raise ValueError(f"expression has no gene named {gene!r} in its var_names.")
    if hits.size > 1:
        raise ValueError(
            f"expression has {hits.size} genes named {gene!r} in its var_names "
            f"({', '.join(names[hits][:5])}): give one as expression_gene."
        )
    return int(hits[0]), str(names[hits[0]])


def _log2_normalized(adata, column: int) -> np.ndarray:
    """log2(10^4 x count / total + 1) of one gene in each cell, the total over
    every gene, read in chunks of cells.

    ArchR's browser draws log2(x + 1) (`R/ArchRBrowser.R`, line 842) of its gene
    expression matrix, which holds each cell's counts scaled to a total of 10^4
    (`R/MatrixGeneExpression.R`, line 268). A cell with no counts gets 0.
    """
    import scipy.sparse as sp
    from anndata import AnnData

    if isinstance(adata, AnnData) and adata.X is None:
        raise ValueError("expression.X is empty: pass a cell by gene count matrix.")
    out = np.empty(adata.n_obs, dtype=np.float64)
    for chunk, start, end in adata.chunked_X(_EXPRESSION_CHUNK):
        csr = sp.csr_matrix(chunk)
        if not (np.isfinite(csr.data).all() and (csr.data >= 0).all()):
            raise ValueError("expression must hold counts, which are finite and non-negative.")
        total = np.asarray(csr.sum(axis=1, dtype=np.float64)).ravel()
        count = csr[:, column].toarray().ravel().astype(np.float64)
        scale = np.divide(1e4, total, out=np.zeros_like(total), where=total > 0)
        out[start:end] = np.log2(count * scale + 1)
    return out


def _bw_nrd0(x: np.ndarray) -> float:
    """R's `bw.nrd0`, the bandwidth of ggplot2's `geom_violin`: 0.9 times the
    smaller of the standard deviation and the interquartile range / 1.34, times
    n^(-1/5); the standard deviation where that is 0, then |x[0]|, then 1."""
    hi = float(np.std(x, ddof=1))
    q75, q25 = np.percentile(x, [75, 25])
    lo = min(hi, float(q75 - q25) / 1.34)
    if not lo:
        lo = hi or abs(float(x[0])) or 1.0
    return 0.9 * lo * x.size ** -0.2


def _violin_outline(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """ggplot2's violin of `values` (`stat_ydensity`): a Gaussian kernel density at
    R's `bw.nrd0`, at 512 points from the lowest value to the highest
    (`trim = TRUE`), as half-widths scaled to 1 at the peak. Signac draws each
    group in a facet of its own, so each violin is scaled alone."""
    x = np.asarray(values, dtype=np.float64)
    bw = _bw_nrd0(x)
    grid = np.linspace(x.min(), x.max(), _VIOLIN_POINTS)
    # Counts give few distinct values, so each is summed once, weighted.
    centres, weights = np.unique(x, return_counts=True)
    density = np.zeros_like(grid)
    for i in range(0, centres.size, 1024):
        z = (grid[:, None] - centres[None, i:i + 1024]) / bw
        density += np.exp(-0.5 * z * z) @ weights[i:i + 1024]
    return grid, density / density.max()


def _value_breaks(lo: float, hi: float, limits: tuple[float, float], length_pt: float,
                  size: float) -> tuple[np.ndarray, list[str]]:
    """About five round breaks from `lo` to `hi` on an axis `length_pt` long that
    spans `limits`, fewer where their labels would come within half a label of
    each other, labelled with the decimals the finest needs, as R's `format`."""
    from matplotlib.ticker import MaxNLocator

    if hi <= lo:
        return np.array([lo]), [_number_label(lo, 0)]
    per_pt = length_pt / (limits[1] - limits[0])
    for nbins in range(5, 0, -1):
        ticks = MaxNLocator(nbins=nbins, steps=[1, 2, 2.5, 5, 10]).tick_values(lo, hi)
        ticks = ticks[(ticks >= lo - 1e-9 * (hi - lo)) & (ticks <= hi + 1e-9 * (hi - lo))] + 0.0
        decimals = next((d for d in range(7) if np.allclose(np.round(ticks, d), ticks,
                                                            rtol=0, atol=1e-9 * (hi - lo))), 6)
        labels = [_number_label(t, decimals) for t in ticks]
        if len(ticks) < 2:
            break
        widest = max(_text_width(label, size) for label in labels)
        if np.diff(ticks).min() * per_pt >= widest + 0.5 * size:
            break
    return ticks, labels


def _number_label(value: float, decimals: int) -> str:
    return f"{value + 0.0:.{decimals}f}".replace("-", "\u2212")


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
    motif_hits=None,
    motifs=None,
    n_motifs: int = 3,
    links=None,
    min_link_correlation: float = 0.5,
    linked_to: str | None = None,
    expression=None,
    expression_gene: str | None = None,
    bin_size: int = 100,
    normalize: Literal["cpm", "tss"] | None = "cpm",
    ylim: float | tuple[float, float] | None = 0.999,
    max_cells: int | None = None,
    seed: int = 0,
    palette: dict | Sequence | None = None,
    height_ratios: Sequence[float] | None = None,
    font_size: float = 11.0,
    figsize: tuple[float, float | None] = (7.0, None),
    style: Literal["signac", "archr"] = "signac",
    out_file: Path | str | None = None,
):
    """Plot genome browser tracks of grouped cells over one region.

    Tn5 insertion coverage of each group on one shared scale, with genes and
    called peaks under it, as ArchR's `plotBrowserTrack` and Signac's
    `CoveragePlot` draw it, and optionally a row of motif matches per motif under
    the peaks, the links between peaks, or from peaks to genes, as arcs at the
    bottom, and a gene's expression in each group as violins beside the coverage.
    The figure is Matplotlib's, and a PDF keeps its text editable. Install
    ``matplotlib`` before calling it.

    The layout is Signac's whatever the `style`: filled coverage in panels that
    touch, group names in strips on the left, the shared range in the axis
    title, genes with strand arrows above the peaks, and ggplot2's colours,
    fonts and line widths. `style` sets how the coverage is summed, over the
    same insertion counts and normalization:

    - ``style="signac"`` (default) is Signac's: each base's insertions summed
      over a window of `bin_size` bp sliding along the region.
    - ``style="archr"`` is ArchR's: insertions in fixed tiles of `bin_size` bp,
      each drawn flat across its tile.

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
    - The layout is Signac's, so ArchR's region title, group names on the
      right and peaks above genes are not drawn.
    - ArchR's loop track (`.loopTracks`, line 1658) draws each link as a half
      ellipse that gets deeper the longer the link, coloured from grey to black
      over the range of every loop given. Links here are Signac's arcs, all of
      one depth, and their colour scale is fixed, as described below.
    - With `useMatrix`, ArchR draws a gene's expression beside its tracks as
      ridges, one per group (`.combinedFeaturePlot`, line 2066). Here they are
      violins, as Signac draws them, of the same values: log2(10^4 x count /
      total + 1) in each cell, ArchR's `log2Norm` of its gene expression matrix,
      except that the total is over every gene of `expression`, where ArchR
      leaves out the genes on chrM and chrY (`excludeChr`).

    Differences from Signac
    -----------------------
    - Signac divides each group by its cells times their mean count in the
      peak matrix (`nCount`), and multiplies by the median of that factor over
      every group of `group.by` (`ApplyMatrixByGroup`), so its unit depends on
      the other groups in the object. `normalize` applies here, in either
      style.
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
    - Signac's `LinkPlot` draws every link whose |score| is above 0, and its
      colour scale runs to the strongest link drawn, so the same colour means
      another correlation in each figure. Here links start at
      `min_link_correlation`, 0.5 as in ArchR, and the scale is fixed: red at
      -1, grey at 0 and blue at 1, interpolated in CIELAB as ggplot2 does, so
      figures of different regions compare directly. The colour bar shows the
      scale from 0, or the lowest correlation drawn, to 1.
    - Signac's `ExpressionPlot` draws the assay's `data` layer, which Seurat's
      `NormalizeData` fills with ln(10^4 x count / total + 1); the values here
      are ArchR's, in log2. Signac's column is a tenth as wide as the tracks,
      and its violins sit in facets 5.5 pt apart over the height of the
      coverage, so they line up only roughly with its rows. Here the column is
      an eighth as wide, each violin is centred on its coverage row, and the
      gene's name over them is set in italics.

    Anti-Patterns
    -------------
    - Do NOT pass `max_cells` together with `tracks`: a stored track has already
      summed its cells. The call raises rather than ignore one of them.
    - Do NOT use `normalize="tss"` before :func:`~snapatac2.metrics.tsse`, which
      writes the `obs["n_tss_insertions"]` it divides by.
    - Do NOT read the motif row as binding. It marks sequence matches, which
      fall at a fixed rate per base whether or not anything binds there.
    - Do NOT read an arc as a contact or as regulation. It marks correlated
      accessibility across groups of cells, and over groups that span cell types
      most pairs at r >= 0.5 are no more correlated than random pairs on other
      chromosomes. Filter the table on its `fdr` column to draw only the links
      that pass.
    - Do NOT pass normalized expression as an AnnData: it is read as counts and
      normalized again. Pass the values as a Series instead.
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
        Regions to shade across the coverage, as Signac does, each as `region`
        is given, or as a ``(start, end)`` pair on the drawn chromosome.
    motif_hits
        Motif matches to draw under the peaks: the result of
        :func:`~snapatac2.tl.match_motifs` run with `positions_file`, the path of
        that file, or a table with its columns. Only the hits in the region are
        read. None draws no motif row.
    motifs
        Which motifs to draw, one row each, with `motif_hits`: motif ids or factor
        names (a name draws every motif of that factor), the dict that
        :func:`~snapatac2.tl.region_enrichment` returns, or one table of it. The
        dict draws, for each group shown, up to `n_motifs` of its motifs at an
        adjusted p-value of at most 0.05 that have a hit in the region, smallest
        p-value first, each motif once. One table draws up to `n_motifs` of its own
        in the same way, whatever groups are shown, as for the enrichment of a peak
        set of your own. A motif named here keeps its row even without a hit in the
        region, as ArchR keeps an empty feature set's row. A row is named after its
        factor, or its id where two rows share a factor. Each hit is a triangle at
        its centre pointing along its strand, shaded from light at the motif's
        cut-off to black at its best possible score; for a table or a path, from the
        lowest to the highest score drawn of that motif.
    n_motifs
        With enrichment results as `motifs`, at most this many motifs from each
        table: per group shown for the dict, in all for one table. Not used for
        motifs named in `motifs`.
    links
        Links to draw as arcs in a row at the bottom, in Signac's style: the
        table of :func:`~snapatac2.tl.co_accessibility`, each pair between its
        peaks' centres, or of :func:`~snapatac2.tl.link_peaks_to_genes` or
        :func:`~snapatac2.tl.peak_to_gene_links`, each linked peak from its centre
        to the gene's TSS. Promoter rows sit on the TSS and are not drawn. A link
        is drawn when both of its ends are in view and its correlation is at
        least `min_link_correlation`. Its colour
        gives its correlation, from red at -1 through grey at 0 to blue at 1, and
        the strongest link is drawn on top. None draws no links.
    min_link_correlation
        The least correlation of a link drawn, from -1 to 1. The default of 0.5
        is ArchR's `corCutOff` in `getCoAccessibility`.
    linked_to
        A gene: draw only its links, from the table of
        :func:`~snapatac2.tl.link_peaks_to_genes` or
        :func:`~snapatac2.tl.peak_to_gene_links` given as `links`, and only the
        motif hits centred in its linked peaks, its promoter peaks included where
        the table has them (:func:`~snapatac2.tl.peak_to_gene_links` has none).
        With enrichment results as `motifs`, a motif then needs a hit in a linked
        peak to be picked. The name matches whatever its case, as `gene` does.
    expression
        Expression to draw beside the coverage, as one violin per group in the
        group's colour, centred on its coverage row: an AnnData, backed AnnData
        or AnnDataSet of RNA counts, of which `expression_gene` is drawn as
        log2(10^4 x count / total + 1) in each cell, the total over every gene;
        or a pandas Series of one value per cell, indexed by cell name, drawn as
        given. Cells are matched to `adata` by name, and every cell of a group
        found in `expression` is drawn, whatever `max_cells`; a group with fewer
        than two gets no violin. Each violin is ggplot2's: a Gaussian kernel
        density at R's `bw.nrd0` bandwidth, from the group's lowest value to its
        highest, as wide at its peak as its row allows. The axis under them
        starts at 0, or at the lowest value if that is below 0. None draws no
        expression.
    expression_gene
        The gene of `expression` to draw: a name in its `var_names`, matched
        whatever its case, as `gene` is, and set in italics over the violins.
        Default: `gene`. With a Series, the name to set over the violins, in
        italics; without it, the Series' own name is set upright.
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
        groups. Default: ggplot2's hue palette, keyed on every group in
        `groupby`, so a group keeps its colour when others are left out.
    height_ratios
        Heights of the coverage, gene, peak, motif and link panels, top to
        bottom; the peak and motif heights are per row, and the fourth and fifth
        values may be left out. None is Signac's 10, 3, 1 and 3 for the links,
        and 1 per motif row. The coverage panel grows past 10 groups and the gene
        panel past two rows of genes, so neither gets crowded, and no panel gets
        less room than its title and rows need.
    font_size
        Base font size in points, ggplot2's `base_size`, which Signac's figures
        use at 11: axis titles take it, axis and strip text 80% of it and gene
        labels 65%. Lines, ticks, margins, motif triangles, the colour bar and,
        with the default height, the panels grow with it, so the figure keeps its proportions and
        only its text and lines grow against its width.
    figsize
        Width and height in inches. A height of None follows the panels and
        `font_size`; a height too small for the panels at `font_size` is refused
        with the least height that fits. Set both to the size the figure will be
        shown at, with a font size that reads there, rather than enlarging a
        saved image: for a journal column ``font_size=7, figsize=(3.5, None)``,
        for a slide ``font_size=18, figsize=(12, 6.5)``.
    style
        ``"signac"`` or ``"archr"``: how the coverage is summed, as described
        above.
    out_file
        Save the figure here, at its size. A PDF or SVG keeps its text editable;
        PNG, JPEG and TIFF are written at 300 dpi.

    Returns
    -------
    matplotlib.figure.Figure
        The figure, also saved to `out_file` if given.

    See Also
    --------
    snapatac2.ex.pseudobulk_coverage : Store the tracks this reads.
    snapatac2.metrics.tsse : Count the TSS insertions `normalize="tss"` needs.
    snapatac2.tl.link_peaks_to_genes : Link peaks to genes for `links` and `linked_to`.
    snapatac2.tl.peak_to_gene_links : The same from matched expression.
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

    CD3E's links, and the hits of RUNX3's motif in the peaks linked to CD3E:

    >>> peaks = snap.tl.macs3(adata, groupby="cell_type", inplace=False)
    >>> merged = snap.tl.merge_peaks(peaks, snap.genome.hg38)
    >>> peak_mat = snap.pp.make_peak_matrix(adata, use_rep=merged["Peaks"], counting_strategy="insertion")
    >>> snap.tl.co_accessibility(peak_mat, use_rep=adata.obsm["X_spectral"])
    >>> links = snap.tl.link_peaks_to_genes(peak_mat, snap.genome.hg38)
    >>> hits = snap.tl.match_motifs(peak_mat, snap.datasets.chromvar_motifs("human"),
    ...                             snap.genome.hg38, positions_file="hits.parquet")
    >>> fig = snap.pl.browser_tracks(
    ...     adata, gene="CD3E", groupby="cell_type", tracks=tracks, genes=snap.genome.hg38,
    ...     links=links, linked_to="CD3E", motif_hits=hits, motifs="RUNX3",
    ... )

    CD3E's expression in each group beside its coverage, from the RNA counts of
    the same cells, as a multiome experiment gives them:

    >>> rna = snap.read(snap.datasets.pbmc10k_multiome(modality="RNA"), backed=None)
    >>> atac = snap.pp.import_fragments(
    ...     snap.datasets.pbmc10k_multiome(modality="ATAC", type="fragment"), snap.genome.hg38,
    ...     file="atac.h5ad", whitelist=rna.obs_names, sorted_by_barcode=False,
    ... )
    >>> atac.obs["cell_type"] = rna.obs["cell_type"].loc[atac.obs_names].tolist()
    >>> fig = snap.pl.browser_tracks(
    ...     atac, gene="CD3E", groupby="cell_type", genes=snap.genome.hg38, expression=rna,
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
    # Labels are text (`_group_labels`), so groups given as numbers match too.
    show = [str(g) for g in groups] if groups is not None else every
    unknown = [g for g in show if g not in set(every)]
    if unknown:
        raise ValueError(f"groupby has no group {', '.join(map(str, unknown))}.")
    if not show:
        raise ValueError("There are no groups to draw.")

    heights = tuple(height_ratios) if height_ratios is not None else _HEIGHTS
    if not 3 <= len(heights) <= len(_HEIGHTS):
        raise ValueError(f"height_ratios takes 3 to 5 values, not {len(heights)}.")
    heights = heights + _HEIGHTS[len(heights):]
    if not np.isfinite(font_size) or font_size <= 0:
        raise ValueError(f"font_size must be a positive number of points, not {font_size}.")
    if len(figsize) != 2 or not (np.isfinite(figsize[0]) and figsize[0] > 0) or (
        figsize[1] is not None and not (np.isfinite(figsize[1]) and figsize[1] > 0)
    ):
        raise ValueError(
            f"figsize must be a positive width and a positive height or None, in inches, not {figsize}."
        )
    link_arcs, linked, linked_name = _link_arcs(
        links, min_link_correlation, linked_to, chrom, start, end
    )
    motif_rows, motif_note = _motif_rows(
        motif_hits, motifs, n_motifs, chrom, start, end, show, within=linked,
        linked_to=linked_name,
    )
    # Before the coverage, which can take a while, so a mismatch is found early.
    violins = _expression_values(expression, expression_gene, gene, adata, labels, show)
    if violins is not None:
        few = [g for g, v in zip(show, violins[0]) if v.size < 2]
        if few:
            logging.warning(
                "No violin for %s: fewer than two of its cells are in expression.",
                ", ".join(few),
            )

    counting = dict(tracks=tracks, normalize=normalize, max_cells=max_cells, seed=seed)
    if style == "signac":
        x, values = _window_values(
            adata, chrom, start, end, labels, show, window=bin_size, **counting
        )
    else:
        values, x = _track_values(
            adata, chrom, start, end, labels, show, bin_size=bin_size, **counting
        )

    fig = _draw(
        chrom=chrom, start=start, end=end, show=show, x=x, values=values,
        tiles=style == "archr", ylim=_axis_top(values, ylim),
        colours=_palette(palette, every, show),
        peak_sets=_peak_rows(adata, peaks, chrom, start, end, show),
        gene_table=gene_table, exon_table=exon_table, unit=_UNITS[normalize],
        heights=heights,
        highlights=_highlights(highlight, chrom, start, end),
        motif_rows=motif_rows, motif_note=motif_note, link_arcs=link_arcs,
        violins=violins, font_size=float(font_size), figsize=(float(figsize[0]), figsize[1]),
    )

    if out_file is not None:
        with matplotlib.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42,
                                    "svg.fonttype": "none"}):
            # At the figure's size, which the layout keeps everything inside, so
            # `figsize` is the size on the page. Vector formats ignore the
            # resolution; 300 dpi is the usual floor for print.
            fig.savefig(out_file, dpi=300)
    return fig


def _x_axis(start: int, end: int, panel_pt: float, label_size: float) -> tuple[np.ndarray, int]:
    """The ticks in view of an x axis `panel_pt` long, and the decimals of their
    labels in Mb.

    As many ticks as Matplotlib's default locator allows, one per three label
    heights up to 9 (`XAxis.get_tick_space`), fewer where their labels would come
    within a label height of each other. Steps are 1, 2 or 5 times a power of
    ten, so a label needs no more decimals than its step: 5 kb steps read
    118.170, 118.175 where base pairs read 118,170,000, 118,175,000.
    """
    from matplotlib.ticker import MaxNLocator

    most = int(np.clip(np.floor(panel_pt / (3 * label_size)), 1, 9))
    for nbins in range(most, 0, -1):
        ticks = MaxNLocator(nbins=nbins, steps=[1, 2, 5, 10]).tick_values(start, end)
        ticks = ticks[(ticks >= start) & (ticks <= end)]
        decimals = _mb_decimals(ticks)
        if len(ticks) < 2:
            break
        widest = max(_text_width(f"{t / 1e6:.{decimals}f}", label_size) for t in ticks)
        if np.diff(ticks).min() / (end - start) * panel_pt >= widest + label_size:
            break
    return ticks, decimals


def _mb_decimals(ticks: np.ndarray) -> int:
    """The fewest decimals that write every tick, in Mb, exactly."""
    for decimals in range(7):
        if all(abs(round(t / 1e6, decimals) * 1e6 - t) < 0.5 for t in ticks):
            return decimals
    return 6


def _panel_heights(free: float, weights: Sequence[float], minimum: Sequence[float]) -> list[float]:
    """`free` points shared among panels in proportion to `weights`, none below its
    `minimum`: a panel held at its minimum leaves the rest to the others."""
    held = [False] * len(weights)
    while True:
        rest = free - sum(m for m, h in zip(minimum, held) if h)
        share = sum(w for w, h in zip(weights, held) if not h)
        out = [m if h else rest * w / share for w, m, h in zip(weights, minimum, held)]
        short = [i for i, (o, m) in enumerate(zip(out, minimum)) if not held[i] and o < m]
        if not short or all(held):
            return out
        for i in short:
            held[i] = True


def _draw(chrom, start, end, show, x, values, tiles, ylim, colours, peak_sets,
          gene_table, exon_table, unit, heights, highlights, motif_rows=(), motif_note=None,
          link_arcs=None, violins=None, font_size=11.0, figsize=(7.0, None)):
    """Signac's figure: `CoverageTrack`, `AnnotationPlot` and `PeakPlot` stacked
    by `CombineTracks`, in the `theme_classic` of ggplot2 they are drawn with.

    Filled coverage in facets that touch, each group named in a strip between
    the axis line and its panel; genes above peaks; gene bodies with an open
    arrowhead every 1/50 of the view; exons as thick bars. Sizes are ggplot2's
    at a base size of `font_size`, 11 pt as in Signac's figures unless given,
    and positions are laid out in points as its panels are, so the figure keeps
    them at any height.

    With `tiles`, `x` holds tile edges and each value is drawn flat across its
    tile, as ArchR's bars; otherwise `x` holds the thinned points of a window
    sliding along the region.

    Motif rows, which Signac does not draw, go under the peaks, one per motif,
    named in the strip column as the peak sets are. Links go last, as in Signac,
    with their colour bar in the strip column beside them.

    `violins`, from `_expression_values`, adds Signac's expression column right
    of the tracks: a violin per group, each centred on its coverage row, the
    x axis under the last and the name over the first. Each violin is a child of
    its coverage axes, so `fig.axes` holds the same panels with or without them.
    """
    import matplotlib
    import matplotlib.ticker
    from matplotlib.collections import LineCollection, PathCollection
    from matplotlib.figure import Figure
    from matplotlib.patches import Polygon
    from matplotlib.path import Path as Curve

    # theme_classic(base_size = 11): titles 11 pt, axis and strip text 8.8 pt,
    # lines 0.5 mm, ticks 2.75 pt, margins 5.5 pt. Text colours are ink,
    # grey10 for strips and grey30 for axis text. ggplot2 derives all of these
    # from the base size, and so does `font_size` here, gene labels included.
    k_size = font_size / 11.0
    title_size, small_size, gene_size = 11.0 * k_size, 8.8 * k_size, 2.5 * _GG_PT * k_size
    axis_lw, tick_len, margin = 0.5 * _GG_LINE * k_size, 2.75 * k_size, 5.5 * k_size
    gg_line = _GG_LINE * k_size  # ggplot2's line width 1
    grey10, grey30 = "#1A1A1A", "#4D4D4D"

    y0, y1 = ylim
    width_in = figsize[0]
    width_pt = width_in * 72
    # Left to right: the margin, the axis titles (two lines for the coverage),
    # their 2.75 pt margin, the ticks, the axis line, the strip, the panel.
    title_pt = 2 * title_size
    axis_pt = margin + title_pt + 2.75 * k_size + tick_len
    names = list(show) + ([p[0] for p in peak_sets] if len(peak_sets) > 1 else [])
    names += [r[0] for r in motif_rows]
    widths = [_text_width(g, small_size) for g in names]
    # The links' colour bar, as Signac's legend at a base size of 11: keys half a
    # line wide, text 7 pt and title 8 pt (CoveragePlot's theme), the bar five keys
    # long. It sits in the strip column, which has no strips beside the links.
    bar = None
    if link_arcs is not None and link_arcs[2].size:
        bar_lo = min(0.0, float(link_arcs[2].min()))
        bar_ticks = _link_ticks(bar_lo, 1.0)
        bar_text, bar_title = 7 * k_size, 8 * k_size
        bar_w = 0.6 * title_size
        bar_gap = 0.5 * margin
        bar_labels = [_correlation_label(t) for t in bar_ticks]
        bar_width = bar_w + bar_gap + max(_text_width(t, bar_text) for t in bar_labels)
        bar = dict(lo=bar_lo, ticks=bar_ticks, labels=bar_labels, text=bar_text,
                   title=bar_title, w=bar_w, h=5 * bar_w, gap=bar_gap, width=bar_width)
        # Its title over the bar, and under it the part of the lowest label below
        # its tick: Matplotlib's text box is about 1.21 sizes tall, and a tick
        # label centred on its baseline reaches about 0.73 of its size below.
        bar["above"] = 1.25 * bar_title + bar_gap
        bar["tall"] = bar["above"] + bar["h"] + 0.75 * bar_text
        widths.append(bar_width)
    strip_pt = 2 * 4.4 * k_size + max(widths)
    left_pt = axis_pt + strip_pt
    panel_pt = width_pt - left_pt - 3 * margin
    # The expression column, right of the tracks with a margin of each beside
    # the gap, as patchwork sets two plots side by side.
    violin_gap = 2 * margin if violins is not None else 0.0
    if violins is not None:
        panel_pt = (panel_pt - violin_gap) / (1 + _EXPRESSION_WIDTH)
    # A tick label centred near the panel's right end can reach past the figure,
    # where saving at the figure's size would cut it: keep every label a margin
    # inside, narrowing the panel, which may thin the ticks in turn.
    x_ticks = None
    while x_ticks is None or not np.array_equal(x_ticks, _x_axis(start, end, panel_pt, small_size)[0]):
        x_ticks, decimals = _x_axis(start, end, panel_pt, small_size)
        for t in x_ticks[x_ticks > start]:
            label = _text_width(f"{t / 1e6:.{decimals}f}", small_size)
            room = width_pt - margin - left_pt - label / 2
            panel_pt = min(panel_pt, room * (end - start) / (t - start))
    if panel_pt < 72:
        raise ValueError(
            f"A figure {width_in} in wide leaves {panel_pt / 72:.2f} in for the tracks at "
            f"font_size={font_size:g}: widen figsize or lower font_size."
        )
    gene_rows, n_gene_rows = _gene_rows(
        gene_table, chrom, start, end, panel_pt / 72, fontsize=gene_size, italic=False
    )
    violin_left = left_pt + panel_pt + violin_gap
    violin_pt = panel_pt * _EXPRESSION_WIDTH
    if violins is not None and not (gene_rows or peak_sets or motif_rows or link_arcs is not None):
        # The tracks' x axis then runs along the violins', so its labels stop
        # half a margin short of their column.
        clear = [left_pt + (t - start) / (end - start) * panel_pt
                 + _text_width(f"{t / 1e6:.{decimals}f}", small_size) / 2
                 <= violin_left - margin / 2 for t in x_ticks]
        x_ticks = x_ticks[np.array(clear, dtype=bool)]

    # Top to bottom: the coverage, genes and peaks, 11 pt apart as patchwork
    # stacks plots, then the x axis under the last one.
    # The groups share the coverage panel, so past 10 of them each would
    # get less than about 25 pt, and the strips would run into each other.
    # The panel grows instead.
    cov_title = f"{unit}\n(range {_signif(y0)} - {_signif(y1)})"
    # Each panel's weight, and the least height it needs: room for its rows of
    # labels, and for its side title, which may reach half a margin into the
    # gap on either side, so two titles in a column stay a margin apart.
    row_pt = 1.25 * small_size

    def least(title, rows):
        long = max(_text_width(line, title_size) for line in title.split("\n"))
        return max(long - margin, rows)

    blocks = [heights[0] * max(1.0, len(show) / 10)]
    minimum = [least(cov_title, len(show) * row_pt)]
    if gene_rows:
        # Signac keeps the gene panel at 3 whatever the rows, which crowds a
        # label onto the exons of its gene by the third row. Past two rows the
        # panel grows to keep about 40 pt between rows.
        blocks.append(heights[1] * max(1.0, (n_gene_rows - 0.5) / 1.6))
        minimum.append(least("Genes", n_gene_rows * 2 * gene_size))
    if peak_sets:
        blocks.append(heights[2] * len(peak_sets))
        minimum.append(least("Peaks", len(peak_sets) * row_pt if len(peak_sets) > 1 else 0))
    if motif_rows:
        blocks.append(heights[3] * len(motif_rows))
        minimum.append(least("Motifs", len(motif_rows) * row_pt))
    if link_arcs is not None:
        blocks.append(heights[4])
        minimum.append(least("Links", bar["tall"] if bar else 0))
    # Room over the coverage for the name over the violins.
    head_pt = 1.25 * small_size + 0.5 * margin if violins is not None and violins[1] else 0.0
    if figsize[1] is None:
        height_in = k_size * max(3.0, 0.35 * sum(blocks) + 0.8) + head_pt / 72
    else:
        height_in = figsize[1]
    below_pt = (tick_len + 2.2 * k_size + 1.2 * small_size + 2.75 * k_size
                + 1.2 * title_size + margin)
    gaps_pt = margin + head_pt + below_pt + 2 * margin * (len(blocks) - 1)
    free_pt = height_in * 72 - gaps_pt
    if free_pt < sum(minimum):
        if figsize[1] is not None:
            raise ValueError(
                f"A figure {height_in} in high leaves too little room for its panels at "
                f"font_size={font_size:g}; it needs {(sum(minimum) + gaps_pt) / 72:.2f} in. "
                "Raise the height in figsize, lower font_size, or leave the height None."
            )
        free_pt = sum(minimum)
        height_in = (free_pt + gaps_pt) / 72
    height_pt = height_in * 72
    spans, top = [], margin + head_pt
    for h in _panel_heights(free_pt, blocks, minimum):
        spans.append((top, h))
        top += h + 2 * margin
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
    # stay within the limits. Thinned points are stretch centres, so the first
    # and last values are carried to the edges of the view.
    pad = 0.05 * (y1 - y0)
    breaks = matplotlib.ticker.MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]).tick_values(y0, y1)
    breaks = breaks[(breaks >= y0 - 1e-9 * (y1 - y0)) & (breaks <= y1 + 1e-9 * (y1 - y0))]
    for ax, g, row in zip(axes, show, values):
        if tiles:
            xs, ys = np.repeat(x, 2)[1:-1], np.repeat(row, 2)
        else:
            xs = np.concatenate([[start], x, [end]])
            ys = np.concatenate([[row[0]], row, [row[-1]]])
        ax.fill_between(xs, ys, 0, color=colours[g], linewidth=0)
        ax.axhline(0, color="black", linewidth=0.1 * gg_line)  # geom_hline(size = 0.1)
        ax.set_ylim(y0 - pad, y1 + pad)
        ax.set_yticks(breaks)
        ax.tick_params(axis="y", left=True, length=tick_len, width=axis_lw)
        strip(ax, g)
        # Signac shades the coverage only (`CoverageTrack`'s `geom_rect`).
        for a, b in highlights:
            ax.axvspan(a, b, color=_SHADE, alpha=0.2, linewidth=0)
    side_title(cov_title, spans[0][0], spans[0][1])

    if violins is not None:
        groups, name, italic = violins
        filled = [v for v in groups if v.size]
        lo = min(0.0, min(float(v.min()) for v in filled)) if filled else 0.0
        hi = max(float(v.max()) for v in filled) if filled else 0.0
        # ggplot2 pads the range by 5% at each end, or widens a range of zero
        # width to 1.
        limits = (lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo)) if hi > lo else (lo - 0.5, hi + 0.5)
        value_size = 8 * k_size  # `ExpressionPlot`'s `axis.text.x = element_text(size = 8)`
        breaks, break_labels = _value_breaks(lo, hi, limits, violin_pt, value_size)
        for i, (ax, g, v) in enumerate(zip(axes, show, groups)):
            top = spans[0][0] + i * facet
            vax = ax.inset_axes(
                [violin_left / width_pt, 1 - (top + facet) / height_pt,
                 violin_pt / width_pt, facet / height_pt],
                transform=fig.transFigure,
            )
            # A discrete y axis of one level: the violin's width of 0.9 over a
            # range padded by 0.6 either side of it.
            vax.set_xlim(*limits)
            vax.set_ylim(-0.6, 0.6)
            vax.patch.set_visible(False)
            for spine in vax.spines.values():
                spine.set_visible(False)
            vax.tick_params(left=False, labelleft=False, bottom=False, labelbottom=False)
            if v.size >= 2:
                grid, width = _violin_outline(v)
                half = 0.45 * width
                vax.add_patch(Polygon(
                    np.column_stack([np.concatenate([grid, grid[::-1]]),
                                     np.concatenate([half, -half[::-1]])]),
                    closed=True, facecolor=colours[g], edgecolor=_VIOLIN_LINE,
                    linewidth=0.25 * gg_line,  # geom_violin(size = 1/4)
                ))
        vax.spines["bottom"].set_visible(True)
        vax.spines["bottom"].set_linewidth(axis_lw)
        vax.set_xticks(breaks, break_labels)
        vax.tick_params(axis="x", bottom=True, labelbottom=True, length=tick_len, width=axis_lw,
                        labelsize=value_size, labelcolor=grey30, pad=2.2 * k_size)
        if name:
            # Centred over the column, or kept a margin inside the figure.
            name_w = _text_width(name, small_size, italic=italic)
            centre = violin_left + violin_pt / 2
            right = min(centre + name_w / 2, width_pt - margin)
            fig.text(right / width_pt, 1 - (spans[0][0] - 0.5 * margin) / height_pt, name,
                     ha="right", va="bottom", fontsize=small_size, color=grey10,
                     fontstyle="italic" if italic else "normal")

    k, block = len(show), 1
    if gene_rows:
        ax = axes[k]
        top, h = spans[block]
        k, block = k + 1, block + 1
        side_title("Genes", top, h)
        # Rows count up from 1 at the bottom, each label 0.2 above its gene,
        # in the limits AnnotationPlot sets, padded by ggplot2's 5%.
        lo, hi = 0.9, n_gene_rows + 0.4
        ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
        e_start, e_end, e_name = _exons_in_view(exon_table, chrom, start, end)
        # An open arrowhead every 1/50 of the view (Signac's `split_body`) and
        # one at the end of each gene body, its arms 0.04 inch at 45 degrees.
        tick = (end - start) / 50
        arm = 0.04 * k_size * np.cos(np.radians(45))
        dx = arm * (end - start) / (panel_pt / 72)
        dy = arm * 1.1 * (hi - lo) / (h / 72)
        bodies, exons, heads, body_colours, exon_colours, head_colours = [], [], [], [], [], []
        for name, gl, gr, strand, row, mid in gene_rows:
            colour = _MINUS if strand == "-" else _PLUS
            y = row + 1
            bodies.append([(gl, y), (gr, y)])
            body_colours.append(colour)
            # Exons are matched by name, which GENCODE gives to more than one
            # gene (122 names in v41, 84 pairs within 100 kb), so the span keeps
            # another copy's exons off this row.
            mine = (e_name == name) & (e_start >= gl) & (e_end <= gr)
            for a, b in zip(e_start[mine], e_end[mine]):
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
            ax.text(mid, y + 0.2, name, ha="center", va="center", fontsize=gene_size)
        ax.add_collection(LineCollection(exons, colors=exon_colours, linewidths=3 * gg_line,
                                         capstyle="butt"))
        ax.add_collection(LineCollection(bodies, colors=body_colours,
                                         linewidths=0.5 * gg_line, capstyle="butt"))
        ax.add_collection(LineCollection(heads, colors=head_colours, linewidths=0.5 * gg_line,
                                         capstyle="butt", joinstyle="round"))

    if peak_sets:
        ax = axes[k]
        top, h = spans[block]
        k, block = k + 1, block + 1
        side_title("Peaks", top, h)
        n = len(peak_sets)
        # One row per set, the first on top. One set sits mid-panel, where
        # ggplot2 puts the single y value of `PeakPlot`.
        ax.set_ylim(-0.5, n - 0.5)
        for r, (name, s, e) in enumerate(peak_sets):
            y = n - 1 - r
            colour = colours.get(name, _PEAK) if n > 1 else _PEAK
            ax.add_collection(LineCollection(
                [[(a, y), (b, y)] for a, b in zip(np.maximum(s, start), np.minimum(e, end))],
                colors=colour, linewidths=2 * gg_line, capstyle="butt"))
            if n > 1:
                strip(ax, name, y=y, coords="data")

    if motif_rows:
        ax = axes[k]
        top, h = spans[block]
        k, block = k + 1, block + 1
        side_title("Motifs", top, h)
        n = len(motif_rows)
        ax.set_ylim(-0.5, n - 0.5)
        greys = matplotlib.colormaps["Greys"]
        # Triangles a little taller than the gene labels, or 60% of a crowded row.
        side = min(1.2 * gene_size, 0.6 * h / n)
        for r, (name, centres, forward, shade) in enumerate(motif_rows):
            y = n - 1 - r
            fill = greys(_MOTIF_LIGHT + (1 - _MOTIF_LIGHT) * shade)
            for strand, marker in ((forward, ">"), (~forward, "<")):
                if strand.any():
                    ax.scatter(centres[strand], np.full(strand.sum(), y), marker=marker,
                               s=side ** 2, c=fill[strand], linewidths=0)
            strip(ax, name, y=y, coords="data")
        if motif_note:
            ax.annotate(motif_note, xy=(1, 1), xycoords="axes fraction", xytext=(0, k_size),
                        textcoords="offset points", ha="right", va="bottom",
                        fontsize=0.8 * small_size, color=grey30)

    if link_arcs is not None:
        ax = axes[k]
        top, h = spans[block]
        side_title("Links", top, h)
        # Signac's arcs: a quadratic Bezier from each end, on a grey baseline at 0,
        # through a control point at -1 halfway, so every arc bottoms out at -0.5;
        # the limits padded by ggplot2's 5%.
        ax.set_ylim(-0.525, 0.025)
        ax.axhline(0, color=_LINK_MID, linewidth=0.5 * gg_line)
        a, b, r = link_arcs
        if r.size:
            codes = [Curve.MOVETO, Curve.CURVE3, Curve.CURVE3]
            arcs = [Curve([(p, 0.0), ((p + q) / 2, -1.0), (q, 0.0)], codes) for p, q in zip(a, b)]
            ax.add_collection(PathCollection(arcs, facecolors="none",
                                             edgecolors=_link_colours(r),
                                             linewidths=0.5 * gg_line))
            # The bar, its labels and its title, centred in the strip column and
            # on the panel.
            left = left_pt - strip_pt / 2 - bar["width"] / 2
            bar_top = top + (h - bar["tall"]) / 2 + bar["above"]
            cax = ax.inset_axes(
                [left / width_pt, 1 - (bar_top + bar["h"]) / height_pt,
                 bar["w"] / width_pt, bar["h"] / height_pt],
                transform=fig.transFigure,
            )
            ramp = np.linspace(bar["lo"], 1.0, 256)
            cax.imshow(_link_colours(ramp)[:, None, :], origin="lower", aspect="auto",
                       extent=(0, 1, bar["lo"], 1.0), interpolation="nearest")
            cax.set_xlim(0, 1)
            cax.set_ylim(bar["lo"], 1.0)
            for spine in cax.spines.values():
                spine.set_visible(False)
            cax.set_xticks([])
            cax.set_yticks(bar["ticks"], bar["labels"])
            # ggplot2 marks a colour bar's breaks with white ticks a fifth of
            # the way in from either edge.
            cax.tick_params(axis="y", left=True, right=True, labelleft=False,
                            labelright=True, direction="in", length=0.2 * bar["w"],
                            width=0.5 * gg_line, color="white", labelsize=bar["text"],
                            labelcolor="black", pad=bar["gap"])
            cax.annotate("r", xy=(0, 1), xycoords="axes fraction", xytext=(0, bar["gap"]),
                         textcoords="offset points", ha="left", va="bottom",
                         fontsize=bar["title"], fontstyle="italic")

    axes[0].set_xlim(start, end)
    last = axes[-1]
    last.spines["bottom"].set_visible(True)
    last.spines["bottom"].set_linewidth(axis_lw)
    last.tick_params(axis="x", bottom=True, labelbottom=True, length=tick_len, width=axis_lw,
                     labelsize=small_size, labelcolor=grey30, pad=2.2 * k_size)
    last.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(x_ticks))
    last.xaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1e6:.{decimals}f}"))
    last.set_xlabel(f"{chrom} position (Mb)", fontsize=title_size, labelpad=2.75 * k_size)
    return fig
