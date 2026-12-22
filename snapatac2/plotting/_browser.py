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


def _palette(palette, every: list[str], show: list[str]) -> dict:
    """A colour per drawn group, keyed on all groups so a colour never moves.

    `tab10` while there are ten groups or fewer. Past that `tab20`, taking its
    strong colours before its pale ones, since `tab20` pairs each colour with a
    paler copy and neighbouring groups would otherwise look alike.
    """
    import matplotlib

    if isinstance(palette, dict):
        missing = [g for g in show if g not in palette]
        if missing:
            raise ValueError(f"palette has no colour for {', '.join(missing)}.")
        return {g: palette[g] for g in show}
    if palette is not None:
        cycle = list(palette)
    elif len(every) <= 10:
        cycle = list(matplotlib.colormaps["tab10"].colors)
    else:
        colors = matplotlib.colormaps["tab20"].colors
        cycle = list(colors[0::2]) + list(colors[1::2])
    cycle = [matplotlib.colors.to_hex(c) for c in cycle]
    return {g: cycle[every.index(g) % len(cycle)] for g in show}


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
    height_ratios: tuple[float, float, float] = (10, 1.5, 4),
    out_file: Path | str | None = None,
):
    """Plot genome browser tracks of grouped cells over one region.

    This is ArchR's `plotBrowserTrack`: from top to bottom, Tn5 insertion
    coverage of each group on one shared scale, called peaks, and genes. The
    figure is Matplotlib's, and a PDF keeps its text editable. Install
    ``matplotlib`` before calling it.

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
        Peak sets to draw under the coverage. ``"auto"`` draws one row per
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
        Regions to shade across every panel, each as `region` is given, or as
        a ``(start, end)`` pair on the drawn chromosome.
    bin_size
        Width of the bins in base pairs.
    normalize
        ``"cpm"``: insertions per million insertions of the group.
        ``"tss"``: insertions per 10,000 of the group's insertions near TSSs,
        ArchR's scaling. None: raw insertions.
    ylim
        Where the shared y axis stops. A float in (0, 1] is a quantile of the
        bins with signal, a pair is the range itself, None is the maximum.
    max_cells
        Draw at most this many cells per group, from the fragments. None uses
        every cell.
    seed
        Seed for `max_cells`. The same seed draws the same cells, and each
        group draws its own, so adding a group to the figure changes no other.
    palette
        Colour of each group, as a dict or a sequence in the order of all
        groups. Default: Matplotlib's `tab10`, or `tab20` past ten groups,
        keyed on every group in `groupby`, so a group keeps its colour when
        others are left out.
    height_ratios
        Heights of the coverage, peak and gene panels.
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
    import matplotlib.ticker
    from matplotlib.figure import Figure
    from matplotlib.patches import Rectangle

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

    values, edges = _track_values(
        adata, chrom, start, end, labels, show,
        tracks=tracks, bin_size=bin_size, normalize=normalize,
        max_cells=max_cells, seed=seed,
    )
    y0, y1 = _axis_top(values, ylim)

    colours = _palette(palette, every, show)

    peak_sets = _peak_rows(adata, peaks, chrom, start, end, show)

    # Genes in view, packed so that neither bodies nor labels collide. A label
    # is about 0.6 em wide per character; at 6 pt on a 6.2 inch axis that is
    # this fraction of the view per character.
    gene_rows = []
    n_gene_rows = 0
    if gene_table is not None:
        g_chrom = np.asarray(gene_table["chrom"], dtype=object)
        g_start = np.asarray(gene_table["start"], dtype=np.int64)
        g_end = np.asarray(gene_table["end"], dtype=np.int64)
        here = np.flatnonzero((g_chrom == chrom) & (g_start < end) & (g_end > start))
        if here.size:
            width = end - start
            per_char = width * (6 * 0.6 / 72) / 6.2
            names = [str(gene_table["gene_name"][int(i)]) for i in here]
            left = np.maximum(g_start[here], start)
            right = np.minimum(g_end[here], end)
            centre = (left + right) / 2
            half_label = np.array([len(n) for n in names]) * per_char / 2
            rows = _pack_rows(
                np.minimum(left, centre - half_label),
                np.maximum(right, centre + half_label),
                gap=0.01 * width,
            )
            strands = np.asarray(gene_table["strand"], dtype=object)[here]
            gene_rows = list(zip(names, left, right, strands, rows))
            n_gene_rows = int(rows.max()) + 1

    n = len(show)
    panels = [height_ratios[0] / n] * n
    if peak_sets:
        panels.append(height_ratios[1] * max(1, len(peak_sets)) / 2)
    if gene_rows:
        panels.append(height_ratios[2] * max(1, n_gene_rows) / 3)
    fig = Figure(figsize=(7, max(3.0, 0.35 * sum(panels) + 0.8)))
    grid = fig.add_gridspec(len(panels), 1, height_ratios=panels, hspace=0.08)
    axes = [fig.add_subplot(grid[i, 0]) for i in range(len(panels))]
    for ax in axes[1:]:
        ax.sharex(axes[0])

    unit = {"cpm": "Insertions per million", "tss": "Insertions per 10$^4$ TSS insertions",
            None: "Insertions"}[normalize]
    for ax, g, row in zip(axes, show, values):
        x = np.repeat(edges, 2)[1:-1]
        y = np.repeat(row, 2)
        ax.fill_between(x, y, 0, color=colours[g], linewidth=0)
        ax.set_ylim(y0, y1)
        ax.set_yticks([])
        ax.text(1.005, 0.5, g, transform=ax.transAxes, va="center", ha="left", fontsize=7)
        ax.text(0.002, 0.95, f"[{y0:g}-{y1:.3g}]", transform=ax.transAxes,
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
        e_chrom = np.asarray(exon_table["chrom"], dtype=object)
        e_start = np.asarray(exon_table["start"], dtype=np.int64)
        e_end = np.asarray(exon_table["end"], dtype=np.int64)
        e_name = (
            np.asarray(exon_table["gene_name"], dtype=object)
            if "gene_name" in exon_table.columns else np.full(e_chrom.size, None)
        )
        in_view = (e_chrom == chrom) & (e_start < end) & (e_end > start)
        for name, left, right, strand, row in gene_rows:
            colour = _MINUS if strand == "-" else _PLUS
            y = row + 0.5
            tail, head = (right, left) if strand == "-" else (left, right)
            ax.annotate("", xy=(head, y), xytext=(tail, y),
                        arrowprops=dict(arrowstyle="-|>", color=colour, lw=0.8,
                                        mutation_scale=6, shrinkA=0, shrinkB=0))
            for a, b in zip(e_start[in_view & (e_name == name)],
                            e_end[in_view & (e_name == name)]):
                ax.add_patch(Rectangle((max(a, start), y - 0.22), min(b, end) - max(a, start),
                                       0.44, color=colour, linewidth=0))
            ax.text((left + right) / 2, y - 0.3, name, ha="center", va="bottom",
                    fontsize=6, style="italic")
        ax.set_ylim(n_gene_rows, -0.1)
        ax.set_yticks([])
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)

    for ax in axes:
        for item in highlight or []:
            if isinstance(item, (tuple, list)) and len(item) == 2:
                a, b = item
            else:
                h_chrom, a, b = _parse_region(item)
                if h_chrom != chrom:
                    continue
            ax.axvspan(max(a, start), min(b, end), color=_HIGHLIGHT, alpha=0.15,
                       linewidth=0)
    axes[0].set_xlim(start, end)
    for ax in axes[:-1]:
        ax.tick_params(axis="x", labelbottom=False, length=0)
    axes[-1].tick_params(axis="x", labelsize=6)
    axes[-1].xaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda x, _: f"{x / 1e6:,.3f}")
    )
    axes[-1].set_xlabel(f"{chrom} (Mb)", fontsize=7)

    if out_file is not None:
        with matplotlib.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42,
                                    "svg.fonttype": "none"}):
            fig.savefig(out_file, bbox_inches="tight")
    return fig
