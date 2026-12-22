from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

import numpy as np

import snapatac2._snapatac2 as _snapatac2
from snapatac2._snapatac2 import AnnData, AnnDataSet
from snapatac2.genome import Genome

__all__ = ["reproducible_peaks"]


def _quantiles(values: np.ndarray) -> np.ndarray:
    """ArchR's `.getQuantiles`: `trunc(rank(v)) / length(v)`, rounded to 3 dp.

    `R/HiddenUtils.R`, line 136. R's `rank` averages ties, and `trunc` then
    floors those averages, so two tied values in the middle of a run share the
    lower of their two ranks.
    """
    from scipy.stats import rankdata

    if values.size == 0:
        return values.astype(np.float64)
    ranks = np.trunc(rankdata(values, method="average"))
    return np.round(ranks / values.size, 3)


def _disjoint_batches(membership) -> list[list[int]]:
    """Group replicate columns so that no two in a batch share a cell.

    Each batch is one pass over the fragments, as `ex.pseudobulk_coverage`
    does. Replicates of different groups never share a cell, and within a group
    they only do when the group had too few cells.
    """
    membership = membership.tocsc()
    batches: list[list[int]] = []
    cells: list[set] = []
    for j in range(membership.shape[1]):
        column = set(membership[:, [j]].nonzero()[0].tolist())
        for batch, taken in zip(batches, cells):
            if not (taken & column):
                batch.append(j)
                taken |= column
                break
        else:
            batches.append([j])
            cells.append(column)
    return batches


def _count_replicates(peaks, by_replicate: dict[str, tuple], width: int) -> np.ndarray:
    """How many replicates called a peak overlapping each row of `peaks`.

    Every peak is `width` bp wide by this point, so two of them overlap exactly
    when their starts are less than `width` apart, which a sorted search answers
    without building an interval tree.
    """
    counts = np.zeros(peaks.height, dtype=np.int32)
    chroms = np.asarray(peaks["chrom"], dtype=object)
    starts = np.asarray(peaks["start"], dtype=np.int64)
    for chroms_rep, starts_rep in by_replicate.values():
        hit = np.zeros(peaks.height, dtype=bool)
        for chrom in np.unique(chroms):
            here = chroms == chrom
            theirs = np.sort(starts_rep[chroms_rep == chrom])
            if theirs.size == 0:
                continue
            mine = starts[here]
            # The nearest start at or below ours, and the one above it.
            right = np.searchsorted(theirs, mine, side="right")
            close = np.zeros(mine.size, dtype=bool)
            left = right - 1
            ok = left >= 0
            close[ok] |= mine[ok] - theirs[left[ok]] < width
            ok = right < theirs.size
            close[ok] |= theirs[right[ok]] - mine[ok] < width
            hit[here] = close
        counts += hit
    return counts


def reproducible_peaks(
    adata: AnnData | AnnDataSet,
    *,
    key: str = "pseudobulk",
    groupby: str | list[str] | None = None,
    reproducibility: int | float | str = 2,
    qvalue: float = 0.1,
    shift: int = -75,
    extsize: int = 150,
    nolambda: bool = True,
    half_width: int = 250,
    peaks_per_cell: int | float = 500,
    max_peaks: int = 150_000,
    min_cells: int = 25,
    genome: Genome | None = None,
    genome_size: int | None = None,
    exclude_chroms: Sequence[str] | None = ("chrM", "chrY"),
    blacklist: Path | None = None,
    key_added: str = "reproducible_peaks",
    tempdir: Path | None = None,
    inplace: bool = True,
    n_jobs: int = 8,
) -> dict[str, "polars.DataFrame"] | None:
    """Call a reproducible, fixed-width peak set for each group of cells.

    This is ArchR's `addReproduciblePeakSet` (`R/ReproduciblePeakSet.R`): peaks
    are called in each pseudobulk replicate of a group, the summits are extended
    to a fixed width, overlaps are resolved so that no two peaks of a group
    touch, and only peaks that several replicates agree on are kept. Peaks are
    ranked by their quantile within the replicate that called them rather than
    by raw significance, so a deeply sequenced replicate does not win every
    contest, and the ranking stays comparable between groups.

    Run :func:`~snapatac2.tools.pseudobulk` first: the replicates come from
    `obsm[key]` and `uns[key]`.

    Anti-Patterns
    -------------
    - Do NOT call this on groups whose replicates were made with different
      `min_cells`; the cap depends on how many cells a replicate holds.
    - Do NOT raise `qvalue` to get more peaks. The default of 0.1 is already
      lenient because `reproducibility` is what filters; raising it loosens both.
    - Do NOT compare `score` across groups. Compare `group_score_quantile`,
      which is what the merge across groups ranks by.

    Parameters
    ----------
    adata
        The dataset, with fragments and a `tl.pseudobulk` result.
    key
        Where `tl.pseudobulk` put its replicates: the table in `uns[key]` and
        the cell by replicate matrix in `obsm[key]`.
    groupby
        Call peaks for these groups instead of the `group` column of
        `uns[key]`: a key in `adata.obs`, or one label per cell. Replicates whose
        cells fall in more than one of these groups are dropped with a warning.
    reproducibility
        How many replicates of a group must call a peak for it to be kept, as a
        count, a fraction of the group's replicates in `(0, 1]`, `"majority"`
        (`n // 2 + 1`) or `"all"`. ArchR's default is 2. A group with one
        replicate keeps every peak, as in ArchR.
    qvalue
        MACS3 q-value cutoff for each replicate.
    shift, extsize
        MACS3 shift and extension. The defaults are ArchR's and ENCODE's ATAC
        settings, which differ from `tl.macs3`'s own.
    nolambda
        Disable MACS3's local lambda. Without a control the local lambda is
        estimated from the sample itself, which loses accessibility peaks, so
        MACS's author recommends turning it off for this kind of data.
    half_width
        Summits are extended this far both ways, giving peaks of
        `2 * half_width + 1` bp. ArchR's 250 gives 501 bp.
    peaks_per_cell, max_peaks
        A group keeps at most `min(max_peaks, n_cells * peaks_per_cell)` peaks,
        rounded down, the worst by `group_score_quantile` first to go.
        `peaks_per_cell` may be fractional, where ArchR takes an integer.
    min_cells
        Replicates with fewer cells than this are skipped.
    genome
        Used to drop peaks whose sequence is more than 0.1% N, as ArchR does
        before the cap. Without it that filter is skipped and a warning says so.
    genome_size
        MACS3's effective genome size. By default the summed length of the
        chromosomes used, so `exclude_chroms` shrinks it too.
    exclude_chroms
        Chromosomes to leave out. ArchR's default drops chrM, whose reads are
        not chromatin, and chrY, which mismaps in samples that have none.
    blacklist
        BED file of regions to drop.
    key_added
        Key in `adata.uns` for the result.
    tempdir
        Directory for temporary files.
    inplace
        Store the tables in `adata.uns[key_added]`, or return them.
    n_jobs
        Worker processes for peak calling.

    Returns
    -------
    dict[str, 'polars.DataFrame'] | None
        One table per group, keyed by group name, with the narrowPeak columns of
        :func:`macs3` plus `replicate`, the replicate whose call won the peak,
        `replicate_score_quantile`, `group_score_quantile` and `n_replicates`.
        Returns None when `inplace=True`.

    Differences from ArchR
    ----------------------
    - `reproducibility` takes a count, a fraction or a word. ArchR takes an R
      expression in `n` and runs it through `eval(parse(text = ...))`.
    - The within-replicate quantile is computed from `p_value`, where ArchR uses
      the summit's score. Within one MACS run the two rank the peaks
      identically, because q is a monotone transform of p, so the quantiles
      match.
    - Peaks are called from the fragments, in batches of replicates that share
      no cell. ArchR writes a coverage file per replicate and calls peaks on
      that.
    - The N-fraction filter needs `genome`; ArchR always has a `BSgenome`.

    See Also
    --------
    pseudobulk
    merge_peaks

    Examples
    --------
    >>> import snapatac2 as snap
    >>> data = snap.datasets.pbmc5k(type="annotated_h5ad")  # doctest: +SKIP
    >>> snap.tl.pseudobulk(data, groupby="cell_type")       # doctest: +SKIP
    >>> peaks = snap.tl.reproducible_peaks(data, inplace=False)  # doctest: +SKIP
    """
    import polars as pl

    from snapatac2.tools._call_peaks import _resolve_reproducibility, macs3

    if key not in adata.obsm:
        raise KeyError(
            f"{key!r} is not in adata.obsm. Run tl.pseudobulk first, or pass the "
            "key it wrote."
        )
    table = adata.uns[key]
    if not isinstance(table, pl.DataFrame):
        table = pl.DataFrame(table)
    membership = adata.obsm[key].tocsc()
    if membership.shape[1] != table.height:
        raise ValueError(
            f"adata.obsm[{key!r}] has {membership.shape[1]} replicates but "
            f"adata.uns[{key!r}] has {table.height} rows"
        )

    replicates = list(table["replicate"])
    if groupby is None:
        groups = list(table["group"])
    else:
        labels = np.asarray(
            adata.obs[groupby] if isinstance(groupby, str) else groupby, dtype=object
        )
        groups = []
        for j in range(membership.shape[1]):
            seen = set(labels[membership[:, [j]].nonzero()[0]])
            if len(seen) != 1:
                logging.warning(
                    "Replicate %s spans %d of the groups in groupby, so it is "
                    "dropped.",
                    replicates[j],
                    len(seen),
                )
                groups.append(None)
            else:
                groups.append(seen.pop())

    n_cells = np.ravel(membership.sum(axis=0)).astype(np.int64)
    keep = [
        j
        for j in range(membership.shape[1])
        if groups[j] is not None and n_cells[j] >= min_cells
    ]
    for j in range(membership.shape[1]):
        if groups[j] is not None and n_cells[j] < min_cells:
            logging.warning(
                "Replicate %s has %d cells, fewer than min_cells=%d, so it is "
                "skipped.",
                replicates[j],
                n_cells[j],
                min_cells,
            )
    if not keep:
        raise ValueError(
            f"No replicate has at least min_cells={min_cells} cells in a single group."
        )

    width = 2 * half_width + 1
    chrom_sizes = dict(
        zip(
            adata.uns["reference_sequences"]["reference_seq_name"],
            adata.uns["reference_sequences"]["reference_seq_length"],
        )
    )
    # Resolved once, so `tl.macs3` does not warn about the same missing
    # chromosome on every batch.
    if exclude_chroms is not None:
        missing = set(exclude_chroms).difference(chrom_sizes)
        if missing:
            logging.info(
                "exclude_chroms names %s, which this reference does not have.",
                ", ".join(sorted(missing)),
            )
        exclude_chroms = [c for c in exclude_chroms if c in chrom_sizes]
    if genome is None:
        logging.warning(
            "No genome given, so peaks that are mostly N were not dropped. ArchR "
            "drops those before capping."
        )

    # One MACS3 pass per batch of replicates that share no cell.
    called: dict[str, "pl.DataFrame"] = {}
    for batch in _disjoint_batches(membership[:, keep]):
        columns = [keep[j] for j in batch]
        names = [replicates[j] for j in columns]
        per_cell = np.full(adata.n_obs, "", dtype=object)
        for name, j in zip(names, columns):
            per_cell[membership[:, [j]].nonzero()[0]] = name
        called.update(
            macs3(
                adata,
                groupby=list(per_cell),
                selections=set(names),
                qvalue=qvalue,
                shift=shift,
                extsize=extsize,
                nolambda=nolambda,
                genome_size=genome_size,
                exclude_chroms=exclude_chroms,
                blacklist=blacklist,
                tempdir=tempdir,
                inplace=False,
                n_jobs=n_jobs,
            )
        )

    out: dict[str, "pl.DataFrame"] = {}
    for group in dict.fromkeys(groups[j] for j in keep):
        members = [replicates[j] for j in keep if groups[j] == group]
        # ArchR's cap is `length(unique(unlist(cellGroups)))* peaksPerCell`
        # (`R/ReproduciblePeakSet.R`, line 167): the group's *distinct* cells.
        # Summing over replicates counts twice every cell that two overlapping
        # replicates share, which loosens the cap exactly where the group was
        # too small to split cleanly.
        columns = [j for j in keep if groups[j] == group]
        cells_used = _distinct_cells(membership, columns)
        peaks = resolve_replicate_peaks(
            {name: called[name] for name in members if name in called},
            half_width=half_width,
            reproducibility=reproducibility,
            chrom_sizes=chrom_sizes,
            group=group,
        )
        if peaks is None:
            continue

        if genome is not None and peaks.height:
            peaks = peaks.filter(pl.Series(_n_fraction(peaks, genome) < 0.001))

        peaks = peaks.with_columns(
            pl.Series(
                "group_score_quantile",
                _quantiles(np.asarray(peaks["replicate_score_quantile"])),
            )
        ).sort("group_score_quantile", descending=True)
        cap = int(min(max_peaks, cells_used * peaks_per_cell))
        if peaks.height > cap:
            logging.info(
                "Group %s keeps %d of %d peaks (%d cells).",
                group,
                cap,
                peaks.height,
                cells_used,
            )
            peaks = peaks.head(cap)
        out[str(group)] = peaks

    if not inplace:
        return out
    adata.uns[key_added] = (
        out if adata.isbacked else {k: v.to_pandas() for k, v in out.items()}
    )


def resolve_replicate_peaks(
    called: dict,
    *,
    half_width: int = 250,
    reproducibility: int | float | str = 2,
    chrom_sizes: dict[str, int] | None = None,
    group: str = "",
):
    """Turn one group's per-replicate peak calls into its reproducible peaks.

    This is ArchR's `.identifyReproduciblePeaks` (`R/ReproduciblePeakSet.R`,
    line 655) with nothing of MACS in it, so it can be run against ArchR's own
    exported summits to check the method on its own. `called` maps a replicate
    name to its peak table; the tables need `chrom`, `start`, `peak` and
    `p_value`, which is what `tl.macs3` writes.

    Returns the group's peaks with `replicate`, `replicate_score_quantile` and
    `n_replicates`, or None when no replicate called anything.
    """
    import polars as pl

    from snapatac2.tools._call_peaks import _resolve_reproducibility

    width = 2 * half_width + 1
    per_replicate = {}
    frames = []
    for name, peaks in called.items():
        if peaks is None or peaks.height == 0:
            logging.warning("Replicate %s called no peaks.", name)
            continue
        idx = _snapatac2.nonoverlapping_peak_indices(peaks, half_width, "p_value")
        peaks = peaks[idx].with_columns(
            pl.Series("replicate", [name] * len(idx)),
            pl.Series(
                "replicate_score_quantile",
                _quantiles(np.asarray(peaks["p_value"])[idx]),
            ),
        )
        summits = np.asarray(peaks["start"], dtype=np.int64) + np.asarray(
            peaks["peak"], dtype=np.int64
        )
        # Kept as u64, the dtype `tl.macs3` writes, so `tl.merge_peaks` and
        # anything else that reads a peak table still accepts this one.
        # `peak` is the summit's offset from `start`, so clamping the start at
        # the chromosome's left edge has to move the offset with it, or
        # `merge_peaks` and `annotate_peaks` read the wrong base as the summit.
        clamped = np.maximum(summits - half_width, 0)
        peaks = peaks.with_columns(
            pl.Series("start", clamped).cast(pl.UInt64),
            pl.Series("end", summits + half_width + 1).cast(pl.UInt64),
            pl.Series("peak", summits - clamped).cast(pl.UInt64),
        )
        per_replicate[name] = (
            np.asarray(peaks["chrom"], dtype=object),
            np.asarray(peaks["start"], dtype=np.int64),
        )
        frames.append(peaks)
    if not frames:
        logging.warning("Group %s has no peaks in any replicate.", group)
        return None

    # Across the group's replicates, ranked by that quantile rather than by raw
    # significance, so a deeper replicate does not win every contest.
    pooled = pl.concat(frames, how="vertical")
    idx = _snapatac2.nonoverlapping_peak_indices(
        pooled, half_width, "replicate_score_quantile"
    )
    peaks = pooled[idx]

    counts = _count_replicates(peaks, per_replicate, width)
    wanted = _resolve_reproducibility(reproducibility, len(per_replicate))
    peaks = peaks.with_columns(pl.Series("n_replicates", counts)).filter(
        pl.col("n_replicates") >= wanted
    )

    if chrom_sizes is not None:
        # Inside the chromosome, as ArchR's `type = "within"` requires.
        sizes = np.array([chrom_sizes.get(c, 0) for c in peaks["chrom"]], dtype=np.int64)
        peaks = peaks.filter(
            pl.Series(
                (np.asarray(peaks["start"], dtype=np.int64) >= 0)
                & (np.asarray(peaks["end"], dtype=np.int64) <= sizes)
            )
        )
    return peaks


def _distinct_cells(membership, columns) -> int:
    """How many cells appear in at least one of these replicates.

    ArchR caps a group's peaks at `length(unique(unlist(cellGroups))) *
    peaksPerCell` (`R/ReproduciblePeakSet.R`, line 167): the group's *distinct*
    cells. Summing the replicates' sizes counts twice every cell that two
    overlapping replicates share, which loosens the cap exactly where the group
    was too small to split cleanly.
    """
    if not columns:
        return 0
    return int(np.unique(membership[:, columns].tocoo().row).size)


def _n_fraction(peaks, genome: Genome) -> np.ndarray:
    """Fraction of each peak's sequence that is N.

    A chromosome the FASTA does not carry gives 1.0, so the peak is dropped: a
    peak whose sequence cannot be checked is not a peak worth keeping.
    """
    from pyfaidx import Fasta

    fasta = Fasta(str(genome.fasta), one_based_attributes=False)
    fractions = np.ones(peaks.height, dtype=np.float64)
    for i, (chrom, start, end) in enumerate(
        zip(peaks["chrom"], peaks["start"], peaks["end"])
    ):
        try:
            seq = fasta[str(chrom)][int(start) : int(end)].seq
        except (KeyError, ValueError):
            continue
        if seq:
            fractions[i] = seq.upper().count("N") / len(seq)
    return fractions
