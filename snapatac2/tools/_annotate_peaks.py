from __future__ import annotations

import logging

import numpy as np

import snapatac2._snapatac2 as _snapatac2
from snapatac2.genome import Genome

__all__ = ["annotate_peaks"]


def _nearest(points: np.ndarray, targets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each point, the index of the nearest target and the distance to it.

    `targets` must be sorted. Both neighbours of the insertion point are
    checked, so this is exact.
    """
    right = np.searchsorted(targets, points)
    left = np.clip(right - 1, 0, targets.size - 1)
    right = np.clip(right, 0, targets.size - 1)
    to_left = np.abs(points - targets[left])
    to_right = np.abs(targets[right] - points)
    pick_right = to_right < to_left
    return (
        np.where(pick_right, right, left),
        np.where(pick_right, to_right, to_left),
    )


def _covered(points: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """Whether any of the half-open intervals covers each point.

    The intervals may overlap, so the running maximum of the ends is what
    decides it: once sorted by start, a point is covered exactly when some
    interval starting at or before it reaches past it.
    """
    if starts.size == 0:
        return np.zeros(points.size, dtype=bool)
    order = np.argsort(starts, kind="stable")
    starts = starts[order]
    reach = np.maximum.accumulate(ends[order])
    idx = np.searchsorted(starts, points, side="right") - 1
    covered = np.zeros(points.size, dtype=bool)
    ok = idx >= 0
    covered[ok] = reach[idx[ok]] > points[ok]
    return covered


def _by_chrom(table, chrom_column: str = "chrom") -> dict[str, np.ndarray]:
    """Row indices of each chromosome in a table."""
    chroms = np.asarray(table[chrom_column], dtype=object)
    return {c: np.flatnonzero(chroms == c) for c in np.unique(chroms)}


def annotate_peaks(
    peaks,
    genome: Genome,
    *,
    promoter_upstream: int = 2000,
    promoter_downstream: int = 100,
) -> "polars.DataFrame | dict[str, polars.DataFrame]":
    """Label each peak as promoter, exonic, intronic or distal, and more.

    This is ArchR's `.fastAnnoPeaks` (`R/ReproduciblePeakSet.R`, line 604).
    Every annotation is read at the peak's **summit**, not anywhere in the peak,
    so a 501 bp peak whose summit sits 50 bp outside a promoter is distal, as it
    is in ArchR.

    Anti-Patterns
    -------------
    - Do NOT pass peaks whose coordinates are from another genome build than
      `genome`. Nothing here can detect that, and every annotation will be wrong.
    - Do NOT read `peak_type` as a statement about the whole peak. It describes
      the summit.

    Parameters
    ----------
    peaks
        A peak table from :func:`macs3` or :func:`reproducible_peaks`, or a dict
        of them keyed by group, which is returned in the same shape.
    genome
        The genome, for its annotation and its sequence.
    promoter_upstream, promoter_downstream
        The promoter window around each gene's start, in the gene's own
        direction. ArchR's `promoterRegion = c(2000, 100)`.

    Returns
    -------
    'polars.DataFrame' | dict[str, 'polars.DataFrame']
        The input with six columns added: `peak_type`, one of `Promoter`,
        `Exonic`, `Intronic` and `Distal`; `nearest_gene` and
        `dist_to_gene_start`; `nearest_tss` and `dist_to_tss`; and `gc`, the
        fraction of the peak's sequence that is G or C.

    Differences from ArchR
    ----------------------
    - Distances are `abs(summit - target)`. ArchR reports GenomicRanges'
      distance, the number of positions separating two ranges, so a summit one
      base from a TSS is 0 there and 1 here.
    - `gc` is computed over the whole peak, as in ArchR, but the `N` column
      ArchR adds and then deletes is not kept;
      :func:`reproducible_peaks` already drops peaks that are mostly N.
    - Genes are pooled from the transcripts of a GTF or GFF, where ArchR takes
      them from a `TxDb`. A gene spans the widest of its transcripts.

    See Also
    --------
    reproducible_peaks

    Examples
    --------
    >>> import snapatac2 as snap
    >>> data = snap.datasets.pbmc5k(type="annotated_h5ad")   # doctest: +SKIP
    >>> peaks = snap.tl.macs3(data, groupby="cell_type", inplace=False)  # doctest: +SKIP
    >>> peaks = snap.tl.annotate_peaks(peaks, snap.genome.hg38)  # doctest: +SKIP
    """
    from pyfaidx import Fasta

    if isinstance(peaks, dict):
        genes, exons, tss = _read_annotation(genome)
        fasta = Fasta(str(genome.fasta), one_based_attributes=False)
        return {
            key: _annotate(
                _as_polars(table),
                genes,
                exons,
                tss,
                fasta,
                promoter_upstream,
                promoter_downstream,
            )
            for key, table in peaks.items()
        }
    genes, exons, tss = _read_annotation(genome)
    return _annotate(
        _as_polars(peaks),
        genes,
        exons,
        tss,
        Fasta(str(genome.fasta), one_based_attributes=False),
        promoter_upstream,
        promoter_downstream,
    )


def _as_polars(table):
    import pandas as pd
    import polars as pl

    return pl.from_pandas(table) if isinstance(table, pd.DataFrame) else table


def _read_annotation(genome: Genome):
    genes, exons, tss = _snapatac2.read_gene_annotation(str(genome.annotation))
    return genes, exons, tss


def _annotate(peaks, genes, exons, tss, fasta, upstream: int, downstream: int):
    import polars as pl

    if peaks.height == 0:
        return peaks

    summits = np.asarray(peaks["start"], dtype=np.int64) + np.asarray(
        peaks["peak"], dtype=np.int64
    )
    peak_chroms = np.asarray(peaks["chrom"], dtype=object)

    gene_chroms = np.asarray(genes["chrom"], dtype=object)
    gene_starts = np.asarray(genes["start"], dtype=np.int64)
    gene_ends = np.asarray(genes["end"], dtype=np.int64)
    gene_names = np.asarray(genes["gene_name"], dtype=object)
    forward = np.asarray(genes["strand"], dtype=object) == "+"
    # resize(genes, 1, "start") is the gene's own start, so the right end of a
    # gene on the reverse strand.
    starts_1bp = np.where(forward, gene_starts, gene_ends - 1)
    promoter_starts = np.where(
        forward, starts_1bp - upstream, starts_1bp - downstream
    )
    promoter_ends = np.where(
        forward, starts_1bp + downstream + 1, starts_1bp + upstream + 1
    )

    exon_rows = _by_chrom(exons)
    exon_starts = np.asarray(exons["start"], dtype=np.int64)
    exon_ends = np.asarray(exons["end"], dtype=np.int64)

    tss_chroms = np.asarray(tss["chrom"], dtype=object)
    tss_positions = np.asarray(tss["position"], dtype=np.int64)
    tss_names = np.asarray(tss["name"], dtype=object)

    # Null, not a sentinel, where there is nothing to measure to: a -1 reads as
    # 1 bp from the gene, so `peaks.filter(pl.col("dist_to_gene_start") < 2000)`
    # would select exactly the peaks whose distance is unknown.
    nearest_gene = np.full(peaks.height, None, dtype=object)
    dist_to_gene = np.full(peaks.height, -1, dtype=np.int64)
    known_gene = np.zeros(peaks.height, dtype=bool)
    nearest_tss = np.full(peaks.height, None, dtype=object)
    dist_to_tss = np.full(peaks.height, -1, dtype=np.int64)
    known_tss = np.zeros(peaks.height, dtype=bool)
    peak_type = np.full(peaks.height, "Distal", dtype=object)

    missing = set()
    for chrom in np.unique(peak_chroms):
        here = np.flatnonzero(peak_chroms == chrom)
        points = summits[here]

        on_chrom = np.flatnonzero(gene_chroms == chrom)
        if on_chrom.size == 0:
            missing.add(str(chrom))
        else:
            order = np.argsort(starts_1bp[on_chrom], kind="stable")
            sorted_rows = on_chrom[order]
            idx, dist = _nearest(points, starts_1bp[sorted_rows])
            nearest_gene[here] = gene_names[sorted_rows[idx]]
            dist_to_gene[here] = dist
            known_gene[here] = True

            in_gene = _covered(points, gene_starts[on_chrom], gene_ends[on_chrom])
            in_promoter = _covered(
                points, promoter_starts[on_chrom], promoter_ends[on_chrom]
            )
            rows = exon_rows.get(chrom, np.empty(0, dtype=np.int64))
            in_exon = _covered(points, exon_starts[rows], exon_ends[rows])
            # Order matters: promoter wins over everything, as in ArchR.
            kinds = np.where(
                in_gene & in_exon, "Exonic", np.where(in_gene, "Intronic", "Distal")
            )
            peak_type[here] = np.where(in_promoter, "Promoter", kinds)

        on_chrom = np.flatnonzero(tss_chroms == chrom)
        if on_chrom.size:
            order = np.argsort(tss_positions[on_chrom], kind="stable")
            sorted_rows = on_chrom[order]
            idx, dist = _nearest(points, tss_positions[sorted_rows])
            nearest_tss[here] = tss_names[sorted_rows[idx]]
            dist_to_tss[here] = dist
            known_tss[here] = True

    if missing:
        logging.warning(
            "The annotation has no genes on %s, so peaks there are Distal with "
            "no nearest gene.",
            ", ".join(sorted(missing)),
        )

    return peaks.with_columns(
        pl.Series("peak_type", peak_type, dtype=pl.String),
        pl.Series("nearest_gene", nearest_gene, dtype=pl.String),
        pl.Series("dist_to_gene_start", np.where(known_gene, dist_to_gene, None)),
        pl.Series("nearest_tss", nearest_tss, dtype=pl.String),
        pl.Series("dist_to_tss", np.where(known_tss, dist_to_tss, None)),
        pl.Series("gc", _gc_fraction(peaks, fasta)),
    )


def _gc_fraction(peaks, fasta) -> np.ndarray:
    """Fraction of each peak's sequence that is G or C.

    Over the whole peak, N included in the denominator, as ArchR's
    `rowSums(nucFreq[, c("G", "C")]) / rowSums(nucFreq)` does.
    """
    out = np.full(peaks.height, np.nan, dtype=np.float64)
    if fasta is None:
        return out
    for i, (chrom, start, end) in enumerate(
        zip(peaks["chrom"], peaks["start"], peaks["end"])
    ):
        try:
            seq = fasta[str(chrom)][int(start) : int(end)].seq
        except (KeyError, ValueError):
            continue
        if seq:
            seq = seq.upper()
            out[i] = (seq.count("G") + seq.count("C")) / len(seq)
    return out
