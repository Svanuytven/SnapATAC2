"""Match motifs and region sets to peaks once, for enrichment tests and chromVAR."""
from __future__ import annotations

import gzip
import logging
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData

import snapatac2._snapatac2 as internal
from snapatac2.genome import Genome

__all__ = ["match_motifs", "match_regions"]

# Regions read and scanned per batch: one batch of sequence and hits is in memory.
_BATCH_SIZE = 5000


def match_motifs(
    peaks,
    motifs: Sequence[internal.PyDNAMotif],
    genome_fasta: Path | str | Genome,
    *,
    pvalue: float = 5e-5,
    background: Literal["peaks", "uniform"] | Sequence[float] = "peaks",
    positions_file: Path | str | None = None,
    n_jobs: int = 8,
) -> AnnData:
    """Find which peaks hold a match to each motif, on either strand.

    This is ArchR's `addMotifAnnotations` (`R/AnnotationPeaks.R`, line 355), which
    calls motifmatchr, which runs MOODS. Scan the peaks once with this function, then
    pass the result to :func:`region_enrichment`, and later to chromVAR. Each window
    is scored as the sum of `ln(p / bg)` over the motif's positions: the log-odds of
    each base under the motif against the background. A window is a hit when its
    score reaches the motif's cut-off, which is set from `pvalue` as MOODS sets it,
    once per motif for both strands. Windows holding a letter other than A, C, G or T
    are skipped. The scan runs in Rust over batches of peaks, so memory holds one
    batch of sequence and hits at a time, whatever the number of peaks.

    Anti-Patterns
    -------------
    - Do NOT compare hits with ArchR's without reading "Differences from ArchR":
      ArchR's motif scores carry motifmatchr's background error, so about a third of
      its hits on GC-rich peaks differ.
    - Do NOT read a hit as binding. It is a sequence match; at p < 5e-5, 870 motifs
      give dozens of chance hits per 500 bp peak.
    - Do NOT pass peaks from one genome build with the FASTA of another. Nothing here
      can detect it, and every match will be wrong.
    - Do NOT expect the same hits for a peak scanned with different neighbours when
      `background="peaks"`: the background is the composition of all peaks scanned
      together, as in ArchR.

    Parameters
    ----------
    peaks
        The peaks: an AnnData, backed AnnData or AnnDataSet whose `var_names` are
        peaks (only the names are read), a list of `"chrom:start-end"` strings
        (0-based, half-open), or the path of a BED file.
    motifs : Sequence[PyDNAMotif]
        The motifs, such as :func:`~snapatac2.datasets.chromvar_motifs` (ArchR's
        default) or :func:`~snapatac2.datasets.cis_bp`. Their ids must be unique.
    genome_fasta : Path | str | Genome
        The genome FASTA, or a Genome object holding one. It must be indexed
        (`.fai`), or uncompressed so that the index can be built beside it.
    pvalue : float, default: 5e-5
        The p-value of a match under the background, per window and strand. ArchR's
        default.
    background : {"peaks", "uniform"} | Sequence[float], default: "peaks"
        The base frequencies scores are measured against: the composition of the
        peaks' forward strand (motifmatchr's `"subject"`, ArchR's default), equal
        frequencies, or four values in A/C/G/T order, scaled to sum to 1.
    positions_file : Path | str | None, default: None
        Where to write every hit as Parquet, with columns `chrom`, `start`, `end`
        (0-based, half-open), `strand`, `score` (in nats), `motif` (the motif's id)
        and `peak` (its row in the result). Rows follow the peaks sorted by chromosome
        name, start and end, and each peak's hits by start, so a hit inside two
        overlapping peaks is written once for each. Needed by the motif row of
        :func:`~snapatac2.pl.browser_tracks`, which finds it through the absolute
        path recorded in the result. Not written if None.
    n_jobs : int, default: 8
        Threads used for scanning. `n_jobs <= 0` uses every available thread, as
        elsewhere in SnapATAC2.

    Returns
    -------
    AnnData
        Peaks x motifs, in the order given. `X` is a boolean CSR matrix, True where
        the peak holds at least one hit on either strand. `obs["gc"]` is each peak's
        G + C share over its whole length, N included, as ArchR's peak `GC` and
        :func:`annotate_peaks`' `gc`. `var` has `name` (the id for a motif without
        one), `family` (categorical, missing where the motif file has none), `width`,
        the score `threshold`, the best score the motif can reach (`max_score`) and
        `n_peaks`, the number of peaks with a hit.
        `uns["motif_matching"]` records `pvalue`, the `background` used (A, C, G, T),
        the `fasta`, the total `n_hits` and, if written, the absolute path of the
        `positions_file`.

    Raises
    ------
    ValueError
        If a peak cannot be read as `chrom:start-end`, peaks repeat, motif ids
        repeat, `pvalue` is not in (0, 1), or `background` is not one of the
        allowed values.
    FileNotFoundError
        If the FASTA or the folder of `positions_file` does not exist.
    RuntimeError
        If a peak lies on a sequence missing from the FASTA, or past its end.

    Differences from ArchR
    ----------------------
    - Scores subtract the background, `ln(p / bg)`, as motifmatchr has since 1.36.1.
      Earlier motifmatchr, and so ArchR, scored log-odds motifs as
      `ln(p / 0.25) + ln(bg / 0.25)`, rewarding the bases common in the peaks (Rohland
      et al. 2026, https://doi.org/10.21203/rs.3.rs-12072330/v1). On PBSmall's peaks
      34% of ArchR's hits drop out and 151 of 870 motifs change more than two-fold.
      Fed ArchR's own matrices, this scanner gives all of ArchR's hits.
    - Motifs with no hit stay, as empty columns; ArchR drops them (line 602).
    - A hit of a motif shorter than seven bases that ends on a peak's last base is
      kept. MOODS, with motifmatchr's window of 7, drops it.

    See Also
    --------
    region_enrichment : Test which motifs are enriched in sets of peaks.
    match_regions : The same layout from BED files or region lists.
    snapatac2.datasets.chromvar_motifs : ArchR's default CIS-BP motifs.

    Examples
    --------
    >>> import snapatac2 as snap
    >>> motifs = snap.datasets.chromvar_motifs("human")
    >>> peaks = ["chr1:1000000-1000500", "chr1:2000000-2000500"]
    >>> hits = snap.tl.match_motifs(peaks, motifs, snap.genome.hg38)  # doctest: +SKIP
    >>> hits.X.shape  # doctest: +SKIP
    (2, 870)
    """
    regions = _peak_names(peaks)
    motifs = list(motifs)
    if not motifs:
        raise ValueError("motifs is empty")
    ids = [m.id for m in motifs]
    _check_unique(ids, "motif ids")
    if not 0.0 < float(pvalue) < 1.0:
        raise ValueError(f"pvalue must lie strictly between 0 and 1, not {pvalue}")
    bg = _background(background)
    fasta = Path(genome_fasta.fasta if isinstance(genome_fasta, Genome) else genome_fasta)
    if not fasta.exists():
        raise FileNotFoundError(f"FASTA file not found: {fasta}")
    if positions_file is not None:
        # Recorded absolute, so the browser finds it from another working directory.
        positions_file = Path(positions_file).resolve()
        if not positions_file.parent.exists():
            raise FileNotFoundError(f"folder not found: {positions_file.parent}")
    n_jobs = int(n_jobs) if int(n_jobs) > 0 else _available_threads()

    out = internal.match_motifs(
        str(fasta),
        regions,
        motifs,
        float(pvalue),
        bg,
        None if positions_file is None else str(positions_file),
        _BATCH_SIZE,
        n_jobs,
    )
    x = _csr(out["indptr"], out["indices"], (len(regions), len(motifs)))
    var = pd.DataFrame(
        {
            "name": [m.id if m.name is None else str(m.name) for m in motifs],
            "family": pd.Categorical([m.family for m in motifs]),
            "width": np.array([m.width for m in motifs], dtype=np.int64),
            "threshold": np.asarray(out["thresholds"], dtype=np.float64),
            "max_score": np.asarray(out["max_scores"], dtype=np.float64),
            "n_peaks": np.asarray(x.sum(axis=0)).ravel().astype(np.int64),
        },
        index=pd.Index(ids, dtype=str),
    )
    obs = pd.DataFrame({"gc": np.asarray(out["gc"], dtype=np.float64)}, index=pd.Index(regions, dtype=str))
    result = AnnData(X=x, obs=obs, var=var)
    info = {
        "pvalue": float(pvalue),
        "background": np.asarray(out["background"], dtype=np.float64),
        "fasta": str(fasta),
        "n_hits": int(out["n_hits"]),
    }
    if positions_file is not None:
        info["positions_file"] = str(positions_file)
    result.uns["motif_matching"] = info
    return result


def match_regions(
    peaks,
    annotations: Mapping[str, Path | str | Sequence[str]],
) -> AnnData:
    """Find which peaks overlap each set of regions, such as ChIP-seq peaks.

    This is ArchR's `addPeakAnnotations` (`R/AnnotationPeaks.R`, line 157): a peak
    is annotated with a set when it overlaps at least one of its regions by one base
    or more, strand ignored. The result has the layout of :func:`match_motifs`, so
    :func:`region_enrichment` takes either.

    Anti-Patterns
    -------------
    - Do NOT pass region sets from another genome build than the peaks. Nothing
      here can detect it.
    - Do NOT expect a region that only touches a peak to count. Coordinates are
      0-based and half-open, so `chr1:100-200` and `chr1:200-300` do not overlap.

    Parameters
    ----------
    peaks
        The peaks: an AnnData, backed AnnData or AnnDataSet whose `var_names` are
        peaks, a list of `"chrom:start-end"` strings, or the path of a BED file.
    annotations : Mapping[str, Path | str | Sequence[str]]
        The region sets by name. Each is the path of a BED file (gzipped or not),
        or a list of `"chrom:start-end"` strings.

    Returns
    -------
    AnnData
        Peaks x sets, in the order given. `X` is a boolean CSR matrix, True where the
        peak overlaps the set. `var` has `n_regions`, the regions in the set, and
        `n_peaks`, the peaks overlapping it.

    Raises
    ------
    ValueError
        If `annotations` is empty, or a peak or region cannot be read.

    Differences from ArchR
    ----------------------
    - A set that overlaps no peak gives an empty column and a warning; ArchR stops.

    See Also
    --------
    match_motifs : The same layout for motif matches.
    region_enrichment : Test which sets are enriched in sets of peaks.

    Examples
    --------
    >>> import snapatac2 as snap
    >>> peaks = ["chr1:100-200", "chr1:300-400"]
    >>> sets = snap.tl.match_regions(peaks, {"ChIP": ["chr1:150-160"]})
    >>> sets.X.toarray().ravel().tolist()
    [True, False]
    """
    regions = _peak_names(peaks)
    if not annotations:
        raise ValueError("annotations is empty")
    names = [str(k) for k in annotations]
    _check_unique(names, "annotation names")
    sets = []
    for name, source in annotations.items():
        if isinstance(source, (str, Path)):
            sets.append(_read_bed(source))
        else:
            sets.append(_validated(list(source), f"region set {name!r}"))
    indptr, indices = internal.overlap_regions(regions, sets)
    x = _csr(indptr, indices, (len(regions), len(sets)))
    n_peaks = np.asarray(x.sum(axis=0)).ravel().astype(np.int64)
    for name, n in zip(names, n_peaks):
        if n == 0:
            logging.warning("No peak overlaps the region set %r.", name)
    var = pd.DataFrame(
        {"n_regions": np.array([len(s) for s in sets], dtype=np.int64), "n_peaks": n_peaks},
        index=pd.Index(names, dtype=str),
    )
    return AnnData(X=x, obs=pd.DataFrame(index=pd.Index(regions, dtype=str)), var=var)


def _available_threads() -> int:
    """The threads this process may run on: its CPU affinity where the system reports
    one, as under a batch scheduler, otherwise every CPU."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def _csr(indptr, indices, shape) -> sp.csr_matrix:
    indices = np.asarray(indices, dtype=np.int64)
    return sp.csr_matrix(
        (np.ones(indices.size, dtype=bool), indices, np.asarray(indptr, dtype=np.int64)),
        shape=shape,
    )


def _background(background) -> list[float] | None:
    if isinstance(background, str):
        if background == "peaks":
            return None
        if background == "uniform":
            return [0.25, 0.25, 0.25, 0.25]
        raise ValueError(
            f'background must be "peaks", "uniform" or four frequencies, not {background!r}'
        )
    bg = np.asarray(background, dtype=np.float64)
    if bg.shape != (4,) or not np.all(np.isfinite(bg)) or np.any(bg <= 0):
        raise ValueError(
            "background must be four positive frequencies in A/C/G/T order, "
            f"not {background!r}"
        )
    return (bg / bg.sum()).tolist()


def _check_unique(values: list[str], what: str) -> None:
    if len(set(values)) < len(values):
        seen, dup = set(), []
        for v in values:
            if v in seen and v not in dup:
                dup.append(v)
            seen.add(v)
        raise ValueError(f"{what} must be unique; repeated: {dup[:5]}")


def _peak_names(peaks) -> list[str]:
    if hasattr(peaks, "var_names"):
        names = [str(x) for x in peaks.var_names]
    elif isinstance(peaks, (str, Path)):
        names = _read_bed(peaks)
    else:
        names = [str(x) for x in peaks]
    if not names:
        raise ValueError("no peaks given")
    names = _validated(names, "peaks")
    _check_unique(names, "peaks")
    return names


def _validated(regions: list[str], what: str) -> list[str]:
    """Check that each region reads as `chrom:start-end` with start < end."""
    for r in regions:
        r = str(r)
        chrom, sep, span = r.rpartition(":")
        start, dash, end = span.partition("-")
        ok = bool(sep and dash and chrom and start.isdigit() and end.isdigit())
        if ok and ("-" in chrom or ":" in chrom):
            raise ValueError(
                f"in {what}, the chromosome name of {r!r} holds ':' or '-', which "
                "region strings cannot carry"
            )
        if not ok or int(start) >= int(end):
            raise ValueError(f"in {what}, {r!r} is not a region of the form chrom:start-end")
    return [str(r) for r in regions]


def _read_bed(path: Path | str) -> list[str]:
    """The regions of a BED file, gzipped or not, as `chrom:start-end` strings."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"BED file not found: {path}")
    opener = gzip.open if path.suffix == ".gz" else open
    regions = []
    with opener(path, "rt") as f:
        for n, line in enumerate(f, 1):
            if not line.strip() or line.startswith(("#", "track", "browser")):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 3 or not fields[1].isdigit() or not fields[2].isdigit():
                raise ValueError(f"{path}, line {n}: not a BED record: {line.strip()!r}")
            regions.append(f"{fields[0]}:{fields[1]}-{fields[2]}")
    return _validated(regions, str(path))
