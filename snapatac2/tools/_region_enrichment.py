"""Test which motifs or region sets are enriched in sets of peaks."""
from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Literal

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData

from snapatac2.tools._diff import _p_adjust_bh

__all__ = ["region_enrichment"]


def region_enrichment(
    regions: Mapping[str, Sequence[str]],
    annotations: AnnData,
    *,
    background: Literal["all"] | np.ndarray = "all",
) -> dict:
    """Test which motifs, or region sets, are enriched in each group's peaks.

    This is ArchR's `peakAnnoEnrichment` (`R/AnnotationPeaks.R`, line 1183): for
    each group and each annotation, a hypergeometric test of whether the group's
    peaks carry the annotation more often than the background peaks do. Run
    :func:`match_motifs` or :func:`match_regions` once, then test any number of peak
    sets against the result, such as the marker peaks of :func:`get_markers`.

    Anti-Patterns
    -------------
    - Do NOT pass peaks that are not rows of `annotations`; they raise rather than
      being dropped, because a silently shrunk set changes every p-value.
    - Do NOT read a small p-value for a depleted annotation into this test: it
      tests enrichment only, and a depleted annotation gets a p-value near 1 and a
      negative fold change.
    - Do NOT pass a `background` array whose rows are not those of `annotations`.
      Build both from the same peaks, in the same order.

    Parameters
    ----------
    regions : Mapping[str, Sequence[str]]
        Peak sets by group, as :func:`get_markers` returns. Every peak must be one of
        the `obs_names` of `annotations`.
    annotations : AnnData
        Peaks x annotations, from :func:`match_motifs` or :func:`match_regions`.
    background : "all" | numpy.ndarray, default: "all"
        `"all"` compares each group with every peak of `annotations`, ArchR's
        `"all"`. An integer array of shape `(n_peaks, k)`, rows of `annotations`,
        gives each peak k matched background peaks, as ArchR's `bgdPeaks`: a group is
        then compared with its own peaks plus their background peaks, repeats kept.

    Returns
    -------
    dict[str, polars.DataFrame]
        One table per group, one row per annotation, in the order of `annotations`
        for every group: `id`, `name`, `family`, `log2(fold change)`, `p-value`,
        `adjusted p-value` (Benjamini-Hochberg over the annotations), then
        `n_regions`, `n_regions_with`, `n_background` and `n_background_with`. The
        first six are the columns of :func:`motif_enrichment`, so
        :func:`~snapatac2.pl.motif_enrichment` draws the result. The fold change is
        the share of the group's peaks with the annotation over that of the
        background; it is `-inf` for an annotation the group lacks and NaN for an
        empty group or an annotation absent from the background.

    Raises
    ------
    TypeError
        If `annotations` is not an in-memory AnnData.
    ValueError
        If a group names a peak missing from `annotations`, repeats a peak, or
        `background` has the wrong shape or values.

    Differences from ArchR
    ----------------------
    - Adjusted p-values are Benjamini-Hochberg over all annotations of a group.
      ArchR subtracts `log10(9)`, the number of columns of its table, from -log10 p
      (line 1325).
    - p-values are not rounded; ArchR rounds -log10 p to four decimals (line 1322).
    - With background peaks, each group's own peaks bring their background peaks.
      ArchR indexes the background peaks by the rows of its marker table, which are
      other peaks (line 1266).
    - An empty group gives a p-value of 1 for every annotation, as ArchR, with a NaN
      fold change and a warning.

    See Also
    --------
    match_motifs : Match motifs to peaks.
    match_regions : Match region sets to peaks.
    get_markers : Marker peaks per group.

    Examples
    --------
    >>> import snapatac2 as snap
    >>> peaks = ["chr1:100-200", "chr1:300-400", "chr1:500-600", "chr1:700-800"]
    >>> sets = snap.tl.match_regions(peaks, {"ChIP": ["chr1:150-160", "chr1:350-360"]})
    >>> result = snap.tl.region_enrichment({"A": peaks[:2]}, sets)
    >>> float(result["A"]["log2(fold change)"][0])
    1.0
    """
    import polars as pl
    from scipy.stats import hypergeom

    if not isinstance(annotations, AnnData) or annotations.isbacked:
        raise TypeError(
            "annotations must be the in-memory AnnData of tl.match_motifs or "
            "tl.match_regions"
        )
    # Column sums of a boolean matrix count its True values, so the matches need no
    # copy as integers, which would take 8 bytes for each.
    x = sp.csr_matrix(annotations.X)
    if x.dtype != bool:
        x = x.astype(np.int64)
    n_peaks = x.shape[0]
    row_of = {name: i for i, name in enumerate(annotations.obs_names)}
    var = annotations.var
    ids = [str(v) for v in annotations.var_names]
    names = _column(var, "name", ids)
    families = _column(var, "family", [None] * len(ids))

    bgd = None
    if isinstance(background, str):
        if background != "all":
            raise ValueError(f'background must be "all" or an array, not {background!r}')
    else:
        bgd = np.asarray(background)
        if bgd.ndim != 2 or bgd.shape[0] != n_peaks or bgd.shape[1] == 0:
            raise ValueError(
                f"background must have shape (n_peaks, k) = ({n_peaks}, k), not {bgd.shape}"
            )
        if not np.issubdtype(bgd.dtype, np.integer):
            raise ValueError("background must hold integer row indices")
        if bgd.min() < 0 or bgd.max() >= n_peaks:
            raise ValueError(f"background indices must lie in [0, {n_peaks})")
        bgd = bgd.astype(np.int64)
    k_all = np.asarray(x.sum(axis=0)).ravel()

    out = {}
    for group, peaks in regions.items():
        peaks = [str(p) for p in peaks]
        missing = [p for p in peaks if p not in row_of]
        if missing:
            raise ValueError(
                f"group {group!r}: {len(missing)} peak(s) are not rows of annotations, "
                f"such as {missing[:5]}"
            )
        if len(set(peaks)) < len(peaks):
            raise ValueError(f"group {group!r} repeats peaks")
        rows = np.array([row_of[p] for p in peaks], dtype=np.int64)
        n = rows.size
        if n == 0:
            logging.warning("Group %r has no peaks: every p-value is 1.", group)
        hits = np.asarray(x[rows].sum(axis=0)).ravel()
        if bgd is None:
            n_bg, hits_bg = n_peaks, k_all
        else:
            universe = np.concatenate([rows, bgd[rows].ravel()])
            n_bg = universe.size
            hits_bg = np.asarray(x[universe].sum(axis=0)).ravel()
        if n == 0:
            # SciPy gives NaN for an empty universe; nothing drawn is never enriched.
            pval = np.ones(len(ids))
        else:
            pval = hypergeom.sf(hits - 1, n_bg, hits_bg, n)
        with np.errstate(divide="ignore", invalid="ignore"):
            fold = (hits / n) / (hits_bg / n_bg)
            log_fold = np.log2(fold)
        out[group] = pl.DataFrame(
            {
                "id": ids,
                "name": names,
                "family": families,
                "log2(fold change)": log_fold.astype(np.float64),
                "p-value": pval.astype(np.float64),
                "adjusted p-value": _p_adjust_bh(pval),
                "n_regions": np.full(len(ids), n, dtype=np.int64),
                "n_regions_with": hits.astype(np.int64),
                "n_background": np.full(len(ids), n_bg, dtype=np.int64),
                "n_background_with": hits_bg.astype(np.int64),
            },
            schema_overrides={"name": pl.String, "family": pl.String},
        )
    return out


def _column(var, key: str, default: list) -> list:
    if key not in var.columns:
        return list(default)
    return [None if pd.isna(v) else str(v) for v in var[key].tolist()]
