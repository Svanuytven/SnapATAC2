"""Marker features of groups of cells, after ArchR's `getMarkerFeatures`."""
from __future__ import annotations

import logging
import zlib
from typing import Literal, Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData

import snapatac2._snapatac2 as internal
from snapatac2._utils import _group_labels, _natural_key, _obs_column

__all__ = ["marker_features", "get_markers"]

# The layers each test fills.
_LAYERS = {
    "wilcoxon": ("log2fc", "pvalue", "fdr", "mean", "mean_bg", "auc"),
    "ttest": ("log2fc", "pvalue", "fdr", "mean", "mean_bg", "var", "var_bg"),
    "fisher": ("log2fc", "pvalue", "fdr", "mean", "mean_bg"),
}

# Foreground cells whose nearest background cells are looked up at once.
_BLOCK = 1024

# Features tested at once, so that only this many are held as float64.
_FEATURE_BLOCK = 20_000

# Rows of `adata.X` read at once to sum each cell's counts.
_CHUNK = 500


def marker_features(
    adata: internal.AnnData | internal.AnnDataSet | AnnData,
    groupby: str | Sequence[str],
    *,
    groups: Sequence[str] | None = None,
    background: Sequence[str] | None = None,
    test: Literal["wilcoxon", "ttest", "fisher"] = "wilcoxon",
    bias: Sequence[str] = ("tsse", "n_fragment"),
    normalize: Literal["tss", "total"] | None = "tss",
    scale_to: float = 10_000,
    max_cells: int = 500,
    k: int = 100,
    buffer_ratio: float = 0.8,
    seed: int = 0,
) -> AnnData:
    """
    Test every feature of each group of cells against a background matched on bias.

    To find the peaks, tiles or genes that mark a group, run this on a cell by
    feature matrix and pass the result to :func:`get_markers`. It is ArchR's
    `getMarkerFeatures` (`R/MarkerFeatures.R`, line 63). For each group, its
    cells are paired one to one with background cells that are as close as
    possible in every `bias` column, so that a feature which only tracks
    sequencing depth or TSS enrichment does not come out as a marker. Each
    feature is then tested between the paired cells.

    Only the paired cells' rows of `adata.X` are read, one group at a time, so a
    backed AnnData or an AnnDataSet is never loaded whole.

    Anti-Patterns
    -------------
    - Do NOT read `pvalue` across groups as if all cells were tested: each group
      tests at most `max_cells` of its cells and as many background cells.
      Report `fdr`, which is corrected within each group.
    - Do NOT pass `normalize` with `test="fisher"` and expect it to matter.
      Fisher's test counts each cell as accessible or not, so normalization
      cannot change it and is skipped.
    - Do NOT use a cell by gene score matrix with `normalize="tss"`. ArchR
      scales peak and tile matrices by reads in TSS, and other matrices by
      each cell's total, which is `normalize="total"`.

    Parameters
    ----------
    adata
        Annotated data object with a cell by feature count matrix in `.X`, such
        as the output of :func:`~snapatac2.pp.make_peak_matrix`.
    groupby
        Group of each cell, as a key of `adata.obs` or one label per cell.
        Cells with no label belong to no group and are never background.
    groups
        Groups to test, ArchR's `useGroups`. Default: every group, in
        natural order (`C2` before `C10`).
    background
        Groups that background cells are drawn from, ArchR's `bgdGroups`.
        Default: every group. A group is never its own background.
    test
        `"wilcoxon"`, the Mann-Whitney U test, as ArchR's default; `"ttest"`,
        Student's t-test with a pooled variance; or `"fisher"`, Fisher's exact
        test of accessible or not, for each cell, by group or background.
    bias
        Columns of `adata.obs` to match the background on. Each is turned into
        quantiles over all cells, so a log or other monotone transform of a
        column matches the same cells. `"tsse"` and `"n_fragment"` are
        written by :func:`~snapatac2.metrics.tsse` and
        :func:`~snapatac2.pp.import_fragments`.
    normalize
        `"tss"` multiplies each cell by `median(n_tss_insertions) /
        n_tss_insertions`, from :func:`~snapatac2.metrics.tsse`, then
        rescales all cells so that the median cell sums to `scale_to`. This is
        ArchR's default for peak and tile matrices. `"total"` scales each cell
        to sum to `scale_to`, ArchR's default for other matrices. None tests
        the counts as they are.
    scale_to
        Sum of the median cell after normalization.
    max_cells
        Most cells of a group to test, and so most background cells.
    k
        Nearest background cells each group cell may be paired with.
    buffer_ratio
        At most this fraction of a group's cells is paired, so that the
        background never runs out of close cells for a large group.
    seed
        Seed of the matching. Each group draws from its own generator, seeded
        by `seed` and the group's name, so the same seed pairs the same cells
        whichever other groups are tested.

    Returns
    -------
    AnnData
        Groups by features, with `var_names` from `adata`. Layers, one value
        per group and feature:

        - `log2fc`: `log2((sum + 1) / (sum_bg + 1))` over the paired cells,
          group over background, after normalization.
        - `pvalue` and `fdr`, Benjamini-Hochberg within each group over the
          features with a non-zero mean in the group or its background. `fdr`
          is NaN for the others.
        - `mean` and `mean_bg`: mean of the group's and background's paired
          cells. With `test="fisher"` these are the fractions of cells with a
          positive count.
        - `auc` with `test="wilcoxon"`: the probability that a group cell
          scores higher than a background cell, ties counting half.
        - `var` and `var_bg` with `test="ttest"`: sample variances.

        `obs` holds `n_cells`, the group's size, `n_matched`, the number of
        cells tested on each side, and `background`, the groups its background
        could come from. `uns["matching"]` holds two tables: `pairs`, a row
        per pair with its `group`, the group's `cell` and the `background`
        cell paired with it, in pair order; and `proportions`, for each
        `group` and `background_group`, the `target` and `drawn` numbers of
        cells.
        `uns["params"]` records the arguments.

    Raises
    ------
    KeyError
        If `groupby`, a `bias` column, or `n_tss_insertions` with
        `normalize="tss"`, is not in `adata.obs`.
    ValueError
        If an argument is out of range, a group in `groups` or `background`
        has no cells, a `bias` column has missing values, or a cell has no
        insertion at a TSS with `normalize="tss"`.

    Differences from ArchR
    ----------------------
    - `test="fisher"` replaces `testMethod = "binomial"`. ArchR compares the
      group's count with a binomial at the background's observed rate as if
      that rate were known, and doubles one tail (lines 542-587). The
      background's rate is as noisy as the group's, so the test is
      anti-conservative: with shuffled labels it finds markers that are not
      there. Fisher's exact test is the exact test of the same table.
    - With `test="ttest"`, `var` is the group's variance. ArchR reports the
      background's variance under both names (line 534).
    - The matching takes `seed`, and each group has its own generator. ArchR
      fixes `set.seed(1)` once for all groups (lines 597 and 625), so a
      group's cells depend on which groups come before it.
    - The `k`-th nearest background cell can be paired. ArchR's loop gives up
      on reaching it, even when it is free (lines 775 and 784).
    - `bias` names columns of `obs`. ArchR evaluates R expressions such as
      `"log10(nFrags)"` (line 632); quantiles make the log unnecessary.
    - `normalize="total"` leaves a cell with no counts at zero. ArchR divides
      by its total of zero, which turns every factor into NA.
    - ArchR's `closest = TRUE`, an alternative matching that is off by
      default, and `useSeqnames` are not ported.

    See Also
    --------
    get_markers : The markers of each group, from this result.
    marker_regions : A quicker screen by z-score, with no test or matching.
    diff_test : Test two groups of cells against each other.

    Examples
    --------
    >>> import snapatac2 as snap
    >>> adata = snap.read(snap.datasets.pbmc5k(type="annotated_h5ad"), backed=None)
    >>> snap.metrics.tsse(adata, snap.genome.hg38)
    >>> peaks = snap.tl.macs3(adata, groupby="cell_type", inplace=False)
    >>> merged = snap.tl.merge_peaks(peaks, snap.genome.hg38)
    >>> peak_mat = snap.pp.make_peak_matrix(adata, use_rep=merged["Peaks"])
    >>> result = snap.tl.marker_features(peak_mat, "cell_type", seed=0)
    >>> result.layers["fdr"].shape == (len(result.obs_names), peak_mat.n_vars)
    True
    >>> markers = snap.tl.get_markers(result, max_fdr=0.1, min_log2fc=0.5)
    """
    if test not in _LAYERS:
        raise ValueError(f"test must be 'wilcoxon', 'ttest' or 'fisher', not {test!r}.")
    if normalize not in ("tss", "total", None):
        raise ValueError(f"normalize must be 'tss', 'total' or None, not {normalize!r}.")
    bias = [bias] if isinstance(bias, str) else list(bias)
    if not bias:
        raise ValueError("bias needs at least one column of adata.obs to match on.")
    if max_cells < 1 or k < 1:
        raise ValueError("max_cells and k must be at least 1.")
    if not 0 < buffer_ratio <= 1:
        raise ValueError(f"buffer_ratio must be in (0, 1], not {buffer_ratio}.")
    if not scale_to > 0:
        raise ValueError(f"scale_to must be positive, not {scale_to}.")

    labels = _group_labels(adata, groupby)
    present = sorted({x for x in labels if x is not None}, key=_natural_key)
    if not present:
        raise ValueError("groupby gives no cell a group.")
    groups = _choose(groups, present, "groups")
    background = _choose(background, present, "background")

    quantiles = _bias_quantiles(adata, bias)
    factors = None
    if test != "fisher" and normalize is not None:
        factors = _norm_factors(adata, normalize, scale_to)

    sizes = pd.Series(labels).dropna().value_counts()
    bg_size = np.array([sizes[g] for g in background], dtype=float)
    bg_prob = dict(zip(background, bg_size / bg_size.sum()))
    barcodes = np.asarray(adata.obs_names, dtype=object)

    layers = {name: np.full((len(groups), adata.n_vars), np.nan) for name in _LAYERS[test]}
    n_matched, drawn_from, pairs, proportions = [], [], [], []
    for i, group in enumerate(groups):
        rng = np.random.default_rng([seed, zlib.crc32(group.encode())])
        fg, bg, table = _match(
            quantiles, labels, group, bg_prob,
            k=k, max_cells=max_cells, buffer_ratio=buffer_ratio, rng=rng,
        )
        if fg.size == 0:
            logging.warning(
                "Group %s: no background cell could be paired with its cells, "
                "so its row is NaN. Check `background`.", group,
            )
        else:
            stats = _test_group(adata, fg, bg, factors, test)
            for name in layers:
                layers[name][i] = stats[name]
        n_matched.append(fg.size)
        drawn_from.append(", ".join(table.index))
        pairs.append(
            pd.DataFrame(
                {"group": group, "cell": barcodes[fg].astype(str), "background": barcodes[bg].astype(str)}
            )
        )
        proportions.append(
            pd.DataFrame(
                {
                    "group": group,
                    "background_group": table.index.to_numpy(dtype=str),
                    "target": table["target"].to_numpy(),
                    "drawn": table["drawn"].to_numpy(),
                }
            )
        )

    obs = pd.DataFrame(
        {
            "n_cells": [int(sizes[g]) for g in groups],
            "n_matched": n_matched,
            "background": drawn_from,
        },
        index=pd.Index(groups),
    )
    var = pd.DataFrame(index=pd.Index(np.asarray(adata.var_names, dtype=str)))
    result = AnnData(obs=obs, var=var, layers=layers)
    # Long tables rather than one entry per group: a group name such as
    # "NK/T" cannot be a key of `uns` in an h5ad file.
    result.uns["matching"] = {"pairs": _stack(pairs), "proportions": _stack(proportions)}
    result.uns["params"] = {
        "test": test,
        "bias": np.array(bias, dtype=str),
        "normalize": "none" if normalize is None else normalize,
        "scale_to": float(scale_to),
        "max_cells": int(max_cells),
        "k": int(k),
        "buffer_ratio": float(buffer_ratio),
        "seed": int(seed),
    }
    return result


def get_markers(
    result: AnnData,
    max_fdr: float = 0.1,
    min_log2fc: float = 0.5,
    n: int | None = None,
    direction: Literal["up", "down", "both"] = "up",
) -> dict[str, list[str]]:
    """
    List the marker features of each group in a :func:`marker_features` or
    :func:`diff_pseudobulk` result.

    To turn the tests of :func:`marker_features` into marker lists, call this
    with the cut-offs to apply. It is ArchR's `getMarkers` with its default
    `cutOff = "FDR <= 0.1 & Log2FC >= 0.5"` (`R/MarkerFeatures.R`, line 1303).
    The output is the mapping that :func:`marker_regions` returns and
    :func:`motif_enrichment` takes. On a :func:`diff_pseudobulk` result it
    lists the features that differ between the conditions in each group.

    Anti-Patterns
    -------------
    - Do NOT expect features that are depleted in a group with the default
      `direction="up"`. The fold change cut-off then keeps features higher in
      the group than in its background, or higher in the tested condition than
      in the reference; pass `direction="down"` or `"both"` for the others.

    Parameters
    ----------
    result
        Output of :func:`marker_features`.
    max_fdr
        Largest FDR a marker may have.
    min_log2fc
        Smallest log2 fold change, group over background, a marker may have.
    n
        Most markers to return per group, those with the lowest FDR. None
        returns them all.
    direction
        `"up"` keeps features with a log2 fold change of `min_log2fc` or more,
        `"down"` those with `-min_log2fc` or less, and `"both"` either.

    Returns
    -------
    dict[str, list[str]]
        Each group's markers, lowest FDR first; equal FDRs keep the order of
        `result.var_names`. A group with no marker has an empty list.

    Raises
    ------
    KeyError
        If `result` lacks the `fdr` or `log2fc` layer.
    ValueError
        If `direction` is not `"up"`, `"down"` or `"both"`.

    See Also
    --------
    marker_features : The tests this reads.
    diff_pseudobulk : Tests between conditions this reads too.
    motif_enrichment : Motifs enriched in each group's markers.

    Examples
    --------
    >>> import snapatac2 as snap
    >>> adata = snap.read(snap.datasets.pbmc5k(type="annotated_h5ad"), backed=None)
    >>> snap.metrics.tsse(adata, snap.genome.hg38)
    >>> peaks = snap.tl.macs3(adata, groupby="cell_type", inplace=False)
    >>> merged = snap.tl.merge_peaks(peaks, snap.genome.hg38)
    >>> peak_mat = snap.pp.make_peak_matrix(adata, use_rep=merged["Peaks"])
    >>> result = snap.tl.marker_features(peak_mat, "cell_type")
    >>> markers = snap.tl.get_markers(result, n=100)
    >>> all(len(v) <= 100 for v in markers.values())
    True
    """
    if direction not in ("up", "down", "both"):
        raise ValueError(f"direction must be 'up', 'down' or 'both', not {direction!r}.")
    fdr = np.asarray(result.layers["fdr"], dtype=float)
    log2fc = np.asarray(result.layers["log2fc"], dtype=float)
    if direction == "down":
        log2fc = -log2fc
    elif direction == "both":
        log2fc = np.abs(log2fc)
    names = np.asarray(result.var_names, dtype=object)
    out = {}
    for i, group in enumerate(result.obs_names):
        with np.errstate(invalid="ignore"):
            hit = np.flatnonzero((fdr[i] <= max_fdr) & (log2fc[i] >= min_log2fc))
        hit = hit[np.argsort(fdr[i, hit], kind="stable")]
        if n is not None:
            hit = hit[:n]
        out[str(group)] = [str(x) for x in names[hit]]
    return out


def _choose(names, present: list[str], what: str) -> list[str]:
    """The groups `names` asks for, as text, or every group."""
    if names is None:
        return list(present)
    names = [names] if isinstance(names, str) else [str(x) for x in names]
    missing = [x for x in names if x not in set(present)]
    if missing:
        raise ValueError(f"{what} names groups with no cells: {missing}.")
    return list(dict.fromkeys(names))


def _bias_quantiles(adata, bias: list[str]) -> np.ndarray:
    """Each bias column as quantiles over all cells, as ArchR's `.getQuantiles`
    (`R/HiddenUtils.R`, line 129): `trunc(rank(v)) / length(v)`, ties taking
    their average rank."""
    from scipy.stats import rankdata

    columns = []
    for key in bias:
        try:
            values = np.asarray(_obs_column(adata, key), dtype=float)
        except KeyError:
            hint = {
                "tsse": " Run snap.metrics.tsse first.",
                "n_fragment": " snap.pp.import_fragments writes it.",
            }.get(key, "")
            raise KeyError(f"bias column {key!r} is not in adata.obs.{hint}") from None
        if np.isnan(values).any():
            raise ValueError(
                f"obs[{key!r}] has missing values; matching needs one for every cell."
            )
        columns.append(np.trunc(rankdata(values)) / values.size)
    return np.column_stack(columns)


def _cell_totals(adata) -> np.ndarray:
    """Sum of each cell's row of `adata.X`, read in chunks."""
    totals = np.zeros(adata.n_obs)
    for chunk, start, end in adata.chunked_X(_CHUNK):
        totals[start:end] = np.asarray(chunk.sum(axis=1)).ravel()
    return totals


def _norm_factors(adata, normalize: str, scale_to: float) -> np.ndarray:
    """Each cell's scale factor, as ArchR computes it (lines 215-255)."""
    totals = _cell_totals(adata)
    if normalize == "total":
        out = np.zeros(totals.size)
        np.divide(scale_to, totals, out=out, where=totals > 0)
        return out
    try:
        n_tss = np.asarray(_obs_column(adata, "n_tss_insertions"), dtype=float)
    except KeyError:
        raise KeyError(
            "normalize='tss' divides by obs['n_tss_insertions'], which "
            "snap.metrics.tsse writes. Run it first, or pass normalize='total'."
        ) from None
    bad = int(np.sum(~(n_tss > 0)))
    if bad:
        raise ValueError(
            f"{bad} cells have no insertion at a TSS, so normalize='tss' cannot "
            "scale them. Filter them out or pass normalize='total'."
        )
    factors = np.median(n_tss) / n_tss
    return factors * (scale_to / np.median(factors * totals))


def _match(
    quantiles: np.ndarray,
    labels: np.ndarray,
    group: str,
    bg_prob: dict[str, float],
    *,
    k: int,
    max_cells: int,
    buffer_ratio: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Pair a group's cells with background cells, as ArchR's
    `.matchBiasCellGroups` (`R/MarkerFeatures.R`, lines 589-868).

    The group's cells are visited in random order. Each is paired with the
    first of its `k` nearest background cells, in quantile space, that is not
    yet paired and whose group still has room. The room of each background
    group keeps the groups' proportions, and at most
    `min(max_cells, buffer_ratio * group size)` pairs are made.

    Returns the paired group cells and background cells, as row indices in
    pair order, and each background group's target and drawn number of cells.
    """
    from scipy.spatial import cKDTree

    fg = np.flatnonzero(labels == group)
    prob = dict(bg_prob)
    if group in prob:
        if len(prob) == 1:
            empty = np.zeros(0, dtype=np.int64)
            return empty, empty, pd.DataFrame(
                {"target": [], "drawn": []}, index=pd.Index([], name="group"), dtype=int
            )
        del prob[group]
    names = list(prob)
    p = np.array([prob[g] for g in names])
    p /= p.sum()

    # A group too small to take one cell from each background group takes
    # them from as many groups as it can pair cells, chosen at random and
    # weighted equally (lines 679-684).
    if np.all(fg.size * p < 1) and fg.size < len(names):
        chosen = np.sort(rng.choice(len(names), size=int(fg.size * buffer_ratio), replace=False))
        names = [names[j] for j in chosen]
        p = np.full(len(names), 1 / max(len(names), 1))

    bg_cells = np.flatnonzero(pd.Series(labels).isin(names).to_numpy())
    group_of = pd.Categorical(labels[bg_cells], categories=names).codes.astype(np.int64)
    min_total = min(max_cells, fg.size * buffer_ratio)
    target = np.floor(min_total * p)
    room = target.copy()
    open_ = room > 0
    k = min(k, bg_cells.size)

    pairs_fg, pairs_bg = [], []
    if k > 0 and fg.size > 0 and open_.any():
        tree = cKDTree(quantiles[bg_cells])
        used = np.zeros(bg_cells.size, dtype=bool)
        order = rng.permutation(fg.size)
        done = False
        for start in range(0, order.size, _BLOCK):
            block = order[start:start + _BLOCK]
            _, nearest = tree.query(quantiles[fg[block]], k=k)
            nearest = np.asarray(nearest).reshape(block.size, k)
            for cell, row in zip(block, nearest):
                free = open_[group_of[row]] & ~used[row]
                if free.any():
                    chosen = row[np.argmax(free)]
                    g = group_of[chosen]
                    used[chosen] = True
                    pairs_fg.append(fg[cell])
                    pairs_bg.append(chosen)
                    room[g] -= 1
                    if room[g] <= 0:
                        open_[g] = False
                if not open_.any() or len(pairs_fg) >= min_total:
                    done = True
                    break
            if done:
                break

    pairs_bg = np.asarray(pairs_bg, dtype=np.int64)
    table = pd.DataFrame(
        {
            "target": target.astype(int),
            "drawn": np.bincount(group_of[pairs_bg], minlength=len(names)),
        },
        index=pd.Index(names, name="group"),
    )
    return np.asarray(pairs_fg, dtype=np.int64), bg_cells[pairs_bg], table


def _stack(tables: list) -> pd.DataFrame:
    """Tables one under the other, indexed "0", "1", ... as h5ad stores them."""
    out = pd.concat(tables, ignore_index=True)
    out.index = out.index.astype(str)
    return out


def _test_group(adata, fg: np.ndarray, bg: np.ndarray, factors, test: str) -> dict:
    """Test every feature between the cells `fg` and `bg`, rows of `adata.X`.

    The rows are read once and kept in their stored type, features by cells;
    `_FEATURE_BLOCK` features at a time are scaled to float64 and tested.
    """
    rows = np.concatenate([fg, bg])
    # Read the rows in increasing order, which h5py requires of an X in
    # anndata's backed mode, then put them back in pair order.
    unique, order = np.unique(rows, return_inverse=True)
    features = sp.csr_matrix(adata.X[unique.tolist(), :])[order].T.tocsr()
    scale = None if factors is None else factors[rows]
    parts = []
    for start in range(0, features.shape[0], _FEATURE_BLOCK):
        block = features[start:start + _FEATURE_BLOCK].astype(np.float64)
        if test == "fisher":
            block.data = (block.data > 0).astype(np.float64)
        elif scale is not None:
            block.data *= scale[block.indices]
        block.eliminate_zeros()
        block.sort_indices()
        parts.append(internal.marker_test(block, fg.size, test))
    stats = {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}
    stats["fdr"] = _fdr(stats["pvalue"], stats["mean"], stats["mean_bg"])
    return stats


def _fdr(pvalue: np.ndarray, mean: np.ndarray, mean_bg: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg over the features with a non-zero mean on either
    side, as ArchR (`R/MarkerFeatures.R`, lines 448-458); NaN elsewhere.

    R's `p.adjust` leaves missing p-values out of the count, so this does too.
    """
    keep = (mean + mean_bg != 0) & ~np.isnan(mean + mean_bg) & ~np.isnan(pvalue)
    out = np.full(pvalue.size, np.nan)
    out[keep] = _bh(pvalue[keep])
    return out


def _bh(p: np.ndarray) -> np.ndarray:
    """R's `p.adjust(p, "BH")`, operation for operation."""
    n = p.size
    if n == 0:
        return p.astype(float)
    order = np.argsort(-p, kind="stable")
    i = np.arange(n, 0, -1, dtype=float)
    q = np.minimum.accumulate(n / i * p[order])
    out = np.empty(n)
    out[order] = np.minimum(q, 1.0)
    return out
