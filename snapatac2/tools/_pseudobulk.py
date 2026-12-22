from __future__ import annotations

from itertools import combinations
import logging

import numpy as np
import scipy.sparse as ss

import snapatac2._snapatac2 as internal

__all__ = ["pseudobulk"]

# Kinds of replicate, stored in the `kind` column of the replicate table.
_SAMPLE = "sample"
_MERGED = "merged"
_RESAMPLED = "resampled"


def pseudobulk(
    adata: internal.AnnData | internal.AnnDataSet,
    groupby: str | list[str],
    sample_key: str | list[str] | None = "sample",
    *,
    min_cells: int = 40,
    max_cells: int = 500,
    min_replicates: int = 2,
    max_replicates: int | None = 5,
    max_fragments: int | None = 25_000_000,
    sample_ratio: float = 0.8,
    allow_resampling: bool = True,
    random_state: int = 0,
    key_added: str = "pseudobulk",
    inplace: bool = True,
) -> "polars.DataFrame | None":
    """
    Split each group of cells into pseudobulk replicates.

    Reproducible peak calling needs more than one pseudobulk per group, so that a
    peak can be required to appear in several of them. This function decides which
    cells make up each replicate, following the rules of ArchR's
    `.identifyGroupsForPseudoBulk` (`R/GroupCoverages.R`, line 455). Each sample
    with enough cells becomes a replicate of its own; where a group has too few
    such samples, the remaining cells are merged into the missing replicates, and
    where it has too few cells altogether, overlapping replicates are drawn from
    the cells there are.

    The result is a cell by replicate matrix rather than one label per cell,
    because a cell can belong to two overlapping replicates.

    Anti-Patterns
    -------------
    - Do NOT treat `merged` or `resampled` replicates as biological replicates.
      They split or reuse the cells of a single group, so they measure how
      reproducible a peak call is, not how a condition varies between samples.
    - Do NOT compare replicate counts with ArchR's without reading
      `Differences from ArchR` below; three of its rules behave in ways its own
      source marks as unintended.

    Parameters
    ----------
    adata
        Annotated data object with fragments.
    groupby
        Group of each cell, as a key of `adata.obs` or one label per cell. One
        set of replicates is made per group.
    sample_key
        Biological sample of each cell, as a key of `adata.obs` or one label per
        cell. `"sample"` is the column `AnnDataSet` writes when it is built from
        several files. Pass None to ignore samples, which leaves every group with
        overlapping replicates of `min_cells` cells.
    min_cells
        Fewest cells a replicate may have. A sample with at least this many cells
        becomes a replicate of its own.
    max_cells
        Most cells a replicate may have. Larger replicates are downsampled.
    min_replicates
        Fewest replicates to make per group.
    max_replicates
        Most replicates to keep per group, the ones with most cells first. Pass
        None to keep all of them.
    max_fragments
        Most fragments a replicate may hold, from `obs["n_fragment"]`. Cells are
        dropped from the largest down until the total fits. Pass None to keep
        every cell; the table still reports the fragments of each replicate
        where that column is there.
    sample_ratio
        A group with fewer than `min_cells / sample_ratio` cells cannot give
        each replicate its own cells, so its replicates are drawn from the
        whole group and overlap.
    allow_resampling
        If False, skip such a group and warn, rather than making overlapping
        replicates for it.
    random_state
        Seed for every random step: which samples break a tie, which cells are
        moved, split, downsampled or drawn. The same seed gives the same
        replicates.
    key_added
        `obsm[key_added]` holds the cell by replicate matrix and
        `uns[key_added]` the replicate table.
    inplace
        If True, write both to `adata`; if False, return the table only.

    Returns
    -------
    polars.DataFrame | None
        One row per replicate, with columns `replicate`, `group`, `sample`,
        `kind`, `n_cells` and `n_fragments`, in the column order of
        `obsm[key_added]`. `sample` is empty unless `kind` is `sample`.
        `coverage_file` is added by :func:`snapatac2.ex.pseudobulk_coverage`.
        If `inplace=True`, writes to `adata` and returns None.

    Differences from ArchR
    ----------------------
    - A sample with exactly `min_cells` cells becomes a replicate of its own
      here. ArchR counts it as passing with `>=` but then selects passing
      samples with `>` (`R/GroupCoverages.R`, lines 497 and 501), so such a
      sample is merged with the leftovers instead.
    - Replicates are named `<sample>`, `Merged<i>` or `Resampled<i>`, and the
      `kind` column says which. ArchR names them after the sample, `Other`,
      `Rep<i>` or a bare number, depending on which rule fired.
    - A group with enough cells for `min_replicates` replicates of `min_cells`
      but no usable samples gets disjoint replicates of equal size, covering
      every cell. ArchR draws `min_cells` cells per replicate however many the
      group holds, with `length(cells) * sampleRatio` commented out beside the
      call (`R/GroupCoverages.R`, line 557), so a 10,000-cell group gets two
      replicates of 40 cells and the rest is discarded.
    - When cells have to be moved out of the passing samples, enough are moved
      for every replicate to come out the same size. ArchR moves exactly
      `min_cells` per missing replicate, so one sample of 300 cells becomes
      replicates of 260 and 40.
    - Each overlapping replicate holds the `min_cells` cells it was asked for,
      drawn without replacement. ArchR draws them *with* replacement and then
      sets a 0/1 column from the draw (`R/GroupCoverages.R`, line 604), so the
      duplicates collapse and the replicate keeps only the cells drawn at least
      once: about 63% of `min_cells`, which is 26 and 27 of 45 where it asked
      for 40. Replacement is not what makes the replicates differ -- each is
      drawn independently from the whole group -- it only shrinks them, below
      the threshold that `min_cells` is there to guarantee.
    - A group of `min_cells` cells or fewer gets one replicate of all of them
      and a warning, since every draw would be the whole group.
    - Randomness comes from `random_state`. ArchR's `.leastOverlapCells` calls
      `set.seed(1)`, which resets the global generator of the R session.
    - Of the draws that overlap, the one whose *closest* two replicates are
      farthest apart is kept. ArchR keeps the one whose farthest two are
      farthest apart (`R/GroupCoverages.R`, line 606), which for more than two
      replicates ignores every other pair: two identical replicates cost
      nothing as long as one pair is far apart.

    Examples
    --------
    >>> import snapatac2 as snap
    >>> adata = snap.read(snap.datasets.pbmc5k(type="annotated_h5ad"), backed=None)
    >>> replicates = snap.tl.pseudobulk(adata, groupby="cell_type", sample_key=None,
    ...                                inplace=False)
    >>> sorted(set(replicates["kind"]))
    ['resampled']

    See Also
    --------
    :func:`snapatac2.ex.pseudobulk_coverage`
    """
    import polars

    if isinstance(groupby, str):
        groupby = adata.obs[groupby]
    groupby = np.asarray(groupby, dtype=object)
    if groupby.size != adata.n_obs:
        raise ValueError(
            f"groupby has {groupby.size} labels but adata has {adata.n_obs} cells"
        )

    if sample_key is None:
        samples = None
    else:
        if isinstance(sample_key, str):
            if sample_key not in adata.obs:
                raise KeyError(
                    f"'{sample_key}' is not a column of adata.obs. Pass the column "
                    "that holds the biological sample of each cell, or "
                    "sample_key=None to ignore samples."
                )
            sample_key = adata.obs[sample_key]
        samples = np.asarray(sample_key, dtype=object)
        if samples.size != adata.n_obs:
            raise ValueError(
                f"sample_key has {samples.size} labels but adata has "
                f"{adata.n_obs} cells"
            )

    # Read the fragment counts whenever they are there, so that the table
    # reports them even when no cap is asked for.
    n_fragment = None
    if "n_fragment" in adata.obs:
        n_fragment = np.asarray(adata.obs["n_fragment"], dtype=np.int64)
    elif max_fragments is not None:
        logging.warning(
            "max_fragments was given but adata.obs has no 'n_fragment' column, "
            "so the fragment cap is not applied."
        )

    rng = np.random.default_rng(random_state)
    rows: list[dict] = []
    columns: list[np.ndarray] = []
    # Natural order over groups, so that the replicates of a group are always
    # built from the same stream of random numbers.
    for group in sorted(set(groupby.tolist()), key=_natural_key):
        cells = np.flatnonzero(groupby == group)
        labels = None if samples is None else samples[cells]
        replicates = _assign_replicates(
            cells,
            labels,
            min_cells=min_cells,
            min_replicates=min_replicates,
            sample_ratio=sample_ratio,
            allow_resampling=allow_resampling,
            group=group,
            rng=rng,
        )
        replicates = _apply_caps(
            replicates,
            group=group,
            max_cells=max_cells,
            max_replicates=max_replicates,
            max_fragments=max_fragments,
            n_fragment=n_fragment,
            rng=rng,
        )
        for name, kind, members in replicates:
            rows.append(
                {
                    "replicate": f"{group}.{name}",
                    "group": str(group),
                    "sample": name if kind == _SAMPLE else "",
                    "kind": kind,
                    "n_cells": int(members.size),
                    "n_fragments": (
                        0 if n_fragment is None else int(n_fragment[members].sum())
                    ),
                }
            )
            columns.append(members)

    table = polars.DataFrame(
        rows,
        schema={
            "replicate": polars.Utf8,
            "group": polars.Utf8,
            "sample": polars.Utf8,
            "kind": polars.Utf8,
            "n_cells": polars.Int64,
            "n_fragments": polars.Int64,
        },
    )
    if not inplace:
        return table

    membership = _membership_matrix(columns, adata.n_obs)
    adata.obsm[key_added] = membership
    adata.uns[key_added] = table if adata.isbacked else table.to_pandas()
    return None


def _natural_key(label) -> tuple:
    """Sort key that puts group10 after group2, as ArchR's `mixedsort` does."""
    text = str(label)
    parts = []
    digits = ""
    for char in text:
        if char.isdigit():
            digits += char
        else:
            if digits:
                parts.append((1, int(digits), ""))
                digits = ""
            parts.append((0, 0, char))
    if digits:
        parts.append((1, int(digits), ""))
    return tuple(parts)


def _assign_replicates(
    cells: np.ndarray,
    samples: np.ndarray | None,
    *,
    min_cells: int,
    min_replicates: int,
    sample_ratio: float,
    allow_resampling: bool,
    group,
    rng: np.random.Generator,
) -> list[tuple[str, str, np.ndarray]]:
    """Split one group's cells into replicates. Returns (name, kind, cells)."""
    n_cells = cells.size
    if samples is None or n_cells < min_cells * min_replicates:
        return _overlapping_replicates(
            cells,
            min_cells=min_cells,
            min_replicates=min_replicates,
            sample_ratio=sample_ratio,
            allow_resampling=allow_resampling,
            group=group,
            rng=rng,
        )

    names, counts = np.unique(samples.astype(str), return_counts=True)
    # Shuffle the samples, as ArchR does, so that ties in the ranking by size
    # and the truncation to max_replicates do not always fall the same way.
    order = rng.permutation(names.size)
    names, counts = names[order], counts[order]
    # `>=`, not ArchR's `>`: see `Differences from ArchR`.
    passing = counts >= min_cells
    n_passing = int(passing.sum())
    n_mergeable = int(counts[~passing].sum() // min_cells)

    by_sample = {name: cells[samples.astype(str) == name] for name in names}
    replicates = [(name, _SAMPLE, by_sample[name]) for name in names[passing]]
    leftover = (
        np.concatenate([by_sample[name] for name in names[~passing]])
        if (~passing).any()
        else np.empty(0, dtype=cells.dtype)
    )

    if n_passing >= min_replicates:
        # Enough replicates already; the leftovers make one more if there are
        # enough of them, and are dropped otherwise.
        if leftover.size >= min_cells:
            replicates.append(("Merged1", _MERGED, leftover))
    elif n_passing + n_mergeable >= min_replicates:
        # Split the leftovers into the replicates that are missing.
        n_groups = min_replicates - n_passing
        shuffled = rng.permutation(leftover)
        chunk = -(-shuffled.size // n_groups)
        for i in range(n_groups):
            piece = shuffled[i * chunk : (i + 1) * chunk]
            if piece.size:
                replicates.append((f"Merged{i + 1}", _MERGED, piece))
    else:
        # Not even the leftovers can fill the missing replicates, so move cells
        # out of the passing samples. The cells move: they leave the sample
        # they came from.
        #
        # ArchR moves exactly `minCells` cells per missing replicate, which
        # leaves one sample of 300 cells as replicates of 260 and 40. Move
        # enough for every replicate to come out the same size instead, because
        # a peak call on 40 cells and one on 260 are not comparable. Drawing
        # from the pooled cells takes from each passing sample in proportion to
        # its size, so the samples that stay also land near that size.
        n_missing = min_replicates - n_passing
        target = n_cells // min_replicates
        needed = max(0, target * n_missing - leftover.size)
        pool = (
            np.concatenate([members for _, _, members in replicates])
            if replicates
            else np.empty(0, dtype=cells.dtype)
        )
        moved = rng.choice(pool, size=min(needed, pool.size), replace=False)
        kept = cells[np.isin(cells, moved, invert=True)]
        replicates = [
            (name, kind, members[np.isin(members, kept)])
            for name, kind, members in replicates
        ]
        filling = rng.permutation(np.concatenate([leftover, moved]))
        for i, piece in enumerate(np.array_split(filling, n_missing)):
            if piece.size:
                replicates.append((f"Merged{i + 1}", _MERGED, np.sort(piece)))
    return replicates


def _overlapping_replicates(
    cells: np.ndarray,
    *,
    min_cells: int,
    min_replicates: int,
    sample_ratio: float,
    allow_resampling: bool,
    group,
    rng: np.random.Generator,
    iterations: int = 100,
) -> list[tuple[str, str, np.ndarray]]:
    """Split the cells into replicates, overlapping only where they must.

    Reached when samples are ignored, or when a group has too few cells to give
    each replicate its own. With enough cells for `min_replicates` replicates of
    `min_cells`, the cells are shuffled and dealt out, so the replicates are
    disjoint and every cell is used. Below that each replicate is an
    independent draw of `min_cells` cells from the whole group, so they overlap
    but still differ. A group of `min_cells` or fewer gets one replicate of all
    its cells, because every draw would be the whole group.
    """
    if cells.size >= min_cells * min_replicates:
        # ArchR draws `min_cells` cells per replicate here whatever the group
        # holds, with `length(cells) * sampleRatio` commented out beside the
        # call (`R/GroupCoverages.R`, line 557), so a 10,000-cell group still
        # gets two replicates of 40 and the rest is discarded. Deal the cells
        # out instead: disjoint replicates of equal size that use all of them.
        shuffled = rng.permutation(cells)
        return [
            (f"Resampled{i + 1}", _RESAMPLED, np.sort(piece))
            for i, piece in enumerate(np.array_split(shuffled, min_replicates))
        ]

    needs_resampling = cells.size < min_cells / sample_ratio
    if needs_resampling and not allow_resampling:
        logging.warning(
            "Group %s has %d cells, too few for %d replicates of %d cells, and "
            "allow_resampling is False, so it has no replicates.",
            group,
            cells.size,
            min_replicates,
            min_cells,
        )
        return []

    # ArchR draws `minCells` cells *with replacement* here
    # (`R/GroupCoverages.R`, line 604) and then sets a 0/1 column from the draw,
    # so the duplicates collapse and the replicate keeps only the cells drawn at
    # least once: about 63% of `minCells`. A group of 45 cells asked for two
    # replicates of 40 came out with 23 and 27, and a group of 30 with 21 and
    # 20, which `tl.reproducible_peaks` then drops for holding fewer than
    # `min_cells`. Replacement is not what makes the replicates differ -- each
    # is drawn independently from the whole group, so they differ anyway -- it
    # only shrinks them. Draw the cells the replicate is supposed to have.
    if cells.size <= min_cells:
        logging.warning(
            "Group %s has %d cells, at or below min_cells=%d, so it gets one "
            "replicate of all of them: any further replicate would hold the "
            "same cells and the reproducibility filter would have nothing to "
            "compare.",
            group,
            cells.size,
            min_cells,
        )
        return [("Resampled1", _RESAMPLED, np.sort(cells))]

    best, best_score = None, -1
    for _ in range(iterations):
        draws = [
            np.sort(rng.choice(cells, size=min_cells, replace=False))
            for _ in range(min_replicates)
        ]
        # Keep the draw whose closest two replicates are farthest apart. ArchR
        # keeps the one whose farthest two are, which ignores every other pair.
        score = (
            min(
                np.setdiff1d(a, b).size + np.setdiff1d(b, a).size
                for a, b in combinations(draws, 2)
            )
            if len(draws) > 1
            else 0
        )
        if score > best_score:
            best, best_score = draws, score
    return [
        (f"Resampled{i + 1}", _RESAMPLED, members) for i, members in enumerate(best)
    ]


def _apply_caps(
    replicates: list[tuple[str, str, np.ndarray]],
    *,
    group,
    max_cells: int,
    max_replicates: int | None,
    max_fragments: int | None,
    n_fragment: np.ndarray | None,
    rng: np.random.Generator,
) -> list[tuple[str, str, np.ndarray]]:
    """Downsample, drop empty replicates, rank by size and keep the largest."""
    capped = []
    for name, kind, members in replicates:
        if members.size > max_cells:
            members = np.sort(rng.choice(members, size=max_cells, replace=False))
        if members.size:
            capped.append((name, kind, members))

    if max_fragments is not None and n_fragment is not None:
        trimmed = []
        for name, kind, members in capped:
            counts = n_fragment[members]
            if counts.sum() > max_fragments:
                # Keep the cells with fewest fragments, as ArchR does, so that
                # the replicate holds as many cells as the cap allows.
                order = np.argsort(counts, kind="stable")
                keep = np.cumsum(counts[order]) < max_fragments
                members = np.sort(members[order][keep])
            if members.size:
                trimmed.append((name, kind, members))
            else:
                # Every cell on its own is over the cap, so nothing survives.
                # Silence here would surface much later, as a group with too
                # few replicates or none.
                logging.warning(
                    "Replicate %s of group %s has no cell under "
                    "max_fragments=%d, so it is dropped.",
                    name,
                    group,
                    max_fragments,
                )
        capped = trimmed

    # Stable, so samples keep the shuffled order above when sizes tie.
    capped.sort(key=lambda r: -r[2].size)
    if max_replicates is not None:
        capped = capped[:max_replicates]
    return capped


def _membership_matrix(columns: list[np.ndarray], n_obs: int):
    """Cell by replicate matrix; the value counts a cell's places in a replicate."""
    rows, cols = [], []
    for j, members in enumerate(columns):
        rows.append(members)
        cols.append(np.full(members.size, j, dtype=np.int64))
    if columns:
        rows = np.concatenate(rows)
        cols = np.concatenate(cols)
    else:
        rows = np.empty(0, dtype=np.int64)
        cols = np.empty(0, dtype=np.int64)
    matrix = ss.coo_matrix(
        (np.ones(rows.size, dtype=np.float64), (rows, cols)),
        shape=(n_obs, len(columns)),
    )
    return matrix.tocsr()
