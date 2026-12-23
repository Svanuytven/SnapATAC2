"""Differential features between conditions, tested across biological samples."""
from __future__ import annotations

import logging
import re
import warnings
from importlib import metadata
from types import SimpleNamespace
from typing import Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData

import snapatac2._snapatac2 as internal
from snapatac2._utils import _group_labels, _natural_key, _obs_column
from snapatac2.tools._markers import _bh, _choose

__all__ = ["diff_pseudobulk"]

# The FDR at which independent filtering maximizes discoveries: the default
# `alpha` of DESeq2's `results()`, and the default `max_fdr` of `get_markers`.
_ALPHA = 0.1

# Sums held at once while summing cells, as float64: 2**25 values is 256 MB.
_MAX_BLOCK = 2**25

_LAYERS = ("log2fc", "lfc_se", "stat", "pvalue", "fdr", "base_mean")

# Columns of the sample table in `uns["samples"]`, besides the covariates,
# which may therefore not take these names.
_SAMPLE_COLUMNS = ("group", "sample", "condition", "n_cells", "total_counts", "size_factor", "used")


def diff_pseudobulk(
    adata: internal.AnnData | internal.AnnDataSet | AnnData,
    condition: str,
    contrast: Sequence[str],
    *,
    sample_key: str = "sample",
    groupby: str | None = None,
    groups: Sequence[str] | None = None,
    covariates: Sequence[str] = (),
    min_cells: int = 10,
    min_samples: int = 2,
    min_count: int = 10,
    n_jobs: int = 8,
) -> AnnData:
    """
    Test every feature for a difference between two conditions, across samples.

    To find the peaks, tiles or genes whose counts change between conditions,
    such as disease and control, run this on a cell by feature count matrix
    from several biological samples. The counts of each sample's cells are
    summed into one pseudobulk profile, per group of cells when `groupby` is
    given, and the samples are compared with DESeq2's likelihood ratio test.
    The biological sample, not the cell, is the unit of replication, so the
    test does not find differences that only separate the cells of one sample
    from those of another.

    The cells are summed in Rust in one pass over `adata.X` per batch of
    groups, so a backed AnnData or an AnnDataSet is never loaded whole; an
    AnnData opened in anndata's own backed mode is summed in blocks of rows. The
    test runs in PyDESeq2, an optional dependency: install it with
    `pip install snapatac2[deseq2]`.

    Anti-Patterns
    -------------
    - Do NOT split one sample's cells into made-up replicates, by cluster or at
      random, to get more samples. Replicates must be biological samples:
      cells of one sample share its biology and its library, and a test that
      treats them as independent finds differences that are not there.
    - Do NOT pass normalized values. `adata.X` must hold raw counts, as
      DESeq2 normalizes the summed counts itself.
    - Do NOT use this to find the markers of clusters; use
      :func:`marker_features`, which compares each group with a background
      of other cells.
    - Do NOT put a column that varies within a sample in `covariates`. Each
      sample is one observation, so a covariate must take one value per
      sample.

    Parameters
    ----------
    adata
        Annotated data object with a cell by feature count matrix in `.X`, such
        as the output of :func:`~snapatac2.pp.make_peak_matrix`.
    condition
        Key of `adata.obs` with each cell's condition. It must take one value
        per sample. Cells whose condition is neither level of `contrast` are
        left out.
    contrast
        `(tested, reference)`: the two levels of `condition` to compare.
        `log2fc` is positive where `tested` has the higher count.
    sample_key
        Key of `adata.obs` naming each cell's biological sample, such as a
        donor, or a donor and time point. `"sample"` is the column `AnnDataSet`
        writes when it is built from one AnnData per sample.
    groupby
        Key of `adata.obs` with each cell's group, such as its cell type. Each
        group is tested on its own. None tests all cells as one group, named
        `"all"`.
    groups
        Groups to test. Default: every group with cells in either condition, in
        natural order (`C2` before `C10`).
    covariates
        Keys of `adata.obs` with sample-level variables to adjust for, such as
        a donor in a paired design or a batch. Each must take one value per
        sample. Numeric columns enter the design as numbers, centred and
        scaled; other columns enter it as levels. A covariate may not be named
        after a column of `uns["samples"]`.
    min_cells
        Fewest cells a sample must have in a group to enter that group's test.
        10 is muscat's default (`pbDS`).
    min_samples
        Fewest samples per condition, after `min_cells`, for a group to be
        tested. A group with fewer gets a row of NaN and a warning.
    min_count
        A feature is tested in a group only if at least as many samples as the
        smaller condition has hold `min_count` or more counts of it. This is
        the DESeq2 vignette's pre-filter; features below it get NaN.
    n_jobs
        Number of processes PyDESeq2 fits features with.

    Returns
    -------
    AnnData
        Groups by features, with `var_names` from `adata`. Layers, one value
        per group and feature:

        - `log2fc`: DESeq2's maximum likelihood log2 fold change, `tested` over
          `reference`, adjusted for `covariates`.
        - `lfc_se`: its standard error.
        - `stat`: the likelihood ratio statistic of the model with `condition`
          against the model without it.
        - `pvalue`: from that statistic, as a chi-squared with one degree of
          freedom.
        - `fdr`: DESeq2's adjusted p-value, Benjamini-Hochberg after its
          independent filtering at an FDR of 0.1, as `results()` does in R.
        - `base_mean`: mean of the size-factor-normalized counts.

        A feature below `min_count` is NaN in every layer. One with an
        outlying sample by Cook's distance keeps its fold change and statistic
        but gets no p-value or FDR, as in DESeq2. `fdr` is also NaN for the
        features that independent filtering removed.

        `obs` holds `n_tested` and `n_reference`, the samples of each
        condition in the group's test; `n_cells`, the cells summed; and
        `n_features`, the features that passed `min_count`.
        `uns["samples"]` is a table with a row for each group and each sample
        with cells in it: `group`, `sample`, `condition`, the covariates,
        `n_cells`, `total_counts`, `size_factor`, and `used`, whether the
        sample entered the group's test. `uns["params"]` records the
        arguments, the design and PyDESeq2's version.

    Raises
    ------
    ImportError
        If PyDESeq2 0.7 or later is not installed.
    KeyError
        If `condition`, `sample_key`, `groupby` or a covariate is not in
        `adata.obs`.
    ValueError
        If `contrast` does not name two different levels that some sample has,
        `condition` or a covariate varies within a sample, a covariate is
        missing for a sample, is confounded with the condition or takes the
        name of a column of `uns["samples"]`, `adata.X` does not hold counts,
        a group in `groups` has no cells, or an argument is out of range.
    TypeError
        If `adata.X` is a sparse matrix in a format other than CSR.

    Differences from ArchR
    ----------------------
    - ArchR has no test across samples. Its only pairwise test is
      `getMarkerFeatures(useGroups, bgdGroups)` (`R/MarkerFeatures.R`, lines
      66-67), which compares cells.
    - ArchR's pseudobulk export, `getPBGroupSE` (`R/GroupExport.R`, line
      175), follows its peak-calling rules: at most 500 cells per replicate,
      replicates merged across samples or drawn with overlapping cells, and
      values divided by the number of cells and scaled to 10,000. None of
      that belongs in a count test, so every cell of each sample is summed,
      unscaled, and :func:`pseudobulk`'s replicates are not used.
    - The test is DESeq2's, run by PyDESeq2, with two steps changed to match
      R's DESeq2. Independent filtering smooths its curve of rejections with
      R's `lowess`, and PyDESeq2's own lowess differs from it, so the filtering
      is done here with one that matches R's. Where the parametric dispersion
      trend cannot be fitted, DESeq2 substitutes a local regression and
      PyDESeq2 a constant, so the local regression is used here; it is
      PyDESeq2's, which approximates R's `locfit`.
    - Where every feature tested has a zero in some sample, R's DESeq2 stops,
      and PyDESeq2 estimates the size factors iteratively instead, as DESeq2
      does when asked (`estimateSizeFactors(type = "iterate")`). That is kept.
      A sample with no counts at all in the features tested cannot be
      normalized either way, so its group gets a row of NaN and a warning.

    See Also
    --------
    get_markers : The features that pass FDR and fold change cut-offs.
    marker_features : The markers of each group of cells.
    aggregate_X : Pseudobulk profiles, for plotting.

    Examples
    --------
    >>> import anndata as ad
    >>> import numpy as np
    >>> import scipy.sparse as sp
    >>> import snapatac2 as snap
    >>> rng = np.random.default_rng(0)

    1. Eight samples of 100 cells, whose 300 features vary between samples but
       not between conditions
    >>> base = rng.lognormal(0.0, 1.0, size=300)
    >>> alpha = 0.05 + 0.02 / base
    >>> level = base * rng.gamma(1 / alpha, alpha, size=(8, 300))
    >>> adata = ad.AnnData(
    ...     X=sp.csr_matrix(rng.poisson(np.repeat(level, 100, axis=0))),
    ...     obs={
    ...         "sample": np.repeat([f"s{i}" for i in range(8)], 100),
    ...         "condition": np.repeat(["case", "control"] * 4, 100),
    ...     },
    ... )

    2. Test case against control across the samples: nothing differs
    >>> result = snap.tl.diff_pseudobulk(adata, "condition", ("case", "control"), n_jobs=1)
    >>> result.obs[["n_tested", "n_reference"]].values.tolist()
    [[4, 4]]
    >>> snap.tl.get_markers(result, direction="both")
    {'all': []}

    With a peak matrix of several samples and a cell type column, pass
    `groupby="cell_type"` to test each cell type on its own.
    """
    deseq = _import_pydeseq2()
    tested, reference = _check_contrast(contrast)
    if min_cells < 1:
        raise ValueError(f"min_cells must be at least 1, not {min_cells}.")
    if min_samples < 2:
        raise ValueError(f"min_samples must be at least 2, not {min_samples}.")
    if min_count < 0:
        raise ValueError(f"min_count must not be negative, not {min_count}.")
    covariates = [covariates] if isinstance(covariates, str) else [str(x) for x in covariates]
    clash = [x for x in covariates if x in (condition, sample_key) or x in _SAMPLE_COLUMNS]
    if clash or len(set(covariates)) < len(covariates):
        raise ValueError(
            f"covariates must be distinct and differ from condition, sample_key and "
            f"{list(_SAMPLE_COLUMNS)}; got {covariates}."
        )
    _check_x(adata)

    cond = _labels(adata, condition, "condition")
    sample = _labels(adata, sample_key, "sample_key")
    group = (
        np.full(adata.n_obs, "all", dtype=object)
        if groupby is None
        else _labels(adata, groupby, "groupby")
    )
    # Covariates go by internal names (`cov0`, ...), so that no name a user
    # gives can overwrite a column of the tables below.
    terms = [f"cov{j}" for j in range(len(covariates))]
    numeric = {}
    cells = pd.DataFrame({"sample": sample, "condition": cond})
    for term, key in zip(terms, covariates):
        cells[term], numeric[term] = _covariate(adata, key)
    info = _sample_table(cells, dict(zip(terms, covariates)), tested, reference)

    used = _isin(cond, {tested, reference}) & _isin(sample, set(info.index)) & _isin(group, None)
    present = sorted(set(group[used]), key=_natural_key)
    if not present:
        raise ValueError("No cell has both a sample and a group in either condition.")
    groups = _choose(groups, present, "groups")
    used &= _isin(group, set(groups))

    design, reduced = _design(covariates, condition)
    if not _full_rank(_metadata(info, terms, numeric, tested), design["internal"]):
        raise ValueError(
            f"The design {design['shown']} is not of full rank over the samples of "
            "the contrast: a covariate is confounded with the condition or with "
            "another covariate, or takes the same value in every sample."
        )

    n_cells = (
        pd.DataFrame({"group": group[used], "sample": sample[used]})
        .value_counts()
        .rename("n")
    )
    plans = {}
    for g in groups:
        plans[g] = _plan_group(
            g, n_cells.loc[g], info, terms, numeric, tested, design, reduced,
            min_cells, min_samples,
        )

    layers = {name: np.full((len(groups), adata.n_vars), np.nan) for name in _LAYERS}
    row_of = {g: i for i, g in enumerate(groups)}
    n_features = dict.fromkeys(groups, 0)
    runnable = [g for g in groups if plans[g]["meta"] is not None]
    for batch in _batches(runnable, plans, adata.n_vars):
        sums, rows = _sum_cells(adata, group, sample, used, batch, plans)
        for g in batch:
            plan = plans[g]
            counts = sums[rows[g]]
            out = _test_group(counts, plan, min_count, n_jobs, deseq)
            n_features[g] = out["n_features"]
            for name in _LAYERS:
                layers[name][row_of[g], out["keep"]] = out[name]
            plan["table"].loc[plan["kept"], "total_counts"] = counts.sum(axis=1)
            plan["table"].loc[plan["kept"], "size_factor"] = out["size_factors"]
        del sums

    obs = pd.DataFrame(
        {
            "n_tested": [plans[g]["n_tested"] for g in groups],
            "n_reference": [plans[g]["n_reference"] for g in groups],
            "n_cells": [plans[g]["n_cells"] for g in groups],
            "n_features": [n_features[g] for g in groups],
        },
        index=pd.Index(groups),
    )
    var = pd.DataFrame(index=pd.Index(np.asarray(adata.var_names, dtype=str)))
    result = AnnData(obs=obs, var=var, layers=layers)
    # One long table rather than a table per group: a group name such as
    # "NK/T" cannot be a key of `uns` in an h5ad file.
    result.uns["samples"] = _long_table(plans, groups, dict(zip(terms, covariates)))
    result.uns["params"] = {
        "condition": condition,
        "tested": tested,
        "reference": reference,
        "sample_key": sample_key,
        "groupby": "" if groupby is None else groupby,
        "covariates": np.array(covariates, dtype=str),
        "design": design["shown"],
        "reduced": reduced["shown"],
        "test": "LRT",
        "alpha": _ALPHA,
        "min_cells": int(min_cells),
        "min_samples": int(min_samples),
        "min_count": int(min_count),
        "pydeseq2": deseq.version,
    }
    return result


def _import_pydeseq2() -> SimpleNamespace:
    """PyDESeq2's classes, or an ImportError that says how to install it."""
    hint = "tl.diff_pseudobulk needs PyDESeq2 0.7 or later: pip install 'snapatac2[deseq2]'"
    try:
        from pydeseq2.dds import DeseqDataSet
        from pydeseq2.default_inference import DefaultInference
        from pydeseq2.ds import DeseqStats
        version = metadata.version("pydeseq2")
    except ImportError as e:
        raise ImportError(hint) from e
    if tuple(int(x) for x in re.findall(r"\d+", version)[:2]) < (0, 7):
        raise ImportError(f"{hint} (found {version}).")
    return SimpleNamespace(
        DeseqDataSet=DeseqDataSet, DeseqStats=DeseqStats,
        DefaultInference=DefaultInference, version=version,
    )


def _check_contrast(contrast) -> tuple[str, str]:
    if isinstance(contrast, str) or len(contrast) != 2:
        raise ValueError(
            f"contrast must be two levels of condition, (tested, reference); got {contrast!r}."
        )
    tested, reference = (str(x) for x in contrast)
    if tested == reference:
        raise ValueError(f"contrast compares {tested!r} with itself.")
    return tested, reference


def _check_x(adata) -> None:
    """The Rust summing reads CSR or dense rows; refuse other sparse formats."""
    if isinstance(adata, AnnData) and sp.issparse(adata.X) and adata.X.format != "csr":
        raise TypeError(
            f"adata.X is a {adata.X.format.upper()} matrix but must be CSR or dense; "
            "convert it with adata.X = adata.X.tocsr()."
        )


def _labels(adata, key: str, what: str) -> np.ndarray:
    """One text label per cell, or None, from a column of `adata.obs`."""
    if not isinstance(key, str):
        raise TypeError(f"{what} must be a key of adata.obs, not {type(key).__name__}.")
    try:
        return _group_labels(adata, key)
    except KeyError:
        raise KeyError(f"{what} {key!r} is not a column of adata.obs.") from None


def _isin(labels: np.ndarray, values: set | None) -> np.ndarray:
    """Whether each label is in `values`; with None, whether it is present."""
    if values is None:
        return np.fromiter((x is not None for x in labels), dtype=bool, count=labels.size)
    return np.fromiter((x in values for x in labels), dtype=bool, count=labels.size)


def _covariate(adata, key: str) -> tuple[np.ndarray, bool]:
    """A covariate's values per cell, and whether it is numeric."""
    try:
        values = _obs_column(adata, key)
    except KeyError:
        raise KeyError(f"covariate {key!r} is not a column of adata.obs.") from None
    dtype = getattr(values, "dtype", None)
    if hasattr(dtype, "is_numeric"):  # polars
        is_numeric = bool(dtype.is_numeric())
    else:
        is_numeric = pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype)
    if is_numeric:
        return np.asarray(values, dtype=float), True
    return _group_labels(adata, values), False


def _sample_table(cells: pd.DataFrame, covariates: dict, tested, reference) -> pd.DataFrame:
    """The condition and covariates of each sample in the contrast, one row per
    sample, in natural order.

    A sample's cells must agree on its condition and covariates: a missing value
    counts as a value of its own, so a sample half labelled is refused too.
    `covariates` maps the covariates' columns in `cells` to their names.
    """
    cells = cells[cells["sample"].notna()]
    if cells.empty:
        raise ValueError("No cell has a sample.")
    grouped = cells.groupby("sample", sort=False)
    distinct = grouped.nunique(dropna=False)
    for col in ["condition", *covariates]:
        bad = distinct.index[distinct[col] > 1]
        if len(bad):
            s = bad[0]
            seen = sorted({str(v) for v in cells.loc[cells["sample"] == s, col]})
            what = "condition" if col == "condition" else f"covariate {covariates[col]!r}"
            raise ValueError(
                f"The {what} must take one value per sample, but sample {s!r} has {seen}."
            )
    info = grouped.head(1).set_index("sample")
    levels = set(info["condition"].dropna())
    for level in (tested, reference):
        if level not in levels:
            raise ValueError(
                f"No sample has condition {level!r}; its levels are "
                f"{sorted(levels, key=_natural_key)}."
            )
    info = info[info["condition"].isin([tested, reference])]
    for col, key in covariates.items():
        missing = info.index[pd.isna(info[col])]
        if len(missing):
            raise ValueError(f"covariate {key!r} is missing for sample {missing[0]!r}.")
    info.index = info.index.astype(str)
    # In natural order, so that the order of the cells cannot change the fit.
    return info.loc[sorted(info.index, key=_natural_key)]


def _design(covariates, condition):
    """The full and reduced designs, as shown to the user and as fitted.

    PyDESeq2 gets internal column names (`cov0`, ..., `condition`) and levels
    (`tested`, `reference`), so that no name or level can break its formula.
    """
    terms = [f"cov{j}" for j in range(len(covariates))]
    design = {
        "shown": "~ " + " + ".join([*covariates, condition]),
        "internal": "~ " + " + ".join([*terms, "condition"]),
    }
    reduced = {
        "shown": "~ " + (" + ".join(covariates) if covariates else "1"),
        "internal": "~ " + (" + ".join(terms) if terms else "1"),
    }
    return design, reduced


def _metadata(info, terms, numeric, tested) -> pd.DataFrame:
    """PyDESeq2's sample metadata for the samples of `info`, whose covariates
    are the columns `terms`."""
    meta = pd.DataFrame(index=[f"s{i}" for i in range(len(info))])
    is_tested = (info["condition"] == tested).to_numpy()
    meta["condition"] = pd.Categorical(
        np.where(is_tested, "tested", "reference"), categories=["reference", "tested"]
    )
    for term in terms:
        v = info[term].to_numpy()
        if numeric[term]:
            v = v.astype(float)
            sd = v.std()
            v = (v - v.mean()) / sd if sd > 0 else v - v.mean()
        else:
            v = pd.Categorical([str(x) for x in v])
        meta[term] = v
    return meta


def _full_rank(meta: pd.DataFrame, design: str, need_residual: bool = False) -> bool:
    from formulaic import model_matrix

    x = np.asarray(model_matrix(design, meta), dtype=float)
    ok = np.linalg.matrix_rank(x) == x.shape[1]
    if need_residual:
        ok = ok and x.shape[0] > x.shape[1]
    return ok


def _plan_group(
    g, n_cells, info, terms, numeric, tested, design, reduced, min_cells, min_samples,
):
    """Which of a group's samples enter its test, or why the group is skipped."""
    n_cells = n_cells.reindex(info.index).fillna(0).astype(int)
    present = n_cells.index[n_cells > 0]
    table = info.loc[present, ["condition", *terms]].copy()
    table["n_cells"] = n_cells[present].to_numpy()
    table["total_counts"] = np.nan
    table["size_factor"] = np.nan
    table["used"] = table["n_cells"] >= min_cells
    kept = table.index[table["used"]]
    is_tested = (table.loc[kept, "condition"] == tested).to_numpy()
    plan = {
        "name": g,
        "table": table,
        "kept": kept,
        "n_tested": int(is_tested.sum()),
        "n_reference": int((~is_tested).sum()),
        "n_cells": int(table.loc[kept, "n_cells"].sum()),
        "meta": None,
    }
    if min(plan["n_tested"], plan["n_reference"]) < min_samples:
        logging.warning(
            "Group %s: %d sample(s) of %r and %d of the reference have %d or more "
            "cells, fewer than min_samples = %d per condition, so its row is NaN.",
            g, plan["n_tested"], tested, plan["n_reference"], min_cells, min_samples,
        )
        return plan
    meta = _metadata(info.loc[kept], terms, numeric, tested)
    if not _full_rank(meta, design["internal"], need_residual=True):
        logging.warning(
            "Group %s: with only its samples of %d or more cells, the design is not "
            "of full rank or leaves no residual degree of freedom (a covariate is "
            "confounded with the condition there), so its row is NaN.",
            g, min_cells,
        )
        return plan
    plan["meta"] = meta
    plan["design"] = design["internal"]
    plan["reduced"] = reduced["internal"]
    return plan


def _batches(runnable, plans, n_vars):
    """Split the groups to test so that each batch's sums fit in `_MAX_BLOCK`."""
    per_batch = max(1, _MAX_BLOCK // max(n_vars, 1))
    batch, size = [], 0
    for g in runnable:
        k = len(plans[g]["kept"])
        if batch and size + k > per_batch:
            yield batch
            batch, size = [], 0
        batch.append(g)
        size += k
    if batch:
        yield batch


def _sum_cells(adata, group, sample, used, batch, plans):
    """The batch's groups' counts summed per sample, in Rust, in one pass over X.

    Returns the sums, one row per (group, sample), and for each group the rows
    of its samples, in the order of `plan["kept"]`.
    """
    pair_of = {}
    for g in batch:
        for s in plans[g]["kept"]:
            pair_of[(g, s)] = str(len(pair_of))
    labels = [
        pair_of.get((g, s)) if u else None
        for g, s, u in zip(group.tolist(), sample.tolist(), used.tolist())
    ]
    if isinstance(adata, AnnData) and adata.isbacked:
        names, mat = _sum_blocks(adata, labels, len(pair_of))
    else:
        try:
            names, mat = internal.aggregate_x(adata, labels)
        except BaseException as e:  # a Rust panic is a BaseException
            if type(e).__name__ == "PanicException":
                raise TypeError(
                    f"adata.X could not be read for summing ({e}); it must be a CSR or "
                    "dense count matrix."
                ) from None
            raise
    for r in mat:  # row by row, so the check costs no copy of the sums
        if (r < 0).any() or (r != np.floor(r)).any():
            raise ValueError(
                "adata.X must hold raw counts: the summed values are not whole, "
                "non-negative numbers."
            )
    row = {name: i for i, name in enumerate(names)}
    rows = {g: [row[pair_of[(g, s)]] for s in plans[g]["kept"]] for g in batch}
    return mat, rows


def _sum_blocks(adata, labels, n_labels):
    """Sum rows by label, a block of rows at a time, for an AnnData in anndata's
    own backed mode, whose X the Rust reader cannot open. Labels are the
    numbers `"0"` to `n_labels - 1`, or None for rows left out."""
    codes = np.array([-1 if x is None else int(x) for x in labels], dtype=np.int64)
    sums = np.zeros((n_labels, adata.n_vars))
    step = max(1, _MAX_BLOCK // max(adata.n_vars, 1))
    for block, start, end in adata.chunked_X(step):
        code = codes[start:end]
        rows = np.flatnonzero(code >= 0)
        if rows.size:
            onehot = sp.csr_matrix(
                (np.ones(rows.size), (code[rows], rows)), shape=(n_labels, end - start)
            )
            part = onehot @ block
            sums += part.toarray() if sp.issparse(part) else np.asarray(part)
    return [str(i) for i in range(n_labels)], sums


def _long_table(plans, groups, names: dict) -> pd.DataFrame:
    """Every group's sample table in one, with the covariates under their names."""
    parts = []
    for g in groups:
        table = plans[g]["table"].rename(columns=names)
        table.insert(0, "sample", table.index.to_numpy())
        table.insert(0, "group", g)
        parts.append(table)
    out = pd.concat(parts, ignore_index=True)
    out.index = out.index.astype(str)
    return out


def _test_group(counts, plan, min_count, n_jobs, deseq) -> dict:
    """DESeq2's likelihood ratio test of one group's summed counts."""
    meta = plan["meta"]
    smaller = min(plan["n_tested"], plan["n_reference"])
    keep = np.flatnonzero((counts >= min_count).sum(axis=0) >= smaller)
    out = {"keep": keep, "n_features": int(keep.size), "size_factors": np.nan}
    empty = plan["kept"][counts[:, keep].sum(axis=1) == 0]
    if keep.size and len(empty):
        logging.warning(
            "Group %s: sample(s) %s have no counts in the features tested, so their "
            "size factors cannot be estimated and the group's row is NaN. Leave "
            "them out, for example by filtering their cells.",
            plan["name"], ", ".join(map(str, empty)),
        )
        keep = keep[:0]
        out["keep"] = keep
    if keep.size == 0:
        for name in _LAYERS:
            out[name] = np.empty(0)
        return out
    data = pd.DataFrame(
        counts[:, keep].astype(np.int64), index=meta.index, columns=keep.astype(str)
    )
    inference = deseq.DefaultInference(n_cpus=n_jobs)

    def fit(fit_type):
        dds = deseq.DeseqDataSet(
            counts=data, metadata=meta, design=plan["design"], fit_type=fit_type,
            inference=inference, quiet=True,
        )
        dds.deseq2()
        return dds

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The dispersion trend curve fitting did not converge")
        dds = fit("parametric")
    if dds.uns.get("disp_function_type") != "parametric":
        # PyDESeq2 falls back on a constant trend where the parametric one
        # cannot be fitted; DESeq2 substitutes a local regression.
        logging.info(
            "Group %s: the parametric dispersion trend could not be fitted, so a local "
            "regression is used instead, as DESeq2 does.", plan["name"],
        )
        dds = fit("local")
    stats = deseq.DeseqStats(
        dds, contrast=["condition", "tested", "reference"], reduced=plan["reduced"],
        independent_filter=False, inference=inference, quiet=True,
    )
    stats.summary()
    res = stats.results_df
    pvalue = res["pvalue"].to_numpy(dtype=float)
    base_mean = res["baseMean"].to_numpy(dtype=float)
    fdr, _, _ = _independent_filtering(base_mean, pvalue, _ALPHA)
    out.update(
        log2fc=res["log2FoldChange"].to_numpy(dtype=float),
        lfc_se=res["lfcSE"].to_numpy(dtype=float),
        stat=res["stat"].to_numpy(dtype=float),
        pvalue=pvalue,
        fdr=fdr,
        base_mean=base_mean,
        size_factors=np.asarray(dds.obs["size_factors"], dtype=float),
    )
    return out


def _independent_filtering(base_mean: np.ndarray, pvalue: np.ndarray, alpha: float):
    """DESeq2's independent filtering, as `results()` runs it with its defaults.

    Features are filtered by `base_mean` at 50 quantiles from the fraction of
    zero means to 0.95. At each, Benjamini-Hochberg runs on the p-values of the
    features kept, and the rejections at `alpha` are counted. The curve of
    rejections is smoothed with lowess (span 1/5), and the first quantile whose
    rejections exceed the smoothed maximum minus the root mean square residual
    is chosen; failing that, the first above 0.9 and then 0.8 of the maximum.
    With 10 rejections or fewer, nothing is filtered.

    Returns the adjusted p-values, the mean cut-off and its quantile.
    """
    lower = float(np.mean(base_mean == 0))
    upper = 0.95 if lower < 0.95 else 1.0
    theta = np.linspace(lower, upper, 50)
    cutoffs = np.quantile(base_mean, theta)
    padj = np.full((base_mean.size, theta.size), np.nan)
    has_p = ~np.isnan(pvalue)
    for i, cut in enumerate(cutoffs):
        use = (base_mean >= cut) & has_p
        if use.any():
            padj[use, i] = _bh(pvalue[use])
    with np.errstate(invalid="ignore"):
        num_rej = np.sum(padj < alpha, axis=0)
    j = 0
    if num_rej.max() > 10:
        fit = _lowess(theta, num_rej.astype(float), frac=1 / 5)
        residual = num_rej[num_rej > 0] - fit[num_rej > 0]
        max_fit = fit.max()
        thresh = max_fit - np.sqrt(np.mean(residual**2))
        for bound in (thresh, 0.9 * max_fit, 0.8 * max_fit):
            above = np.flatnonzero(num_rej > bound)
            if above.size:
                j = int(above[0])
                break
    return padj[:, j], float(cutoffs[j]), float(theta[j])


def _lowess(x: np.ndarray, y: np.ndarray, frac: float, iters: int = 3) -> np.ndarray:
    """Cleveland's (1979) robust locally weighted linear regression, as R's
    `lowess(x, y, f = frac, iter = iters)` computes it for sorted, distinct x.

    Each fit uses the `floor(frac * n)` points nearest to x[i], weighted by the
    tricube of their distance over the farthest one's; `iters` robustness
    passes follow the first fit, each down-weighting points by the bisquare of
    their residual over six times the median absolute residual. R's `delta`,
    which skips points closer than 1% of the range of x, never applies to the
    evenly spaced quantiles of independent filtering, so it is left out.
    """
    n = x.size
    ns = max(2, min(n, int(frac * n + 1e-7)))
    dist = np.abs(x[:, None] - x[None, :])  # dist[j, i]: point j to centre i
    h = np.sort(dist, axis=0)[ns - 1]
    u = dist / np.where(h > 0, h, 1.0)
    w_dist = np.where(u <= 0.001, 1.0, np.where(u > 0.999, 0.0, (1 - np.clip(u, 0, 1) ** 3) ** 3))
    span = x[-1] - x[0]
    robust = np.ones(n)
    fit = np.empty(n)
    for step in range(iters + 1):
        w = w_dist * robust[:, None]
        total = w.sum(axis=0)
        for i in range(n):
            if total[i] <= 0:
                fit[i] = y[i]
                continue
            wi = w[:, i] / total[i]
            centre = wi @ x
            spread = wi @ (x - centre) ** 2
            slope = (wi @ ((x - centre) * y)) / spread if np.sqrt(spread) > 0.001 * span else 0.0
            fit[i] = wi @ y + slope * (x[i] - centre)
        if step == iters:
            break
        resid = np.abs(y - fit)
        cmad = 6 * np.median(resid)
        if cmad < 1e-7 * np.mean(np.abs(y)):
            break
        robust = np.where(
            resid <= 0.001 * cmad, 1.0,
            np.where(resid > 0.999 * cmad, 0.0, (1 - (resid / cmad) ** 2) ** 2),
        )
    return fit
