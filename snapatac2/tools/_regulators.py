"""Positive TF regulators: motifs whose chromVAR z-scores rise and fall with their
factor's expression (ArchR's `correlateMatrices` and the ArchR book's maxDelta rule)."""
from __future__ import annotations

import logging
import warnings
from typing import Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData

import snapatac2._snapatac2 as internal
from snapatac2._utils import _group_labels, _obs_column
from snapatac2.tools._coaccessibility import (
    _available_threads,
    _cell_groups,
    _check_matrix,
    _whole,
)

__all__ = ["tf_regulators"]

# Cells read at once. It does not change the result.
_CHUNK = 2000
# Genes correlated with the motifs at once when ranking. It does not change the result.
_GENE_BLOCK = 4096
# The share of motifs whose max_delta a regulator must exceed: the ArchR book's
# quantile(maxDelta, 0.75).
_DELTA_QUANTILE = 0.75
# A gene ranks above a motif's factor only if its correlation is higher by more than
# this. Genes with the same values across the groups, such as factors found in one cell
# and other genes found only there, then share a rank instead of being ordered by
# rounding, which is about 1e-15.
_TIE = 1e-12


def tf_regulators(
    deviations: internal.AnnData | AnnData,
    gene_mat: internal.AnnData | internal.AnnDataSet | AnnData,
    *,
    groupby: str | Sequence[str],
    use_rep: str | np.ndarray = "X_spectral",
    use_dims: int | Sequence[int] | None = None,
    max_depth_correlation: float | None = 0.75,
    k: int = 100,
    max_groups: int = 500,
    max_overlap: float = 0.8,
    min_correlation: float = 0.5,
    seed: int = 0,
    n_jobs: int = 8,
) -> "polars.DataFrame":
    """
    Find transcription factors whose expression follows the accessibility of their motif.

    To ask which factors may open the chromatin their motif marks, when the same
    cells were profiled for RNA, as in a multiome experiment, run this on the
    result of :func:`chromvar` and the cell by gene count matrix. It is the
    ArchR book's "Identification of Positive TF-Regulators": ArchR's
    `correlateMatrices` (`R/IntegrativeAnalysis.R`, line 53) between the
    expression and the motif z-scores, and the spread of each motif's z-score
    between clusters, its maxDelta:

    1. Pair each motif with the gene of its factor's name,
       `deviations.var["name"]`, matched to `gene_mat.var_names`, exactly or
       else case aside.
    2. Group cells as :func:`co_accessibility` does: seed cells and their
       k - 1 nearest cells, groups that share more than floor(`max_overlap` x
       k) cells with a group kept before them dropped (lines 186-204).
    3. Divide each cell's gene counts by the cell's total and multiply by
       10^4, as ArchR stores its GeneExpressionMatrix
       (`R/MatrixGeneExpression.R`, lines 257 and 268); a gene's value in a
       group is log2(the group's mean + 1), a motif's is the group's mean z,
       not logged as it is negative too (lines 242-262).
    4. Correlate (Pearson) each motif with its factor's gene across the groups
       (line 268), and rank the factor among all genes by their correlation
       with the motif.
    5. A motif's `max_delta` is the largest difference between the mean z of
       two clusters of `groupby`. The motif's factor is a regulator when its
       correlation is above `min_correlation` and its `max_delta` above the
       75th percentile of all motifs in the table.

    Both matrices are read in chunks of cells and never held whole; memory is
    8 bytes x groups x genes, plus a chunk of 2,000 cells.

    Anti-Patterns
    -------------
    - Do NOT read a high correlation as the factor binding its motif. Factors of
      one family share nearly the same motif, and a motif's z follows every gene
      of the cell type where its sites are open. `rank` shows whether the factor
      itself stands out: on the 10k PBMC multiome the CEBPB motif correlates
      0.81 with CEBPB but better with 1,169 other genes, while the LEF1 and SPI1
      motifs rank their own factor 6th and 8th of 29,095 genes.
    - Do NOT pass normalized or log-transformed expression. Each cell's counts
      are scaled to its total here.
    - Do NOT pass matrices of other cells, or in another order. The two must
      hold the same cells, in the same order.
    - Do NOT expect a row for a motif named after a dimer or a family, such as
      JASPAR's "FOS::JUN": only a motif whose name is a gene of `gene_mat` has
      one.

    Parameters
    ----------
    deviations
        The result of :func:`chromvar`, in memory or backed: cells by motifs
        with z-scores in `.X` and each motif's factor in `var["name"]`, as
        :func:`~snapatac2.datasets.chromvar_motifs` names them.
    gene_mat
        Annotated data object with the same cells, in the same order, and a
        cell by gene count matrix in `.X`.
    groupby
        Column of `deviations.obs`, else of `gene_mat.obs`, with each cell's
        cluster, or one label per cell; `None` leaves a cell out. The clusters
        give `max_delta`.
    use_rep
        Key of `deviations.obsm`, else of `gene_mat.obsm`, holding the
        embedding, or the cells x dimensions array itself. :func:`chromvar`
        copies obs but not obsm, so pass the peak matrix's, such as
        `use_rep=peak_mat.obsm["X_spectral"]`, or the joint embedding of
        :func:`~snapatac2.tl.multi_spectral`.
    use_dims
        Dimensions of the embedding to use: the first `use_dims` if an integer,
        those columns (0-based) if a list. Default: all.
    max_depth_correlation
        Dimensions whose |Pearson r| with log10(depth + 1) is above this are
        dropped, depth being `deviations.obs["n_fragment"]`. `None` keeps every
        dimension. ArchR's `corCutOff`.
    k
        Cells per group.
    max_groups
        Seed cells drawn, and so the most groups. ArchR's `knnIteration`.
    max_overlap
        The largest share of a group's cells it may share with a group kept
        before it. ArchR's `overlapCutoff`.
    min_correlation
        The correlation a regulator must exceed: the ArchR book's 0.5.
    seed
        Seed for the seed cells. The same seed gives the same result, with any
        number of threads.
    n_jobs
        Threads for the nearest cells. `n_jobs <= 0` uses every available
        thread. It does not change the result.

    Returns
    -------
    'polars.DataFrame'
        One row per motif whose factor is a gene of `gene_mat`: `motif`, the id
        in `deviations.var_names`; `name`, its factor; `gene`, as in
        `gene_mat.var_names`; `correlation`, Pearson's r across the groups;
        `rank`, 1 + the number of genes of `gene_mat` whose correlation with the
        motif is higher by more than 1e-12, so that genes with the same values
        across the groups share a rank and genes constant across them do not
        count; `max_delta`; and `regulator`. Ordered by
        correlation, highest first. `correlation` and `rank` are empty where
        the gene or the motif is the same in every group.

    Raises
    ------
    KeyError
        If `groupby`, `use_rep`, `deviations.var["name"]` or, with
        `max_depth_correlation`, `deviations.obs["n_fragment"]` is missing.
    ValueError
        If the two matrices hold other cells, no motif's factor is a gene of
        `gene_mat`, `groupby` has fewer than 2 clusters, fewer than 3 groups
        are kept, `gene_mat` has a negative value, or an argument is out of
        range.

    Differences from ArchR
    ----------------------
    - **Names.** ArchR upper-cases names and cuts them at the first "_" and
      "-" (lines 131-157), so a motif also pairs with genes that only begin
      with its factor's name. On ArchR's test data 5 of its 66 pairs joined a
      motif to an antisense gene (PAX6-AS1, WT1-AS, PGR-AS1, NR2F1-AS1,
      SMAD5-AS1), and the book's table, which keeps each motif's pair of
      highest |r|, kept WT1-AS and SMAD5-AS1 in place of WT1 and SMAD5. Here a
      motif pairs only with its factor's own gene, case aside.
    - **No p-value.** ArchR tests each pair with `cor.test` and Bonferroni's
      correction (lines 268-276), as if the groups were independent; they
      share up to 80% of their cells. The book's `padj < 0.01` changed no
      call on ArchR's test data (2 regulators with it and without) or on the
      10k PBMC multiome (48 and 48: every pair with r > 0.5 had a `padj`
      below 1e-29). `rank` takes its place.
    - **maxDelta** comes from the clusters' mean z here; the book takes it
      from `getGroupSE` as the largest difference between two clusters, which
      is the same number.
    - **Missing z-scores.** :func:`chromvar` leaves z out where a cell's
      expected count is below 1. A group's or cluster's mean is over its cells
      with a value, and a motif is correlated over the groups that have one,
      at least 3. ArchR's z has no such gaps, and its group mean is the sum
      over k (line 242).
    - One call returns the table. The book runs `correlateMatrices`, then
      `getGroupSE`, then its own rule, after removing repeated motifs with
      `gsub("\\-.*", "", ...)`; one row per motif needs no such step.
    - ArchR stops when fewer than 5% of either matrix's names pair, unless an
      undefined `force` is set (lines 171-177); here only a table without any
      pair is an error.
    - The seed cells come from this package's own generator, not R's
      `sample`, so the same seed gives other groups than ArchR's.

    See Also
    --------
    chromvar : The motif z-scores this correlates.
    peak_to_gene_links : The same groups, peak with gene.
    variable_motifs : Rank motifs by how much their z-scores vary.

    Examples
    --------
    >>> import snapatac2 as snap
    >>> atac = snap.read(snap.datasets.pbmc10k_multiome(modality="ATAC"), backed=None)
    >>> rna = snap.read(snap.datasets.pbmc10k_multiome(modality="RNA"), backed=None)
    >>> hits = snap.tl.match_motifs(atac.var_names, snap.datasets.chromvar_motifs("human"), snap.genome.hg38)
    >>> snap.tl.background_peaks(atac, hits, method="archr")
    >>> z = snap.tl.chromvar(atac, hits)
    >>> table = snap.tl.tf_regulators(z, rna, groupby="cell_type", use_rep=atac.obsm["X_spectral"], max_depth_correlation=None)
    >>> regulators = table.filter(table["regulator"])
    """
    k = _whole(k, "k", 1)
    max_groups = _whole(max_groups, "max_groups", 3)
    seed = _whole(seed, "seed", 0)
    if not 0 <= max_overlap <= 1:
        raise ValueError(f"max_overlap must lie between 0 and 1, not {max_overlap!r}")
    if max_depth_correlation is not None and not 0 <= max_depth_correlation <= 1:
        raise ValueError(
            "max_depth_correlation must lie between 0 and 1, or be None, not "
            f"{max_depth_correlation!r}"
        )
    if not -1 <= min_correlation <= 1:
        raise ValueError(f"min_correlation must lie between -1 and 1, not {min_correlation!r}")
    n_jobs = int(n_jobs) if int(n_jobs) > 0 else _available_threads()
    if isinstance(deviations, AnnData) and deviations.X is None:
        raise ValueError("deviations.X is empty: pass the result of snap.tl.chromvar")
    if deviations.n_obs == 0 or deviations.n_vars == 0:
        raise ValueError("deviations has no cells or no motifs")
    _check_matrix(gene_mat, "gene_mat", "gene", k)
    if gene_mat.n_obs != deviations.n_obs or list(map(str, gene_mat.obs_names)) != list(
        map(str, deviations.obs_names)
    ):
        raise ValueError(
            "deviations and gene_mat must hold the same cells in the same order; subset "
            "and order one by the other's obs_names first"
        )
    pairs = _tf_pairs(deviations, gene_mat)
    labels = _cluster_labels(deviations, gene_mat, groupby)
    embedding = _representation(deviations, gene_mat, use_rep)
    depth = None if max_depth_correlation is None else _fragment_depth(deviations)
    groups, _ = _cell_groups(
        deviations, embedding, use_dims, max_depth_correlation, k, max_groups, max_overlap,
        seed, n_jobs, depth=depth,
    )
    return _regulators(deviations, gene_mat, groups, labels, min_correlation, pairs)


def _tf_pairs(deviations, gene_mat) -> tuple[np.ndarray, np.ndarray]:
    """Each motif whose factor is a gene of `gene_mat`: its row and the gene's column.

    The gene of the same name wins, else the one that differs only in case; of
    several, the first.
    """
    if "name" not in deviations.var:
        raise KeyError(
            "deviations.var has no 'name' column with each motif's factor; snap.tl.chromvar "
            "writes it when the motifs of snap.tl.match_motifs have names"
        )
    names = np.asarray(deviations.var["name"], dtype=object)
    genes = [str(v) for v in gene_mat.var_names]
    exact: dict[str, list[int]] = {}
    folded: dict[str, list[int]] = {}
    for j, gene in enumerate(genes):
        exact.setdefault(gene, []).append(j)
        folded.setdefault(gene.casefold(), []).append(j)
    rows, cols, ambiguous = [], [], 0
    for i, name in enumerate(names):
        if pd.isna(name) or str(name) == "":
            continue
        name = str(name)
        candidates = exact.get(name) or folded.get(name.casefold(), [])
        if not candidates:
            continue
        ambiguous += len(candidates) > 1
        rows.append(i)
        cols.append(candidates[0])
    if not rows:
        raise ValueError(
            "no motif's factor in deviations.var['name'] is a gene of gene_mat.var_names "
            f"(motifs such as {[str(v) for v in names[:3]]}, genes such as {genes[:3]})"
        )
    if ambiguous:
        logging.warning(
            "%d motif(s) match more than one gene of gene_mat by name; the first is used.",
            ambiguous,
        )
    logging.info("%d of %d motifs have their factor in gene_mat.", len(rows), len(names))
    return np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64)


def _cluster_labels(deviations, gene_mat, groupby) -> np.ndarray:
    values = groupby
    if isinstance(groupby, str):
        for adata in (deviations, gene_mat):
            try:
                values = _obs_column(adata, groupby)
                break
            except KeyError:
                continue
        else:
            raise KeyError(
                f"groupby {groupby!r} is a column of neither deviations.obs nor gene_mat.obs"
            )
    labels = _group_labels(deviations, values)
    if len({v for v in labels if v is not None}) < 2:
        raise ValueError("groupby needs at least 2 clusters of cells to measure max_delta")
    return labels


def _representation(deviations, gene_mat, use_rep):
    if not isinstance(use_rep, str):
        return use_rep
    for adata in (deviations, gene_mat):
        if use_rep in adata.obsm.keys():
            return adata.obsm[use_rep]
    raise KeyError(
        f"neither deviations.obsm nor gene_mat.obsm has {use_rep!r}. snap.tl.chromvar "
        f"copies obs but not obsm, so pass the embedding itself, e.g. "
        f"use_rep=peak_mat.obsm[{use_rep!r}]."
    )


def _fragment_depth(deviations) -> np.ndarray:
    try:
        return np.asarray(_obs_column(deviations, "n_fragment"), dtype=np.float64)
    except KeyError:
        raise KeyError(
            "max_depth_correlation needs each cell's number of fragments in "
            "deviations.obs['n_fragment'], which snap.tl.chromvar copies from the peak "
            "matrix; add it, or pass max_depth_correlation=None to keep every dimension"
        ) from None


def _regulators(
    deviations, gene_mat, groups, labels, min_correlation: float, pairs=None
) -> "polars.DataFrame":
    """The table of :func:`tf_regulators`, from groups of cells (groups x k, 0-based)."""
    import polars as pl

    motif_rows, gene_cols = _tf_pairs(deviations, gene_mat) if pairs is None else pairs
    groups = np.asarray(groups, dtype=np.int64)
    n_groups, k = groups.shape
    n_cells = deviations.n_obs
    member = sp.csr_matrix(
        (np.ones(groups.size), (np.repeat(np.arange(n_groups), k), groups.ravel())),
        shape=(n_groups, n_cells),
    ).tocsc()
    labels = np.asarray(labels, dtype=object)
    labelled = np.flatnonzero(pd.notna(labels))
    clusters, cluster_of = np.unique(labels[labelled].astype(str), return_inverse=True)
    cluster_member = sp.csr_matrix(
        (np.ones(labelled.size), (cluster_of, labelled)), shape=(len(clusters), n_cells)
    ).tocsc()

    motif_values, cluster_means = _motif_means(deviations, motif_rows, member, cluster_member)
    gene_values = _gene_sums(gene_mat, member)
    gene_values /= k
    gene_values += 1.0
    np.log2(gene_values, out=gene_values)
    correlation, rank = _correlate(gene_values, motif_values, gene_cols)
    with warnings.catch_warnings():
        # A motif without a value in any cluster gives NaN, as it should.
        warnings.simplefilter("ignore", RuntimeWarning)
        max_delta = np.nanmax(cluster_means, axis=0) - np.nanmin(cluster_means, axis=0)
    known = max_delta[~np.isnan(max_delta)]
    cutoff = np.quantile(known, _DELTA_QUANTILE) if known.size else np.nan
    with np.errstate(invalid="ignore"):
        regulator = (correlation > min_correlation) & (max_delta > cutoff)
    logging.info(
        "%d regulators among %d motifs with their factor, from %d groups; max_delta above "
        "%.4g, its 75th percentile.",
        int(regulator.sum()), motif_rows.size, n_groups, cutoff,
    )

    order = np.argsort(np.where(np.isnan(correlation), np.inf, -correlation), kind="stable")
    ids = [str(v) for v in deviations.var_names]
    names = np.asarray(deviations.var["name"], dtype=object)
    genes = [str(v) for v in gene_mat.var_names]
    rows, cols = motif_rows[order], gene_cols[order]
    return pl.DataFrame(
        {
            "motif": pl.Series([ids[i] for i in rows], dtype=pl.String),
            "name": pl.Series([str(names[i]) for i in rows], dtype=pl.String),
            "gene": pl.Series([genes[j] for j in cols], dtype=pl.String),
            "correlation": pl.Series(correlation[order], dtype=pl.Float64, nan_to_null=True),
            "rank": pl.Series(
                [None if np.isnan(v) else int(v) for v in rank[order]], dtype=pl.Int64
            ),
            "max_delta": pl.Series(max_delta[order], dtype=pl.Float64, nan_to_null=True),
            "regulator": pl.Series(regulator[order], dtype=pl.Boolean),
        }
    )


def _motif_means(deviations, motif_rows, member, cluster_member) -> tuple[np.ndarray, np.ndarray]:
    """Each group's and each cluster's mean z of the motifs, over its cells with a value."""
    shape = (member.shape[0], motif_rows.size)
    group_sum, group_n = np.zeros(shape), np.zeros(shape)
    shape = (cluster_member.shape[0], motif_rows.size)
    cluster_sum, cluster_n = np.zeros(shape), np.zeros(shape)
    for chunk, start, end in deviations.chunked_X(_CHUNK):
        x = chunk.toarray() if sp.issparse(chunk) else np.asarray(chunk)
        x = np.array(x[:, motif_rows], dtype=np.float64)
        if np.isinf(x).any():
            raise ValueError("deviations.X has infinite values")
        valid = ~np.isnan(x)
        x[~valid] = 0.0
        valid = valid.astype(np.float64)
        part = member[:, start:end]
        group_sum += part @ x
        group_n += part @ valid
        part = cluster_member[:, start:end]
        cluster_sum += part @ x
        cluster_n += part @ valid
    with np.errstate(invalid="ignore", divide="ignore"):
        return (
            np.where(group_n > 0, group_sum / group_n, np.nan),
            np.where(cluster_n > 0, cluster_sum / cluster_n, np.nan),
        )


def _gene_sums(gene_mat, member) -> np.ndarray:
    """Each group's sum of its cells' counts x 10^4 / the cell's total, in float64.

    Added a block of genes at a time, so that no second groups x genes matrix is made.
    """
    sums = np.zeros((member.shape[0], gene_mat.n_vars))
    for chunk, start, end in gene_mat.chunked_X(_CHUNK):
        # A copy, scaled in place: an in-memory matrix must not change.
        csr = sp.csr_matrix(chunk, dtype=np.float64, copy=True)
        if not (np.isfinite(csr.data) & (csr.data >= 0)).all():
            raise ValueError("gene_mat must hold counts: finite and non-negative values")
        total = np.asarray(csr.sum(axis=1), dtype=np.float64).ravel()
        scale = np.divide(1e4, total, out=np.zeros_like(total), where=total > 0)
        csr.data *= np.repeat(scale, np.diff(csr.indptr))
        scaled = csr.tocsc()
        del csr
        part = member[:, start:end]
        for first in range(0, sums.shape[1], _GENE_BLOCK):
            last = min(first + _GENE_BLOCK, sums.shape[1])
            sums[:, first:last] += (part @ scaled[:, first:last]).toarray()
    return sums


def _correlate(
    genes: np.ndarray, motifs: np.ndarray, tf: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Each motif's Pearson r with its factor's gene across the groups, and the gene's rank.

    `genes` is groups x genes, `motifs` groups x motifs with NaN where a group
    has no value, `tf` each motif's gene column. A motif is correlated over the
    groups where it has a value, at least 3; its gene's rank is 1 + the number
    of genes whose r over the same groups is higher by more than `_TIE`.
    """
    n_motifs = motifs.shape[1]
    correlation = np.full(n_motifs, np.nan)
    rank = np.full(n_motifs, np.nan)
    valid = ~np.isnan(motifs)
    patterns: dict[bytes, list[int]] = {}
    for j in range(n_motifs):
        patterns.setdefault(valid[:, j].tobytes(), []).append(j)
    for columns in patterns.values():
        columns = np.asarray(columns)
        rows = valid[:, columns[0]]
        if rows.sum() < 3:
            continue
        z = _standardize(motifs[np.ix_(rows, columns)])
        own = tf[columns]
        r = np.einsum("ij,ij->j", _standardize(genes[np.ix_(rows, own)]), z)
        better = np.zeros(columns.size, dtype=np.int64)
        for start in range(0, genes.shape[1], _GENE_BLOCK):
            end = min(start + _GENE_BLOCK, genes.shape[1])
            with np.errstate(invalid="ignore"):
                block = _standardize(genes[rows, start:end]).T @ z
                better += (block > r + _TIE).sum(axis=0)
        correlation[columns] = r
        rank[columns] = np.where(np.isnan(r), np.nan, better + 1)
    return correlation, rank


def _standardize(x: np.ndarray) -> np.ndarray:
    """Columns centred and scaled to unit length; NaN for a constant column."""
    centred = x - x.mean(axis=0)
    norm = np.sqrt((centred**2).sum(axis=0))
    norm[x.max(axis=0) == x.min(axis=0)] = np.nan
    with np.errstate(invalid="ignore", divide="ignore"):
        return centred / norm

