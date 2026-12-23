"""Co-accessible peaks (ArchR's `addCoAccessibility`), peak-to-gene links built
from them without expression data, and peak-to-gene links from matched expression
(ArchR's `addPeak2GeneLinks`)."""
from __future__ import annotations

import logging
import math
import os
import re
from typing import Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData

import snapatac2._snapatac2 as internal
from snapatac2._utils import _obs_column
from snapatac2.genome import Genome

__all__ = ["co_accessibility", "link_peaks_to_genes", "peak_to_gene_links"]

_REGION = re.compile(r"^(.+):(\d+)-(\d+)$")
# Cells read from the count matrix at once. It does not change the result.
_CHUNK = 2000


def co_accessibility(
    adata: internal.AnnData | internal.AnnDataSet | AnnData,
    *,
    use_rep: str | np.ndarray = "X_spectral",
    use_dims: int | Sequence[int] | None = None,
    max_depth_correlation: float | None = 0.75,
    k: int = 100,
    max_groups: int = 500,
    max_overlap: float = 0.8,
    max_distance: int = 100_000,
    seed: int = 0,
    key_added: str = "co_accessibility",
    inplace: bool = True,
    n_jobs: int = 8,
) -> "polars.DataFrame | None":
    """
    Find co-accessible peaks: nearby peaks whose accessibility rises and falls together across cells.

    To find candidate regulatory partners of a peak, such as the enhancers of a
    promoter, run this on a cell by peak count matrix, then link peaks to genes
    with :func:`link_peaks_to_genes`. It is ArchR's `addCoAccessibility`
    (`R/IntegrativeAnalysis.R`, line 727):

    1. Drop each dimension of the embedding whose correlation with
       log10(depth + 1) exceeds `max_depth_correlation` in absolute value.
    2. Draw `max_groups` seed cells. Each group is a seed cell and its k - 1
       nearest cells (exact Euclidean distance). A group that shares more than
       floor(`max_overlap` x k) cells with a group kept before it is dropped.
    3. Sum each group's counts per peak, divide by the group's total, multiply
       by 10^4 and take log2(x + 1).
    4. Correlate (Pearson) every pair of peaks on the same chromosome whose
       centres are at most `max_distance` apart, across the groups.
    5. Estimate each pair's false discovery rate from decoys: pairs of peaks on
       different chromosomes, matched on variability. The peaks in pairs are
       binned by their variance across groups into at most 20 bins of equal
       size, and for each pair of bins the decoys are all pairs on different
       chromosomes between 300 peaks drawn from the first bin and 3,000 from
       the second, so the decoys have the same mix of variability as the pairs.
       At a correlation r, the pairs expected by chance are the sum over pairs
       of bins of (pairs there x share of their decoys at r or above); `fdr` is
       that over the pairs at r or above, the lowest such rate at any cut-off
       that keeps the pair, at most 1. It is one-sided, for positive
       co-accessibility: a negatively correlated pair gets an `fdr` near 1.
       Decoys are computed in float32, so one within 1e-5 of a pair's
       correlation counts as tied with it; two peaks with the same profile
       across groups, correlated exactly 1, then never fall either side of
       each other by rounding.

    The count matrix is read in chunks of cells and never held whole; memory
    is 4 bytes x groups x peaks, plus the pairs and one bin pair's decoys per
    thread.

    Anti-Patterns
    -------------
    - Do NOT read a correlation of 0.5 as a regulatory link. The groups span
      cell types, so peaks of the same cell type are correlated wherever they
      are in the genome: on 5k PBMCs, 9% of random pairs on different
      chromosomes reach r >= 0.5. Filter on `fdr`, which measures exactly
      that, or run this on one cell type's cells.
    - Do NOT read `fdr` as a per-pair p-value. It is the share of chance pairs
      among all pairs at least as correlated, so it changes with the cut-off,
      not with the pair alone.
    - Do NOT pass an embedding computed on other cells, or in another cell
      order, than `adata`'s.
    - Do NOT pass binarized or normalized values: groups are normalized by
      their total counts here.

    Parameters
    ----------
    adata
        Annotated data object with a cell by peak count matrix in `.X`, peaks
        named "chrom:start-end" in `var_names`.
    use_rep
        Key of `adata.obsm` holding the embedding, or the cells x dimensions
        array itself. :func:`~snapatac2.pp.make_peak_matrix` copies `obs` but
        not `obsm`, so pass the array of the AnnData the embedding was computed
        on.
    use_dims
        Dimensions of the embedding to use: the first `use_dims` if an integer,
        those columns (0-based) if a list. Default: all.
    max_depth_correlation
        Dimensions whose |Pearson r| with log10(depth + 1) is above this are
        dropped. Depth is `obs["n_fragment"]`, or each cell's total in
        `adata.X` where that column is missing. `None` keeps every dimension.
    k
        Cells per group.
    max_groups
        Seed cells drawn, and so the most groups. Drawn with replacement when
        there are fewer cells.
    max_overlap
        The largest share of a group's cells it may share with a group kept
        before it.
    max_distance
        The largest distance between two peaks' centres, in bp.
    seed
        Seed for the seed cells and the decoys. The same seed gives the same
        result, with any number of threads.
    key_added
        `adata.uns` key for the table; the settings go to
        `adata.uns[key_added + "_params"]`.
    inplace
        Store the table in `adata.uns` (pandas in memory, polars when backed)
        and return None. If False, return it and leave `adata` unchanged.
    n_jobs
        Threads. `n_jobs <= 0` uses every available thread. It does not change
        the result.

    Returns
    -------
    'polars.DataFrame' | None
        One row per pair of peaks: `peak1` and `peak2`, with `peak1`'s centre
        first along the chromosome; `distance`, centre to centre in bp;
        `correlation`; and `fdr`. Ordered by chromosome, then by the two
        centres. A peak whose value is the same in every group, such as one
        without counts, has no pairs. `fdr` is empty when all peaks with pairs
        lie on one chromosome, since there are then no decoys. The settings
        stored beside the table record the number of variability bins
        (`decoy_bins`) and of decoys (`decoys`).

    Raises
    ------
    KeyError
        If `use_rep` is not a key of `adata.obsm`.
    ValueError
        If fewer than 3 groups are kept, `k` exceeds the number of cells, a
        peak name is not "chrom:start-end", peak names repeat, `adata.X` has a
        negative value, or an argument is out of range.

    Differences from ArchR
    ----------------------
    - **Significance.** ArchR tests each correlation with a t-test on groups
      - 2 degrees of freedom and adjusts with Benjamini-Hochberg (lines
      875-877), as if the groups were independent. They share up to 80% of
      their cells: with every peak shuffled over cells so that nothing
      co-varies, that test still calls 27% of pairs significant on ArchR's
      test data and 39% on 5k PBMCs. Here `fdr` comes from decoy pairs on
      other chromosomes, correlated across the same groups, as ArchR's
      `addPeak2GeneLinks` uses its trans pairs (line 1290), but counted rather
      than fitted to a normal curve, and matched on the two peaks'
      variability, which decides how far chance correlations spread. There is
      no per-pair p-value: with a million pairs, Benjamini-Hochberg over decoy
      p-values rests on the far tail of the decoys and changes with their
      number, while this rate does not.
    - Each pair appears once. ArchR lists each pair twice, as (i, j) and
      (j, i) (lines 815-816).
    - No `Variability` or `VarQuantile` columns; `getCoAccessibility` never
      uses them.
    - The seed cells come from this package's own generator, not R's
      `sample`, so the same seed gives other groups than ArchR's.
    - The embedding is used as given. ArchR's per-cell scaling of LSI
      dimensions is not applied; `addCoAccessibility` never passes its own
      `scaleDims` on (line 774).
    - The 10^4 scaling and the log2 are fixed; ArchR exposes them as `scaleTo`
      and `log2Norm`.
    - Fewer than 3 groups raises an error. ArchR fails with one group left,
      where line 791 turns the group matrix into a vector.
    - Correlations are computed from float32 values, and equal ArchR's to
      about 1e-7.

    See Also
    --------
    link_peaks_to_genes : Link peaks to genes through promoter peaks.
    ~snapatac2.pl.browser_tracks : Draw the links under a region's tracks.

    Examples
    --------
    >>> import snapatac2 as snap
    >>> data = snap.read(snap.datasets.pbmc5k(type="annotated_h5ad"), backed=None)
    >>> peaks = snap.tl.macs3(data, groupby="cell_type", inplace=False)
    >>> merged = snap.tl.merge_peaks(peaks, snap.genome.hg38)
    >>> peak_mat = snap.pp.make_peak_matrix(data, use_rep=merged["Peaks"], counting_strategy="insertion")
    >>> snap.tl.co_accessibility(peak_mat, use_rep=data.obsm["X_spectral"], seed=0)
    >>> pairs = peak_mat.uns["co_accessibility"]
    >>> strong = pairs[(pairs["correlation"] >= 0.5) & (pairs["fdr"] <= 0.1)]
    """
    k = _whole(k, "k", 1)
    max_groups = _whole(max_groups, "max_groups", 3)
    max_distance = _whole(max_distance, "max_distance", 0)
    seed = _whole(seed, "seed", 0)
    if not 0 <= max_overlap <= 1:
        raise ValueError(f"max_overlap must lie between 0 and 1, not {max_overlap!r}")
    if max_depth_correlation is not None and not 0 <= max_depth_correlation <= 1:
        raise ValueError(
            "max_depth_correlation must lie between 0 and 1, or be None, not "
            f"{max_depth_correlation!r}"
        )
    n_jobs = int(n_jobs) if int(n_jobs) > 0 else _available_threads()
    _check_matrix(adata, "adata", "peak", k)
    names = [str(v) for v in adata.var_names]
    chrom, centre, _ = _peak_positions(names)

    groups, dims = _cell_groups(
        adata, use_rep, use_dims, max_depth_correlation, k, max_groups, max_overlap, seed, n_jobs
    )
    pairs, n_constant = _pairs(adata, groups, chrom, centre, max_distance, seed, n_jobs)

    with_pairs = pairs["stratum_pairs"] > 0
    params = {
        "use_rep": use_rep if isinstance(use_rep, str) else "array",
        "dims": dims.astype(np.int64),
        "k": k,
        "max_groups": max_groups,
        "max_overlap": float(max_overlap),
        "max_distance": max_distance,
        "seed": seed,
        "n_groups": int(len(groups)),
        "n_constant_peaks": int(n_constant),
        "fdr": "decoys on other chromosomes matched on variability",
        "decoy_bins": int(pairs["n_bins"]),
        "decoys": int(pairs["stratum_decoys"][with_pairs].sum()),
    }
    if max_depth_correlation is not None:
        params["max_depth_correlation"] = float(max_depth_correlation)
    if not inplace:
        return _table(names, pairs)
    if adata.isbacked:
        adata.uns[key_added] = _table(names, pairs)
    else:
        adata.uns[key_added] = _to_pandas(names, pairs)
    adata.uns[key_added + "_params"] = params
    return None


def link_peaks_to_genes(
    co_accessibility: internal.AnnData | internal.AnnDataSet | AnnData | pd.DataFrame | "polars.DataFrame",
    genome: Genome,
    *,
    min_correlation: float = 0.5,
    max_fdr: float | None = None,
    promoter_upstream: int = 2000,
    promoter_downstream: int = 100,
    key: str = "co_accessibility",
) -> "polars.DataFrame":
    """
    Link peaks to genes through the genes' promoter peaks, without expression data.

    To ask which peaks may regulate a gene when there is no matched RNA, run
    :func:`co_accessibility`, then this. A peak is linked to a gene when its
    centre lies in the gene's promoter, or when it is co-accessible with such a
    peak at `min_correlation` or above (and at `max_fdr` or below, when that is
    given). This is Cicero's rule for gene activity [Pliner18]_ applied to
    ArchR's co-accessibility. Pass the result to
    :func:`~snapatac2.pl.browser_tracks` as `links`, with `linked_to`, to draw a
    gene's links and the motif hits in its linked peaks.

    Anti-Patterns
    -------------
    - Do NOT read a link as evidence that the peak regulates the gene. It says
      the peak is accessible in the same cells as the gene's promoter, which
      cell-type programs alone produce; check `fdr`.
    - Do NOT pass a genome of another build than the peaks'. Nothing here can
      detect that, and every promoter will be wrong.
    - Do NOT expect links for a gene without a promoter peak. Like Cicero, the
      rule links through promoter peaks only.

    Parameters
    ----------
    co_accessibility
        An AnnData or AnnDataSet with the result of :func:`co_accessibility` in
        `uns[key]`, or that table itself (pandas or polars). With a table, only
        the peaks it holds are known, so a promoter peak without any pair is
        missing.
    genome
        The genome whose annotation gives the genes, read as
        :func:`annotate_peaks` reads it.
    min_correlation
        The lowest correlation for a co-accessible link. ArchR's
        `getCoAccessibility` default.
    max_fdr
        The highest `fdr` for a co-accessible link. Default: no limit.
    promoter_upstream, promoter_downstream
        The promoter window around each gene's start, in the gene's direction.
        ArchR's `promoterRegion = c(2000, 100)`, so a promoter peak here is one
        :func:`annotate_peaks` calls `Promoter`.
    key
        The `uns` key of the co-accessibility table.

    Returns
    -------
    'polars.DataFrame'
        One row per peak and gene: `peak`; `gene`; `tss`, the gene's start
        (0-based); `link`, "promoter" or "co-accessible"; `via`, the promoter
        peak it is co-accessible with (the peak itself for a promoter row);
        `correlation` and `fdr` of that pair, empty for promoter rows; and
        `distance`, from the peak's centre to `tss` in bp. A peak
        co-accessible with several promoter peaks of the gene keeps the pair
        with the highest correlation, and a promoter peak of the gene is a
        promoter row only. Ordered by gene, promoter rows first, then by
        correlation, highest first.

    Raises
    ------
    KeyError
        If `co_accessibility` is an AnnData without `uns[key]`.
    ValueError
        If the table lacks a column of :func:`co_accessibility`'s output, a peak
        name is not "chrom:start-end", or an argument is out of range.

    Differences from ArchR and Cicero
    ---------------------------------
    - ArchR links peaks to genes only with matched expression
      (`addPeak2GeneLinks`). Given gene scores instead, it would correlate each
      peak with a score built from that same peak.
    - Cicero links within 250 kb at its graphical-lasso score of 0.25
      (`build_composite_gene_activity_matrix`, `R/activityScores.R:119-125`).
      Here the score is ArchR's correlation, its reach the co-accessibility's
      `max_distance`, and its cut-off ArchR's 0.5.
    - Promoter peaks come from ArchR's promoter window around each gene's
      start, where Cicero takes promoter peaks the user supplies.

    See Also
    --------
    co_accessibility : The pairs this needs.
    annotate_peaks : The same promoter rule, per peak.
    ~snapatac2.pl.browser_tracks : Draw a gene's links and the motif hits in
        its linked peaks.

    Examples
    --------
    >>> import snapatac2 as snap
    >>> data = snap.read(snap.datasets.pbmc5k(type="annotated_h5ad"), backed=None)
    >>> peaks = snap.tl.macs3(data, groupby="cell_type", inplace=False)
    >>> merged = snap.tl.merge_peaks(peaks, snap.genome.hg38)
    >>> peak_mat = snap.pp.make_peak_matrix(data, use_rep=merged["Peaks"], counting_strategy="insertion")
    >>> snap.tl.co_accessibility(peak_mat, use_rep=data.obsm["X_spectral"], seed=0)
    >>> links = snap.tl.link_peaks_to_genes(peak_mat, snap.genome.hg38)
    >>> cd3e = links.filter(links["gene"] == "CD3E")
    """
    promoter_upstream = _whole(promoter_upstream, "promoter_upstream", 0)
    promoter_downstream = _whole(promoter_downstream, "promoter_downstream", 0)
    if not -1 <= min_correlation <= 1:
        raise ValueError(f"min_correlation must lie between -1 and 1, not {min_correlation!r}")
    if max_fdr is not None and not 0 <= max_fdr <= 1:
        raise ValueError(f"max_fdr must lie between 0 and 1, or be None, not {max_fdr!r}")
    table, peaks = _co_accessibility_table(co_accessibility, key)
    genes, _, _ = internal.read_gene_annotation(str(genome.annotation))
    return _link(
        table,
        peaks,
        genes,
        min_correlation,
        max_fdr,
        promoter_upstream,
        promoter_downstream,
    )


def peak_to_gene_links(
    peak_mat: internal.AnnData | internal.AnnDataSet | AnnData,
    gene_mat: internal.AnnData | internal.AnnDataSet | AnnData,
    genome: Genome,
    *,
    use_rep: str | np.ndarray = "X_spectral",
    use_dims: int | Sequence[int] | None = None,
    max_depth_correlation: float | None = 0.75,
    k: int = 100,
    max_groups: int = 500,
    max_overlap: float = 0.8,
    max_distance: int = 250_000,
    min_correlation: float | None = 0.45,
    min_variance_quantile: float = 0.25,
    max_fdr: float | None = None,
    gene_ids: str | None = "gene_ids",
    seed: int = 0,
    n_jobs: int = 8,
) -> "polars.DataFrame":
    """
    Link peaks to genes whose expression rises and falls with the peak's accessibility.

    To ask which peaks may regulate a gene when the same cells were profiled for
    RNA, as in a multiome experiment, run this on the cell by peak and cell by
    gene count matrices. It is ArchR's `addPeak2GeneLinks` with
    `getPeak2GeneLinks`' selection (`R/IntegrativeAnalysis.R`, lines 1054 and
    1406):

    1. Group cells as :func:`co_accessibility` does, from `peak_mat`'s
       embedding and depth: seed cells and their k - 1 nearest cells, groups
       that share more than floor(`max_overlap` x k) cells with a group kept
       before them dropped (lines 1144-1176).
    2. Divide each cell's gene counts by the cell's total and multiply by
       10^4, as ArchR stores its GeneExpressionMatrix
       (`R/MatrixGeneExpression.R`, lines 257 and 268). Sum each group's genes
       and peaks, divide by the group's total, multiply by 10^4 and take
       log2(x + 1) (lines 1228-1233).
    3. Pair every peak with every gene whose TSS lies at most `max_distance`
       from the peak's centre on the same chromosome (lines 1259-1266), and
       correlate (Pearson) the two across the groups (line 1273).
    4. Rank each feature's variance across groups among all peaks, or all
       genes, as ArchR's `VarQATAC` and `VarQRNA` (lines 1274-1275), and keep
       the pairs whose peak and gene are both above `min_variance_quantile`.
    5. Estimate each pair's false discovery rate from decoys matched on
       variability, as :func:`co_accessibility` does, with genes binned as the
       first side and peaks as the second: the decoys of a pair of bins are
       all pairs on different chromosomes between 300 of its genes and 3,000 of
       its peaks. A positive link is measured against the decoys at its
       correlation or above, a negative one against those at or below.

    Both matrices are read in chunks of cells and never held whole; memory is
    4 bytes x groups x peaks plus 8 bytes x groups x genes, plus the pairs and
    one bin pair's decoys per thread.

    Anti-Patterns
    -------------
    - Do NOT read a link at ArchR's default cut-off as a regulatory link. The
      groups span cell types, so a gene correlates with every peak of its cell
      type, near or far: on the 10k PBMC multiome, two thirds of the links at
      r >= 0.45 are expected by chance. Filter on `fdr`, or set `max_fdr`.
    - Do NOT pass normalized or log-transformed expression. Each cell's counts
      are scaled to its total here.
    - Do NOT pass matrices of other cells, or in another order. The two must
      hold the same cells, in the same order.
    - Do NOT expect a link for a gene the genome's annotation lacks. Genes are
      found by `var[gene_ids]`, else by name; those not found are left out
      and counted in the log.

    Parameters
    ----------
    peak_mat
        Annotated data object with a cell by peak count matrix in `.X`, peaks
        named "chrom:start-end" in `var_names`.
    gene_mat
        Annotated data object with the same cells, in the same order, and a
        cell by gene count matrix in `.X`.
    genome
        The genome of both matrices. Its annotation gives each gene's TSS: the
        gene's start, its end on the reverse strand.
    use_rep
        Key of `peak_mat.obsm` holding the embedding, or the cells x dimensions
        array itself, such as the joint embedding of
        :func:`~snapatac2.tl.multi_spectral`, as ArchR's multiome tutorial
        passes its combined LSI.
    use_dims
        Dimensions of the embedding to use: the first `use_dims` if an integer,
        those columns (0-based) if a list. Default: all.
    max_depth_correlation
        Dimensions whose |Pearson r| with log10(depth + 1) is above this are
        dropped, depth from `peak_mat` as in :func:`co_accessibility`. `None`
        keeps every dimension. ArchR's `corCutOff` of `addPeak2GeneLinks`.
    k
        Cells per group.
    max_groups
        Seed cells drawn, and so the most groups.
    max_overlap
        The largest share of a group's cells it may share with a group kept
        before it.
    max_distance
        The largest distance from a peak's centre to a gene's TSS, in bp.
    min_correlation
        A positive value keeps links at this correlation or above, a negative
        one links at or below it, as ArchR's `corCutOff` of
        `getPeak2GeneLinks`. `None` keeps every pair.
    min_variance_quantile
        Peaks and genes whose variance quantile is not above this have no
        links; they count neither among the pairs nor the decoys. ArchR's
        `varCutOffATAC` and `varCutOffRNA`. 0 keeps every feature.
    max_fdr
        The highest `fdr` of a link kept. Default: no limit.
    gene_ids
        Column of `gene_mat.var` with each gene's id, such as the Ensembl ids
        10x writes, matched to the annotation's `gene_id` without the version
        suffix. `None`, or a column that is missing, matches `var_names` to the
        annotation's gene names instead.
    seed
        Seed for the seed cells and the decoys. The same seed gives the same
        result, with any number of threads.
    n_jobs
        Threads. `n_jobs <= 0` uses every available thread. It does not change
        the result.

    Returns
    -------
    'polars.DataFrame'
        One row per link, in :func:`link_peaks_to_genes`' format so that both
        tables go to :func:`~snapatac2.pl.browser_tracks` as `links`: `peak`;
        `gene`, as in `gene_mat.var_names`; `tss`, the gene's TSS (0-based);
        `link`, "expression"; `via`, empty; `correlation`; `fdr`; `distance`,
        from the peak's centre to `tss` in bp; and `variance_quantile_peak`
        and `variance_quantile_gene`, ArchR's `VarQATAC` and `VarQRNA`.
        Ordered by gene, then by correlation, highest first. `fdr` is empty
        when every gene and peak in a pair lies on one chromosome, since there
        are then no decoys. `polars.concat([links, peak_links],
        how="diagonal")` joins this to :func:`link_peaks_to_genes`' table.

    Raises
    ------
    KeyError
        If `use_rep` is not a key of `peak_mat.obsm`.
    ValueError
        If the two matrices hold other cells, no gene is found in the
        annotation, fewer than 3 groups are kept, a peak name is not
        "chrom:start-end", a matrix has a negative value, or an argument is
        out of range.

    Differences from ArchR
    ----------------------
    - **Significance.** ArchR tests each correlation with a t-test on groups
      - 2 degrees of freedom and adjusts with Benjamini-Hochberg (lines
      1276-1278), as if the groups were independent; they share up to 80% of
      their cells, and on the 10k PBMC multiome the test gives p < 1e-4 to
      39% of random gene-peak pairs on different chromosomes, so its
      `FDRCutOff` of 1e-4 never decides a link. Its optional empirical
      p-value fits one normal curve to trans pairs (lines 1287-1292). Here
      `fdr` comes from trans decoys matched on the gene's and the peak's
      variability, which decides how far chance correlations spread, and
      there is no per-pair p-value. `max_fdr` is off by default, so the
      default links are ArchR's.
    - **Gene anchor.** ArchR anchors each gene at its expression matrix's
      start, whatever the strand (line 1158); for a minus-strand gene that is
      its far end. Here it is the gene's TSS from `genome`.
    - **Genes found by id.** ArchR matches genes by name inside its own
      matrix. Here `var[gene_ids]` is matched to the annotation's ids: by name,
      only 20,169 of the 29,095 genes of 10x's PBMC multiome are found in
      GENCODE v41, by id 29,000.
    - **Pairs with a constant feature.** A gene or peak whose value is the
      same in every group has no links. ArchR keeps its pairs with an `NA`
      correlation.
    - **Expression totals.** ArchR's `addGeneExpressionMatrix` drops genes on
      chrM and chrY before it takes each cell's total; here the total is over
      every gene of `gene_mat`, so subset it first to match.
    - **distance** is from the peak's centre to the TSS; ArchR's is from the
      gene's start to the peak's nearest end.
    - One call returns the links: ArchR stores every pair with
      `addPeak2GeneLinks` and selects with `getPeak2GeneLinks`. The variance
      cut-offs use ArchR's strict `>` (lines 1443-1447).
    - `predictionCutoff` is left out: the expression is measured in the same
      cells, not integrated; ArchR computes that filter for every project.
    - The seed cells come from this package's own generator, not R's
      `sample`, so the same seed gives other groups than ArchR's. Peak values
      are float32 and gene values float64: correlations equal ArchR's to about
      1e-7, variance quantiles exactly.

    See Also
    --------
    co_accessibility : The same groups, peak with peak.
    link_peaks_to_genes : Links without expression, through promoter peaks.
    ~snapatac2.pl.browser_tracks : Draw the links under a region's tracks.

    Examples
    --------
    >>> import snapatac2 as snap
    >>> rna = snap.read(snap.datasets.pbmc10k_multiome(modality="RNA"), backed=None)
    >>> atac = snap.read(snap.datasets.pbmc10k_multiome(modality="ATAC"), backed=None)
    >>> links = snap.tl.peak_to_gene_links(atac, rna, snap.genome.hg38, seed=0)
    >>> strong = links.filter(links["fdr"] <= 0.2)
    """
    k = _whole(k, "k", 1)
    max_groups = _whole(max_groups, "max_groups", 3)
    max_distance = _whole(max_distance, "max_distance", 0)
    seed = _whole(seed, "seed", 0)
    if not 0 <= max_overlap <= 1:
        raise ValueError(f"max_overlap must lie between 0 and 1, not {max_overlap!r}")
    if max_depth_correlation is not None and not 0 <= max_depth_correlation <= 1:
        raise ValueError(
            "max_depth_correlation must lie between 0 and 1, or be None, not "
            f"{max_depth_correlation!r}"
        )
    if min_correlation is not None and not -1 <= min_correlation <= 1:
        raise ValueError(
            f"min_correlation must lie between -1 and 1, or be None, not {min_correlation!r}"
        )
    if not 0 <= min_variance_quantile <= 1:
        raise ValueError(
            f"min_variance_quantile must lie between 0 and 1, not {min_variance_quantile!r}"
        )
    if max_fdr is not None and not 0 <= max_fdr <= 1:
        raise ValueError(f"max_fdr must lie between 0 and 1, or be None, not {max_fdr!r}")
    n_jobs = int(n_jobs) if int(n_jobs) > 0 else _available_threads()
    _check_matrix(peak_mat, "peak_mat", "peak", k)
    _check_matrix(gene_mat, "gene_mat", "gene", k)
    if gene_mat.n_obs != peak_mat.n_obs or list(map(str, gene_mat.obs_names)) != list(
        map(str, peak_mat.obs_names)
    ):
        raise ValueError(
            "peak_mat and gene_mat must hold the same cells in the same order; subset "
            "and order one by the other's obs_names first"
        )
    names = [str(v) for v in peak_mat.var_names]
    chrom, centre, chrom_names = _peak_positions(names)
    annotation, _, _ = internal.read_gene_annotation(str(genome.annotation))
    gene_names = [str(v) for v in gene_mat.var_names]
    gene_chrom, tss = _gene_tss(gene_mat, annotation, gene_ids, chrom_names)

    groups, _ = _cell_groups(
        peak_mat, use_rep, use_dims, max_depth_correlation, k, max_groups, max_overlap, seed, n_jobs
    )
    peaks, _ = _group_kernel(peak_mat, groups, n_jobs)
    genes, _ = _group_kernel(gene_mat, groups, n_jobs, scaled=True)
    peak_quantile = _variance_quantiles(peaks.variances())
    gene_quantile = _variance_quantiles(genes.variances())
    pairs = peaks.gene_links(
        genes,
        np.ascontiguousarray(chrom, dtype=np.int64),
        np.ascontiguousarray(centre, dtype=np.int64),
        np.ascontiguousarray(peak_quantile > min_variance_quantile),
        np.ascontiguousarray(gene_chrom, dtype=np.int64),
        np.ascontiguousarray(tss, dtype=np.int64),
        np.ascontiguousarray(gene_quantile > min_variance_quantile),
        max_distance,
        seed,
    )
    pairs = {key: np.asarray(value) for key, value in pairs.items()}
    if pairs["gene"].size and pairs["fdr"].size == 0:
        logging.warning(
            "All genes and peaks with pairs lie on one chromosome, so there are no decoy "
            "pairs on other chromosomes: fdr is left empty."
        )
    logging.info(
        "%d gene-peak pairs from %d groups; fdr from %d decoys in %d x %d variability bins.",
        pairs["gene"].size,
        len(groups),
        int(pairs["stratum_decoys"][pairs["stratum_pairs"] > 0].sum()),
        int(pairs["n_bins"]),
        int(pairs["n_bins"]),
    )
    return _gene_link_table(
        names, gene_names, tss, pairs, peak_quantile, gene_quantile, min_correlation, max_fdr
    )


# --- co_accessibility -------------------------------------------------------


def _peak_positions(names: list[str]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Each peak's chromosome code, in order of first appearance, and its centre.

    The centre is GenomicRanges' `resize(peak, 1, "center")`, which ArchR
    measures distances from (line 811): the left middle base of an even-width
    peak.
    """
    if len(set(names)) != len(names):
        raise ValueError("peak names repeat; each peak needs its own name")
    codes: dict[str, int] = {}
    chrom = np.empty(len(names), dtype=np.int64)
    centre = np.empty(len(names), dtype=np.int64)
    for i, name in enumerate(names):
        found = _REGION.match(name)
        if found is None:
            raise ValueError(f"peak names must be 'chrom:start-end', not {name!r}")
        start, end = int(found.group(2)), int(found.group(3))
        if end <= start:
            raise ValueError(f"peak {name!r} ends before it starts")
        chrom[i] = codes.setdefault(found.group(1), len(codes))
        centre[i] = start + (end - start - 1) // 2
    return chrom, centre, list(codes)


def _cell_groups(
    adata, use_rep, use_dims, max_depth_correlation, k, max_groups, max_overlap, seed, n_jobs,
    depth=None,
) -> tuple[np.ndarray, np.ndarray]:
    """The kept groups of cells, groups x k, and the dimensions of the embedding used.

    `depth`, each cell's depth for `max_depth_correlation`, defaults to `_depth(adata)`.
    """
    embedding, dims = _embedding(adata, use_rep, use_dims)
    if max_depth_correlation is not None:
        depth = _depth(adata) if depth is None else depth
        r = _depth_correlations(embedding, depth)
        keep = ~(np.abs(r) > max_depth_correlation)
        if not keep.any():
            raise ValueError(
                f"every dimension of the embedding correlates with depth above "
                f"{max_depth_correlation}; raise max_depth_correlation"
            )
        if not keep.all():
            logging.info(
                "Dropped %d dimension(s) correlated with log10(depth + 1) above %s.",
                int((~keep).sum()),
                max_depth_correlation,
            )
        embedding, dims = embedding[:, keep], dims[keep]

    seeds, neighbours, kept = _groups(embedding, k, max_groups, max_overlap, seed, n_jobs)
    groups = neighbours[kept]
    if len(groups) < 3:
        raise ValueError(
            f"Only {len(groups)} group(s) of k = {k} cells overlap by at most "
            f"{max_overlap:.0%}; at least 3 are needed for a correlation. Lower k "
            "(ArchR's example takes k = 20 for its 127 test cells) or raise "
            "max_overlap."
        )
    return groups, dims


def _check_matrix(adata, name: str, what: str, k: int) -> None:
    if isinstance(adata, AnnData) and adata.X is None:
        raise ValueError(f"{name}.X is empty: pass a cell by {what} count matrix")
    if adata.n_obs == 0 or adata.n_vars == 0:
        raise ValueError(f"{name} has no cells or no {what}s")
    if k > adata.n_obs:
        raise ValueError(f"k = {k} is more than the {adata.n_obs} cells")


def _embedding(adata, use_rep, use_dims) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(use_rep, str):
        if use_rep not in adata.obsm.keys():
            raise KeyError(
                f"adata.obsm has no {use_rep!r}. snap.pp.make_peak_matrix copies obs "
                f"but not obsm, so pass the embedding itself, e.g. "
                f"use_rep=data.obsm[{use_rep!r}]."
            )
        values = adata.obsm[use_rep]
    else:
        values = use_rep
    if sp.issparse(values):
        values = values.toarray()
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] != adata.n_obs:
        raise ValueError(
            f"the embedding must be cells x dimensions with {adata.n_obs} rows, not "
            f"shape {values.shape}"
        )
    dims = np.arange(values.shape[1])
    if isinstance(use_dims, (int, np.integer)) and not isinstance(use_dims, bool):
        if not 1 <= use_dims <= values.shape[1]:
            raise ValueError(
                f"use_dims must lie between 1 and {values.shape[1]}, not {use_dims}"
            )
        dims = dims[:use_dims]
    elif use_dims is not None:
        dims = np.asarray(list(use_dims), dtype=np.int64)
        if dims.size == 0 or dims.min() < 0 or dims.max() >= values.shape[1]:
            raise ValueError(f"use_dims must be columns of the embedding, 0 to {values.shape[1] - 1}")
    values = values[:, dims]
    if not np.isfinite(values).all():
        raise ValueError("the embedding has missing or infinite values")
    return values, dims


def _depth(adata) -> np.ndarray:
    """Each cell's number of fragments, or its total in `adata.X`."""
    try:
        return np.asarray(_obs_column(adata, "n_fragment"), dtype=np.float64)
    except KeyError:
        depth = np.zeros(adata.n_obs)
        for chunk, start, end in adata.chunked_X(_CHUNK):
            depth[start:end] = np.asarray(chunk.sum(axis=1), dtype=np.float64).ravel()
        return depth


def _depth_correlations(embedding: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """|Pearson r| of each dimension with log10(depth + 1), 0 where undefined.

    ArchR's `corToDepth` (`R/IterativeLSI.R`, lines 611-614), as
    `getReducedDims` reads it (`R/ProjectMethods.R:902`).
    """
    y = np.log10(depth + 1)
    y = y - y.mean()
    x = embedding - embedding.mean(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (x * y[:, None]).sum(axis=0) / np.sqrt((x**2).sum(axis=0) * (y**2).sum())
    return np.nan_to_num(np.abs(r), nan=0.0)


def _groups(
    embedding: np.ndarray,
    k: int,
    max_groups: int,
    max_overlap: float,
    seed: int,
    n_jobs: int,
    seeds: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Seed cells, each one's k nearest cells, and which groups to keep."""
    if seeds is None:
        seeds = internal.coaccessibility_seed_cells(embedding.shape[0], max_groups, seed)
    seeds = np.ascontiguousarray(seeds, dtype=np.int64)
    neighbours = internal.coaccessibility_nearest_cells(
        np.ascontiguousarray(embedding, dtype=np.float64), seeds, k, n_jobs
    )
    # determineOverlapCpp(knnObj, floor(overlapCutoff * k)), line 788
    kept = internal.coaccessibility_non_overlapping(neighbours, math.floor(max_overlap * k))
    return seeds, neighbours, np.asarray(kept, dtype=bool)


def _group_kernel(adata, groups, n_jobs: int, scaled: bool = False):
    """The group matrix of `adata.X`, read in chunks of cells.

    With `scaled`, each cell's values are first divided by the cell's total and
    multiplied by 10^4, ArchR's `NormCounts` for expression
    (`R/MatrixGeneExpression.R`, lines 257 and 268), and the group sums are kept
    in float64.
    """
    kernel = internal.CoAccessibilityKernel(
        np.ascontiguousarray(groups, dtype=np.int64), adata.n_obs, adata.n_vars, n_jobs, scaled
    )
    for chunk, start, _ in adata.chunked_X(_CHUNK):
        csr = sp.csr_matrix(chunk)
        data = np.asarray(csr.data, dtype=np.float64)
        if scaled:
            # Checked before scaling, which would hide a negative total.
            if not (np.isfinite(data) & (data >= 0)).all():
                raise ValueError("counts must be finite and non-negative")
            total = np.asarray(csr.sum(axis=1), dtype=np.float64).ravel()
            scale = np.divide(1e4, total, out=np.zeros_like(total), where=total > 0)
            data = data * np.repeat(scale, np.diff(csr.indptr))
        kernel.add(
            int(start),
            np.ascontiguousarray(csr.indptr, dtype=np.int64),
            np.ascontiguousarray(csr.indices, dtype=np.int64),
            np.ascontiguousarray(data, dtype=np.float64),
        )
    n_constant = kernel.finish()
    return kernel, n_constant


def _pairs(adata, groups, chrom, centre, max_distance, seed, n_jobs) -> tuple[dict, int]:
    """The pairs, their correlations and false discovery rates, from the kept groups."""
    kernel, n_constant = _group_kernel(adata, groups, n_jobs)
    pairs = kernel.pairs(
        np.ascontiguousarray(chrom, dtype=np.int64),
        np.ascontiguousarray(centre, dtype=np.int64),
        max_distance,
        seed,
    )
    pairs = {key: np.asarray(value) for key, value in pairs.items()}
    if pairs["peak1"].size and pairs["fdr"].size == 0:
        logging.warning(
            "All peaks with pairs lie on one chromosome, so there are no decoy pairs "
            "on other chromosomes: fdr is left empty."
        )
    return pairs, n_constant


def _fdr_column(pairs: dict, n: int) -> np.ndarray:
    """`fdr`, or NaN for every pair when there were no decoys."""
    return pairs["fdr"] if pairs["fdr"].size == n else np.full(n, np.nan)


def _table(names: list[str], pairs: dict) -> "polars.DataFrame":
    import polars as pl

    peaks = pl.Series("peak", names, dtype=pl.String)
    fdr = _fdr_column(pairs, pairs["peak1"].size)
    return pl.DataFrame(
        [
            peaks.gather(pairs["peak1"].astype(np.int64)).alias("peak1"),
            peaks.gather(pairs["peak2"].astype(np.int64)).alias("peak2"),
            pl.Series("distance", pairs["distance"].astype(np.int64)),
            pl.Series("correlation", pairs["correlation"], dtype=pl.Float64),
            pl.Series("fdr", fdr, dtype=pl.Float64, nan_to_null=True),
        ]
    )


def _to_pandas(names: list[str], pairs: dict) -> pd.DataFrame:
    """The table for an in-memory AnnData, peaks as categories of the peak names.

    Categories keep millions of pairs small, in memory and in an h5ad file.
    """
    categories = pd.Index(names, dtype=object)
    fdr = _fdr_column(pairs, pairs["peak1"].size)
    return pd.DataFrame(
        {
            "peak1": pd.Categorical.from_codes(pairs["peak1"].astype(np.int64), categories=categories),
            "peak2": pd.Categorical.from_codes(pairs["peak2"].astype(np.int64), categories=categories),
            "distance": pairs["distance"].astype(np.int64),
            "correlation": pairs["correlation"].astype(np.float64),
            "fdr": fdr.astype(np.float64),
        }
    )


# --- link_peaks_to_genes ----------------------------------------------------

_COLUMNS = ("peak1", "peak2", "correlation", "fdr")


def _co_accessibility_table(source, key: str) -> tuple["polars.DataFrame", list[str]]:
    """The co-accessibility table as polars, and the peaks known."""
    import polars as pl

    if isinstance(source, (pd.DataFrame, pl.DataFrame)):
        table, peaks = source, None
    else:
        if key not in source.uns:
            raise KeyError(
                f"uns has no {key!r}: run snap.tl.co_accessibility first, or pass its table"
            )
        table = source.uns[key]
        peaks = [str(v) for v in source.var_names]
    if isinstance(table, pd.DataFrame):
        table = pl.from_pandas(table)
    missing = [c for c in _COLUMNS if c not in table.columns]
    if missing:
        raise ValueError(
            f"the co-accessibility table lacks column(s) {missing}; pass the output of "
            "snap.tl.co_accessibility"
        )
    # A backed AnnData returns a missing fdr as NaN.
    table = table.with_columns(
        pl.col("peak1").cast(pl.String),
        pl.col("peak2").cast(pl.String),
        pl.col("correlation").cast(pl.Float64),
        pl.col("fdr").cast(pl.Float64).fill_nan(None),
    )
    if peaks is None:
        peaks = pl.concat([table["peak1"], table["peak2"]]).unique(maintain_order=True).to_list()
    return table, peaks


def _positions(peaks) -> "polars.DataFrame":
    """Each peak's chromosome, start, end and centre, as `_peak_positions`
    places the centre. `pl.browser_tracks` draws links from the same centres."""
    import polars as pl

    names = pl.Series("peak", peaks, dtype=pl.String)
    parts = names.str.extract_groups(_REGION.pattern)
    frame = pl.DataFrame({"peak": names}).with_columns(
        parts.struct.field("1").alias("chrom"),
        parts.struct.field("2").cast(pl.Int64, strict=False).alias("start"),
        parts.struct.field("3").cast(pl.Int64, strict=False).alias("end"),
    )
    bad = frame.filter(pl.col("start").is_null() | pl.col("end").is_null())
    if bad.height:
        raise ValueError(f"peak names must be 'chrom:start-end', not {bad['peak'][0]!r}")
    return frame.with_columns(
        (pl.col("start") + (pl.col("end") - pl.col("start") - 1) // 2).alias("centre")
    )


def _promoter_peaks(positions, genes, upstream: int, downstream: int) -> "polars.DataFrame":
    """Each (peak, gene) whose promoter window holds the peak's centre.

    The window is `tl.annotate_peaks`'s: [start - upstream, start + downstream]
    around the gene's own start, its right end on the reverse strand.
    """
    import polars as pl

    names = np.asarray(positions["peak"].to_list(), dtype=object)
    peak_chrom = np.asarray(positions["chrom"].to_list(), dtype=object)
    centre = positions["centre"].to_numpy()

    gene_chrom = np.asarray(genes["chrom"], dtype=object)
    forward = np.asarray(genes["strand"], dtype=object) == "+"
    tss = np.where(
        forward,
        np.asarray(genes["start"], dtype=np.int64),
        np.asarray(genes["end"], dtype=np.int64) - 1,
    )
    window_start = np.where(forward, tss - upstream, tss - downstream)
    width = upstream + downstream + 1
    gene_names = np.asarray(genes["gene_name"], dtype=object)

    rows_peak, rows_gene = [], []
    for chrom in np.unique(peak_chrom):
        here = np.flatnonzero(peak_chrom == chrom)
        on_chrom = np.flatnonzero(gene_chrom == chrom)
        if on_chrom.size == 0:
            continue
        order = on_chrom[np.argsort(window_start[on_chrom], kind="stable")]
        starts = window_start[order]
        # Every window is `width` long, so it holds the centre exactly when it
        # starts in (centre - width, centre].
        lo = np.searchsorted(starts, centre[here] - width, side="right")
        hi = np.searchsorted(starts, centre[here], side="right")
        counts = hi - lo
        rows_peak.append(np.repeat(here, counts))
        offsets = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
        rows_gene.append(order[np.repeat(lo, counts) + offsets])
    if rows_peak:
        p = np.concatenate(rows_peak)
        g = np.concatenate(rows_gene)
    else:
        p = g = np.empty(0, dtype=np.int64)
    out = pl.DataFrame(
        {
            "peak": pl.Series(names[p].tolist(), dtype=pl.String),
            "gene": pl.Series(gene_names[g].tolist(), dtype=pl.String),
            "tss": pl.Series(tss[g], dtype=pl.Int64),
            "centre": pl.Series(centre[p], dtype=pl.Int64),
        }
    )
    return out.unique(["peak", "gene"], keep="first", maintain_order=True)


def _link(table, peaks, genes, min_correlation, max_fdr, upstream, downstream) -> "polars.DataFrame":
    import polars as pl

    positions = _positions(peaks)
    promoters = _promoter_peaks(positions, genes, upstream, downstream)
    if promoters.height == 0 and len(peaks):
        logging.warning(
            "No peak's centre lies in a gene's promoter, so nothing is linked. Check "
            "that the peaks and the genome use the same build and chromosome names."
        )
    keep = pl.col("correlation") >= min_correlation
    if max_fdr is not None:
        keep = keep & (pl.col("fdr") <= max_fdr)
    pairs = table.filter(keep).select(_COLUMNS)
    # Each pair links each end to the genes the other end is a promoter peak of.
    both = pl.concat(
        [
            pairs.rename({"peak1": "via", "peak2": "peak"}),
            pairs.rename({"peak2": "via", "peak1": "peak"}),
        ],
        how="diagonal",
    )
    linked = both.join(
        promoters.select("peak", "gene", "tss").rename({"peak": "via"}), on="via", how="inner"
    )
    # A promoter peak of the gene is a promoter row only.
    linked = linked.join(promoters.select("peak", "gene"), on=["peak", "gene"], how="anti")
    linked = (
        linked.sort(["correlation", "via"], descending=[True, False])
        .unique(["peak", "gene"], keep="first", maintain_order=True)
        .join(positions.select("peak", "centre"), on="peak", how="left")
        .with_columns(pl.lit("co-accessible").alias("link"))
    )
    promoter_rows = promoters.with_columns(
        pl.col("peak").alias("via"),
        pl.lit("promoter").alias("link"),
        pl.lit(None, dtype=pl.Float64).alias("correlation"),
        pl.lit(None, dtype=pl.Float64).alias("fdr"),
    )
    columns = ["peak", "gene", "tss", "link", "via", "correlation", "fdr", "centre"]
    out = pl.concat([promoter_rows.select(columns), linked.select(columns)])
    out = out.with_columns((pl.col("centre") - pl.col("tss")).abs().alias("distance")).drop("centre")
    return out.sort(
        ["gene", pl.col("link") != "promoter", "correlation", "peak"],
        descending=[False, False, True, False],
        nulls_last=True,
    )


# --- peak_to_gene_links ----------------------------------------------------


def _gene_tss(gene_mat, annotation, gene_ids, chrom_names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Each gene's chromosome code, -1 where the annotation lacks the gene, and
    its TSS (0-based): the start, or the last base on the reverse strand.

    Codes follow `chrom_names`, the peaks' chromosomes, and continue past them
    for chromosomes without peaks. A gene id or name the annotation holds twice,
    as the PAR genes on chrX and chrY, takes its first row, which is the same on
    every run: the annotation is sorted by chromosome name and position.
    """
    table_chrom = np.asarray(annotation["chrom"].to_list(), dtype=object)
    forward = np.asarray(annotation["strand"].to_list(), dtype=object) == "+"
    table_tss = np.where(
        forward,
        annotation["start"].to_numpy().astype(np.int64),
        annotation["end"].to_numpy().astype(np.int64) - 1,
    )
    if gene_ids is not None and gene_ids in gene_mat.var:
        keys = [_unversioned(v) for v in gene_mat.var[gene_ids]]
        table_keys = [_unversioned(v) for v in annotation["gene_id"].to_list()]
        how = f"var[{gene_ids!r}] to the annotation's gene ids"
    else:
        if gene_ids is not None:
            logging.info("gene_mat.var has no %r: genes are matched by name.", gene_ids)
        keys = [str(v) for v in gene_mat.var_names]
        table_keys = [None if v is None else str(v) for v in annotation["gene_name"].to_list()]
        how = "var_names to the annotation's gene names"
    first: dict[str, int] = {}
    for row, key in enumerate(table_keys):
        if key is not None:
            first.setdefault(key, row)
    rows = np.array([first.get(key, -1) if key is not None else -1 for key in keys], dtype=np.int64)
    found = rows >= 0
    if not found.any():
        raise ValueError(
            f"No gene of gene_mat is in the genome's annotation, matching {how}. Check "
            "that the genome is the matrices' build, or set gene_ids."
        )
    if not found.all():
        logging.warning(
            "%d of %d genes of gene_mat are not in the genome's annotation (matching %s) "
            "and have no links.",
            int((~found).sum()),
            found.size,
            how,
        )
    codes = {name: i for i, name in enumerate(chrom_names)}
    chrom = np.full(rows.size, -1, dtype=np.int64)
    tss = np.zeros(rows.size, dtype=np.int64)
    for i in np.flatnonzero(found):
        chrom[i] = codes.setdefault(table_chrom[rows[i]], len(codes))
        tss[i] = table_tss[rows[i]]
    return chrom, tss


def _unversioned(value) -> str | None:
    """A gene id without its version suffix: ENSG00000228572.7_PAR_Y gives
    ENSG00000228572. Missing ids give None."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    return str(value).split(".")[0]


def _variance_quantiles(variances) -> np.ndarray:
    """ArchR's `.getQuantiles` (`R/HiddenUtils.R:129`): trunc(rank) / n, ties at
    their average rank."""
    from scipy.stats import rankdata

    variances = np.asarray(variances, dtype=np.float64)
    return np.trunc(rankdata(variances, method="average")) / variances.size


def _gene_link_table(
    names, gene_names, tss, pairs, peak_quantile, gene_quantile, min_correlation, max_fdr
) -> "polars.DataFrame":
    import polars as pl

    peak = pairs["peak"].astype(np.int64)
    gene = pairs["gene"].astype(np.int64)
    n = peak.size
    table = pl.DataFrame(
        [
            pl.Series("peak", names, dtype=pl.String).gather(peak),
            pl.Series("gene", gene_names, dtype=pl.String).gather(gene),
            pl.Series("tss", tss[gene], dtype=pl.Int64),
            pl.Series("link", ["expression"] * n, dtype=pl.String),
            pl.Series("via", [None] * n, dtype=pl.String),
            pl.Series("correlation", pairs["correlation"], dtype=pl.Float64),
            pl.Series("fdr", _fdr_column(pairs, n), dtype=pl.Float64, nan_to_null=True),
            pl.Series("distance", pairs["distance"].astype(np.int64)),
            pl.Series("variance_quantile_peak", peak_quantile[peak], dtype=pl.Float64),
            pl.Series("variance_quantile_gene", gene_quantile[gene], dtype=pl.Float64),
        ]
    )
    if min_correlation is not None:
        if min_correlation >= 0:
            table = table.filter(pl.col("correlation") >= min_correlation)
        else:
            table = table.filter(pl.col("correlation") <= min_correlation)
    if max_fdr is not None:
        table = table.filter(pl.col("fdr") <= max_fdr)
    return table.sort(["gene", "correlation", "peak"], descending=[False, True, False])


# --- helpers ----------------------------------------------------------------


def _whole(value, name: str, least: int) -> int:
    if isinstance(value, bool) or int(value) != value or value < least:
        raise ValueError(f"{name} must be a whole number of at least {least}, not {value!r}")
    return int(value)


def _available_threads() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1
