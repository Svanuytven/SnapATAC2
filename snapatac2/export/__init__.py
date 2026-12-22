from __future__ import annotations

from typing import Literal
from pathlib import Path

import snapatac2._snapatac2 as internal
from snapatac2._utils import get_file_format

def export_fragments(
    adata: internal.AnnData | internal.AnnDataSet,
    groupby: str | list[str],
    selections: list[str] | None = None,
    ids: str | list[str] | None = None,
    min_frag_length: int | None = None,
    max_frag_length: int | None = None,
    out_dir: Path = "./",
    prefix: str = "",
    suffix: str = ".bed.zst",
    compression: Literal["gzip", "zstandard"] | None = None,
    compression_level: int | None = None,
) -> dict[str, str]:
    """Export grouped fragments to BED-like files.

    Use this function after importing fragments to write one fragment file per
    cell group. Provide group labels directly or pass the name of an `.obs`
    column. The output filenames are constructed as
    `{prefix}{group_name}{suffix}` inside `out_dir`.

    Anti-Patterns
    -------------
    - Do NOT pass an AnnData object without fragment metadata created by
      :func:`~snapatac2.pp.import_fragments`.
    - Do NOT pass `groupby` or `ids` lists with lengths different from
      `adata.n_obs`.

    Parameters
    ----------
    adata : snapatac2._snapatac2.AnnData or snapatac2._snapatac2.AnnDataSet
        Annotated data object with `n_obs` cells and fragment metadata.
    groupby : str or list[str]
        Group assignment for each cell. If a string, values are read from
        `adata.obs[groupby]`. If a list, it must contain one group label per
        cell in observation order.
    selections : list[str] or None, default: None
        Group names to export. If None, export every group found in `groupby`.
    ids : str, list[str], or None, default: None
        Cell IDs to write into BED records. If a string, values are read from
        `adata.obs[ids]`. If a list, it must contain one ID per cell. If None,
        `adata.obs_names` are used.
    min_frag_length : int or None, default: None
        Minimum fragment length to export. If None, do not apply a minimum.
    max_frag_length : int or None, default: None
        Maximum fragment length to export. If None, do not apply a maximum.
    out_dir : pathlib.Path, default: "./"
        Directory where output files are written.
    prefix : str, default: ""
        Text prepended to each output filename.
    suffix : str, default: ".bed.zst"
        Text appended to each output filename. Used to infer compression when
        `compression=None`.
    compression : {"gzip", "zstandard"} or None, default: None
        Compression codec. If None, infer it from `suffix`.
    compression_level : int or None, default: None
        Compression level. Use 1-9 for gzip or 1-22 for zstandard. If None, use
        the backend default: 6 for gzip or 3 for zstandard.

    Returns
    -------
    dict[str, str]
        Mapping from group name to output filename.

    See Also
    --------
    export_coverage

    Examples
    --------
    >>> import snapatac2 as snap
    >>> data = snap.pp.import_fragments(
    ...     snap.datasets.pbmc500(downsample=True),
    ...     chrom_sizes=snap.genome.hg38,
    ...     sorted_by_barcode=False,
    ... )
    >>> snap.ex.export_fragments(
    ...     data,
    ...     groupby=["pbmc500"] * data.n_obs,
    ...     out_dir="fragments_by_group",
    ... )
    {'pbmc500': 'fragments_by_group/pbmc500.bed.zst'}
    """
    if isinstance(groupby, str):
        groupby = adata.obs[groupby]
    if selections is not None:
        selections = set(selections)
    
    if ids is None:
        ids = adata.obs_names
    elif isinstance(ids, str):
        ids = adata.obs[ids]

    if compression is None:
        _, compression = get_file_format(suffix)

    return internal.export_fragments(
        adata, list(ids), list(groupby), out_dir, prefix, suffix, selections, 
        min_frag_length, max_frag_length, compression, compression_level,
    )

def export_coverage(
    adata: internal.AnnData | internal.AnnDataSet,
    groupby: str | list[str],
    selections: list[str] | None = None,
    bin_size: int = 10,
    blacklist: Path | None = None,
    normalization: Literal["RPKM", "CPM", "BPM"] | None = "RPKM",
    include_for_norm: list[str] | Path = None,
    exclude_for_norm: list[str] | Path = None,
    min_frag_length: int | None = None,
    max_frag_length: int | None = 2000,
    counting_strategy: Literal['fragment', 'insertion'] = 'fragment',
    smooth_base: int | None = None,
    out_dir: Path = "./",
    prefix: str = "",
    suffix: str = ".bw",
    output_format: Literal["bedgraph", "bigwig"] | None = None,
    compression: Literal["gzip", "zstandard"] | None = None,
    compression_level: int | None = None,
    tempdir: Path | None = None,
    n_jobs: int = 8,
) -> dict[str, str]:
    """Export grouped genome-wide coverage tracks.

    Use this function after importing fragments to write one bedGraph or bigWig
    coverage track per cell group. Coverage is counted in fixed-width genomic
    bins, optionally filtered by fragment length, smoothed, and normalized.
    Disable normalization with `normalization=None`.

    Anti-Patterns
    -------------
    - Do NOT pass an AnnData object without fragment metadata created by
      :func:`~snapatac2.pp.import_fragments`.
    - Do NOT use `include_for_norm` and `exclude_for_norm` as peak-calling
      filters; they only define which fragments contribute to normalization.
    - Do NOT rely on suffix inference for custom extensions; pass
      `output_format` and `compression` explicitly.

    .. image:: /_static/images/func+export_coverage.svg
        :align: center

    Parameters
    ----------
    adata : snapatac2._snapatac2.AnnData or snapatac2._snapatac2.AnnDataSet
        Annotated data object with `n_obs` cells and fragment metadata.
    groupby : str or list[str]
        Group assignment for each cell. If a string, values are read from
        `adata.obs[groupby]`. If a list, it must contain one group label per
        cell in observation order.
    selections : list[str] or None, default: None
        Group names to export. If None, export every group found in `groupby`.
    bin_size : int, default: 10
        Width, in bases, of each coverage bin.
    blacklist : pathlib.Path or None, default: None
        BED file of regions to exclude from coverage output.
    normalization : {"RPKM", "CPM", "BPM"} or None, default: "RPKM"
        Coverage normalization method. Use None to export raw counts. RPKM
        divides each bin by mapped reads in millions and bin length in kilobases;
        CPM divides by mapped reads in millions; BPM divides by the sum of all
        binned reads in millions.
    include_for_norm : list[str] or pathlib.Path, default: None
        Genomic intervals or BED file of intervals to include when computing the
        normalization denominator. If None, include all non-excluded fragments.
    exclude_for_norm : list[str] or pathlib.Path, default: None
        Genomic intervals or BED file of intervals to exclude when computing the
        normalization denominator. If a fragment overlaps both included and
        excluded intervals, it is excluded.
    min_frag_length : int or None, default: None
        Minimum fragment length to count. If None, do not apply a minimum.
    max_frag_length : int or None, default: 2000
        Maximum fragment length to count. If None, do not apply a maximum.
    counting_strategy : {"fragment", "insertion"}, default: "fragment"
        Counting mode. Use "fragment" to count overlapping fragments or
        "insertion" to count transposition insertion sites.
    smooth_base : int or None, default: None
        Width, in bases, of the smoothing window. If None, do not smooth.
    out_dir : pathlib.Path, default: "./"
        Directory where output files are written.
    prefix : str, default: ""
        Text prepended to each output filename.
    suffix : str, default: ".bw"
        Text appended to each output filename. Used to infer output format and
        compression when the corresponding arguments are None.
    output_format : {"bedgraph", "bigwig"} or None, default: None
        Coverage-track format. If None, infer it from `suffix`.
    compression : {"gzip", "zstandard"} or None, default: None
        Compression codec for compressed bedGraph output. If None, infer it from
        `suffix`.
    compression_level : int or None, default: None
        Compression level. Use 1-9 for gzip or 1-22 for zstandard. If None, use
        the backend default: 6 for gzip or 3 for zstandard.
    tempdir : pathlib.Path or None, default: None
        Directory for temporary files created during export. If None, use the
        system temporary directory.
    n_jobs : int, default: 8
        Number of worker threads. If `n_jobs <= 0`, use all available threads.

    Returns
    -------
    dict[str, str]
        Mapping from group name to output filename.

    See Also
    --------
    export_fragments

    Examples
    --------
    >>> import snapatac2 as snap
    >>> data = snap.read(snap.datasets.pbmc5k(type="annotated_h5ad"), backed='r')
    >>> snap.ex.export_coverage(
    ...     data,
    ...     groupby='cell_type',
    ...     selections=['Naive B'],
    ...     suffix='.bedgraph.zst',
    ... )
    {'Naive B': './Naive B.bedgraph.zst'}
    """
    if isinstance(groupby, str):
        groupby = adata.obs[groupby]
    if selections is not None:
        selections = set(selections)
    
    if output_format is None:
        output_format, inferred_compression = get_file_format(suffix)
        if output_format is None:
            raise ValueError("Output format cannot be inferred from suffix.")
        if compression is None:
            compression = inferred_compression

    n_jobs = None if n_jobs <= 0 else n_jobs
    return internal.export_coverage(
        adata, list(groupby), bin_size, out_dir, prefix, suffix, output_format, counting_strategy,
        selections, blacklist, normalization, include_for_norm, exclude_for_norm, min_frag_length,
        max_frag_length, smooth_base, compression, compression_level, tempdir, n_jobs,
    )

def pseudobulk_coverage(
    adata: internal.AnnData | internal.AnnDataSet,
    key: str = "pseudobulk",
    *,
    groupby: str | list[str] | None = None,
    blacklist: Path | None = None,
    out_dir: Path = "./",
    prefix: str = "",
    suffix: str = ".bw",
    compression: Literal["gzip", "zstandard"] | None = None,
    compression_level: int | None = None,
    tempdir: Path | None = None,
    n_jobs: int = 8,
) -> dict[str, Path]:
    """Store 1 bp insertion coverage for each pseudobulk replicate and group.

    Writes one track per replicate of :func:`snapatac2.tl.pseudobulk`, for peak
    calling and footprinting, and one per group, for browser tracks. Group
    tracks are separate because replicates are capped at `max_cells` and can
    overlap, so their union is neither all of the group's cells nor a clean
    sum.

    The tracks hold raw Tn5 insertion counts at 1 bp, both ends of a paired
    fragment and the 5' end of a single-end read, with no normalization and no
    fragment-length filter, so that a later step can normalize them as it needs.
    Use :func:`snapatac2.ex.export_coverage` instead to choose those settings.

    Replicates that share no cell are written in one pass over the fragments, so
    a run whose replicates come from different samples reads the fragments twice:
    once for the replicates and once for the groups.

    Anti-Patterns
    -------------
    - Do NOT add two replicate tracks together to get a group track. Replicates
      can share cells, and cells dropped by `max_cells` or `max_fragments` are
      in neither.
    - Do NOT normalize these tracks before calling peaks. MACS3 needs counts.

    Parameters
    ----------
    adata
        Annotated data object that :func:`snapatac2.tl.pseudobulk` has run on.
    key
        Key of `obsm` and `uns` holding the replicates.
    groupby
        Group of each cell, as a key of `adata.obs` or one label per cell, used
        for the group tracks. If None, a group track covers the union of that
        group's replicates, which leaves out the cells those replicates dropped.
        Pass the same value as :func:`snapatac2.tl.pseudobulk` to cover every
        cell of the group.
    blacklist
        BED file of regions to leave out.
    out_dir
        Directory the files are written to.
    prefix, suffix
        Added before and after each track's name. The suffix decides the format.
    compression
        Compression of the output files, inferred from `suffix` when None.
    compression_level
        Compression level.
    tempdir
        Directory for temporary files.
    n_jobs
        Number of threads. -1 or 0 uses all cores.

    Returns
    -------
    dict[str, pathlib.Path]
        Track file of each replicate and each group, by name. The replicate
        table in `uns[key]` gains a `coverage_file` column holding the same
        paths as text.

    Examples
    --------
    >>> import snapatac2 as snap
    >>> adata = snap.read(snap.datasets.pbmc5k(type="annotated_h5ad"), backed=None)
    >>> snap.tl.pseudobulk(adata, groupby="cell_type", sample_key=None)
    >>> files = snap.ex.pseudobulk_coverage(adata, out_dir="tracks")

    See Also
    --------
    :func:`snapatac2.tl.pseudobulk`
    :func:`snapatac2.ex.export_coverage`
    """
    import numpy as np
    import scipy.sparse as ss

    if key not in adata.obsm:
        raise KeyError(
            f"'{key}' is not in adata.obsm. Run `tl.pseudobulk` first, or pass "
            "the key it wrote."
        )
    table = adata.uns[key]
    names = [str(x) for x in table["replicate"]]
    groups = [str(x) for x in table["group"]]

    membership = ss.csc_matrix(adata.obsm[key])
    if membership.shape[1] != len(names):
        raise ValueError(
            f"adata.obsm['{key}'] has {membership.shape[1]} replicates but "
            f"adata.uns['{key}'] has {len(names)} rows"
        )
    members = [
        membership.indices[membership.indptr[j] : membership.indptr[j + 1]]
        for j in range(len(names))
    ]

    settings = dict(
        bin_size=1,
        normalization=None,
        counting_strategy="insertion",
        min_frag_length=None,
        max_frag_length=None,
        blacklist=blacklist,
        out_dir=out_dir,
        prefix=prefix,
        suffix=suffix,
        compression=compression,
        compression_level=compression_level,
        tempdir=tempdir,
        n_jobs=n_jobs,
    )

    # Replicates that share no cell can be written in one pass, because then
    # each cell carries at most one label.
    batches: list[tuple[np.ndarray, list[int]]] = []
    for j, cells in enumerate(members):
        for taken, columns in batches:
            if not taken[cells].any():
                taken[cells] = True
                columns.append(j)
                break
        else:
            taken = np.zeros(adata.n_obs, dtype=bool)
            taken[cells] = True
            batches.append((taken, [j]))

    files: dict[str, str] = {}
    for _, columns in batches:
        labels = np.full(adata.n_obs, "", dtype=object)
        for j in columns:
            labels[members[j]] = names[j]
        files.update(
            export_coverage(
                adata,
                groupby=list(labels),
                selections=[names[j] for j in columns],
                **settings,
            )
        )

    if groupby is None:
        labels = np.full(adata.n_obs, "", dtype=object)
        for j, group in enumerate(groups):
            labels[members[j]] = group
    else:
        if isinstance(groupby, str):
            groupby = adata.obs[groupby]
        labels = np.asarray(groupby, dtype=object)
        if labels.size != adata.n_obs:
            raise ValueError(
                f"groupby has {labels.size} labels but adata has {adata.n_obs} cells"
            )
    files.update(
        export_coverage(
            adata,
            groupby=list(labels),
            selections=sorted(set(groups)),
            **settings,
        )
    )

    # `export_coverage` hands back Path objects; the table stores their text.
    paths = [str(files.get(name, "")) for name in names]
    if hasattr(table, "with_columns"):  # polars
        import polars
        adata.uns[key] = table.with_columns(
            polars.Series("coverage_file", paths, dtype=polars.Utf8)
        )
    else:  # pandas
        table = table.copy()
        table["coverage_file"] = paths
        adata.uns[key] = table
    return files
