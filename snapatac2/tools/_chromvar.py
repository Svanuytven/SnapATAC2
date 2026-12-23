"""chromVAR deviations of motifs or region sets, after ArchR's `addDeviationsMatrix`."""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Literal, Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData

import snapatac2._snapatac2 as internal
from snapatac2.tools._diff import _p_adjust_bh

__all__ = ["background_peaks", "chromvar", "variable_motifs"]

# Rows of `adata.X` read at once to sum each peak's counts.
_CHUNK = 2000

_REGION = re.compile(r"^(.+):(\d+)-(\d+)$")


def background_peaks(
    adata: internal.AnnData | internal.AnnDataSet | AnnData,
    gc: AnnData | Sequence[float],
    *,
    n_iterations: int = 50,
    method: Literal["chromvar", "archr"] = "chromvar",
    w: float = 0.1,
    bin_size: int = 50,
    seed: int = 0,
    key_added: str = "background_peaks",
    inplace: bool = True,
) -> np.ndarray | None:
    """
    Pick background peaks for each peak, alike in accessibility and GC.

    To run :func:`chromvar`, run this first on the same cell by peak count
    matrix. It is ArchR's `addBgdPeaks` (`R/MatrixDeviations.R`, line 714).
    Each peak gets `n_iterations` background peaks that are about as
    accessible across all cells and as GC-rich as itself, so that a motif's
    deviation can be corrected for the bias these two cause. The result also
    serves as the `background` of :func:`region_enrichment`.

    Peak totals are read from `adata.X` in chunks, so a backed AnnData or an
    AnnDataSet is never loaded whole.

    Anti-Patterns
    -------------
    - Do NOT pass a matrix of normalized values: the totals rank peaks by their
      raw counts.
    - Do NOT reorder or subset the peaks of `adata` after this step: the
      background holds row numbers of `adata.var`.
    - Do NOT expect ArchR's exact draws for the same seed. The method and its
      probabilities are chromVAR's, but R's random numbers are not reproduced.

    Parameters
    ----------
    adata
        Annotated data object with a cell by peak count matrix in `.X`, such as
        the output of :func:`~snapatac2.pp.make_peak_matrix`. Peak names must be
        `chrom:start-end`.
    gc
        The result of :func:`match_motifs` on these peaks, whose `obs["gc"]` is
        each peak's GC share, matched to `adata` by peak name; or one GC value
        per peak, in the order of `adata.var`.
    n_iterations
        Background peaks drawn for each peak.
    method
        `"chromvar"`, chromVAR's sampling, ArchR's default: each peak's
        log10(total count + 1) and GC are whitened, a `bin_size` by `bin_size`
        grid is laid over them, and a peak in bin `a` draws peak `k` with
        probability proportional to N(d(a, bin(k)); 0, `w`) / (peaks in
        bin(k)), with replacement, so a peak can draw itself. It needs peaks of
        one width, as ArchR does. `"archr"`, ArchR's `.ArchRBdgPeaks` (line
        1037): each peak's count + 1, GC and width are turned into quantiles and
        it takes its `n_iterations` nearest other peaks, in a random order. Use
        it for peaks of different widths.
    w
        Width of chromVAR's normal kernel, in whitened units. `"chromvar"`
        only.
    bin_size
        Grid points on each axis. `"chromvar"` only.
    seed
        Seed of the draws, a whole number from 0. Each bin (`"chromvar"`) or
        peak (`"archr"`) draws from its own stream, so the same seed gives the
        same background on any machine with any number of threads.
    key_added
        Key of `adata.varm` to store the result in, with the settings in
        `adata.uns[key_added]`.
    inplace
        Store the result in `adata`. With False, return it and leave `adata`
        unchanged.

    Returns
    -------
    np.ndarray | None
        Peaks by `n_iterations` 0-based row numbers of `adata.var`, int64.
        Returned with `inplace=False`; otherwise stored in
        `adata.varm[key_added]`, and None is returned.

    Raises
    ------
    KeyError
        If `gc` is an AnnData without `obs["gc"]`.
    ValueError
        If an argument is out of range, a peak has no GC value, peak names are
        not `chrom:start-end`, `"chromvar"` meets peaks of different widths or
        counts and GC it cannot whiten, or `"archr"` has no more peaks than
        `n_iterations`.

    Differences from ArchR
    ----------------------
    - `seed` is used. ArchR's `.computeBgdPeaks` calls `set.seed(1)` (line 926)
      whatever seed it is given.
    - No silent change of method. When chromVAR's method fails, ArchR falls
      back to its own and only prints a message (lines 987-989); here it raises
      an error that names `method="archr"`.
    - `"archr"` breaks ties among neighbours at the same distance at random,
      where ArchR keeps the ones its search finds first. As in ArchR, a peak is
      never its own background with `"archr"`.

    See Also
    --------
    chromvar : Deviations of motifs or region sets, using this background.
    match_motifs : The motif matches and GC of peaks.
    region_enrichment : Enrichment of peak sets, which takes this background.

    Examples
    --------
    >>> import snapatac2 as snap
    >>> adata = snap.read(snap.datasets.pbmc5k(type="annotated_h5ad"), backed=None)
    >>> peaks = snap.tl.macs3(adata, groupby="cell_type", inplace=False)
    >>> merged = snap.tl.merge_peaks(peaks, snap.genome.hg38)
    >>> peak_mat = snap.pp.make_peak_matrix(adata, use_rep=merged["Peaks"], counting_strategy="insertion")
    >>> hits = snap.tl.match_motifs(peak_mat.var_names, snap.datasets.chromvar_motifs("human"), snap.genome.hg38)
    >>> snap.tl.background_peaks(peak_mat, hits, seed=0)
    >>> peak_mat.varm["background_peaks"].shape == (peak_mat.n_vars, 50)
    True
    """
    if method not in ("chromvar", "archr"):
        raise ValueError(f'method must be "chromvar" or "archr", not {method!r}')
    n_iterations = _whole(n_iterations, "n_iterations", 1)
    seed = _whole(seed, "seed", 0)
    if seed >= 2**63:
        raise ValueError("seed must be below 2**63")
    names = [str(v) for v in adata.var_names]
    if len(names) < 2:
        raise ValueError("adata needs at least two peaks")
    widths = _widths(names)
    gc_values = _gc_values(gc, names)
    totals = _peak_totals(adata, _CHUNK)
    params = {"method": method, "n_iterations": n_iterations, "seed": seed}
    if method == "chromvar":
        if not (np.isfinite(w) and w > 0):
            raise ValueError(f"w must be positive, not {w}")
        bin_size = _whole(bin_size, "bin_size", 2)
        if np.unique(widths).size > 1:
            raise ValueError(
                "chromVAR's method needs peaks of one width, as ArchR requires "
                f"(R/MatrixDeviations.R, line 959); these are {int(widths.min())} to "
                f'{int(widths.max())} bp wide. Use method="archr".'
            )
        result = internal.chromvar_background(
            totals.tolist(), gc_values.tolist(), n_iterations, float(w), bin_size, seed,
            _available_threads(),
        )
        params.update({"w": float(w), "bin_size": bin_size})
    else:
        if len(names) <= n_iterations:
            raise ValueError(
                f"ArchR's method needs more peaks ({len(names)}) than n_iterations "
                f"({n_iterations})"
            )
        result = internal.archr_background(
            totals.tolist(), gc_values.tolist(), widths.tolist(), n_iterations, seed,
            _available_threads(),
        )
    result = np.asarray(result, dtype=np.int64)
    if not inplace:
        return result
    adata.varm[key_added] = result
    adata.uns[key_added] = params
    return None


def chromvar(
    adata: internal.AnnData | internal.AnnDataSet | AnnData,
    annotations: AnnData,
    *,
    background: str | np.ndarray = "background_peaks",
    file: Path | None = None,
    chunk_size: int = 2000,
    n_jobs: int = 8,
) -> AnnData | internal.AnnData:
    """
    Compute each cell's chromVAR deviation and z-score for each motif or region set.

    To see which motifs' peaks are more or less accessible in a cell than
    expected, run :func:`background_peaks`, then this, on a cell by peak count
    matrix, and rank the motifs with :func:`variable_motifs`. It is ArchR's
    `addDeviationsMatrix` (`R/MatrixDeviations.R`, line 44), the method of
    chromVAR [Schep17]_. For a cell with N counts in peaks and a motif whose
    peaks are P, with e each peak's share of all counts:

    - expected = N x the sum of e over P; deviation = (observed - expected) /
      expected, observed being the cell's counts in P;
    - the same for each of the k background sets, where each peak of P is
      replaced by its background peak of that iteration;
    - corrected deviation = deviation - mean(background deviations);
    - z = corrected deviation / sd(background deviations), sd over k - 1.

    The count matrix is read in chunks of `chunk_size` cells, computed in
    parallel in Rust, and never held whole; with `file` the result is written
    a chunk at a time as well.

    Anti-Patterns
    -------------
    - Do NOT pass normalized or binarized values: the method compares counts
      with their expectation. For ArchR's numbers, count insertions
      (`make_peak_matrix(counting_strategy="insertion")`); ArchR's peak matrix
      also caps each count at 4 (`addPeakMatrix(ceiling = 4)`).
    - Do NOT compare z-scores computed with different backgrounds or peak
      sets: both define the expectation.
    - Do NOT drop the NaN values as if they were zero: they mark cells with too
      few expected counts for a z-score.

    Parameters
    ----------
    adata
        Annotated data object with a cell by peak count matrix in `.X`, the one
        :func:`background_peaks` was run on.
    annotations
        The result of :func:`match_motifs` or :func:`match_regions`: peaks by
        motifs or region sets, matched to `adata` by peak name. Peaks it holds
        beyond `adata`'s are ignored.
    background
        Key of `adata.varm` holding the result of :func:`background_peaks`, or
        that array itself: peaks by iterations, 0-based rows of `adata.var`.
    file
        Write the result to this h5ad file, a chunk of cells at a time, and
        return it as a backed AnnData. Default: an in-memory AnnData.
    chunk_size
        Cells read and computed at once. It does not change the result.
    n_jobs
        Threads. `n_jobs <= 0` uses every available thread. It does not change
        the result.

    Returns
    -------
    AnnData | internal.AnnData
        Cells by motifs (or region sets), with `obs` from `adata` and
        `var_names` the ids of `annotations`:

        - `X`: z-scores, float32 (computed in float64);
        - `layers["deviations"]`: bias-corrected deviations, float32;
        - `var["name"]` (where `annotations` has names), `var["n_peaks"]`, the
          motif's peaks in `adata`, `var["fraction_matches"]`, that number over
          all peaks, and `var["fraction_background_overlap"]`, chromVAR's share
          of the background draws that are themselves peaks of the motif;
        - `uns["chromvar"]`: the settings.

        Both values are NaN where the expected count is below 1, which includes
        every cell of a motif without peaks, and where all background
        deviations are equal, so that z would be infinite.

    Raises
    ------
    KeyError
        If `background` is not a key of `adata.varm`.
    ValueError
        If a peak of `adata` is not in `annotations`, the background does not
        fit the peaks, `adata.X` has no counts or a negative value, or an
        argument is out of range.

    Differences from ArchR
    ----------------------
    - Values are left out where the expected count is below 1, as chromVAR's
      `computeDeviations` does (`threshold = 1`). ArchR's default
      (`version = 2`) keeps them and only turns NaN into NA (lines 620-621);
      its `version = 1` leaves out only an expected count of 0 (line 495).
    - Where all background deviations are equal, ArchR and chromVAR give an
      infinite z, which breaks the variability; here both values are NaN.
    - One AnnData for all cells. ArchR writes a `MotifMatrix` into each
      sample's Arrow file.
    - ArchR's `binarize`, off by default there, is not ported.

    See Also
    --------
    background_peaks : The background this needs.
    variable_motifs : Rank the motifs by the variability of their z-scores.
    match_motifs : Which peaks hold each motif.
    match_regions : Which peaks overlap each region set, such as ChIP-seq peaks.

    Examples
    --------
    >>> import snapatac2 as snap
    >>> adata = snap.read(snap.datasets.pbmc5k(type="annotated_h5ad"), backed=None)
    >>> peaks = snap.tl.macs3(adata, groupby="cell_type", inplace=False)
    >>> merged = snap.tl.merge_peaks(peaks, snap.genome.hg38)
    >>> peak_mat = snap.pp.make_peak_matrix(adata, use_rep=merged["Peaks"], counting_strategy="insertion")
    >>> hits = snap.tl.match_motifs(peak_mat.var_names, snap.datasets.chromvar_motifs("human"), snap.genome.hg38)
    >>> snap.tl.background_peaks(peak_mat, hits, seed=0)
    >>> dev = snap.tl.chromvar(peak_mat, hits)
    >>> dev.shape == (peak_mat.n_obs, hits.n_vars)
    True
    >>> top = snap.tl.variable_motifs(dev)
    """
    if not isinstance(annotations, AnnData) or annotations.isbacked:
        raise TypeError(
            "annotations must be the in-memory AnnData of tl.match_motifs or "
            "tl.match_regions"
        )
    chunk_size = _whole(chunk_size, "chunk_size", 1)
    n_jobs = int(n_jobs) if int(n_jobs) > 0 else _available_threads()
    names = [str(v) for v in adata.var_names]
    n_peaks = len(names)
    if n_peaks == 0 or adata.n_obs == 0:
        raise ValueError("adata has no cells or no peaks")
    rows = pd.Index([str(v) for v in annotations.obs_names]).get_indexer(names)
    missing = [names[i] for i in np.flatnonzero(rows < 0)]
    if missing:
        raise ValueError(
            f"{len(missing)} peak(s) of adata are not rows of annotations, such as "
            f"{missing[:3]}. Run snap.tl.match_motifs (or match_regions) on adata.var_names."
        )
    ids = [str(v) for v in annotations.var_names]
    if not ids:
        raise ValueError("annotations has no motifs or region sets")
    matches = sp.csr_matrix(annotations.X)[rows]
    matches.eliminate_zeros()
    bgd, bgd_name = _background(adata, background, n_peaks)
    totals = _peak_totals(adata, chunk_size)
    total = totals.sum()
    if not total > 0:
        raise ValueError("adata.X has no counts")

    kernel = internal.ChromVarKernel(
        np.ascontiguousarray(matches.indptr, dtype=np.int64),
        np.ascontiguousarray(matches.indices, dtype=np.int64),
        len(ids),
        np.ascontiguousarray(bgd, dtype=np.int64),
        np.ascontiguousarray(totals / total, dtype=np.float64),
        n_jobs,
    )
    n_matched = np.asarray(kernel.n_peaks(), dtype=np.int64)
    var = pd.DataFrame(index=pd.Index(ids, dtype=str))
    if "name" in annotations.var.columns:
        var["name"] = [str(v) for v in annotations.var["name"].tolist()]
    var["n_peaks"] = n_matched
    var["fraction_matches"] = n_matched / n_peaks
    var["fraction_background_overlap"] = np.asarray(kernel.background_overlap(), dtype=np.float64)
    uns = {
        "chromvar": {
            "background": bgd_name,
            "n_iterations": int(bgd.shape[1]),
            "threshold": 1.0,
        }
    }
    obs = _obs_frame(adata)
    n_cells, n_motifs = adata.n_obs, len(ids)

    if file is None:
        z = np.empty((n_cells, n_motifs), dtype=np.float32)
        dev = np.empty((n_cells, n_motifs), dtype=np.float32)
        for chunk, start, end in adata.chunked_X(chunk_size):
            z[start:end], dev[start:end] = _compute(kernel, chunk)
        return AnnData(X=z, obs=obs, var=var, layers={"deviations": dev}, uns=uns)

    import h5py

    file = Path(file)
    AnnData(obs=obs, var=var, uns=uns).write_h5ad(file)
    with h5py.File(file, "r+") as f:
        if "layers" not in f:
            layers = f.create_group("layers")
            layers.attrs["encoding-type"] = "dict"
            layers.attrs["encoding-version"] = "0.1.0"
        out = {}
        for key in ("X", "layers/deviations"):
            if key in f:
                del f[key]
            out[key] = f.create_dataset(
                key, shape=(n_cells, n_motifs), dtype="float32",
                chunks=(min(chunk_size, n_cells), n_motifs),
            )
            out[key].attrs["encoding-type"] = "array"
            out[key].attrs["encoding-version"] = "0.2.0"
        for chunk, start, end in adata.chunked_X(chunk_size):
            out["X"][start:end], out["layers/deviations"][start:end] = _compute(kernel, chunk)
    return internal.read(str(file), backed="r+")


def variable_motifs(deviations: internal.AnnData | AnnData) -> pd.DataFrame:
    """
    Rank motifs by how much their chromVAR z-scores vary across cells.

    To find the motifs whose accessibility differs most between cells, pass the
    result of :func:`chromvar`. This is chromVAR's `computeVariability`, and
    ranks motifs as ArchR's `getVarDeviations` (`R/MatrixDeviations.R`, line
    658) does, by the variance of z (`combinedVars`, line 666). The z-scores are
    read in chunks.

    Anti-Patterns
    -------------
    - Do NOT read `p_value` as evidence of a difference between groups of
      cells: it tests whether a motif's z-scores vary more than the standard
      normal they would follow by chance.
    - Do NOT pass `layers["deviations"]`: the ranking uses the z-scores in `X`.

    Parameters
    ----------
    deviations
        The result of :func:`chromvar`, cells by motifs with z-scores in `.X`;
        in-memory or backed.

    Returns
    -------
    pd.DataFrame
        One row per motif, indexed by motif id and sorted by `rank`:

        - `name`: the motif's name, from `deviations.var["name"]` where present;
        - `variability`: the standard deviation of z over the cells with a value,
          n - 1 in the denominator; its square is ArchR's `combinedVars`;
        - `mean`: the mean of z over those cells, ArchR's `combinedMeans`;
        - `p_value`: chromVAR's chi-squared test that z has unit variance,
          `chi2.sf((n - 1) variability^2, n - 1)`, n the cells with a value;
        - `p_value_adj`: Benjamini-Hochberg over the motifs with a p-value;
        - `rank`: 1 for the most variable motif. Motifs with fewer than two
          values come last, with NaN statistics.

    Raises
    ------
    ValueError
        If `deviations` has no motifs.

    Differences from chromVAR
    -------------------------
    - n counts the cells with a z for that motif. chromVAR's test takes its
      degrees of freedom from all cells, even where z is missing.
    - chromVAR's bootstrap interval (1,000 resamples) is not ported; ArchR has
      none either.

    See Also
    --------
    chromvar : The deviations and z-scores this ranks.

    Examples
    --------
    >>> import snapatac2 as snap
    >>> adata = snap.read(snap.datasets.pbmc5k(type="annotated_h5ad"), backed=None)
    >>> peaks = snap.tl.macs3(adata, groupby="cell_type", inplace=False)
    >>> merged = snap.tl.merge_peaks(peaks, snap.genome.hg38)
    >>> peak_mat = snap.pp.make_peak_matrix(adata, use_rep=merged["Peaks"], counting_strategy="insertion")
    >>> hits = snap.tl.match_motifs(peak_mat.var_names, snap.datasets.chromvar_motifs("human"), snap.genome.hg38)
    >>> snap.tl.background_peaks(peak_mat, hits, seed=0)
    >>> top = snap.tl.variable_motifs(snap.tl.chromvar(peak_mat, hits))
    >>> list(top.columns)
    ['name', 'variability', 'mean', 'p_value', 'p_value_adj', 'rank']
    """
    from scipy.stats import chi2

    ids = [str(v) for v in deviations.var_names]
    if not ids:
        raise ValueError("deviations has no motifs")
    m = len(ids)
    # Chan et al.'s pairwise update of count, mean and squared deviations,
    # chunk by chunk, in float64.
    count = np.zeros(m)
    mean = np.zeros(m)
    m2 = np.zeros(m)
    for chunk, _, _ in deviations.chunked_X(_CHUNK):
        x = chunk.toarray() if sp.issparse(chunk) else np.asarray(chunk)
        x = x.astype(np.float64, copy=False)
        valid = ~np.isnan(x)
        n_b = valid.sum(axis=0).astype(np.float64)
        sum_b = np.where(valid, x, 0.0).sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean_b = np.where(n_b > 0, sum_b / n_b, 0.0)
        m2_b = np.where(valid, (x - mean_b) ** 2, 0.0).sum(axis=0)
        n = count + n_b
        with np.errstate(invalid="ignore", divide="ignore"):
            delta = mean_b - mean
            mean = np.where(n > 0, mean + delta * n_b / np.where(n > 0, n, 1), 0.0)
            m2 = m2 + m2_b + np.where(n > 0, delta**2 * count * n_b / np.where(n > 0, n, 1), 0.0)
        count = n

    ok = count >= 2
    variance = np.full(m, np.nan)
    variance[ok] = m2[ok] / (count[ok] - 1)
    variability = np.sqrt(variance)
    p_value = np.full(m, np.nan)
    p_value[ok] = chi2.sf((count[ok] - 1) * variance[ok], count[ok] - 1)
    p_adj = np.full(m, np.nan)
    tested = ~np.isnan(p_value)
    if tested.any():
        p_adj[tested] = _p_adjust_bh(p_value[tested])
    means = np.where(count > 0, mean, np.nan)

    if "name" in deviations.var:
        names = [str(v) for v in np.asarray(deviations.var["name"])]
    else:
        names = ids
    order = np.argsort(-np.where(ok, variance, -np.inf), kind="stable")
    rank = np.empty(m, dtype=np.int64)
    rank[order] = np.arange(1, m + 1)
    table = pd.DataFrame(
        {
            "name": names,
            "variability": variability,
            "mean": means,
            "p_value": p_value,
            "p_value_adj": p_adj,
            "rank": rank,
        },
        index=pd.Index(ids, dtype=str),
    )
    return table.iloc[order]


def _compute(kernel, chunk) -> tuple[np.ndarray, np.ndarray]:
    csr = sp.csr_matrix(chunk)
    return kernel.compute(
        np.ascontiguousarray(csr.indptr, dtype=np.int64),
        np.ascontiguousarray(csr.indices, dtype=np.int64),
        np.ascontiguousarray(csr.data, dtype=np.float64),
    )


def _background(adata, background, n_peaks: int) -> tuple[np.ndarray, str]:
    if isinstance(background, str):
        if background not in adata.varm:
            raise KeyError(
                f"adata.varm has no {background!r}. Run snap.tl.background_peaks(adata, "
                "hits) first, or pass the background array."
            )
        bgd, name = np.asarray(adata.varm[background]), background
    else:
        bgd, name = np.asarray(background), "array"
    if bgd.ndim != 2 or bgd.shape[0] != n_peaks or bgd.shape[1] < 2:
        raise ValueError(
            f"the background must be peaks by iterations, ({n_peaks}, k) with k >= 2, "
            f"not {bgd.shape}"
        )
    if not np.issubdtype(bgd.dtype, np.integer):
        raise ValueError("the background must hold integer row numbers of adata.var")
    if bgd.min() < 0 or bgd.max() >= n_peaks:
        raise ValueError(f"background row numbers must lie in [0, {n_peaks})")
    return bgd, name


def _peak_totals(adata, chunk_size: int) -> np.ndarray:
    """Sum of each column of `adata.X`, read in chunks of rows."""
    if isinstance(adata, AnnData) and adata.X is None:
        raise ValueError("adata.X is empty: pass a cell by peak count matrix")
    totals = np.zeros(adata.n_vars)
    for chunk, _, _ in adata.chunked_X(chunk_size):
        totals += np.asarray(chunk.sum(axis=0), dtype=np.float64).ravel()
    return totals


def _gc_values(gc, names: list[str]) -> np.ndarray:
    if isinstance(gc, AnnData):
        if "gc" not in gc.obs:
            raise KeyError(
                "gc has no obs['gc']: pass the result of snap.tl.match_motifs on these "
                "peaks, or one GC value per peak"
            )
        index = pd.Index([str(v) for v in gc.obs_names])
        if not index.is_unique:
            raise ValueError("gc repeats peak names")
        rows = index.get_indexer(names)
        missing = [names[i] for i in np.flatnonzero(rows < 0)]
        if missing:
            raise ValueError(
                f"{len(missing)} peak(s) of adata have no GC in gc, such as {missing[:3]}"
            )
        values = np.asarray(gc.obs["gc"], dtype=np.float64)[rows]
    else:
        values = np.asarray(gc, dtype=np.float64)
        if values.shape != (len(names),):
            raise ValueError(f"gc needs one value per peak ({len(names)}), not shape {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("gc has missing values")
    return values


def _widths(names: list[str]) -> np.ndarray:
    widths = np.empty(len(names))
    for i, name in enumerate(names):
        found = _REGION.match(name)
        if found is None:
            raise ValueError(f"peak names must be 'chrom:start-end', not {name!r}")
        widths[i] = int(found.group(3)) - int(found.group(2))
    return widths


def _obs_frame(adata) -> pd.DataFrame:
    """`adata.obs` as a pandas DataFrame indexed by cell, for any backend."""
    index = pd.Index([str(v) for v in adata.obs_names])
    if isinstance(adata, AnnData):
        obs = adata.obs.copy()
    else:
        obs = adata.obs[:]
        obs = obs.to_pandas() if hasattr(obs, "to_pandas") else pd.DataFrame(obs)
    if obs.shape[1] == 0 or len(obs) != len(index):
        return pd.DataFrame(index=index)
    obs.index = index
    return obs


def _whole(value, name: str, least: int) -> int:
    if isinstance(value, bool) or int(value) != value or value < least:
        raise ValueError(f"{name} must be a whole number of at least {least}, not {value!r}")
    return int(value)


def _available_threads() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1
