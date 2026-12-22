from __future__ import annotations

from scipy.sparse import vstack
import logging
import numpy as np
import scipy.sparse as ss

import snapatac2._snapatac2 as internal
from snapatac2._utils import is_anndata

def smooth(
    adata: internal.AnnData | internal.AnnDataSet | ss.spmatrix,
    distances: str | ss.spmatrix | None = None,
    inplace: bool = True,
) -> np.ndarray | None:
    """
    Smooth cell-by-feature values over a nearest-neighbor graph.

    Use this function to diffuse `.X` values through the cell graph stored in
    `adata.obsp`, or through a sparse distance matrix passed directly.

    Anti-Patterns
    -------------
    - Do NOT run this before constructing a neighbor graph when `distances` is a
      string key.
    - Do NOT expect embeddings to be written; smoothing updates `.X` when
      `inplace=True`.

    Parameters
    ----------
    adata : AnnData | AnnDataSet | scipy.sparse.spmatrix
        Annotated data object whose `.X` matrix is smoothed, or a sparse matrix
        to smooth when `inplace=False`.
    distances : str | scipy.sparse.spmatrix | None
        Neighbor distance graph. If None, use `adata.obsp["distances"]`. If a
        string, use `adata.obsp[distances]`.
    inplace : bool
        If True, store the smoothed matrix in `adata.X`; if False, return it.

    Returns
    -------
    np.ndarray | scipy.sparse.spmatrix | None
        If `inplace=True`, updates `adata.X` and returns None. If
        `inplace=False`, returns the smoothed matrix.

    Examples
    --------
    >>> import snapatac2 as snap
    >>> adata = snap.datasets.pbmc5k(type="annotated_h5ad")
    >>> snap.pp.knn(adata, use_rep="X_spectral")
    >>> snap.tl.smooth(adata)
    >>> adata.X.shape == (adata.n_obs, adata.n_vars)
    True
    """
 
    if distances is None: distances = "distances"
    if isinstance(distances, str): distances = adata.obsp[distances]
    data = adata.X[:] if is_anndata(adata) else adata
    # The operator is row-stochastic over cells, so it multiplies from the left:
    # each cell becomes the weighted average of its neighbours' values.
    data = make_diffuse_operator(distances) @ data
    if inplace:
        adata.X = data
    else:
        return data

def make_diffuse_operator(knn_d, t = 3, ka: int | None = None):
    """Create a diffusion operator from a nearest-neighbor distance matrix.

    Use this helper to convert a KNN distance graph into a Markov matrix and
    raise it to `t` diffusion steps before smoothing feature values.

    Parameters
    ----------
    knn_d
        Sparse nearest-neighbor distance matrix, cells by cells.
    t
        Number of diffusion steps.
    ka
        Rank of the neighbor whose distance sets each cell's kernel width. If
        None, use a third of the cell's stored neighbors, at least one.

    Returns
    -------
    scipy.sparse.spmatrix
        Row-stochastic diffusion operator.
    """
    return make_markov_matrix(knn_d, ka=ka)**t

def make_markov_matrix(knn_d, ka: int | None = None):
    """
    Turn a (knn) distance matrix into a markov matrix.

    Each cell gets its own kernel width, the distance to its `ka`-th nearest
    neighbor, so that the kernel follows the local density.

    Parameters
    ----------
    knn_d
        Sparse nearest-neighbor distance matrix, cells by cells. Distances of a
        cell to itself are not expected to be stored; `pp.knn` does not store
        them.
    ka
        Rank of the neighbor whose distance sets the kernel width. If None, use
        a third of the cell's stored neighbors, at least one. A cell with fewer
        stored neighbors than `ka` uses its farthest one.

    Returns
    -------
    scipy.sparse.csr_matrix
        Row-stochastic matrix, so it multiplies feature values from the left.
    """
    if ka is not None and ka < 1:
        raise ValueError(f"ka must be at least 1, got {ka}")
    knn_d = knn_d.tocsr()
    rows = []
    n_degenerate = 0
    for i in range(knn_d.shape[0]):
        row = knn_d.getrow(i)
        if row.nnz == 0:
            raise ValueError(
                f"cell {i} has no neighbors in the distance graph. Build the "
                "graph again with `pp.knn` or drop isolated cells before "
                "smoothing."
            )
        # local nearest neighbor for estimating local density. A third of the
        # neighbors as before, but never zero: at zero the index below wrapped
        # round to the farthest neighbor, the opposite of a local width.
        k = max(1, row.nnz // 3) if ka is None else min(ka, row.nnz)
        # set sigma for each cell i to the distance to its kath nearest neighbor
        sigma = np.sort(row.data)[k - 1]
        if sigma == 0:
            # `k` or more neighbors sit exactly on this cell, which happens
            # when cells share an embedding. Dividing by zero makes those same
            # neighbors nan, and `t` diffusion steps carry each nan `t` hops
            # out, so fall back to the nearest neighbor that is not on top of
            # it.
            apart = row.data[row.data > 0]
            if apart.size == 0:
                # Every stored neighbor is at distance 0, so no distance is
                # left to weight by and equal weights are all that remain.
                row.data = np.ones_like(row.data)
                rows.append(row)
                n_degenerate += 1
                continue
            sigma = apart.min()
        # apply guassian kernel to get the affinity matrix
        row.data = np.exp(-np.square(row.data / sigma))
        rows.append(row)
    if n_degenerate:
        logging.warning(
            "%d cells have every neighbor at distance 0 and were given equal "
            "weights. Check the embedding for duplicated cells.", n_degenerate,
        )
    affinity = vstack(rows, format="csr")

    # symmetrize the affinity matrix
    affinity += affinity.T
    # make stochastic matrix
    s = np.ravel(affinity.sum(axis=1))
    for i in range(affinity.shape[0]):
        affinity.data[affinity.indptr[i] : affinity.indptr[i+1]] /= s[i]
    return affinity
