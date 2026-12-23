"""tl.background_peaks, tl.chromvar and tl.variable_motifs (checklist item 7), checked
against ArchR 1.0.3 and the chromVAR package 1.32.0 on PBSmall.

The reference files are in tests/data/archr_reference/: ArchR's peak matrix, motif matches,
background peaks, deviations, z-scores and variability from 02_archr_reference.R, and
chromVAR's bins, sampler draws, ArchR's own neighbour method and chromVAR's variability from
05_chromvar.R. R's random draws cannot be reproduced, so the deviations are computed from
ArchR's own background, and the background methods are checked by their bins, their draw
probabilities and their neighbour distances.
"""
from __future__ import annotations

from pathlib import Path

import anndata
import numpy as np
import pandas as pd
import pytest
import scipy.io
import scipy.sparse as sp
from anndata import AnnData
from scipy.stats import chi2, rankdata

import snapatac2 as snap
import snapatac2._snapatac2 as internal

REF = Path(__file__).parent / "data" / "archr_reference"
CV = REF / "chromvar"


@pytest.fixture(scope="module")
def ref():
    counts = sp.csr_matrix(scipy.io.mmread(REF / "peak_matrix" / "counts.mtx")).astype(np.float64)
    cells = pd.read_csv(REF / "peak_matrix" / "counts_cells.tsv", sep="\t")["cell"].astype(str).tolist()
    peaks = pd.read_csv(REF / "peak_matrix" / "counts_peaks.tsv", sep="\t").iloc[:, 0].astype(str).tolist()
    matches = sp.csr_matrix(scipy.io.mmread(REF / "motifs" / "matches.mtx")).astype(bool)
    match_peaks = pd.read_csv(REF / "motifs" / "matches_peaks.tsv", sep="\t")["peak"].astype(str).tolist()
    motifs = pd.read_csv(REF / "motifs" / "matches_motifs.tsv", sep="\t")["motif"].astype(str).tolist()
    bg = pd.read_csv(CV / "background_peaks.tsv", sep="\t", index_col=0)
    bias = pd.read_csv(CV / "peak_bias.tsv", sep="\t")
    assert peaks == match_peaks == bg.index.astype(str).tolist() == bias["peak"].astype(str).tolist()

    def by_cell(name):
        table = pd.read_csv(CV / name, sep="\t", index_col=0)
        table.index = table.index.astype(str)
        assert list(table.columns) == motifs
        return table.loc[cells].to_numpy(dtype=np.float64)

    adata = AnnData(X=counts, obs=pd.DataFrame(index=pd.Index(cells)), var=pd.DataFrame(index=pd.Index(peaks)))
    annotations = AnnData(
        X=matches,
        obs=pd.DataFrame({"gc": bias["gc"].to_numpy(dtype=float)}, index=pd.Index(peaks)),
        var=pd.DataFrame({"name": [m.rsplit("_", 1)[0] for m in motifs]}, index=pd.Index(motifs)),
    )
    return {
        "adata": adata,
        "annotations": annotations,
        "background": bg.to_numpy(dtype=np.int64),
        "bias": bias,
        "motifs": motifs,
        "archr_z": by_cell("z.tsv"),
        "archr_dev": by_cell("deviations.tsv"),
        "chromvar_z": by_cell("chromvar_package_z.tsv"),
        "chromvar_dev": by_cell("chromvar_package_deviations.tsv"),
    }


@pytest.fixture(scope="module")
def result(ref):
    return snap.tl.chromvar(ref["adata"], ref["annotations"], background=ref["background"])


def _expected_counts(ref) -> np.ndarray:
    """Cells by motifs: each cell's counts in peaks times its motif's share of all counts."""
    counts = ref["adata"].X
    totals = np.asarray(counts.sum(axis=0)).ravel()
    share = ref["annotations"].X.astype(np.float64).T @ (totals / totals.sum())
    return np.outer(np.asarray(counts.sum(axis=1)).ravel(), share)


# ---------------------------------------------------------------------------------------
# Deviations, from ArchR's own background
# ---------------------------------------------------------------------------------------

def test_deviations_equal_the_chromvar_packages(ref, result):
    """chromVAR's computeDeviations on the same counts, matches and background: every
    value, and every missing one, to float32 rounding."""
    for ours, theirs in [(result.X, ref["chromvar_z"]), (result.layers["deviations"], ref["chromvar_dev"])]:
        assert ours.dtype == np.float32
        np.testing.assert_array_equal(np.isnan(ours), np.isnan(theirs))
        np.testing.assert_allclose(ours, theirs, rtol=1e-6, atol=1e-7, equal_nan=True)
    assert np.isnan(ref["chromvar_z"]).sum() == 50


def test_deviations_equal_archrs_where_the_expected_count_is_at_least_one(ref, result):
    """ArchR's default keeps values where the expected count is below 1 (50 of 110,490
    here); chromVAR leaves them out, and so does the port. Everywhere else the values are
    ArchR's."""
    low = _expected_counts(ref) < 1
    assert low.sum() == 50
    np.testing.assert_array_equal(np.isnan(result.X), low)
    assert np.isfinite(ref["archr_z"][low]).all()
    for ours, theirs in [(result.X, ref["archr_z"]), (result.layers["deviations"], ref["archr_dev"])]:
        np.testing.assert_allclose(ours[~low], theirs[~low], rtol=1e-6, atol=1e-7)


def test_var_and_obs_describe_the_motifs_and_cells(ref, result):
    matches = ref["annotations"].X
    n_peaks = np.asarray(matches.sum(axis=0)).ravel()
    assert list(result.var_names) == ref["motifs"]
    assert list(result.obs_names) == list(ref["adata"].obs_names)
    np.testing.assert_array_equal(result.var["n_peaks"], n_peaks)
    np.testing.assert_allclose(result.var["fraction_matches"], n_peaks / matches.shape[0], rtol=1e-15)
    assert result.var["name"].tolist() == ref["annotations"].var["name"].tolist()
    # chromVAR's fractionBackgroundOverlap, counted directly.
    bg = ref["background"]
    member = matches.toarray()
    expected = np.array([
        member[bg[member[:, m]], m].sum() / (bg.shape[1] * member[:, m].sum()) if member[:, m].any() else np.nan
        for m in range(member.shape[1])
    ])
    np.testing.assert_allclose(result.var["fraction_background_overlap"], expected, rtol=1e-12)
    assert result.uns["chromvar"]["n_iterations"] == 50
    assert result.uns["chromvar"]["background"] == "array"


def test_chunk_size_and_threads_do_not_change_the_result(ref, result):
    other = snap.tl.chromvar(ref["adata"], ref["annotations"], background=ref["background"], chunk_size=7, n_jobs=1)
    np.testing.assert_array_equal(other.X, result.X)
    np.testing.assert_array_equal(other.layers["deviations"], result.layers["deviations"])


def test_extra_peaks_in_the_annotations_are_ignored(ref, result):
    """The annotations may cover more peaks than adata, in another order."""
    ann = ref["annotations"]
    extra = AnnData(
        X=sp.vstack([ann.X[::-1], ann.X[:3]]).tocsr(),
        obs=pd.DataFrame(index=pd.Index(list(ann.obs_names[::-1]) + ["chr1:1-2", "chr1:3-4", "chr1:5-6"])),
        var=ann.var.copy(),
    )
    other = snap.tl.chromvar(ref["adata"], extra, background=ref["background"])
    np.testing.assert_array_equal(other.X, result.X)


def _backed(adata, path):
    out = snap.AnnData(filename=str(path), X=sp.csr_matrix(adata.X))
    out.obs_names = list(adata.obs_names)
    out.var_names = list(adata.var_names)
    return out


def test_backed_anndata_and_dataset_give_the_same_result(ref, result, tmp_path):
    adata, ann = ref["adata"], ref["annotations"]
    expected_bg = snap.tl.background_peaks(adata, ann, seed=3, inplace=False)

    backed = _backed(adata, tmp_path / "backed.h5ad")
    snap.tl.background_peaks(backed, ann, seed=3)
    np.testing.assert_array_equal(backed.varm["background_peaks"], expected_bg)
    assert backed.uns["background_peaks"]["seed"] == 3
    backed.varm["background_peaks"] = ref["background"]
    out = snap.tl.chromvar(backed, ann)
    np.testing.assert_array_equal(out.X, result.X)
    assert out.uns["chromvar"]["background"] == "background_peaks"
    backed.close()

    half = adata.n_obs // 2
    for name, part in [("one", adata[:half]), ("two", adata[half:])]:
        _backed(part.copy(), tmp_path / f"{name}.h5ad").close()
    dataset = snap.AnnDataSet(
        adatas=[("one", str(tmp_path / "one.h5ad")), ("two", str(tmp_path / "two.h5ad"))],
        filename=str(tmp_path / "set.h5ads"),
    )
    assert list(dataset.obs_names) == list(adata.obs_names)
    snap.tl.background_peaks(dataset, ann, seed=3)
    np.testing.assert_array_equal(dataset.varm["background_peaks"], expected_bg)
    dataset.varm["background_peaks"] = ref["background"]
    out = snap.tl.chromvar(dataset, ann)
    np.testing.assert_array_equal(out.X, result.X)
    np.testing.assert_array_equal(out.layers["deviations"], result.layers["deviations"])
    dataset.close()


def test_a_file_is_written_chunk_by_chunk_and_reads_back(ref, result, tmp_path):
    path = tmp_path / "deviations.h5ad"
    out = snap.tl.chromvar(ref["adata"], ref["annotations"], background=ref["background"], file=path, chunk_size=50)
    assert out.isbacked
    np.testing.assert_array_equal(out.X[:], result.X)
    np.testing.assert_array_equal(out.layers["deviations"][:], result.layers["deviations"])
    assert list(out.var_names) == ref["motifs"] and list(out.obs_names) == list(ref["adata"].obs_names)
    pd.testing.assert_frame_equal(
        snap.tl.variable_motifs(out), snap.tl.variable_motifs(result), check_exact=True
    )
    out.close()
    plain = anndata.read_h5ad(path)
    np.testing.assert_array_equal(plain.X, result.X)
    np.testing.assert_array_equal(plain.var["n_peaks"], result.var["n_peaks"])


def test_missing_inputs_say_what_to_run(ref):
    adata, ann = ref["adata"], ref["annotations"]
    with pytest.raises(KeyError, match="background_peaks"):
        snap.tl.chromvar(adata.copy(), ann)
    with pytest.raises(ValueError, match="match_motifs"):
        snap.tl.chromvar(adata, ann[10:].copy(), background=ref["background"])
    with pytest.raises(ValueError, match="peaks by iterations"):
        snap.tl.chromvar(adata, ann, background=ref["background"][:, :1])
    with pytest.raises(ValueError, match="row numbers"):
        snap.tl.chromvar(adata, ann, background=ref["background"] + 5)
    negative = adata.copy()
    negative.X = negative.X.copy()
    negative.X.data[0] = -1
    with pytest.raises(ValueError, match="non-negative"):
        snap.tl.chromvar(negative, ann, background=ref["background"])


# ---------------------------------------------------------------------------------------
# Background peaks: chromVAR's method
# ---------------------------------------------------------------------------------------

def test_totals_and_gc_are_the_ones_archr_matched_on(ref):
    totals = np.asarray(ref["adata"].X.sum(axis=0)).ravel()
    np.testing.assert_array_equal(totals, ref["bias"]["n_insertions"].to_numpy(dtype=float))


def test_bins_equal_chromvars(ref):
    """chromVAR's whitening, grid and bins, captured from its own code on the input ArchR
    builds (with seed 1 that run reproduces ArchR's background exactly)."""
    bins = pd.read_csv(CV / "bins.tsv", sep="\t")
    grid = pd.read_csv(CV / "grid.tsv", sep="\t")
    coords, our_grid, our_bins = internal.chromvar_bins(
        ref["bias"]["n_insertions"].astype(float).tolist(), ref["bias"]["gc"].astype(float).tolist(), 50
    )
    np.testing.assert_allclose(coords, bins[["t1", "t2"]].to_numpy(), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(our_grid, grid[["grid1", "grid2"]].to_numpy(), rtol=1e-13, atol=1e-13)
    np.testing.assert_array_equal(our_bins, bins["bin"].to_numpy())


def _draw_probabilities(bins: np.ndarray, grid: np.ndarray, w: float, source_bin: int, bin_size: int = 50):
    """chromVAR's probability of drawing each bin from `source_bin`: proportional to
    dnorm(distance between grid points, 0, w) over the occupied bins."""
    occupied = np.unique(bins)
    i, j = divmod(source_bin, bin_size)
    oi, oj = np.divmod(occupied, bin_size)
    d = np.hypot(grid[i, 0] - grid[oi, 0], grid[j, 1] - grid[oj, 1])
    p = np.exp(-0.5 * (d / w) ** 2)
    return occupied, p / p.sum()


def _chi2_p(observed: np.ndarray, expected: np.ndarray) -> float:
    """Pearson's chi-squared test, bins with an expected count below 5 pooled into one."""
    small = expected < 5
    obs = np.append(observed[~small], observed[small].sum())
    exp = np.append(expected[~small], expected[small].sum())
    keep = exp > 0
    obs, exp = obs[keep], exp[keep]
    return float(chi2.sf(((obs - exp) ** 2 / exp).sum(), keep.sum() - 1))


def test_draws_follow_chromvars_probabilities(ref):
    """The bins drawn from, by chromVAR's own sampler (05_chromvar.R, 20,000 draws for each
    of five peaks) and by the port (all peaks of those peaks' bins, 400 draws each), fit
    chromVAR's probabilities; and within a bin, every peak is equally likely."""
    bins = pd.read_csv(CV / "bins.tsv", sep="\t")["bin"].to_numpy()
    grid = pd.read_csv(CV / "grid.tsv", sep="\t")[["grid1", "grid2"]].to_numpy()
    draws = pd.read_csv(CV / "sampler_draws.tsv", sep="\t")
    totals = ref["bias"]["n_insertions"].astype(float).tolist()
    gc = ref["bias"]["gc"].astype(float).tolist()
    ours = internal.chromvar_background(totals, gc, 400, 0.1, 50, 11)
    for source, group in draws.groupby("source"):
        occupied, p = _draw_probabilities(bins, grid, 0.1, bins[source])
        position = {b: k for k, b in enumerate(occupied)}
        theirs = np.zeros(occupied.size)
        np.add.at(theirs, [position[b] for b in bins[group["target"]]], group["n"].to_numpy())
        assert theirs.sum() == 20_000
        assert _chi2_p(theirs, p * theirs.sum()) > 1e-3, f"chromVAR's own draws, source {source}"
        same_bin = np.flatnonzero(bins == bins[source])
        drawn = ours[same_bin].ravel()
        counts = np.zeros(occupied.size)
        np.add.at(counts, [position[b] for b in bins[drawn]], 1)
        assert _chi2_p(counts, p * counts.sum()) > 1e-3, f"our draws, source {source}"
    # Peaks of the fullest bin are drawn equally often from that bin.
    fullest = np.bincount(bins).argmax()
    members = np.flatnonzero(bins == fullest)
    drawn = ours[np.isin(bins[ours.ravel()].reshape(ours.shape), [fullest])]
    hits = np.array([(drawn == m).sum() for m in members], dtype=float)
    assert _chi2_p(hits, np.full(members.size, hits.sum() / members.size)) > 1e-3


def test_chromvar_background_is_seeded_and_stored(ref):
    adata = ref["adata"].copy()
    snap.tl.background_peaks(adata, ref["annotations"], seed=5)
    bg = adata.varm["background_peaks"]
    assert bg.shape == (adata.n_vars, 50) and bg.dtype == np.int64
    assert bg.min() >= 0 and bg.max() < adata.n_vars
    assert adata.uns["background_peaks"] == {"method": "chromvar", "n_iterations": 50, "seed": 5, "w": 0.1, "bin_size": 50}
    np.testing.assert_array_equal(snap.tl.background_peaks(adata, ref["annotations"], seed=5, inplace=False), bg)
    assert not np.array_equal(snap.tl.background_peaks(adata, ref["annotations"], seed=6, inplace=False), bg)
    # GC passed as values gives the same draws as GC read from the matches.
    gc = ref["bias"]["gc"].to_numpy(dtype=float)
    np.testing.assert_array_equal(snap.tl.background_peaks(adata, gc, seed=5, inplace=False), bg)
    # chromVAR's method lets a peak draw itself; on 1,744 peaks that is about 15%, as in
    # ArchR's own background (13,117 of 87,200).
    own = (bg == np.arange(adata.n_vars)[:, None]).mean()
    archr_own = (ref["background"] == np.arange(adata.n_vars)[:, None]).mean()
    assert abs(own - archr_own) < 0.01


def test_mixed_widths_are_refused_by_chromvars_method(ref):
    adata = ref["adata"][:, :100].copy()
    names = list(adata.var_names)
    names[0] = names[0].rsplit("-", 1)[0] + "-" + str(int(names[0].rsplit("-", 1)[1]) + 10)
    adata.var_names = names
    gc = ref["bias"]["gc"].to_numpy(dtype=float)[:100]
    with pytest.raises(ValueError, match='method="archr"'):
        snap.tl.background_peaks(adata, gc)
    bg = snap.tl.background_peaks(adata, gc, method="archr", n_iterations=10, inplace=False)
    assert bg.shape == (100, 10)


def test_bad_arguments_are_refused(ref):
    adata, gc = ref["adata"], ref["bias"]["gc"].to_numpy(dtype=float)
    for kwargs, message in [
        ({"method": "knn"}, "method"),
        ({"n_iterations": 0}, "n_iterations"),
        ({"w": 0}, "w must be positive"),
        ({"bin_size": 1}, "bin_size"),
        ({"seed": -1}, "seed"),
    ]:
        with pytest.raises(ValueError, match=message):
            snap.tl.background_peaks(adata, gc, inplace=False, **kwargs)
    with pytest.raises(ValueError, match="one value per peak"):
        snap.tl.background_peaks(adata, gc[:10], inplace=False)
    with pytest.raises(KeyError, match="gc"):
        snap.tl.background_peaks(adata, AnnData(obs=pd.DataFrame(index=adata.var_names)), inplace=False)


# ---------------------------------------------------------------------------------------
# Background peaks: ArchR's own method
# ---------------------------------------------------------------------------------------

def test_archr_method_takes_archrs_nearest_neighbours(ref):
    """ArchR's .ArchRBdgPeaks on the same input (05_chromvar.R, rows sorted). Its order is
    R's shuffle, and ties at the last distance are broken differently, so each peak's
    neighbour distances are compared, in units of ranks, where ties are exact."""
    adata = ref["adata"]
    archr = pd.read_csv(CV / "archr_method_neighbours.tsv", sep="\t", index_col=0).to_numpy(dtype=np.int64)
    ours = snap.tl.background_peaks(adata, ref["annotations"], method="archr", seed=0, inplace=False)
    bias = ref["bias"]
    widths = np.array([int(p.rsplit("-", 1)[1]) - int(p.split(":")[1].split("-")[0]) for p in bias["peak"]])
    ranks = np.column_stack([
        np.trunc(rankdata(bias["n_insertions"].to_numpy(dtype=float) + 1)),
        np.trunc(rankdata(bias["gc"].to_numpy(dtype=float))),
        np.trunc(rankdata(widths)),
    ])
    rows = np.arange(adata.n_vars)[:, None]
    def distances(neighbours):
        return np.sort(((ranks[neighbours] - ranks[rows]) ** 2).sum(axis=2), axis=1)
    np.testing.assert_array_equal(distances(ours), distances(archr))
    assert not (ours == rows).any() and not (archr == rows).any()
    same = sum(set(a) == set(b) for a, b in zip(ours, archr))
    assert same > 0.9 * adata.n_vars
    again = snap.tl.background_peaks(adata, ref["annotations"], method="archr", seed=0, inplace=False)
    np.testing.assert_array_equal(again, ours)
    other = snap.tl.background_peaks(adata, ref["annotations"], method="archr", seed=1, inplace=False)
    assert not np.array_equal(other, ours)
    np.testing.assert_array_equal(distances(other), distances(ours))


# ---------------------------------------------------------------------------------------
# Variability
# ---------------------------------------------------------------------------------------

def _z(ref, values):
    return AnnData(
        X=values,
        obs=pd.DataFrame(index=ref["adata"].obs_names),
        var=pd.DataFrame({"name": ref["annotations"].var["name"]}, index=pd.Index(ref["motifs"])),
    )


def test_variability_equals_archrs(ref):
    """ArchR's getVarDeviations: combinedVars is the variance of z, combinedMeans its mean,
    and the ranks follow combinedVars."""
    archr = pd.read_csv(CV / "variability.tsv", sep="\t").set_index("name")
    table = snap.tl.variable_motifs(_z(ref, ref["archr_z"]))
    archr = archr.loc[table.index]
    np.testing.assert_allclose(table["variability"] ** 2, archr["combinedVars"], rtol=1e-12)
    np.testing.assert_allclose(table["mean"], archr["combinedMeans"], rtol=1e-12, atol=1e-14)
    np.testing.assert_array_equal(table["rank"], archr["rank"])
    assert table["rank"].tolist() == list(range(1, len(table) + 1))


def test_variability_equals_chromvars(ref, result):
    """chromVAR's computeVariability on its own z-scores: the same variability, and the same
    p-values for the motifs whose z is never missing. For the others its test counts all
    127 cells; this one counts the cells with a value."""
    theirs = pd.read_csv(CV / "chromvar_package_variability.tsv", sep="\t").set_index("motif")
    table = snap.tl.variable_motifs(_z(ref, ref["chromvar_z"]))
    theirs = theirs.loc[table.index]
    np.testing.assert_allclose(table["variability"], theirs["variability"], rtol=1e-12)
    n = (~np.isnan(ref["chromvar_z"])).sum(axis=0)
    full = pd.Series(n == ref["chromvar_z"].shape[0], index=ref["motifs"]).loc[table.index].to_numpy()
    assert 0 < (~full).sum() < len(full)
    np.testing.assert_allclose(table["p_value"][full], theirs["p_value"][full], rtol=1e-9)
    n = pd.Series(n, index=ref["motifs"]).loc[table.index].to_numpy()
    np.testing.assert_allclose(
        table["p_value"][~full], chi2.sf((n[~full] - 1) * table["variability"][~full] ** 2, n[~full] - 1), rtol=1e-12
    )
    # The port's own float32 z-scores give the same variability to float32 precision.
    ours = snap.tl.variable_motifs(result).loc[table.index]
    np.testing.assert_allclose(ours["variability"], table["variability"], rtol=1e-5)


def test_variability_with_too_few_values_comes_last(ref):
    z = ref["archr_z"].copy()
    z[:, 0] = np.nan
    z[1:, 1] = np.nan
    table = snap.tl.variable_motifs(_z(ref, z))
    assert table.index[-2:].tolist() == ref["motifs"][:2]
    assert table.iloc[-2:][["variability", "p_value", "p_value_adj"]].isna().all().all()
    assert table["p_value_adj"].iloc[:-2].notna().all()
