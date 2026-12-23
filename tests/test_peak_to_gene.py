"""tl.peak_to_gene_links (checklist item 9), checked against ArchR 1.0.3 on PBSmall.

tests/data/archr_reference/peak_to_gene/ comes from
scripts/archr_reference/07_peak_to_gene.R: ArchR's LSI embedding and groups (the same as
06_coaccessibility.R's), a synthetic expression matrix added with
`addGeneExpressionMatrix`, since PBSmall has no RNA, and every pair `addPeak2GeneLinks`
tests, with ArchR's correlations and variance quantiles. R's draws cannot be reproduced,
so the pairs are checked from ArchR's own groups. The false discovery rates replace
ArchR's t-test, so they are checked against a direct computation and on synthetic data
where the truth is known.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest
import scipy.io
import scipy.sparse as sp
from anndata import AnnData

import snapatac2 as snap
import snapatac2._snapatac2 as internal
from snapatac2.tools import _coaccessibility as coa

REF = Path(__file__).parent / "data" / "archr_reference"
P2G = REF / "peak_to_gene"
COLUMNS = ["peak", "gene", "tss", "link", "via", "correlation", "fdr", "distance",
           "variance_quantile_peak", "variance_quantile_gene"]


def _genome(path: Path, genes: pd.DataFrame, chrom_sizes: dict[str, int]):
    """A genome whose annotation holds `genes` (gene, chrom, start, end 0-based, strand)."""
    gtf = path / "genes.gtf"
    lines = []
    for gene, chrom, start, end, strand, gene_id in genes[
        ["gene", "chrom", "start", "end", "strand", "gene_id"]
    ].itertuples(index=False):
        attributes = f'gene_id "{gene_id}"; gene_name "{gene}"; transcript_id "{gene_id}.t1";'
        lines.append(f"{chrom}\tt\ttranscript\t{start + 1}\t{end}\t.\t{strand}\t.\t{attributes}")
    gtf.write_text("\n".join(lines) + "\n")
    fasta = path / "genome.fa"
    fasta.write_text(">chr1\nACGT\n")
    return snap.genome.Genome(fasta=fasta, annotation=gtf, chrom_sizes=chrom_sizes)


@pytest.fixture(scope="module")
def ref(tmp_path_factory):
    lsi = pd.read_csv(P2G / "lsi.tsv", sep="\t")
    cells = lsi["barcode"].astype(str).tolist()
    counts = sp.csr_matrix(scipy.io.mmread(REF / "peak_matrix" / "counts.mtx")).astype(np.float64)
    matrix_cells = pd.read_csv(REF / "peak_matrix" / "counts_cells.tsv", sep="\t")["cell"].astype(str)
    peaks = pd.read_csv(REF / "peak_matrix" / "counts_peaks.tsv", sep="\t")["peak"].astype(str).tolist()
    rows = pd.Index(matrix_cells).get_indexer(cells)
    assert (rows >= 0).all()
    embedding = lsi[[f"lsi{i}" for i in range(1, 31)]].to_numpy(dtype=np.float64)
    obs = pd.DataFrame({"n_fragment": lsi["nFrags"].to_numpy(dtype=np.float64)}, index=pd.Index(cells))
    peak_mat = AnnData(X=counts[rows], obs=obs, var=pd.DataFrame(index=pd.Index(peaks)),
                       obsm={"X_lsi": embedding})
    genes = pd.read_csv(P2G / "genes.tsv", sep="\t")
    genes["gene_id"] = [f"ENSG{i:011d}" for i in range(len(genes))]
    expression = sp.csr_matrix(scipy.io.mmread(P2G / "expression.mtx.gz")).astype(np.float64)
    gene_mat = AnnData(
        X=expression,
        obs=obs.copy(),
        var=pd.DataFrame({"gene_ids": genes["gene_id"].to_numpy()}, index=pd.Index(genes["gene"].astype(str))),
    )
    groups = pd.read_csv(P2G / "groups.tsv", sep="\t")
    genome = _genome(tmp_path_factory.mktemp("p2g"), genes, {"chr5": 180_915_260, "chr11": 135_006_516})
    return {
        "peak_mat": peak_mat,
        "gene_mat": gene_mat,
        "genes": genes,
        "genome": genome,
        "embedding": embedding,
        "groups": groups[[f"n{i}" for i in range(1, 21)]].to_numpy(dtype=np.int64)[groups["kept"].to_numpy(bool)],
        "pairs": pd.read_csv(P2G / "pairs.tsv.gz", sep="\t"),
    }


def _kernels(ref, groups):
    peaks, _ = coa._group_kernel(ref["peak_mat"], groups, 2)
    genes, _ = coa._group_kernel(ref["gene_mat"], groups, 2, scaled=True)
    return peaks, genes


def _positions(ref):
    names = list(ref["peak_mat"].var_names)
    chrom, centre, chrom_names = coa._peak_positions(names)
    annotation, _, _ = internal.read_gene_annotation(str(ref["genome"].annotation))
    gene_chrom, tss = coa._gene_tss(ref["gene_mat"], annotation, "gene_ids", chrom_names)
    return chrom, centre, gene_chrom, tss


@pytest.fixture(scope="module")
def from_archr_groups(ref):
    """Every pair and the default links, from ArchR's own 122 groups."""
    peaks, genes = _kernels(ref, ref["groups"])
    chrom, centre, gene_chrom, tss = _positions(ref)
    q_peak = coa._variance_quantiles(peaks.variances())
    q_gene = coa._variance_quantiles(genes.variances())

    def links(peak_kept, gene_kept):
        out = peaks.gene_links(genes, chrom, centre, peak_kept, gene_chrom, tss, gene_kept, 250_000, 1)
        return {k: np.asarray(v) for k, v in out.items()}

    every = links(np.ones(q_peak.size, dtype=bool), np.ones(q_gene.size, dtype=bool))
    default = links(q_peak > 0.25, q_gene > 0.25)
    return {"peaks": peaks, "genes": genes, "every": every, "default": default,
            "q_peak": q_peak, "q_gene": q_gene, "chrom": chrom, "centre": centre,
            "gene_chrom": gene_chrom, "tss": tss}


def _group_values(X, groups, scaled):
    """ArchR's group matrix (lines 1228-1233) in float64 numpy, groups x features."""
    X = sp.csr_matrix(X, dtype=np.float64)
    if scaled:
        total = np.asarray(X.sum(axis=1)).ravel()
        X = sp.diags(np.divide(1e4, total, out=np.zeros_like(total), where=total > 0)) @ X
    member = sp.csr_matrix(
        (np.ones(groups.size), (np.repeat(np.arange(len(groups)), groups.shape[1]), groups.ravel())),
        shape=(len(groups), X.shape[0]),
    )
    sums = (member @ X).toarray()
    return np.log2(sums / sums.sum(axis=1, keepdims=True) * 1e4 + 1)


def _unit(values):
    """Each column centred and scaled to unit length, NaN where constant."""
    z = values - values.mean(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return z / np.sqrt((z**2).sum(axis=0))


# --- against ArchR ----------------------------------------------------------


def test_the_annotation_gives_the_tss_archr_was_given(ref):
    _, _, gene_chrom, tss = _positions(ref)
    np.testing.assert_array_equal(tss, ref["genes"]["tss"].to_numpy())
    assert (gene_chrom >= 0).all()


def test_pairs_correlations_and_variance_quantiles_from_archrs_groups_equal_archrs(ref, from_archr_groups):
    every = from_archr_groups["every"]
    names = np.asarray(ref["peak_mat"].var_names)
    gene_names = np.asarray(ref["gene_mat"].var_names)
    ours = pd.DataFrame({
        "peak": names[every["peak"]],
        "gene": gene_names[every["gene"]],
        "r": every["correlation"],
        "q_peak": from_archr_groups["q_peak"][every["peak"]],
        "q_gene": from_archr_groups["q_gene"][every["gene"]],
    })
    theirs = ref["pairs"]
    assert len(theirs) == 17_940
    # ArchR keeps the pairs of a feature constant across its groups, with NA; here
    # such a feature has no pairs.
    flat = theirs["Correlation"].isna()
    assert flat.sum() == 18
    constant_gene = set(gene_names[from_archr_groups["genes"].variances() == 0])
    constant_peak = set(names[from_archr_groups["peaks"].variances() == 0])
    assert all(g in constant_gene or p in constant_peak
               for p, g in zip(theirs.loc[flat, "peak"], theirs.loc[flat, "gene"]))
    merged = theirs[~flat].merge(ours, on=["peak", "gene"], how="outer", indicator=True)
    assert (merged["_merge"] == "both").all() and len(merged) == 17_922
    # float32 peak values, so not ArchR's 1e-15
    assert np.abs(merged["r"] - merged["Correlation"]).max() < 1e-6
    # A quantile is trunc(rank) / n. R's text keeps 15 digits, so ranks are compared:
    # every one is equal.
    for ours_q, theirs_q, n in [("q_peak", "VarQATAC", ref["peak_mat"].n_vars),
                                ("q_gene", "VarQRNA", ref["gene_mat"].n_vars)]:
        np.testing.assert_array_equal(np.rint(merged[ours_q].to_numpy() * n),
                                      np.rint(merged[theirs_q].to_numpy() * n))
        np.testing.assert_allclose(merged[ours_q], merged[theirs_q], rtol=1e-13)
    # distance is |centre - TSS|, and within 250 kb.
    centre, tss = from_archr_groups["centre"], from_archr_groups["tss"]
    np.testing.assert_array_equal(every["distance"], np.abs(centre[every["peak"]] - tss[every["gene"]]))
    assert every["distance"].max() <= 250_000


def test_the_default_links_from_archrs_groups_are_getpeak2genelinks(ref, from_archr_groups):
    """r >= 0.45 and both variance quantiles above 0.25 give ArchR's 597 links: its
    FDR cut-off of 1e-4 never binds."""
    theirs = ref["pairs"]
    kept = theirs[(theirs["Correlation"] >= 0.45) & (theirs["FDR"] <= 1e-4)
                  & (theirs["VarQATAC"] > 0.25) & (theirs["VarQRNA"] > 0.25)]
    assert len(kept) == 597
    assert ((theirs["Correlation"] >= 0.45) & (theirs["FDR"] > 1e-4)).sum() == 0
    f = from_archr_groups
    table = coa._gene_link_table(
        list(ref["peak_mat"].var_names), list(ref["gene_mat"].var_names), f["tss"], f["default"],
        f["q_peak"], f["q_gene"], 0.45, None,
    )
    assert set(zip(table["peak"], table["gene"])) == set(zip(kept["peak"], kept["gene"]))
    assert table.columns == COLUMNS
    assert (table["link"] == "expression").all() and table["via"].is_null().all()
    # Negative cut-offs keep r at or below them, as corCutOff does.
    negative = coa._gene_link_table(
        list(ref["peak_mat"].var_names), list(ref["gene_mat"].var_names), f["tss"], f["default"],
        f["q_peak"], f["q_gene"], -0.45, None,
    )
    expected = theirs[(theirs["Correlation"] <= -0.45) & (theirs["VarQATAC"] > 0.25)
                      & (theirs["VarQRNA"] > 0.25)]
    assert set(zip(negative["peak"], negative["gene"])) == set(zip(expected["peak"], expected["gene"]))


def _samples(pairs: dict, side: str) -> list[np.ndarray]:
    values, offsets = pairs[side + "_sample"], pairs[side + "_sample_offsets"]
    return [values[offsets[b]:offsets[b + 1]].astype(np.int64) for b in range(offsets.size - 1)]


def direct_fdr_bounds(r, first, second, x, y, x_chrom, y_chrom, pairs, two_sided, slack=2e-6, tie=1e-5):
    """The target-decoy FDR of each pair, from float64 decoys built from the
    returned design: bounds, since a decoy within `slack` of a cut-off may fall on
    either side of it in float32. A decoy within `tie` of a pair's correlation
    counts as at it, as in the kernel. A copy of test_coaccessibility's.

    `x` and `y` are groups x features, each feature centred and scaled to unit
    length; `first` and `second` index their features for each pair.
    """
    b = int(pairs["n_bins"])
    first_bin, second_bin = pairs["first_bin"], pairs["second_bin"]
    first_sample, second_sample = _samples(pairs, "first"), _samples(pairs, "second")
    stratum = first_bin[first] * b + second_bin[second]
    n_in = np.bincount(stratum, minlength=b * b)
    decoys = {}
    for s in np.flatnonzero(n_in):
        xs, ys = first_sample[s // b], second_sample[s % b]
        d = x[:, xs].T @ y[:, ys]
        decoys[s] = np.sort(d[x_chrom[xs][:, None] != y_chrom[ys][None, :]])

    def expected(t, up, shift):
        total = 0.0
        for s, d in decoys.items():
            if up:
                hits = d.size - np.searchsorted(d, t + shift, side="left")
            else:
                hits = np.searchsorted(d, t - shift, side="right")
            total += n_in[s] * hits / d.size
        return total

    positive = (r >= 0) if two_sided else np.ones(r.size, dtype=bool)
    order = np.argsort(r, kind="stable")
    bounds = []
    for shift in (slack, -slack):
        rate = np.empty(r.size)
        for i in range(r.size):
            if positive[i]:
                rate[i] = expected(r[i] - tie, True, shift) / (r >= r[i]).sum()
            else:
                rate[i] = expected(r[i] + tie, False, shift) / (r <= r[i]).sum()
        q = np.empty(r.size)
        up = order[positive[order]]
        q[up] = np.minimum.accumulate(rate[up])
        down = order[~positive[order]][::-1]
        q[down] = np.minimum.accumulate(rate[down])
        for idx in (up, down):
            if idx.size:
                values = r[idx]
                for v in np.unique(values[np.r_[False, values[1:] == values[:-1]]]):
                    tied = idx[values == v]
                    q[tied] = q[tied].min()
        bounds.append(np.minimum(q, 1.0))
    return bounds[0], bounds[1]


def test_decoys_and_fdr_equal_a_direct_computation(ref, from_archr_groups):
    f = from_archr_groups
    pairs = f["default"]
    groups = ref["groups"]
    peak_values = _group_values(ref["peak_mat"].X, groups, False)
    gene_values = _group_values(ref["gene_mat"].X, groups, True)
    np.testing.assert_allclose(f["peaks"].variances(), peak_values.var(axis=0, ddof=1), rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(f["genes"].variances(), gene_values.var(axis=0, ddof=1), rtol=1e-12, atol=1e-15)
    x, y = _unit(gene_values), _unit(peak_values)
    gene, peak = pairs["gene"].astype(np.int64), pairs["peak"].astype(np.int64)
    np.testing.assert_allclose(pairs["correlation"], (x[:, gene] * y[:, peak]).sum(axis=0), atol=1e-6)
    # Only features above the variance cut-off are paired.
    assert (f["q_gene"][gene] > 0.25).all() and (f["q_peak"][peak] > 0.25).all()

    # Genes are binned on one side, peaks on the other, each by variance into
    # equal-count bins of the features in pairs.
    b = int(pairs["n_bins"])
    assert b == 20
    for bins, sample_side, index, variances, n in [
        (pairs["first_bin"], "first", gene, f["genes"].variances(), ref["gene_mat"].n_vars),
        (pairs["second_bin"], "second", peak, f["peaks"].variances(), ref["peak_mat"].n_vars),
    ]:
        pool = np.unique(index)
        by_variance = pool[np.lexsort((pool, variances[pool]))]
        expected_bin = np.full(n, -1)
        expected_bin[by_variance] = np.arange(pool.size) * b // pool.size
        np.testing.assert_array_equal(bins, expected_bin)
        cap = 300 if sample_side == "first" else 3000
        for bin_, sample in enumerate(_samples(pairs, sample_side)):
            size = (expected_bin == bin_).sum()
            assert sample.size == min(cap, size) and (expected_bin[sample] == bin_).all()
            assert np.unique(sample).size == sample.size
    stratum = pairs["first_bin"][gene] * b + pairs["second_bin"][peak]
    np.testing.assert_array_equal(pairs["stratum_pairs"], np.bincount(stratum, minlength=b * b))
    assert (pairs["stratum_decoys"][pairs["stratum_pairs"] > 0] >= 1000).all()

    low, high = direct_fdr_bounds(pairs["correlation"], gene, peak, x, y, f["gene_chrom"], f["chrom"],
                                  pairs, True)
    fdr = pairs["fdr"]
    # Every rate lies between the bounds, and they are within 0.1% of each other.
    assert ((low - 1e-12 <= fdr) & (fdr <= high + 1e-12)).all()
    assert ((high - low) <= 1e-3 * high + 1e-12).all()
    # Two-sided: rates fall from 0 outwards on each side.
    r = pairs["correlation"]
    for side in (r >= 0, r < 0):
        order = np.argsort(np.abs(r[side]))
        assert (np.diff(fdr[side][order]) <= 1e-15).all()


def test_own_groups_give_archrs_pairs(ref):
    """End to end with groups of its own: every pair ArchR tests, but those of
    features constant across these groups."""
    links = snap.tl.peak_to_gene_links(
        ref["peak_mat"], ref["gene_mat"], ref["genome"], use_rep="X_lsi", k=20,
        min_correlation=None, min_variance_quantile=0, seed=0, n_jobs=2,
    )
    assert isinstance(links, pl.DataFrame) and links.columns == COLUMNS
    groups, dims = coa._cell_groups(ref["peak_mat"], "X_lsi", None, 0.75, 20, 500, 0.8, 0, 2)
    assert dims.tolist() == list(range(1, 30))
    peaks, genes = _kernels(ref, groups)
    names = np.asarray(ref["peak_mat"].var_names)
    gene_names = np.asarray(ref["gene_mat"].var_names)
    flat = set(names[peaks.variances() == 0]) | set(gene_names[genes.variances() == 0])
    theirs = ref["pairs"]
    expected = {(p, g) for p, g in zip(theirs["peak"], theirs["gene"]) if p not in flat and g not in flat}
    assert set(zip(links["peak"], links["gene"])) == expected
    assert links.height == len(expected) > 17_000
    assert links["correlation"].is_between(-1, 1).all() and links["fdr"].is_between(0, 1).all()
    # Ordered by gene, then by correlation, highest first.
    assert links["gene"].to_list() == sorted(links["gene"].to_list())
    for _, part in links.group_by("gene"):
        r = part["correlation"].to_numpy()
        assert (np.diff(r) <= 0).all()
    tss = dict(zip(ref["genes"]["gene"], ref["genes"]["tss"]))
    assert links["tss"].to_list() == [tss[g] for g in links["gene"].to_list()]

    default = snap.tl.peak_to_gene_links(
        ref["peak_mat"], ref["gene_mat"], ref["genome"], use_rep="X_lsi", k=20, seed=0, n_jobs=2,
    )
    expected = links.filter((pl.col("correlation") >= 0.45) & (pl.col("variance_quantile_peak") > 0.25)
                            & (pl.col("variance_quantile_gene") > 0.25))
    assert default.height > 0
    assert default.drop("fdr").sort(["gene", "peak"]).equals(expected.drop("fdr").sort(["gene", "peak"]))
    strict = snap.tl.peak_to_gene_links(
        ref["peak_mat"], ref["gene_mat"], ref["genome"], use_rep="X_lsi", k=20, seed=0, n_jobs=2,
        max_fdr=0.5,
    )
    assert strict.equals(default.filter(pl.col("fdr") <= 0.5))


# --- calibration and power ----------------------------------------------------


def _synthetic(seed, planted=0, n_per_type=500, n_peaks=3000, n_genes=600, tmp_path=None):
    """Cells of three types, each with a state u in [0, 1) that the embedding holds.

    Peaks and genes sit at random places on three chromosomes and vary only with
    cell type, by random fold changes, each on its own, so features of the same type
    pattern co-vary wherever they are. A planted gene and the 4 peaks within 20 kb
    of its TSS are active only in one cell type and one half of u: they co-vary
    beyond cell type.
    """
    rng = np.random.default_rng(seed)
    n_types = 3
    cell_type = np.repeat(np.arange(n_types), n_per_type)
    n = cell_type.size
    u = rng.uniform(0, 1, n)
    centres = rng.normal(0, 4, (n_types, 4))
    embedding = np.column_stack([centres[cell_type] + rng.normal(0, 1, (n, 4)), 20 * u])
    depth = rng.lognormal(0, 0.3, n)
    size = rng.lognormal(0, 0.3, n)

    base = rng.lognormal(np.log(0.05), 0.5, n_peaks)
    fold = rng.choice([0.25, 1, 1, 4], size=(n_types, n_peaks))
    peak_rates = [depth[:, None] * base * fold[cell_type]]
    peak_chrom = list(rng.integers(0, 3, n_peaks))
    peak_pos = list(rng.integers(1000, 10_000_000, n_peaks))

    gene_base = rng.lognormal(np.log(0.5), 0.8, n_genes)
    gene_fold = rng.choice([0.2, 1, 1, 5], size=(n_types, n_genes))
    gene_rates = [size[:, None] * gene_base * gene_fold[cell_type]]
    gene_chrom = list(rng.integers(0, 3, n_genes))
    gene_tss = list(rng.integers(300_000, 9_700_000, n_genes))
    strands = list(rng.choice(["+", "-"], n_genes))

    planted_pairs = []
    for m, (t, half) in enumerate([(t, h) for t in range(n_types) for h in range(2)][:planted]):
        active = (cell_type == t) & ((u < 0.5) if half == 0 else (u >= 0.5))
        chrom, tss = m % 3, 1_000_000 + 1_500_000 * m
        gene_rates.append((size * np.where(active, 8.0, 0.02))[:, None])
        gene_chrom.append(chrom)
        gene_tss.append(tss)
        strands.append("+")
        gene = len(gene_tss) - 1
        for offset in (-15_000, -4_000, 6_000, 18_000):
            peak_rates.append((depth * np.where(active, 1.0, 0.002))[:, None])
            peak_chrom.append(chrom)
            peak_pos.append(tss + offset)
            planted_pairs.append((len(peak_pos) - 1, gene))
    peaks = sp.csr_matrix(rng.poisson(np.hstack(peak_rates)).astype(np.float64))
    expression = sp.csr_matrix(rng.poisson(np.hstack(gene_rates)).astype(np.float64))
    peak_names = [f"chr{c + 1}:{p - 250}-{p + 251}" for c, p in zip(peak_chrom, peak_pos)]
    gene_names = [f"G{i}" for i in range(len(gene_tss))]
    obs = pd.DataFrame(index=pd.Index([f"cell{i}" for i in range(n)]))
    peak_mat = AnnData(X=peaks, obs=obs, var=pd.DataFrame(index=pd.Index(peak_names)))
    gene_mat = AnnData(X=expression, obs=obs.copy(), var=pd.DataFrame(index=pd.Index(gene_names)))
    genes = pd.DataFrame({
        "gene": gene_names,
        "gene_id": gene_names,
        "chrom": [f"chr{c + 1}" for c in gene_chrom],
        "start": [t if s == "+" else t - 5000 for t, s in zip(gene_tss, strands)],
        "end": [t + 5000 if s == "+" else t + 1 for t, s in zip(gene_tss, strands)],
        "strand": strands,
    })
    genome = _genome(tmp_path, genes, {"chr1": 10_000_000, "chr2": 10_000_000, "chr3": 10_000_000})
    planted_names = {(peak_names[p], gene_names[g]) for p, g in planted_pairs}
    return peak_mat, gene_mat, genome, embedding, planted_names


def test_nothing_passes_the_fdr_when_only_cell_type_covaries(tmp_path):
    peak_mat, gene_mat, genome, embedding, _ = _synthetic(0, tmp_path=tmp_path)
    links = snap.tl.peak_to_gene_links(
        peak_mat, gene_mat, genome, use_rep=embedding, k=50, max_depth_correlation=None,
        min_correlation=None, seed=0,
    )
    assert links.height > 10_000
    # ArchR's default cut-off keeps many of these chance pairs ...
    assert (links["correlation"] >= 0.45).sum() > 1000
    # ... and the decoys say they are chance pairs, on both sides.
    assert (links["fdr"] < 0.25).sum() == 0


def test_planted_links_pass_the_fdr(tmp_path):
    peak_mat, gene_mat, genome, embedding, planted = _synthetic(0, planted=6, tmp_path=tmp_path)
    links = snap.tl.peak_to_gene_links(
        peak_mat, gene_mat, genome, use_rep=embedding, k=50, max_depth_correlation=None,
        min_correlation=None, min_variance_quantile=0, seed=0,
    )
    is_planted = np.array([(p, g) in planted for p, g in zip(links["peak"], links["gene"])])
    assert is_planted.sum() == len(planted) == 24
    found = (links["fdr"] <= 0.05).to_numpy()
    assert found[is_planted].all()
    assert found[~is_planted].sum() <= 0.1 * found.sum()


# --- backends, threads, chunks, seeds -------------------------------------------


def _backed(adata, path, var=None):
    out = snap.AnnData(filename=str(path), X=sp.csr_matrix(adata.X))
    out.obs_names = list(adata.obs_names)
    out.var_names = list(adata.var_names)
    if "n_fragment" in adata.obs:
        out.obs = pd.DataFrame({"n_fragment": adata.obs["n_fragment"].to_numpy()}, index=adata.obs_names)
    if var is not None:
        out.var = var
    return out


def _dataset(adata, path, name, var=None):
    half = adata.n_obs // 2
    files = []
    for part, rows in [("one", slice(None, half)), ("two", slice(half, None))]:
        file = path / f"{name}_{part}.h5ad"
        _backed(adata[rows].copy(), file, var).close()
        files.append((part, str(file)))
    return snap.AnnDataSet(adatas=files, filename=str(path / f"{name}.h5ads"))


def test_backends_threads_and_chunks_give_the_same_table(ref, tmp_path, monkeypatch):
    kwargs = dict(use_rep=ref["embedding"], k=20, seed=3)
    expected = snap.tl.peak_to_gene_links(ref["peak_mat"], ref["gene_mat"], ref["genome"], **kwargs)
    assert expected.height > 0

    var = pd.DataFrame({"gene_ids": ref["gene_mat"].var["gene_ids"].to_numpy()},
                       index=ref["gene_mat"].var_names)
    peak_backed = _backed(ref["peak_mat"], tmp_path / "peaks.h5ad")
    gene_backed = _backed(ref["gene_mat"], tmp_path / "genes.h5ad", var)
    try:
        got = snap.tl.peak_to_gene_links(peak_backed, gene_backed, ref["genome"], **kwargs)
        assert got.equals(expected)
        # A backed matrix with an in-memory one works too.
        got = snap.tl.peak_to_gene_links(peak_backed, ref["gene_mat"], ref["genome"], **kwargs)
        assert got.equals(expected)
    finally:
        peak_backed.close()
        gene_backed.close()

    peak_set = _dataset(ref["peak_mat"], tmp_path, "peaks")
    gene_set = _dataset(ref["gene_mat"], tmp_path, "genes", var)
    try:
        assert list(peak_set.obs_names) == list(ref["peak_mat"].obs_names)
        got = snap.tl.peak_to_gene_links(peak_set, gene_set, ref["genome"], **kwargs)
        assert got.equals(expected)
    finally:
        peak_set.close()
        gene_set.close()

    monkeypatch.setattr(coa, "_CHUNK", 7)
    one_thread = snap.tl.peak_to_gene_links(ref["peak_mat"], ref["gene_mat"], ref["genome"],
                                            n_jobs=1, **kwargs)
    assert one_thread.equals(expected)


def test_a_seed_gives_the_same_table_and_another_seed_other_groups(ref):
    def run(seed):
        return snap.tl.peak_to_gene_links(ref["peak_mat"], ref["gene_mat"], ref["genome"],
                                          use_rep="X_lsi", k=20, min_correlation=None, seed=seed)

    first = run(5)
    assert first.equals(run(5))
    other = run(6)
    joined = first.join(other, on=["peak", "gene"], suffix="_other")
    assert not np.allclose(joined["correlation"].to_numpy(), joined["correlation_other"].to_numpy())


# --- genes and the annotation ------------------------------------------------------


def _annotation(rows):
    return pl.DataFrame(rows, schema=["chrom", "start", "end", "strand", "gene_name", "gene_id"], orient="row")


def test_genes_are_found_by_id_without_version_else_by_name(caplog):
    annotation = _annotation([
        ("chr1", 100, 900, "+", "A", "ENSG01.3"),
        ("chr1", 2000, 3000, "-", "B", "ENSG02.7"),
        ("chrX", 5000, 6000, "+", "PAR", "ENSG03.2"),
        ("chrY", 5000, 6000, "+", "PAR", "ENSG03.2_PAR_Y"),
        ("chr2", 10, 50, "+", "A", "ENSG04.1"),
    ])
    gene_mat = AnnData(
        X=sp.csr_matrix((2, 4)),
        var=pd.DataFrame({"gene_ids": ["ENSG02", "ENSG03", "ENSG09", "ENSG01"]},
                         index=pd.Index(["B", "PAR", "MISSING", "A"])),
    )
    with caplog.at_level(logging.WARNING):
        chrom, tss = coa._gene_tss(gene_mat, annotation, "gene_ids", ["chr1"])
    # B is on the reverse strand: its TSS is its last base. PAR takes chrX, the first.
    # chrX gets the first code after the peaks' chromosomes.
    assert chrom.tolist() == [0, 1, -1, 0]
    assert tss.tolist() == [2999, 5000, 0, 100]
    assert "1 of 4 genes" in caplog.text
    # By name, the first row of a repeated name wins: A on chr1, not chr2.
    chrom, tss = coa._gene_tss(gene_mat, annotation, None, ["chr1"])
    assert chrom.tolist() == [0, 1, -1, 0] and tss.tolist() == [2999, 5000, 0, 100]
    # A missing column falls back to names.
    bare = AnnData(X=sp.csr_matrix((2, 2)), var=pd.DataFrame(index=pd.Index(["A", "B"])))
    assert coa._gene_tss(bare, annotation, "gene_ids", [])[1].tolist() == [100, 2999]
    with pytest.raises(ValueError, match="No gene of gene_mat"):
        coa._gene_tss(AnnData(X=sp.csr_matrix((1, 1)), var=pd.DataFrame(index=["Z"])),
                      annotation, "gene_ids", [])


def test_the_annotation_has_the_same_order_every_time(ref):
    first, _, _ = internal.read_gene_annotation(str(ref["genome"].annotation))
    for _ in range(3):
        again, _, _ = internal.read_gene_annotation(str(ref["genome"].annotation))
        assert again.equals(first)
    keys = list(zip(first["chrom"], first["start"], first["end"], first["gene_id"]))
    assert keys == sorted(keys)


def test_variance_quantiles_are_archrs_getquantiles():
    # R: trunc(rank(c(3, 1, 1, 2, 5, 5, 5))) / 7
    v = np.array([3, 1, 1, 2, 5, 5, 5], dtype=float)
    np.testing.assert_array_equal(coa._variance_quantiles(v), np.array([4, 1, 1, 3, 6, 6, 6]) / 7)


# --- errors ---------------------------------------------------------------------


def test_features_on_one_chromosome_have_no_fdr(ref, caplog):
    on_chr5 = [n.startswith("chr5:") for n in ref["peak_mat"].var_names]
    peak_mat = ref["peak_mat"][:, on_chr5].copy()
    gene_mat = ref["gene_mat"][:, (ref["genes"]["chrom"] == "chr5").to_numpy()].copy()
    with caplog.at_level(logging.WARNING):
        links = snap.tl.peak_to_gene_links(peak_mat, gene_mat, ref["genome"], use_rep="X_lsi", k=20,
                                           min_correlation=None, seed=0)
    assert links.height > 0 and links["fdr"].is_null().all()
    assert "one chromosome" in caplog.text


def test_bad_input_is_refused(ref):
    peak_mat, gene_mat, genome = ref["peak_mat"], ref["gene_mat"], ref["genome"]

    def run(p=peak_mat, g=gene_mat, **kwargs):
        kwargs.setdefault("k", 20)
        return snap.tl.peak_to_gene_links(p, g, genome, use_rep="X_lsi", **kwargs)

    shuffled = gene_mat[::-1].copy()
    with pytest.raises(ValueError, match="same cells in the same order"):
        run(g=shuffled)
    with pytest.raises(ValueError, match="same cells in the same order"):
        run(g=gene_mat[:100].copy())
    with pytest.raises(ValueError, match="min_correlation"):
        run(min_correlation=1.5)
    with pytest.raises(ValueError, match="min_variance_quantile"):
        run(min_variance_quantile=-0.1)
    with pytest.raises(ValueError, match="max_fdr"):
        run(max_fdr=2)
    with pytest.raises(ValueError, match="more than the 127 cells"):
        run(k=200)
    negative = AnnData(X=-gene_mat.X, obs=gene_mat.obs, var=gene_mat.var)
    with pytest.raises(ValueError, match="non-negative"):
        run(g=negative)
    unknown = AnnData(X=gene_mat.X, obs=gene_mat.obs,
                      var=pd.DataFrame(index=[f"X{i}" for i in range(gene_mat.n_vars)]))
    with pytest.raises(ValueError, match="No gene of gene_mat"):
        run(g=unknown)
