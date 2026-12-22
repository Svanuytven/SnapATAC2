#!/usr/bin/env python3
"""Check the ArchR reference export before it goes into the SnapATAC2 fork.

Recomputes what can be recomputed from the fragment file and from the exported files
themselves, without ArchR or SnapATAC2. Passing these checks confirms the coordinate
conventions the SnapATAC2 tests will rely on: 0-based half-open intervals, Tn5
insertions at both fragment ends (fragment start, and end - 1), peak names chrom:start-end.

Usage:
    python 03_check_reference.py --reference <out>/reference --fragments PBSmall.tsv.gz

Needs numpy, pandas and scipy. Exits with status 1 if any check fails.
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import io, sparse, stats

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--reference", required=True, type=Path)
parser.add_argument("--fragments", required=True, type=Path)
args = parser.parse_args()
ref: Path = args.reference

results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, bool(ok), detail))


def tsv(path: str) -> pd.DataFrame:
    return pd.read_csv(ref / path, sep="\t", keep_default_na=True)


def hyper_sf(k, M, n, N) -> np.ndarray:
    """P(X >= k) for a hypergeometric draw, as R's phyper(k - 1, ..., lower.tail = FALSE).

    R returns 1 for an empty draw; scipy returns NaN when the population is empty too."""
    k, M, n, N = (np.asarray(x, dtype=float) for x in (k, M, n, N))
    with np.errstate(invalid="ignore"):
        p = stats.hypergeom.sf(k - 1, M, n, N)
    return np.where(N == 0, 1.0, p)


def mtx(prefix: str) -> sparse.csr_matrix:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)   # scipy's coming sparse-array default
        return sparse.csr_matrix(io.mmread(ref / f"{prefix}.mtx"))


# --- Inputs -------------------------------------------------------------------------------
frags = pd.read_csv(args.fragments, sep="\t", header=None, comment="#",
                    names=["chrom", "start", "end", "barcode", "count"], usecols=range(5))
cells = tsv("cells.tsv")
peaks = tsv("peaks/peak_set.tsv")
n_peaks = len(peaks)
frags = frags[frags["barcode"].isin(cells["barcode"])]
check("cells: one row per cell passing ArchR QC", cells["barcode"].is_unique, f"{len(cells)} cells")
check("peaks: names are chrom:start-end of the same row",
      (peaks["peak"] == peaks["chrom"] + ":" + peaks["start"].astype(str) + "-" + peaks["end"].astype(str)).all())
check("peaks: all 501 bp", ((peaks["end"] - peaks["start"]) == 501).all())

# Insertions at both ends, 0-based.
ins = pd.concat([
    frags[["chrom", "barcode"]].assign(pos=frags["start"]),
    frags[["chrom", "barcode"]].assign(pos=frags["end"] - 1),
], ignore_index=True)

# --- Pseudobulk replicates ------------------------------------------------------------------
reps = tsv("pseudobulk/replicates.tsv")
rep_cells = tsv("pseudobulk/replicate_cells.tsv")
rep_ins = tsv("pseudobulk/insertions.tsv")
n = rep_cells.groupby("replicate").size()
check("pseudobulk: cells per replicate match replicates.tsv",
      (reps.set_index("replicate")["n_cells"] == n.reindex(reps["replicate"]).values).all())
tot = rep_ins.groupby("replicate")["count"].sum()
check("pseudobulk: insertions per replicate match replicates.tsv",
      (reps.set_index("replicate")["n_insertions"] == tot.reindex(reps["replicate"]).values).all())
bad = []
for rep, cs in rep_cells.groupby("replicate")["barcode"]:
    mine = (ins[ins["barcode"].isin(cs)].groupby(["chrom", "pos"]).size()
            .rename("count").reset_index().rename(columns={"pos": "start"}))
    theirs = rep_ins[rep_ins["replicate"] == rep][["chrom", "start", "count"]]
    merged = mine.merge(theirs, on=["chrom", "start"], how="outer", suffixes=("_mine", "_archr"))
    if merged.isna().any().any() or not (merged["count_mine"] == merged["count_archr"]).all():
        bad.append(rep)
check("pseudobulk: insertions equal both fragment ends (start, end - 1) recomputed from fragments",
      not bad, f"mismatch in {bad}" if bad else f"{len(reps)} replicates")

# --- Peak matrix ----------------------------------------------------------------------------
counts = mtx("peak_matrix/counts")
pm_cells = pd.read_csv(ref / "peak_matrix/counts_cells.tsv", sep="\t")["cell"]
pm_peaks = pd.read_csv(ref / "peak_matrix/counts_peaks.tsv", sep="\t")["peak"]
check("peak matrix: cells x peaks in peak_set order",
      counts.shape == (len(cells), n_peaks) and (pm_peaks.values == peaks["peak"].values).all(),
      f"{counts.shape}")
cell_index = {b: i for i, b in enumerate(pm_cells)}
mine = np.zeros(counts.shape, dtype=np.int64)
for chrom, sub in ins.groupby("chrom"):
    p = peaks[peaks["chrom"] == chrom]
    starts, ends, idx = p["start"].to_numpy(), p["end"].to_numpy(), p.index.to_numpy()
    order = np.argsort(starts)
    starts, ends, idx = starts[order], ends[order], idx[order]
    k = np.searchsorted(starts, sub["pos"].to_numpy(), side="right") - 1
    hit = (k >= 0) & (sub["pos"].to_numpy() < ends[np.clip(k, 0, None)])
    rows = sub["barcode"].map(cell_index).to_numpy()[hit]
    np.add.at(mine, (rows, idx[k[hit]]), 1)
mine = np.minimum(mine, 4)
check("peak matrix: equals insertions in [start, end) per cell, capped at 4",
      np.array_equal(mine, counts.toarray()), f"{int(np.abs(mine - counts.toarray()).sum())} differing counts")

# --- Markers --------------------------------------------------------------------------------
markers = tsv("markers/markers.tsv")
sizes = markers.groupby(["test", "group"]).size()
check("markers: one row per peak for every test and group", (sizes == n_peaks).all(),
      f"{len(sizes)} test x group combinations")
matched = tsv("markers/matched_cells.tsv").merge(cells[["barcode", "CellType"]], on="barcode")
fg = matched[matched["role"] == "foreground"]
bg = matched[matched["role"] == "background"]
check("markers: foreground cells belong to the group, background cells do not",
      (fg["group"] == fg["CellType"]).all() and (bg["group"] != bg["CellType"]).all())
check("markers: background cells are unique within each group",
      not bg.duplicated(["test", "group", "barcode"]).any())
tt = markers[markers["test"] == "ttest"]
check("markers: t-test Variance equals VarianceBGD, ArchR's known defect (var1 = v2)",
      len(tt) > 0 and np.allclose(tt["Variance"], tt["VarianceBGD"], equal_nan=True))

# --- Motifs ---------------------------------------------------------------------------------
pwms = tsv("motifs/pwms.tsv")
check("motifs: PWM probabilities sum to 1 per position", np.allclose(pwms["prob_sum"], 1, atol=1e-3),
      f"largest deviation {np.abs(pwms['prob_sum'] - 1).max():.2e}")
matches = mtx("motifs/matches")
motif_names = pd.read_csv(ref / "motifs/matches_motifs.tsv", sep="\t")["motif"]
pos = tsv("motifs/positions.tsv")
pos_ok = []
peak_by_chrom = {c: g.sort_values("start") for c, g in peaks.groupby("chrom")}
for m_i, motif in enumerate(motif_names[:25]):
    p = pos[pos["motif"] == motif]
    hit_peaks = set()
    for chrom, sub in p.groupby("chrom"):
        pk = peak_by_chrom[chrom]
        s, e = pk["start"].to_numpy(), pk["end"].to_numpy()
        for a, b in zip(sub["start"], sub["end"]):
            hit_peaks.update(pk.index[(s < b) & (e > a)])
    pos_ok.append(set(matches[:, m_i].nonzero()[0]) == hit_peaks)
check("motifs: match matrix equals peaks overlapping a position (first 25 motifs)", all(pos_ok))

enr = tsv("motifs/enrichment.tsv")
sets = tsv("motifs/enrichment_peak_sets.tsv")
peak_row = {p: i for i, p in enumerate(peaks["peak"])}
bgd = tsv("chromvar/background_peaks.tsv").drop(columns="peak").to_numpy()
col_of = {m: i for i, m in enumerate(motif_names)}
# The marker table's row order (chromosomes in text order), which ArchR uses to index matches.
marker_order = markers[(markers["test"] == markers["test"].iloc[0]) & (markers["group"] == markers["group"].iloc[0])]["peak"]
marker_row = {p: i for i, p in enumerate(marker_order)}
matches_marker_order = matches[np.array([peak_row[p] for p in marker_order])]
ok_p, ok_adj, ok_bh, ok_aligned, ok_archr_bgd, n_bgd_aligned_equal = [], [], [], [], [], []
for (cut, bgname, grp), e in enr.groupby(["cutoff", "background", "group"]):
    selected = sets[(sets["cutoff"] == cut) & (sets["group"] == grp)]["peak"]
    rows = np.array([peak_row[p] for p in selected], dtype=int)
    universe = np.arange(n_peaks) if bgname == "all" else np.concatenate([rows, bgd[rows].ravel()])
    cols = e["motif"].map(col_of).to_numpy()
    k = np.asarray(matches[rows][:, cols].sum(axis=0)).ravel()
    K = np.asarray(matches[universe][:, cols].sum(axis=0)).ravel()
    p = hyper_sf(k, len(universe), K, len(rows))
    ok_aligned.append(np.array_equal(K, e["BackgroundFrequency_aligned"])
                      and (e["nBackground_aligned"] == len(universe)).all()
                      and np.allclose(p, e["pvalue_aligned"], rtol=1e-6, atol=1e-300)
                      and np.allclose(stats.false_discovery_control(e["pvalue_aligned"]), e["padj_bh_aligned"], rtol=1e-6))
    # ArchR's own numbers: p from its frequencies, its adjusted value, BH on its p.
    p_archr = hyper_sf(e["CompareFrequency"], e["nBackground"], e["BackgroundFrequency"], e["nCompare"])
    ok_p.append(np.allclose(p_archr, e["pvalue"], rtol=1e-6, atol=1e-300)
                and np.allclose(-np.log10(np.maximum(p_archr, 1e-300)), e["mlog10p"], atol=1e-3))
    ok_adj.append(np.allclose(np.maximum(e["mlog10p"] - np.log10(9), 0), e["mlog10Padj_archr"], atol=1e-6))
    ok_bh.append(np.allclose(stats.false_discovery_control(e["pvalue"]), e["padj_bh"], rtol=1e-6))
    if bgname == "all":
        ok_archr_bgd.append(np.array_equal(K, e["BackgroundFrequency"]))
    else:
        # Reproduce ArchR's indexing: positions in marker-table order, background peaks
        # (rows and values) in peak-set order, applied to matches in marker-table order.
        idx = np.array([marker_row[p] for p in selected], dtype=int)
        uni = np.concatenate([idx, bgd[idx].ravel()])
        K_archr = np.asarray(matches_marker_order[uni][:, cols].sum(axis=0)).ravel()
        ok_archr_bgd.append(np.array_equal(K_archr, e["BackgroundFrequency"]))
        if len(rows):
            n_bgd_aligned_equal.append(f"{grp} {int((K == e['BackgroundFrequency']).sum())}/{len(e)}")
check("enrichment: ArchR's p-values follow from its own frequencies", all(ok_p))
check("enrichment: ArchR's mlog10Padj = mlog10p - log10(9), its known defect", all(ok_adj))
check("enrichment: padj_bh is Benjamini-Hochberg over motifs", all(ok_bh))
check("enrichment: *_aligned columns recomputed from matches, peak sets and background peaks", all(ok_aligned))
check("enrichment: ArchR's background frequencies reproduced, bgdPeaks with its misaligned indexing",
      all(ok_archr_bgd),
      "motifs where ArchR's bgdPeaks background equals the aligned one: " + (", ".join(n_bgd_aligned_equal) or "no marker peaks"))

# --- chromVAR -------------------------------------------------------------------------------
check("chromVAR: 50 background peaks per peak, valid 0-based rows",
      bgd.shape == (n_peaks, 50) and bgd.min() >= 0 and bgd.max() < n_peaks)
for kind in ["deviations", "z"]:
    a = tsv(f"chromvar/{kind}.tsv").set_index("barcode")
    path = ref / f"chromvar/chromvar_package_{kind}.tsv"
    if not path.exists():
        check(f"chromVAR: ArchR {kind} equal the chromVAR package's", False, "package output missing")
        continue
    b = pd.read_csv(path, sep="\t").set_index("barcode").loc[a.index, a.columns]
    both = a.notna().values & b.notna().values
    diff = float(np.abs(a.values[both] - b.values[both]).max())
    only_archr = int((a.notna().values & b.isna().values).sum())
    # chromVAR sets a value to NA when the expected count is below 1; ArchR only when it is 0.
    check(f"chromVAR: ArchR {kind} equal the chromVAR package's where both report a value",
          diff < 1e-8 and int((a.isna().values & b.notna().values).sum()) == 0,
          f"max difference {diff:.1e}; {only_archr} cell-motif values NA in chromVAR only")

# --- Tracks ---------------------------------------------------------------------------------
regions = tsv("tracks/regions.tsv")
bins = tsv("tracks/bins.tsv")
cell_group = cells.set_index("barcode")["CellType"]
track_ok = []
for _, reg in regions.iterrows():
    f = frags[(frags["chrom"] == reg["chrom"]) & (frags["start"] < reg["end"]) & (frags["end"] > reg["start"])]
    b = bins[bins["region"] == reg["region"]]
    tiles = set(b["tile"])
    # ArchR bins 1-based positions: tile = floor(pos1 / 100) * 100.
    start_tile = (f["start"] + 1) // 100 * 100
    end_tile = f["end"] // 100 * 100
    one = pd.DataFrame({"cell": f["barcode"], "tile": start_tile})
    both = pd.concat([one, pd.DataFrame({"cell": f["barcode"], "tile": end_tile})])
    for col, df, unique in [("cells_start_only", one, True), ("cells_both_ends", both, True),
                            ("insertions_both_ends", both, False)]:
        df = df[df["tile"].isin(tiles)].assign(group=lambda d: d["cell"].map(cell_group))
        if unique:
            df = df.drop_duplicates(["cell", "tile"])
        got = df.groupby(["group", "tile"]).size()
        exp = b.set_index(["group", "tile"])[col]
        track_ok.append(got.reindex(exp.index, fill_value=0).equals(exp.astype(got.dtype)))
check("tracks: bin values recomputed from fragments", all(track_ok), f"{len(regions)} regions")
archr = tsv("tracks/archr_plot_values.tsv")
m = archr[archr["value"] > 0].merge(bins, on=["region", "group", "tile"])
check("tracks: ArchR's plotted values = cells_start_only x scale",
      len(m) > 0 and np.allclose(m["value"], m["cells_start_only"] * m["scale"]), f"{len(m)} tiles")

# --- Pseudobulk rules -----------------------------------------------------------------------
rules = ref / "pseudobulk_rules" / "replicates.tsv"
if rules.exists():
    rr = pd.read_csv(rules, sep="\t")
    check("pseudobulk rules: 14 scenarios exported", rr["scenario"].nunique() == 14)
else:
    check("pseudobulk rules: 14 scenarios exported", False, "run 01_pseudobulk_rules.R")

# --- Report ---------------------------------------------------------------------------------
width = max(len(r[0]) for r in results)
for name, ok, detail in results:
    print(f"{'PASS' if ok else 'FAIL'}  {name:<{width}}  {detail}")
n_fail = sum(not ok for _, ok, _ in results)
print(f"\n{len(results) - n_fail} of {len(results)} checks passed")
sys.exit(1 if n_fail else 0)
