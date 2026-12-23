"""tl.match_motifs, tl.match_regions and tl.region_enrichment (checklist item 6).

The reference is ArchR 1.0.3 on PBSmall (`tests/data/archr_reference/motifs`), whose motif
matches come from motifmatchr 1.32.0. Up to 1.36.0 motifmatchr adds the peak background to
log-odds scores instead of subtracting it, so ArchR's hits are reproduced by feeding ArchR's
own matrices to the scanner, and the default scoring is checked against motifmatchr run
with the background term cancelled (`scripts/archr_reference/04_motif_matching.R`).
"""
import gzip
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

REF = Path(__file__).parent / "data" / "archr_reference"
MOTIFS = REF / "motifs"
PVALUE = 5e-5


@pytest.fixture(scope="module")
def peak_fasta(tmp_path_factory):
    """The 1,744 PBSmall peaks' hg19 sequences, one record per peak, as a plain FASTA."""
    path = tmp_path_factory.mktemp("fasta") / "peaks.fa"
    with gzip.open(MOTIFS / "peak_sequences.fa.gz", "rt") as f:
        path.write_text(f.read())
    return path


@pytest.fixture(scope="module")
def peaks():
    """ArchR's peaks, in its order, and the matching regions of the test FASTA."""
    names = pd.read_csv(MOTIFS / "matches_peaks.tsv", sep="\t")["peak"].tolist()
    regions = []
    for p in names:
        chrom, span = p.split(":")
        start, end = map(int, span.split("-"))
        regions.append(f"{chrom}_{start}_{end}:0-{end - start}")
    return names, regions


@pytest.fixture(scope="module")
def human():
    return snap.datasets.chromvar_motifs("human")


@pytest.fixture(scope="module")
def archr_values():
    """ArchR's motifs as stored, natural-log odds against 0.25, in ArchR's order."""
    pwm = pd.read_csv(MOTIFS / "pwms.tsv", sep="\t")
    order = pd.read_csv(MOTIFS / "motifs.tsv", sep="\t")["motif"].tolist()
    values = {
        m: g.sort_values("position")[["value_A", "value_C", "value_G", "value_T"]].to_numpy()
        for m, g in pwm.groupby("motif")
    }
    return order, [values[m] for m in order]


def _composition(fasta: Path) -> np.ndarray:
    counts = np.zeros(4)
    for line in fasta.read_text().splitlines():
        if not line.startswith(">"):
            s = line.upper()
            counts += [s.count(b) for b in "ACGT"]
    return counts / counts.sum()


def _to_genome(positions: pl.DataFrame) -> pd.DataFrame:
    """Positions on the per-peak records, moved to hg19 coordinates."""
    df = positions.to_pandas()
    parts = df["chrom"].str.rsplit("_", n=2, expand=True)
    offset = parts[1].astype(np.int64)
    return pd.DataFrame({
        "motif": df["motif"],
        "chrom": parts[0],
        "start": offset + df["start"].astype(np.int64),
        "end": offset + df["end"].astype(np.int64),
        "strand": df["strand"],
        "score": df["score"],
        "peak": df["peak"],
    })


def test_shipped_human_motifs_are_archrs(human):
    motifs = pd.read_csv(MOTIFS / "motifs.tsv", sep="\t")
    assert [m.id for m in human] == motifs["motif"].tolist()
    # ArchR names a motif TF_index (.summarizeChromVARMotifs), taking the TF from the CIS-BP
    # id where chromVARmotifs' own name is a "LINE" placeholder: three motifs.
    assert [m.name for m in human] == [m.id.rsplit("_", 1)[0] for m in human]
    renamed = [(m.name, tf) for m, tf in zip(human, motifs["tf"]) if m.name != tf]
    assert renamed == [("ZNF75C", "LINE4118"), ("DUX1", "LINE11277"), ("DUX3", "LINE11282")]
    ids = pd.read_csv(Path(snap.__file__).parent / "data" / "motifs" / "chromvar_human_pwms_v2.ids.tsv.gz", sep="\t")
    assert ids["id"].tolist() == motifs["motif"].tolist() and ids["cisbp_id"].tolist() == motifs["id"].tolist()
    pwm = pd.read_csv(MOTIFS / "pwms.tsv", sep="\t")
    probs = {
        m: g.sort_values("position")[["prob_A", "prob_C", "prob_G", "prob_T"]].to_numpy()
        for m, g in pwm.groupby("motif")
    }
    worst = max(np.abs(m.probability - probs[m.id]).max() for m in human)
    assert worst < 1e-11


def test_shipped_mouse_motifs():
    mouse = snap.datasets.chromvar_motifs("mouse")
    assert len(mouse) == 884
    assert len({m.id for m in mouse}) == 884
    assert mouse[0].id.endswith("_1") and all(m.name for m in mouse)
    for m in mouse:
        assert np.allclose(m.probability.sum(axis=1), 1.0, atol=1e-9)
    with pytest.raises(ValueError, match="species"):
        snap.datasets.chromvar_motifs("rat")


def test_archrs_matrices_give_every_archr_hit(peak_fasta, peaks, archr_values, tmp_path):
    """ArchR's matrices, ln(p/0.25) + ln(bg/0.25), through the same scanner and cut-off rule."""
    names, regions = peaks
    ids, values = archr_values
    bg = _composition(peak_fasta)
    matrices = [v + np.log(bg / 0.25) for v in values]
    out = internal._match_score_matrices(
        str(peak_fasta), regions, matrices, ids, bg.tolist(), PVALUE, str(tmp_path / "archr.parquet")
    )
    ours = _to_genome(pl.read_parquet(tmp_path / "archr.parquet"))
    ref = pd.read_csv(MOTIFS / "positions.tsv", sep="\t")
    key = ["motif", "chrom", "start", "strand"]
    merged = ours.merge(ref, on=key, how="outer", indicator=True, suffixes=("", "_archr"))
    assert (merged["_merge"] == "both").sum() == len(ref) == 127_953
    assert (merged["_merge"] == "right_only").sum() == 0
    # The one hit ArchR lacks: a 6 bp motif ending on the peak's last base, which MOODS'
    # end-of-sequence loop drops (scanner.cpp, `size() < end - i`).
    extra = merged.loc[merged["_merge"] == "left_only", key].values.tolist()
    assert extra == [["NFIC_740", "chr5", 156994398, "+"]]
    both = merged[merged["_merge"] == "both"]
    assert np.abs(both["score"] - both["score_archr"]).max() < 1e-12
    assert out["n_hits"] == len(ours)

    # The peak x motif matrix is ArchR's, but for that one hit's peak.
    x = sp.csr_matrix((np.ones(len(out["indices"]), bool), out["indices"], out["indptr"]),
                      shape=(len(regions), len(ids)))
    archr = scipy.io.mmread(MOTIFS / "matches.mtx").tocsr().astype(bool)
    assert pd.read_csv(MOTIFS / "matches_motifs.tsv", sep="\t").iloc[:, 0].tolist() == ids
    diff = (x != archr).nonzero()
    assert [(names[i], ids[j]) for i, j in zip(*diff)] == [("chr5:156993903-156994404", "NFIC_740")]


def test_default_scores_equal_motifmatchr_with_the_background_subtracted(peak_fasta, peaks, human, tmp_path):
    names, regions = peaks
    hits = snap.tl.match_motifs(regions, human, peak_fasta, positions_file=tmp_path / "hits.parquet")
    assert np.allclose(hits.uns["motif_matching"]["background"], _composition(peak_fasta), rtol=0, atol=1e-15)
    positions = _to_genome(pl.read_parquet(tmp_path / "hits.parquet"))

    counts = pd.read_csv(MOTIFS / "motifmatchr_fixed_counts.tsv", sep="\t").set_index("motif")["n_hits"]
    ours = positions.groupby("motif").size().reindex(counts.index, fill_value=0)
    # Equal for every motif but one hit, the window MOODS drops at the end of a sequence (see
    # test_archrs_matrices_give_every_archr_hit), which is a hit under either scoring.
    assert (ours - counts)[ours != counts].to_dict() == {"NFIC_740": 1}
    last = positions[(positions["motif"] == "NFIC_740") & (positions["start"] == 156994398)]
    assert last[["chrom", "end", "strand"]].values.tolist() == [["chr5", 156994404, "+"]]
    assert counts.sum() == 161_016
    assert hits.uns["motif_matching"]["n_hits"] == len(positions) == 161_017

    ref = pd.read_csv(MOTIFS / "motifmatchr_fixed_positions.tsv", sep="\t")
    picked = positions[positions["motif"].isin(set(ref["motif"]))]
    key = ["motif", "chrom", "start", "end", "strand"]
    merged = picked.merge(ref, on=key, how="outer", indicator=True, suffixes=("", "_r"))
    assert (merged["_merge"] == "both").all() and len(merged) == len(ref)
    # 33 of chromVARmotifs' matrices have rows that sum to 1 only within 4e-7 (one of them,
    # DMRT2_307, is among the 40). motifmatchr takes them as they are and the scanner scales
    # each row to sum to 1, which moves every score of such a motif by the same amount. The rest
    # is the 12 significant digits of the shipped probabilities, summed over up to 30 positions.
    pwm = pd.read_csv(MOTIFS / "pwms.tsv", sep="\t")
    shift = -np.log(pwm["prob_sum"]).groupby(pwm["motif"]).sum()
    assert np.abs(merged["score"] - merged["score_r"] - merged["motif"].map(shift)).max() < 1e-10

    # A peak holds a motif exactly where a hit of it lies in the peak.
    x = hits.X.tocsr()
    expected = sp.csr_matrix(
        (np.ones(len(positions), bool),
         (positions["peak"].to_numpy(), pd.Index(hits.var_names).get_indexer(positions["motif"]))),
        shape=x.shape,
    ).astype(bool)
    assert (x != expected).nnz == 0
    assert hits.var["n_peaks"].tolist() == np.asarray(x.sum(axis=0)).ravel().tolist()


def test_result_layout(peak_fasta, peaks, human, tmp_path):
    _, regions = peaks
    motifs = human[:30]
    hits = snap.tl.match_motifs(regions[:200], motifs, peak_fasta, positions_file=tmp_path / "p.parquet")
    assert hits.shape == (200, 30)
    assert hits.X.dtype == bool and sp.issparse(hits.X)
    assert list(hits.obs_names) == regions[:200]
    assert list(hits.var_names) == [m.id for m in motifs]
    assert list(hits.var.columns) == ["name", "family", "width", "threshold", "max_score", "n_peaks"]
    assert hits.var["width"].tolist() == [m.width for m in motifs]
    # GC over the whole peak, as ArchR's peak GC.
    seq = {}
    for line in peak_fasta.read_text().splitlines():
        if line.startswith(">"):
            name = line[1:]
        else:
            seq[name] = line
    first = seq[regions[0].split(":")[0]]
    assert hits.obs["gc"].iloc[0] == pytest.approx((first.count("G") + first.count("C")) / len(first))
    info = hits.uns["motif_matching"]
    assert info["pvalue"] == PVALUE and info["positions_file"] == str(tmp_path / "p.parquet")

    positions = pl.read_parquet(tmp_path / "p.parquet")
    assert positions.columns == ["chrom", "start", "end", "strand", "score", "motif", "peak"]
    assert positions.schema["start"] == pl.UInt64 and positions.schema["peak"] == pl.UInt32
    assert positions.sort(["chrom", "start"], maintain_order=True).equals(positions)
    width = dict(zip(hits.var_names, hits.var["width"]))
    assert (positions["end"] - positions["start"]).to_list() == [width[m] for m in positions["motif"]]
    assert set(positions["strand"].unique()) == {"+", "-"}
    threshold = dict(zip(hits.var_names, hits.var["threshold"]))
    best = dict(zip(hits.var_names, hits.var["max_score"]))
    assert all(threshold[m] <= s <= best[m] + 1e-12 for s, m in zip(positions["score"], positions["motif"]))
    # The best score is each position's best log-odds, summed.
    bg = info["background"]
    p0 = motifs[0].probability / motifs[0].probability.sum(axis=1, keepdims=True)
    assert hits.var["max_score"].iloc[0] == pytest.approx(np.log(p0 / bg).max(axis=1).sum(), abs=1e-9)

    # The result writes to h5ad and reads back.
    hits.write(tmp_path / "hits.h5ad")
    back = snap.read(tmp_path / "hits.h5ad", backed=None)
    assert (back.X != hits.X).nnz == 0
    pd.testing.assert_frame_equal(back.var, hits.var, check_categorical=False)
    assert back.var["family"].isna().all() and back.obs.equals(hits.obs)


def _backed(names, path):
    out = snap.AnnData(filename=str(path), X=sp.csr_matrix((3, len(names)), dtype=np.float32))
    out.obs_names = ["c1", "c2", "c3"]
    out.var_names = list(names)
    return out


def test_every_kind_of_peak_input_gives_the_same_result(peak_fasta, peaks, human, tmp_path):
    _, regions = peaks
    regions, motifs = regions[:150], human[:40]
    expected = snap.tl.match_motifs(regions, motifs, peak_fasta)

    def same(result):
        assert (result.X != expected.X).nnz == 0
        assert result.obs.equals(expected.obs) and result.var.equals(expected.var)

    memory = AnnData(X=sp.csr_matrix((3, len(regions)), dtype=np.float32))
    memory.var_names = regions
    same(snap.tl.match_motifs(memory, motifs, peak_fasta))

    backed = _backed(regions, tmp_path / "b.h5ad")
    same(snap.tl.match_motifs(backed, motifs, peak_fasta))
    backed.close()

    _backed(regions, tmp_path / "one.h5ad").close()
    _backed(regions, tmp_path / "two.h5ad").close()
    dataset = snap.AnnDataSet(
        adatas=[("one", str(tmp_path / "one.h5ad")), ("two", str(tmp_path / "two.h5ad"))],
        filename=str(tmp_path / "set.h5ads"),
    )
    same(snap.tl.match_motifs(dataset, motifs, peak_fasta))
    dataset.close()

    bed = tmp_path / "peaks.bed.gz"
    with gzip.open(bed, "wt") as f:
        f.write("track name=peaks\n# a comment\n")
        for r in regions:
            chrom, span = r.split(":")
            f.write("\t".join([chrom, *span.split("-"), "x"]) + "\n")
    same(snap.tl.match_motifs(bed, motifs, peak_fasta))
    genome = snap.genome.Genome(fasta=peak_fasta, annotation=peak_fasta)
    same(snap.tl.match_motifs(regions, motifs, genome))

    # Batches and threads change nothing; the background follows the peaks scanned.
    import snapatac2.tools._motif_match as module
    old = module._BATCH_SIZE
    module._BATCH_SIZE = 7
    try:
        same(snap.tl.match_motifs(regions, motifs, peak_fasta, n_jobs=1))
    finally:
        module._BATCH_SIZE = old


def _write_fasta(path, records):
    path.write_text("".join(f">{k}\n{v}\n" for k, v in records.items()))
    return path


def _sharp(name, site):
    rows = []
    for b in site:
        row = np.full(4, 0.01)
        row["ACGT".index(b)] = 0.97
        rows.append(row)
    return snap.PyDNAMotif(name, np.array(rows))


def test_other_letters_case_and_short_peaks(tmp_path):
    motif = _sharp("gattaca", "GATTACA")
    fasta = _write_fasta(tmp_path / "g.fa", {
        "upper": "CCGATTACACC" + "A" * 20,
        "lower": "ccgattacacc" + "a" * 20,
        "with_n": "CCGATNACACC" + "A" * 20,
        "with_r": "CCGATRACACC" + "A" * 20,
        "short": "GATTAC",
    })
    regions = ["upper:0-31", "lower:0-31", "with_n:0-31", "with_r:0-31", "short:0-6"]
    hits = snap.tl.match_motifs(regions, [motif], fasta, background="uniform", pvalue=1e-4)
    assert hits.X.toarray().ravel().tolist() == [True, True, False, False, False]
    # The old scanner scores other letters as N instead of raising (defect 10).
    scanner = motif.with_nucl_prob()
    assert 11 in [h[0] for h in scanner.find("CCGATRACACCGATTACA", pvalue=1e-4)]


def test_a_motif_without_hits_stays_and_backgrounds(tmp_path):
    fasta = _write_fasta(tmp_path / "g.fa", {"c": "ACGT" * 50})
    motifs = [_sharp("gattaca", "GATTACA"), _sharp("acgtacg", "ACGTACG")]
    hits = snap.tl.match_motifs(["c:0-200"], motifs, fasta)
    assert hits.var_names.tolist() == ["gattaca", "acgtacg"]
    assert hits.var["n_peaks"].tolist() == [0, 1]
    assert np.allclose(hits.uns["motif_matching"]["background"], 0.25)
    given = snap.tl.match_motifs(["c:0-200"], motifs, fasta, background=[2, 1, 1, 2])
    assert np.allclose(given.uns["motif_matching"]["background"], [1 / 3, 1 / 6, 1 / 6, 1 / 3])


def test_n_jobs_below_one_uses_every_thread(tmp_path):
    """SnapATAC2's `n_jobs=-1` for every thread; it once raised OverflowError."""
    fasta = _write_fasta(tmp_path / "g.fa", {"c": "ACGT" * 50 + "GATTACA" * 3})
    motifs = [_sharp("gattaca", "GATTACA"), _sharp("acgtacg", "ACGTACG")]
    one = snap.tl.match_motifs(["c:0-221"], motifs, fasta, n_jobs=1)
    assert one.var["n_peaks"].tolist() == [1, 1]
    for n in (0, -1):
        every = snap.tl.match_motifs(["c:0-221"], motifs, fasta, n_jobs=n)
        assert (every.X != one.X).nnz == 0


def test_the_positions_file_is_recorded_absolute(tmp_path, monkeypatch):
    """So that the browser finds it from another working directory."""
    fasta = _write_fasta(tmp_path / "g.fa", {"c": "ACGT" * 50})
    monkeypatch.chdir(tmp_path)
    hits = snap.tl.match_motifs(["c:0-200"], [_sharp("acgtacg", "ACGTACG")], fasta,
                                positions_file="p.parquet")
    recorded = hits.uns["motif_matching"]["positions_file"]
    assert recorded == str((tmp_path / "p.parquet").resolve())
    assert Path(recorded).exists()


def test_bad_input_is_refused(tmp_path):
    fasta = _write_fasta(tmp_path / "g.fa", {"c": "ACGT" * 50})
    motif = _sharp("m", "GATTACA")
    with pytest.raises(ValueError, match="repeated"):
        snap.tl.match_motifs(["c:0-10", "c:0-10"], [motif], fasta)
    with pytest.raises(ValueError, match="motif ids"):
        snap.tl.match_motifs(["c:0-10"], [motif, motif], fasta)
    with pytest.raises(ValueError, match="chrom:start-end"):
        snap.tl.match_motifs(["c:10-10"], [motif], fasta)
    with pytest.raises(ValueError, match="chrom:start-end"):
        snap.tl.match_motifs(["c-10"], [motif], fasta)
    with pytest.raises(ValueError, match="pvalue"):
        snap.tl.match_motifs(["c:0-10"], [motif], fasta, pvalue=1.5)
    with pytest.raises(ValueError, match="background"):
        snap.tl.match_motifs(["c:0-10"], [motif], fasta, background="genome")
    with pytest.raises(ValueError, match="background"):
        snap.tl.match_motifs(["c:0-10"], [motif], fasta, background=[1, 1, 1])
    with pytest.raises(FileNotFoundError):
        snap.tl.match_motifs(["c:0-10"], [motif], tmp_path / "missing.fa")
    with pytest.raises(RuntimeError, match="chrX:0-10"):
        snap.tl.match_motifs(["chrX:0-10"], [motif], fasta)
    with pytest.raises(RuntimeError, match="past the end"):
        snap.tl.match_motifs(["c:150-250"], [motif], fasta)
    with pytest.raises(ValueError, match="empty"):
        snap.tl.match_motifs(["c:0-10"], [], fasta)


def test_match_regions(tmp_path):
    peaks = ["chr1:100-200", "chr1:300-400", "chr2:100-200"]
    bed = tmp_path / "set.bed"
    bed.write_text("browser position chr1\n#comment\nchr1\t199\t250\tname\t0\t+\n")
    sets = snap.tl.match_regions(peaks, {
        "file": bed,
        "touching": ["chr1:200-300"],
        "chr2": ["chr2:0-1000", "chr2:150-160"],
    })
    assert sets.X.toarray().tolist() == [[True, False, False], [False, False, False], [False, False, True]]
    assert sets.var["n_regions"].tolist() == [1, 1, 2]
    assert sets.var["n_peaks"].tolist() == [1, 0, 1]
    assert list(sets.obs_names) == peaks
    with pytest.raises(ValueError, match="empty"):
        snap.tl.match_regions(peaks, {})
    with pytest.raises(ValueError, match="not a BED record"):
        (tmp_path / "bad.bed").write_text("chr1\tx\t10\n")
        snap.tl.match_regions(peaks, {"bad": tmp_path / "bad.bed"})


def test_a_region_set_that_overlaps_nothing_warns(caplog):
    with caplog.at_level(logging.WARNING):
        sets = snap.tl.match_regions(["chr1:100-200"], {"far": ["chr9:0-10"]})
    assert sets.var["n_peaks"].tolist() == [0]
    assert "far" in caplog.text


@pytest.fixture(scope="module")
def archr_matches():
    x = scipy.io.mmread(MOTIFS / "matches.mtx").tocsr().astype(bool)
    peaks = pd.read_csv(MOTIFS / "matches_peaks.tsv", sep="\t")["peak"].tolist()
    motifs = pd.read_csv(MOTIFS / "matches_motifs.tsv", sep="\t").iloc[:, 0].tolist()
    adata = AnnData(X=x, obs=pd.DataFrame(index=peaks), var=pd.DataFrame(index=motifs))
    bgd = pd.read_csv(REF / "chromvar" / "background_peaks.tsv", sep="\t")
    assert bgd["peak"].tolist() == peaks
    return adata, bgd.drop(columns="peak").to_numpy()


@pytest.mark.parametrize("cutoff", ["relaxed", "default"])
def test_enrichment_equals_archrs_on_archrs_matches(archr_matches, cutoff, caplog):
    adata, bgd = archr_matches
    sets = pd.read_csv(MOTIFS / "enrichment_peak_sets.tsv", sep="\t")
    enrichment = pd.read_csv(MOTIFS / "enrichment.tsv", sep="\t")
    groups = sorted(enrichment["group"].unique())
    regions = {g: sets.loc[(sets["cutoff"] == cutoff) & (sets["group"] == g), "peak"].tolist() for g in groups}
    with caplog.at_level(logging.WARNING):
        results = {
            "all": snap.tl.region_enrichment(regions, adata),
            "bgdPeaks": snap.tl.region_enrichment(regions, adata, background=bgd),
        }
    for background, result in results.items():
        for g in groups:
            ref = enrichment[(enrichment["cutoff"] == cutoff) & (enrichment["group"] == g)
                             & (enrichment["background"] == background)].set_index("motif").loc[adata.var_names]
            ours = result[g]
            aligned = "_aligned" if background == "bgdPeaks" else ""
            np.testing.assert_allclose(ours["p-value"].to_numpy(), ref[f"pvalue{aligned}"], rtol=1e-12, atol=0)
            np.testing.assert_allclose(ours["adjusted p-value"].to_numpy(), ref[f"padj_bh{aligned}"], rtol=1e-12, atol=0)
            assert ours["n_regions"].to_list() == ref["nCompare"].tolist()
            assert ours["n_regions_with"].to_list() == ref["CompareFrequency"].tolist()
            assert ours["n_background"].to_list() == ref[f"nBackground{aligned}"].tolist()
            assert ours["n_background_with"].to_list() == ref[f"BackgroundFrequency{aligned}"].tolist()
    if cutoff == "default":
        assert "has no peaks" in caplog.text
        assert results["all"]["B"]["log2(fold change)"].is_nan().all()


def test_enrichment_output_and_the_plot(archr_matches):
    adata, _ = archr_matches
    sets = pd.read_csv(MOTIFS / "enrichment_peak_sets.tsv", sep="\t")
    regions = {g: d["peak"].tolist() for g, d in sets.groupby("group")}
    result = snap.tl.region_enrichment(regions, adata)
    assert list(result) == ["B", "M", "T"]
    for table in result.values():
        assert table.columns == ["id", "name", "family", "log2(fold change)", "p-value", "adjusted p-value",
                                 "n_regions", "n_regions_with", "n_background", "n_background_with"]
        assert table["id"].to_list() == list(adata.var_names)
        # Without name and family columns, names are the ids and families are missing.
        assert table["name"].to_list() == list(adata.var_names) and table["family"].null_count() == len(table)
        k, n = table["n_regions_with"].to_numpy(), table["n_regions"].to_numpy()
        kb, nb = table["n_background_with"].to_numpy(), table["n_background"].to_numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            np.testing.assert_allclose(table["log2(fold change)"].to_numpy(), np.log2((k / n) / (kb / nb)))
    # Groups lacking a motif have p = 1 for it, which the plot used to turn into log(0) and
    # an infinite value its clustering refused.
    assert any((t["p-value"] == 1).any() for t in result.values())
    pytest.importorskip("plotly")
    assert snap.pl.motif_enrichment(result, max_fdr=0.5, show=False) is not None


def test_enrichment_refuses_bad_input(archr_matches, tmp_path):
    adata, bgd = archr_matches
    peaks = list(adata.obs_names[:3])
    with pytest.raises(ValueError, match="not rows of annotations"):
        snap.tl.region_enrichment({"A": peaks + ["chr1:1-2"]}, adata)
    with pytest.raises(ValueError, match="repeats"):
        snap.tl.region_enrichment({"A": peaks + peaks[:1]}, adata)
    with pytest.raises(ValueError, match="shape"):
        snap.tl.region_enrichment({"A": peaks}, adata, background=bgd[:10])
    with pytest.raises(ValueError, match="integer"):
        snap.tl.region_enrichment({"A": peaks}, adata, background=bgd.astype(float))
    with pytest.raises(ValueError, match="lie in"):
        snap.tl.region_enrichment({"A": peaks}, adata, background=bgd + adata.n_obs)
    with pytest.raises(ValueError, match="background"):
        snap.tl.region_enrichment({"A": peaks}, adata, background="matched")
    with pytest.raises(TypeError, match="in-memory AnnData"):
        snap.tl.region_enrichment({"A": peaks}, adata.X)


def test_region_enrichment_takes_match_motifs_and_names(peak_fasta, peaks, human):
    names, regions = peaks
    hits = snap.tl.match_motifs(regions, human, peak_fasta)
    sets = pd.read_csv(MOTIFS / "enrichment_peak_sets.tsv", sep="\t")
    region_of = dict(zip(names, regions))
    groups = {g: [region_of[p] for p in d["peak"]] for g, d in sets.groupby("group")}
    result = snap.tl.region_enrichment(groups, hits)
    table = result["T"]
    assert table["name"].to_list() == [m.name for m in human]
    assert table["family"].null_count() == len(human)
    assert table["n_regions"].unique().to_list() == [88]
    x = hits.X.tocsr()
    rows = pd.Index(hits.obs_names).get_indexer(groups["T"])
    assert table["n_regions_with"].to_list() == np.asarray(x[rows].sum(axis=0)).ravel().tolist()
    assert table["n_background_with"].to_list() == hits.var["n_peaks"].tolist()


def test_read_motifs_reads_gzip_and_names_a_missing_file(tmp_path):
    shipped = Path(snap.__file__).parent / "data" / "motifs" / "chromvar_human_pwms_v2.meme.gz"
    plain = tmp_path / "motifs.meme"
    with gzip.open(shipped, "rt") as f:
        plain.write_text(f.read())
    a, b = snap.read_motifs(str(plain)), snap.read_motifs(str(shipped))
    assert [m.id for m in a] == [m.id for m in b] and len(a) == 870
    assert all(np.array_equal(x.probability, y.probability) for x, y in zip(a, b))
    with pytest.raises(Exception, match="could not read motif file.*no such file"):
        snap.read_motifs(str(tmp_path / "missing.meme"))
