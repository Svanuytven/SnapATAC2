# ArchR reference values for the SnapATAC2 fork

Checklist item 0. These scripts run ArchR 1.0.3 on its own test data and export the result of
every step the fork will reimplement, as plain text the SnapATAC2 tests can read without R:
pseudobulk replicates, peak calling, the peak matrix, marker peaks, motif matches and
enrichment, background peaks, chromVAR and browser-track values.

The test data are ArchR's `PBSmall.tsv.gz`: 150 cells (B, M and T, 50 each) on hg19 chr5 and
chr11. Groups are the known cell types (the first letter of the barcode), so no clustering
is involved. 127 cells pass QC (B 45, M 33, T 49).

## Files

| File | What it does |
|---|---|
| `00_install.R` | Installs the R packages once, on a node with internet (a login node) |
| `01_pseudobulk_rules.R` | ArchR's replicate rules on 14 synthetic cases; no data, a few seconds |
| `02_archr_reference.R` | The ArchR run on PBSmall and the export; about 3 min, 1 core, under 8 GB |
| `03_check_reference.py` | Recomputes what it can from the fragment file and the export, without R |
| `04_motif_matching.R` | After `02`: the peaks' sequences, and motifmatchr's matches with the background subtracted as in motifmatchr 1.36.1, for `tl.match_motifs`; about 3 min |
| `05_chromvar.R` | After `02`: chromVAR's bins and sampler draws, ArchR's own background method and chromVAR's variability, for `tl.background_peaks`, `tl.chromvar` and `tl.variable_motifs`; seconds |
| `run_archr_reference.sh` | Slurm job that runs 01, 02 and 03 |
| `06_coaccessibility.R` | After `02`: an LSI of the peak matrix by ArchR's own `.computeLSI`, ArchR's seed cells, nearest cells and kept groups, and `addCoAccessibility`'s pairs, for `tl.co_accessibility`; seconds |
| `07_peak_to_gene.R` | After `02`: a synthetic expression matrix for PBSmall's cells, added with `addGeneExpressionMatrix`, and `addPeak2GeneLinks`' pairs, correlations and variance quantiles from the same groups as `06`, for `tl.peak_to_gene_links`; under a minute |
| `08_tf_regulators.R` | After `02`: `correlateMatrices` between `07`'s synthetic expression and the MotifMatrix z-scores of `02`, from the same groups as `06` and `07`, and the ArchR book's maxDelta and TF regulator rule, for `tl.tf_regulators`; under a minute |

## Requirements

- R 4.3 or later with ArchR 1.0.3 installed from your fork, the real
  `BSgenome.Hsapiens.UCSC.hg19` from Bioconductor, chromVAR, motifmatchr, and chromVARmotifs and
  presto from GitHub. `00_install.R` installs whatever is missing.
- MACS2 or MACS3. Prefer MACS3 3.x: SnapATAC2 calls peaks with MACS3, so the peak comparison is
  then like for like. `metadata.tsv` records which one ran.
- Python 3 with numpy, pandas and scipy 1.11 or later, for `03_check_reference.py`.

```bash
Rscript 00_install.R --archr_src $VSC_DATA/ArchR
```

ArchR's `configure` script only sends install-tracking requests (ipinfo.io, plausible.io) and
fails without internet. The installer skips it; by hand, use `R CMD INSTALL --no-configure ArchR`.

## Running

```bash
sbatch run_archr_reference.sh
# or with your paths:
sbatch --export=ALL,ARCHR_SRC=$VSC_DATA/ArchR,MACS=$VSC_DATA/miniforge3/envs/atac/bin/macs3,PYTHON=$VSC_DATA/miniforge3/envs/atac/bin/python run_archr_reference.sh
```

Uncomment `--clusters` and `--account` in the header if your cluster needs them. The job runs
`module purge` first, because modules can break MACS2 (`undefined symbol: __log_finite`).

By hand:

```bash
Rscript 01_pseudobulk_rules.R --out OUT
Rscript 02_archr_reference.R --out OUT --macs $(command -v macs3) --archr_src $VSC_DATA/ArchR
python -I 03_check_reference.py --reference OUT/reference \
  --fragments $(Rscript -e 'cat(system.file("testdata", "PBSmall.tsv.gz", package = "ArchR"))')
```

`02` exits with status 1 and the warning "Check before using these values" when ArchR is not
1.0.3, the hg19 BSgenome is not Bioconductor's, a group gets no peaks, the matched background
cells differ between marker tests, or the track values do not reproduce ArchR's plot.
`03` prints one PASS or FAIL line per check (25 checks) and exits with status 1 if any fails;
the Slurm job saves its report as `OUT/check_report.txt`.

## Settings

All settings are in the list `P` at the top of `02_archr_reference.R` and are written to
`metadata.tsv`. They are ArchR's defaults except:

| Setting | Value | Why |
|---|---|---|
| `min_frags` | 100 (default 1000) | As in ArchR's own tests; PBSmall cells are small |
| `cov_min_cells` | 20 (default 40) | Groups have 33 to 49 cells. B and T get two disjoint replicates; M gets two overlapping, resampled ones |
| `peak_min_cells` | 20 (default 25) | As in ArchR's own tests |
| Enrichment cutoffs | default and relaxed | The default `FDR <= 0.1 & Log2FC >= 0.5` selects no marker peaks on PBSmall; the relaxed `Pval <= 0.05 & Log2FC >= 0.5` selects B 73, M 82, T 88 |
| Track regions | CD3E and MS4A1, ±50 kb | The first two of CD3E, MS4A1, CD14 and CD74 found in the annotation |

## Output: `OUT/reference/`

Conventions:

- Intervals are 0-based and half-open (BED style), as in SnapATAC2. Peaks are named
  `chrom:start-end` in that convention (ArchR's 1-based start minus 1).
- Barcodes have no `PBSmall#` prefix, so they match the fragment file.
- Matrices are Matrix Market files, cells × features, with name files next to them
  (`counts_cells.tsv`, `counts_peaks.tsv`). The exception is `motifs/matches.mtx`, peaks × motifs.
- Peaks are in the order of `peaks/peak_set.tsv` everywhere. Background peak indices are 0-based
  rows of that file.
- Tab-separated, no quotes, `NA` for missing.
- `manifest.tsv` lists every file with its size and md5. `metadata.tsv` holds the settings,
  versions, the ArchR commit, the MACS version, the md5 of the fragment file and the run's own
  checks. `session_info.txt` is R's `sessionInfo()`.

| Folder | Files | Contents |
|---|---|---|
| `annotation/` | `chrom_sizes`, `genes`, `exons`, `tss`, `blacklist` | ArchR's hg19 test annotation |
| | `cells_prefilter.tsv`, `cells.tsv` | QC of all cells; cells passing QC with peak-matrix totals and normalisation factors |
| `pseudobulk_rules/` | `scenarios`, `replicates`, `replicate_cells` | Inputs and outcomes of the 14 replicate-rule cases (from `01`) |
| `pseudobulk/` | `replicates`, `replicate_cells`, `insertions` | PBSmall replicates, their cells, and insertion counts per position |
| `peaks/` | `replicate_summits`, `group_peaks`, `peak_set` | MACS summits per replicate, reproducible peaks per group, the union peak set with annotation and GC |
| `peak_matrix/` | `counts.mtx` | Insertions per cell and peak, capped at 4 |
| `gene_scores/` | `gene_scores.mtx` | ArchR gene scores |
| `markers/` | `markers`, `matched_cells`, `bias_values` | Statistics per test (wilcoxon, ttest, binomial), group and peak; the matched foreground and background cells; the bias values and quantiles used for matching |
| `motifs/` | `pwms`, `motifs`, `positions`, `matches.mtx` | CIS-BP v2 PWMs as stored and as probabilities, the scan background, motif positions in peaks, the peak × motif match matrix |
| | `enrichment`, `enrichment_peak_sets` | Hypergeometric enrichment per cutoff, background (`all`, `bgdPeaks`) and group, and the marker peaks each cutoff selects |
| | `peak_sequences.fa.gz`, `motifmatchr_fixed_counts`, `motifmatchr_fixed_positions` | From `04`: each peak's hg19 sequence as its own record, and motifmatchr's matches with corrected scores, counts for all 870 motifs and positions for 40 |
| `chromvar/` | `background_peaks`, `peak_bias` | 50 background peaks per peak; the insertions and GC they were matched on |
| | `deviations`, `z`, `variability` | ArchR's chromVAR output |
| | `chromvar_package_deviations`, `chromvar_package_z` | The chromVAR package on the same inputs |
| | `bins`, `grid`, `sampler_draws` | From `05`: chromVAR's whitened coordinates and bin of each peak, its grid, and 20,000 draws of its sampler for five peaks, counted per drawn peak |
| | `archr_method_neighbours`, `chromvar_package_variability` | From `05`: ArchR's `.ArchRBdgPeaks` on the same input, each row sorted; chromVAR's `computeVariability` without its bootstrap |
| `tracks/` | `regions`, `bins`, `archr_plot_values` | Track regions; per group and 100 bp tile the counts behind ArchR's track; ArchR's plotted values |
| `coaccessibility/` | `lsi`, `groups`, `pairs` | From `06`: the embedding with each cell's nFrags; ArchR's 500 seed cells with their 20 nearest cells and whether it kept the group; ArchR's pairs, once each, with its correlation, t statistic, p-value and FDR |
| `peak_to_gene/` | `lsi`, `groups`, `genes`, `expression.mtx.gz`, `pairs.tsv.gz` | From `07`: `06`'s embedding and groups; the synthetic expression's genes with their TSS and its counts, cells x genes in `lsi`'s order; every pair `addPeak2GeneLinks` tests, with its correlation, FDR and variance quantiles |
| `tf_regulators/` | `correlations`, `max_delta`, `regulators` | From `08`: every gene-motif pair `correlateMatrices` tests, with its correlation, Bonferroni-adjusted and raw p-value; each motif's maxDelta over the cell types; the book's table, one row per motif, with TFRegulator |

`tile` in `tracks/bins.tsv` is ArchR's tile start, computed from 1-based positions: tile `t`
holds 1-based positions `t` to `t + 99`, that is 0-based `[t - 1, t + 99)`.

## ArchR behaviour kept in the files

The files hold ArchR's numbers as ArchR computes them, defects included. Where ArchR is wrong, a
corrected column sits next to its own, so a test can assert either. `03` confirms each point.

1. **Motif enrichment, adjusted p-value.** `mlog10Padj` subtracts log10(9), the number of columns
   of ArchR's results table (`R/AnnotationPeaks.R`, line 1325), instead of correcting for the 870
   motifs. `mlog10p` is also rounded to 4 decimals. Corrected: `pvalue` (unrounded) and `padj_bh`.
2. **Motif enrichment against `bgdPeaks`: misaligned background.** `peakAnnoEnrichment` reorders
   the matches to the marker table, whose chromosomes are in text order (chr11 before chr5), but
   takes the background peaks, rows and values, in peak-set order (line 1266). ArchR's background
   counts are reproduced exactly only with that misaligned indexing; with the correct one, 7 to 11
   of 870 motifs agree. Every real genome is affected, since chr10 sorts before chr2 as text.
   Corrected: the `*_aligned` columns. Enrichment against `all` peaks is not affected.
3. **Browser tracks.** ArchR takes both insertions of a fragment from its start and then counts
   each cell once per tile. Its value is the number of cells with at least one fragment start in
   the tile × 10,000 / the group's total ReadsInTSS. `cells_start_only × scale` reproduces it;
   `cells_both_ends` and `insertions_both_ends` give the counts with both fragment ends.
4. **Marker t-test.** The `Variance` column holds the background variance (`var1 = v2`,
   `R/MarkerFeatures.R`, line 534), so it equals `VarianceBGD`.
5. **Pseudobulk.** A sample counts as passing with `>= minCells` cells but is kept only with
   `> minCells`; the case `two_samples_at_min_cells` in `pseudobulk_rules/` captures it.
6. **chromVAR.** ArchR's deviations and z-scores equal the chromVAR package's to 1e-14, except that
   chromVAR reports NA when a cell's expected count is below 1 and ArchR only when it is 0
   (`R/MatrixDeviations.R`, line 495). On PBSmall that is one motif in 41 cells.

## What has been tested

All three analysis scripts ran end to end, and all 25 checks passed, with R 4.5.3, ArchR 1.0.3
from fork commit 6feec354 and MACS3 3.0.5.

The values now in `tests/data/archr_reference/` come from a run on 22 December 2026 on real
hg19 sequence. The hg19 BSgenome of that run was built locally from NCBI's GRCh37 chr5 and
chr11, because Bioconductor could not be reached; it is genuine hg19 sequence but not
Bioconductor's package, and it reports itself as version 1.4.3.9000.
`tests/data/archr_reference/PROVENANCE.md` says exactly what was done and what is left to
check. An earlier trial run used a stand-in BSgenome of random sequence, which made everything
sequence-dependent (GC, motif matches, background peaks, enrichment, chromVAR) meaningless;
`02` refuses a BSgenome older than 1.4 for that reason.

To replace the export with one from Bioconductor's own package, run `00_install.R` and
`run_archr_reference.sh` on a machine that can reach Bioconductor, then diff `manifest.tsv`
against the one in the repository. `00_install.R` and `run_archr_reference.sh` have not been
run; the 22 December run installed the same packages from conda-forge and bioconda instead,
and called `01`, `02` and `03` by hand.

## Putting the files in the fork

The scripts and this README go to `scripts/archr_reference/`. `reference/` goes to
`tests/data/archr_reference/`, together with `check_report.txt`. It is about 25 MB; the largest
files are `motifs/positions.tsv` (4 MB), `annotation/exons.tsv` (2.6 MB),
`markers/markers.tsv` (2.2 MB) and the four chromVAR tables (2 MB each). Copy it as plain text. `.gitignore` ignores `*.gz`, so a gzipped file needs an exception there,
as `motifs/peak_sequences.fa.gz` has (`.gitattributes` keeps `*.gz` out of Git LFS). `OUT/work/` (the ArchR project, logs and the track
PDFs) does not go into the fork.
