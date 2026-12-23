# Provenance of these reference values

Produced by `scripts/archr_reference/01_pseudobulk_rules.R` and
`02_archr_reference.R`, checked by `03_check_reference.py`. `metadata.tsv`,
`manifest.tsv` and `session_info.txt` hold the full settings, file checksums and
package versions; this file records only what a reader cannot see there.

| | |
|---|---|
| Run | 22 December 2026, in a Linux container, 4 cores |
| ArchR | 1.0.3, installed from `Svanuytven/ArchR` commit `6feec354` |
| R | 4.5.3, packages from conda-forge and bioconda |
| MACS | MACS3 3.0.5, the same build SnapATAC2 itself calls (`.venv/bin/macs3`) |
| Fragments | ArchR's `inst/testdata/PBSmall.tsv.gz`, md5 `e8cc59dcb92c079dbfd9774447eb2065` |
| Checks | `02` reported no problems; `03` passed 25 of 25 (`check_report.txt`) |

## The hg19 sequence: read this before trusting anything sequence-dependent

`metadata.tsv` reports the genome as `BSgenome.Hsapiens.UCSC.hg19 1.4.3.9000`.
That is **not** Bioconductor's package. bioconductor.org, bioarchive and the
Galaxy depot are all unreachable from the container that produced this export,
so the package was built locally with `BSgenomeForge::forgeBSgenomeDataPkg()`
from sequence fetched from an allowed host. The `.9000` suffix marks it; the
real Bioconductor release is 1.4.3 exactly.

What went into it:

- `chr5.fna.gz` and `chr11.fna.gz` from
  `ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/001/405/GCF_000001405.13_GRCh37/GCF_000001405.13_GRCh37_assembly_structure/Primary_Assembly/assembled_chromosomes/FASTA/`,
  that is `NC_000005.9` and `NC_000011.9`, the GRCh37 primary reference assembly.
- Downloads verified against NCBI's own `md5checksums.txt`:
  `30fe9e241d01427b0a585553caa865b1` (chr5) and
  `7c875132a473e84dbece09352e3ef701` (chr11).
- FASTA headers renamed to `chr5` and `chr11`, sequence uppercased, nothing else
  changed.
- Lengths 180,915,260 and 135,006,516 bp, equal to ArchR's own `hg19test2`
  `chromSizes` and to UCSC hg19.

So the **sequence is genuine hg19** for the two chromosomes PBSmall uses: UCSC
hg19 takes its primary chromosomes from GRCh37 unchanged (only chrM differs, and
chrM is excluded here). The package holds those two chromosomes and no others,
which is all ArchR's `hg19test2` annotation declares.

Two consequences:

1. Anything sequence-dependent here (GC in `peaks/peak_set.tsv`,
   `motifs/`, `chromvar/background_peaks.tsv`, `chromvar/`, enrichment) rests on
   real hg19 sequence, unlike the earlier trial run described in
   `scripts/archr_reference/README.md`, which used random sequence.
2. It has not been compared base for base against Bioconductor's package. If you
   want that guarantee, re-run `02` on a machine that can install
   `BSgenome.Hsapiens.UCSC.hg19` from Bioconductor and diff `manifest.tsv`
   against this one. The sequence-independent files (pseudobulk, peaks, the peak
   matrix, markers, tracks) should be identical; the rest should be too, if the
   claim above holds.

## Numbers worth knowing

- 127 cells pass QC: B 45, M 33, T 49.
- 6 pseudobulk replicates; 1,744 peaks in the union set.
- The relaxed enrichment cutoff selects B 73, M 82, T 88 marker peaks.
- Scan background base frequencies A/C/G/T = 0.206874, 0.292904, 0.294844,
  0.205378. Real sequence; a run on random sequence gives about 0.25 each, so
  this is a quick way to tell the two apart.

## Co-accessibility files from `06_coaccessibility.R` (23 December 2026)

`coaccessibility/lsi.tsv`, `groups.tsv` and `pairs.tsv` come from `06_coaccessibility.R`, run
on the work directory of `02` with ArchR 1.0.3 and R 4.5.3. `addIterativeLSI` refuses PBSmall's
1,744 peaks (it needs more than 1,000 variable features, and fewer than half of all features),
so the embedding is ArchR's own `.computeLSI` on the Arrow file's peak matrix: LSI method 2,
30 dimensions, seed 1. Its first dimension correlates 0.97 with log10(nFrags + 1), and
`getReducedDims` drops it as it would for any LSI. `addCoAccessibility(k = 20, seed = 1)` kept
122 of its 500 groups; with the default k = 100, the 127 cells leave one group and ArchR stops.
The script's check passed: correlations recomputed in R from the exported groups equal ArchR's
to 4.3e-15 for all 10,056 rows, which are 5,028 pairs that ArchR lists twice and `pairs.tsv`
once.

## Peak-to-gene files from `07_peak_to_gene.R` (23 December 2026)

`peak_to_gene/` comes from `07_peak_to_gene.R`, run on the work directory of `02` with ArchR
1.0.3 and R 4.5.3, on a copy of the Arrow file. PBSmall has no RNA, so the expression is
synthetic: Poisson counts for the 2,454 genes of `hg19test2` with a unique symbol, whose mean
depends on the cell type in the barcode and a size factor per cell (seed 1). Each gene's range
is its strand-aware TSS, one base wide, so that ArchR, which anchors a gene at the start of its
range (`R/IntegrativeAnalysis.R`, line 1158), pairs the same peaks and genes as a strand-aware
port. `addPeak2GeneLinks(k = 20, seed = 1)` used the LSI and groups of `06` (`lsi.tsv` and
`groups.tsv` are identical to `coaccessibility/`'s) and tested 17,940 pairs, 18 of them without
a correlation (a constant peak or gene). The script's checks passed: correlations recomputed in R
from the exported groups, with each cell's counts divided by its total and multiplied by 10^4
first, equal ArchR's to 2.1e-15; the variance quantiles equal ArchR's exactly; and the pairs are
exactly the peak and gene pairs whose peak centre lies within 250 kb of the TSS. All 691 pairs at
r >= 0.45 pass ArchR's FDR of 1e-4.

## TF regulator files from `08_tf_regulators.R` (23 December 2026)

`tf_regulators/` comes from `08_tf_regulators.R`, run on the work directory of `02` with ArchR
1.0.3 and R 4.5.3, on a copy of the Arrow file. It builds `07`'s project, LSI and synthetic
expression with the same seeds and runs `correlateMatrices(useMatrix1 = "GeneExpressionMatrix",
useMatrix2 = "MotifMatrix", k = 20, seed = 1)`, which kept the same 122 groups as `06` and `07`
and tested 66 gene-motif pairs of 61 motifs: the MotifMatrix's z-scores, ArchR's
`chromvar/z.tsv`. The book's maxDelta comes from `getGroupSE` over the cell types in the
barcodes. The script's checks passed: correlations recomputed in R from the repeated groups,
each group's mean NormCounts logged against its mean z, equal ArchR's to 5.6e-16, and maxDelta
equals the range of the cell types' mean z exactly. ArchR's names, upper-cased and cut at "_"
and "-", paired 5 motifs with an antisense gene as well as their factor's (PAX6-AS1, WT1-AS,
PGR-AS1, NR2F1-AS1, SMAD5-AS1); the book's table, which keeps each motif's pair of highest |r|,
kept WT1-AS and SMAD5-AS1. Its rule calls 2 regulators, MYOD1 and ALX4, with or without
`padj < 0.01`. The expression is synthetic, so the correlations say nothing about these
factors' biology.

## Motif files from `04_motif_matching.R` (23 December 2026)

`motifs/peak_sequences.fa.gz`, `motifmatchr_fixed_counts.tsv` and
`motifmatchr_fixed_positions.tsv` come from `04_motif_matching.R --fasta`, run on a FASTA
of the same NCBI GRCh37 chr5 and chr11 that went into the local BSgenome above, with
motifmatchr 1.32.0 from bioconda. Up to 1.36.0 motifmatchr adds the background to a
log-odds motif instead of subtracting it; the script stores each motif against the peaks'
own base frequencies, which cancels that term, so the files hold motifmatchr 1.36.1's
arithmetic. 1.36.1 itself was not run: bioconda has nothing newer than 1.32.0.

## chromVAR files from `05_chromvar.R` (23 December 2026)

`chromvar/bins.tsv`, `grid.tsv`, `sampler_draws.tsv`, `archr_method_neighbours.tsv` and
`chromvar_package_variability.tsv` come from `05_chromvar.R`, run on this folder with chromVAR
1.32.0 from bioconda, ArchR 1.0.3 and R 4.5.3. The script builds the input ArchR's
`.computeBgdPeaks` gives chromVAR (each peak's insertions beside a column of ones, and its GC)
and takes the bins from chromVAR's own code. Its check passed: with `set.seed(1)` that run
draws ArchR's `background_peaks.tsv` exactly, all 87,200 entries, so the input is the one ArchR
used. Its second check passed as well: `computeDeviations` on the exported inputs gives
`chromvar_package_z.tsv`.
