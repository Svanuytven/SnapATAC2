# Release Notes

## Nightly (unreleased)

### Features:

  - Add `tl.pseudobulk`, which splits each group of cells into pseudobulk replicates following the rules of ArchR's `.identifyGroupsForPseudoBulk`: every sample with enough cells becomes a replicate, groups with too few such samples merge their remaining cells into the missing replicates, and groups with too few cells altogether get overlapping replicates. Where ArchR leaves the replicates of a group lopsided, the sizes are evened out: a group with no usable samples has its cells dealt into disjoint replicates rather than sampled down to `min_cells`, and cells moved out of a passing sample are enough to make the replicates equal rather than exactly `min_cells`. It writes a cell by replicate matrix to `obsm`, because a cell can belong to two overlapping replicates, and a replicate table to `uns`. Reproducible peak calling needs this.
  - Add `tl.reproducible_peaks`, which is ArchR's `addReproduciblePeakSet`: peaks are called in each pseudobulk replicate of a group, summits are extended to a fixed 501 bp, overlaps are resolved so no two peaks of a group touch, and only peaks several replicates agree on are kept. Peaks are ranked by their quantile within the replicate that called them, not by raw significance, so a deeply sequenced replicate does not win every contest and the ranking stays comparable between groups.
  - Add `tl.annotate_peaks`, which is ArchR's `.fastAnnoPeaks`: each peak's summit is labelled `Promoter`, `Exonic`, `Intronic` or `Distal`, and the table gains its nearest gene and TSS with the distances to them, and its GC content. A new `snap.read_gene_annotation` reads genes, exons and transcript start sites from a GTF or GFF in one pass.
  - `tl.merge_peaks` gains `rank_by`, which decides what makes one of two overlapping peaks the better. The default `"p_value"` is unchanged; `"group_score_quantile"` is what ArchR ranks its union peak set by.
  - `tl.macs3` gains `genome_size` and `exclude_chroms`. By default the genome size is the summed length of the chromosomes used, so excluding a chromosome shrinks it too. `exclude_chroms` drops those chromosomes' fragments before peaks are called, not after, so their reads do not count toward the background rate either.
  - `tl.macs3` gains `reproducibility`, which sets how many replicates a peak must be called in: a count, a fraction of the replicates, `"majority"` or `"all"`. The default of 2 is ArchR's.
  - Peak tables from `tl.macs3(replicate=...)` gain an `n_replicates` column, the number of replicates each peak was called in.
  - Add `ex.pseudobulk_coverage`, which stores a 1 bp Tn5 insertion track for each replicate and each group of `tl.pseudobulk`. Replicates that share no cell are written in one pass over the fragments. A region of a stored track is read without touching the fragments, which takes 1.2 ms where reading the fragments of an 8 million fragment dataset takes 2.3 s.
  - Add `pl.browser_tracks`, which is ArchR's `plotBrowserTrack`: Tn5 insertion coverage of each group on one shared scale, with peak sets, genes and highlighted regions under it, as a Matplotlib figure whose PDF keeps its text editable. By default it is drawn in the look of Signac's `CoveragePlot`: each base's insertions summed over a sliding 100 bp window, filled panels that touch, genes with strand arrows above the peaks, and ggplot2's fonts, line widths and colours, the colours equal to R's to the hex code. `style="archr"` sums the insertions in ArchR's fixed 100 bp tiles instead, drawn in the same layout. A track wider than 4,000 bp is drawn from the maximum of each stretch of bases, where Signac draws 3,000 random positions, which can miss a narrow peak; the sliding window is summed in Rust from the insertions near the region, so its memory grows with them and not with the region's width. Given the tracks of `ex.pseudobulk_coverage` it reads only the region, not the fragments. It counts insertions at both ends of each fragment, where ArchR's track counts the cells with a fragment start in each tile; it uses every cell, where ArchR draws 500 per group without a seed, and `max_cells` draws a seeded subsample instead; and it scales to insertions per million by default, with `normalize="tss"` for ArchR's scaling. On ArchR's test data its counts equal ArchR's insertions in all 6,012 tiles of the CD3E and MS4A1 tracks, and its TSS scaling equals ArchR's for every group.
  - `metrics.tsse` also writes `obs["n_tss_insertions"]`, each cell's Tn5 insertions within 50 bp of a TSS. This is ArchR's `ReadsInTSS`, equal to it for all 127 cells of ArchR's test data, and what `pl.browser_tracks(normalize="tss")` divides by.
  - The exon table of `read_gene_annotation` gains a `gene_name` column, so that each exon can be drawn with its gene.
  - Add `tl.marker_features` and `tl.get_markers`, which are ArchR's `getMarkerFeatures` and `getMarkers`. Each group's cells are paired one to one with background cells as close as possible in quantiles of bias columns (`tsse` and `n_fragment` by default), keeping the background groups' proportions, and every feature is tested between the pairs with a Wilcoxon test, a t-test or Fisher's exact test, after ArchR's scaling by reads in TSS. The result is an AnnData of groups by features, with fold changes, p-values, FDR and means as layers, and the paired barcodes in `uns`. Only the paired cells' rows are read, one group at a time, and the tests run in Rust. On ArchR's test data, given ArchR's own pairs, the scale factors, fold changes, means, t-test and FDR equal ArchR's; the Wilcoxon test equals it on every peak but those where two values are equal as numbers but computed from different counts and factors, whose tie then depends on rounding (6 of 5,232). Fisher's exact test replaces ArchR's binomial test, which treats the background's rate as known and so finds markers in shuffled labels: in 20 shuffles of the labels of ArchR's test data, three groups each, it reported markers in all 60 tests, and each of the three tests here in none. The t-test reports each set's own variance where ArchR reports the background's twice, and the matching takes a `seed`, with its own generator per group.
  - Add `tl.diff_pseudobulk`, which tests features between two conditions, such as disease and control, across biological samples instead of cells. Each sample's raw counts in each group are summed in Rust, a batch of groups at a time, and DESeq2's likelihood ratio test is run on the sums, with sample-level covariates such as donor or batch in the design. ArchR has no test across samples: `getMarkerFeatures` treats cells as replicates, so differences between samples come out as differences between conditions, and its `getPBGroupSE` caps, merges and scales its pseudobulks. On cells of eight samples that differ only by sample, split four against four, `tl.marker_features` calls 169 to 176 of 600 features at FDR 0.1 and `tl.diff_pseudobulk` 0 or 1. The test is run by PyDESeq2, an optional dependency installed with `pip install snapatac2[deseq2]`, with two of its steps changed to follow R's DESeq2: independent filtering smooths with R's lowess, from which PyDESeq2's differs in its window and its number of passes, and a dispersion trend that cannot be fitted parametrically falls back on a local regression, as in R, instead of a constant. Against R's DESeq2 1.50.2 on simulated counts, with two conditions of seven and of six samples, a paired design and outlying counts, it tests the same features, withholds the same p-values for outliers and the same FDRs for independent filtering, and calls the same features at FDR 0.01, 0.05 and 0.1; fold changes agree within 3.5e-4 and p-values within 0.3% on a log scale. Where the trend falls back, the calls are the same but p-values agree only within 7% on a log scale, because PyDESeq2's local regression approximates R's locfit. Like R's, the test makes a few chance calls on null data with three to six samples per condition, because it treats the fitted dispersions as known: on eight null splits of eight samples, it made exactly R's 7 calls in 4,408 tests.
  - `tl.get_markers` gains `direction`, which keeps features higher in the group (`"up"`, the default), lower (`"down"`) or either (`"both"`), so that it also reads the conditions compared by `tl.diff_pseudobulk` both ways.
  - Add `tl.match_motifs`, which is ArchR's `addMotifAnnotations`: each peak is scanned on both strands for each motif, and the result is a peaks by motifs AnnData marking which peaks hold a match, with each peak's GC content, ready for `tl.region_enrichment` and chromVAR. The scan runs in Rust a batch of peaks at a time, reading the sequence from an indexed FASTA, and can write every match with its position, strand and score to a Parquet file. Like MOODS, it looks up each position's next seven bases in one table that lists the few motifs that could match there, so 150,000 peaks and 870 motifs take 17 s on four threads, and ArchR's test peaks 2.7 s on one, where motifmatchr takes 3.1 s. A window is scored as the log-odds of its bases under the motif against the base frequencies of the peaks, and its cut-off is set from a p-value as MOODS sets it, one per motif for both strands. ArchR's scores come from motifmatchr up to 1.36.0, which adds the background to a log-odds motif instead of subtracting it (Rohland et al. 2026, https://doi.org/10.21203/rs.3.rs-12072330/v1); scores here subtract it, as motifmatchr has since 1.36.1. Given ArchR's own score matrices, the scan finds all 127,953 of ArchR's matches on its test data, with scores equal to 1e-11, and one more: a 6 bp motif ending on a peak's last base, which MOODS drops. With corrected scores, the same peaks give motifmatchr's matches for all 870 motifs when its background term is cancelled; 34% of ArchR's matches drop out and 151 motifs change more than two-fold, the GC-rich ones losing.
  - Add `tl.match_regions`, which is ArchR's `addPeakAnnotations`: which peaks overlap each set of regions, such as ChIP-seq peaks from BED files, in the layout of `tl.match_motifs`.
  - Add `tl.region_enrichment`, which is ArchR's `peakAnnoEnrichment`: a hypergeometric test of each motif or region set in each group's peaks, against all peaks or against each peak's matched background peaks, with Benjamini-Hochberg FDR. On ArchR's own matches its p-values equal ArchR's to 1e-12. With background peaks, a group brings its own peaks' background peaks, where ArchR indexes them by the rows of its marker table, which are other peaks.
  - Add `tl.background_peaks`, `tl.chromvar` and `tl.variable_motifs`, which are ArchR's `addBgdPeaks`, `addDeviationsMatrix` and `getVarDeviations`, the method of chromVAR. `tl.background_peaks` gives each peak background peaks alike in accessibility and GC, by chromVAR's sampling, the default as in ArchR, or by ArchR's nearest neighbours, for peaks of different widths; both take a `seed`, which ArchR ignores, and draw the same background with any number of threads. `tl.chromvar` computes each cell's bias-corrected deviation and z-score for each motif or region set in Rust, a chunk of cells at a time, and returns a cells by motifs AnnData, in memory or written to an h5ad file chunk by chunk. `tl.variable_motifs` ranks motifs by the standard deviation of their z-scores, with chromVAR's chi-squared test. On ArchR's test data, from ArchR's own counts, matches and background, the z-scores and deviations equal those of chromVAR's `computeDeviations` in every value and every missing one, and ArchR's wherever the expected count is at least 1; below it (50 of 110,490 values) chromVAR leaves the value out and ArchR's default keeps it, and the port follows chromVAR. the bins equal chromVAR's own for all 1,744 peaks, the draws of chromVAR's sampler and of the port both fit chromVAR's probabilities, ArchR's method finds neighbours at ArchR's distances for every peak, and the variability equals ArchR's `combinedVars` and chromVAR's `computeVariability`.
  - Add `datasets.chromvar_motifs`, the human (870) and mouse (884) CIS-BP motifs of chromVARmotifs that ArchR uses by default, under ArchR's motif names, shipped with the package under their MIT licence.
  - `read_motifs` reads gzip-compressed files, and zstd-compressed ones named `.zst`. `PyDNAMotif` gains `width` and `probability`.
  - `pl.browser_tracks` gains a motif row under the peaks: given `motif_hits`, the result of `tl.match_motifs` with its positions file, and `motifs`, as ids, factor names or the result of `tl.region_enrichment`, it draws one row per motif, each match a triangle at its centre pointing along its strand and shaded from the motif's cut-off to its best possible score. Enrichment results draw, for each group shown, up to `n_motifs` (3) of its motifs at an adjusted p-value of at most 0.05 that have a match in the region, and a single enrichment table, such as one for a peak set of your own, up to `n_motifs` of its own; a motif named by id or factor keeps its row without a match, as ArchR keeps the row of an empty `features` set, through which it draws motif positions as plain segments. Only the matches in the region are read from the Parquet file. `tl.match_motifs` also records each motif's best possible score, `var["max_score"]`.
  - `pl.browser_tracks` gains `font_size` and `figsize`, to draw a figure at the size it will be shown, such as a journal column (`font_size=7, figsize=(3.5, None)`) or a slide (`font_size=18, figsize=(12, 6.5)`). `font_size` is ggplot2's base size, 11 pt by default as in Signac's figures, and every font, line, tick, margin and motif triangle scales with it, the default height too; `figsize` sets the width, and the height when given. No panel gets less room than its side title and rows need, so the titles of short panels no longer run into one another, and a height too small for the panels is refused with the least height that fits. `out_file` saves the figure at its size, and PNG, JPEG and TIFF at 300 dpi, where it was trimmed to what was drawn and saved at 100 dpi; the last tick label and a gene label at either end of the view are kept inside the figure, so nothing is cut. The x axis is in Mb, where Signac's is in base pairs, each label with only the decimals its step needs (118.170 rather than 118,170,000), and there are fewer ticks where their labels would otherwise come within a label height of each other.
  - Add `tl.co_accessibility` and `tl.link_peaks_to_genes`, which find co-accessible peaks and link peaks to genes without expression data. `tl.co_accessibility` is ArchR's `addCoAccessibility`: cells are pooled into groups of k nearest neighbours that share at most 80% of their cells, each group's counts are normalised to 10^4 and log2-transformed, and peaks within 100 kb are correlated across the groups. It runs in Rust, a chunk of cells at a time, with 4 bytes of memory per group and peak, and works on in-memory and backed AnnData and on AnnDataSet: 4,437 PBMCs x 198,039 peaks take 7.9 s, and 50,000 cells read from disk 18 s in 1.0 GB, on four threads. Given ArchR's seed cells on its test data, it finds ArchR's nearest cells and keeps ArchR's 122 groups, and from those groups it gives ArchR's 5,028 pairs with ArchR's correlations to 2e-8 (they are stored as float32). Its false discovery rates replace ArchR's t-test, which treats the overlapping groups as independent: on synthetic cells where pairs co-vary only through cell type, that test calls 79% of pairs significant at p < 0.05. They come instead from decoys, pairs of peaks on different chromosomes correlated across the same groups and matched on the two peaks' variability across groups, which decides how far chance correlations spread: `fdr` is the share of chance pairs among all pairs at least as correlated, estimated from the decoys. On the same cells no pair has an `fdr` below 0.95, while planted co-accessible pairs all pass 5%. On the 5k PBMCs, whose groups span cell types, two thirds of the pairs at ArchR's cut-off of r >= 0.5 are expected by chance (`fdr` 0.67), and a quarter of those at r >= 0.95. `tl.link_peaks_to_genes` links each peak to the genes whose promoter (ArchR's window of 2,000 bp upstream and 100 bp downstream) holds its centre, and to the genes of the promoter peaks it is co-accessible with at r >= 0.5, Cicero's rule (Pliner et al. 2018, https://doi.org/10.1016/j.molcel.2018.06.044) applied to ArchR's co-accessibility.
  - `pl.browser_tracks` gains a links row at the bottom: `links` takes the table of `tl.co_accessibility`, drawing each pair between its peaks' centres, or of `tl.link_peaks_to_genes` or `tl.peak_to_gene_links`, drawing each linked peak from its centre to its gene's TSS, where ArchR draws its loops. Links are drawn as Signac's `LinkPlot` draws them, quadratic Béziers of one depth under a grey baseline, from a correlation of `min_link_correlation` (0.5, ArchR's cut-off) and with both ends in view, the strongest on top. They are coloured red at -1, grey at 0 and blue at 1, interpolated in CIELAB as ggplot2's `scale_color_gradient2` does, the colours equal to R's to the hex level; where Signac's scale runs to the strongest link drawn, this one is fixed, so a colour means the same correlation in every figure. A colour bar sits beside the row. `linked_to` names a gene: only its links are drawn, and the motif row keeps only the hits centred in the gene's linked peaks, its promoter peaks included, so one call shows a motif's hits in the peaks linked to a gene; with enrichment results as `motifs`, a motif is picked for its hits in those peaks. Reading the 3.55 million pairs of the 5k PBMCs takes 0.4 s, and a gene-link table 0.05 s. `height_ratios` takes a fifth value, the links' height, 3 by default as in Signac's `CoveragePlot`.
  - Add `tl.peak_to_gene_links`, which is ArchR's `addPeak2GeneLinks` with `getPeak2GeneLinks`' selection, for cells profiled for both accessibility and expression, as in a multiome experiment. Cells are grouped as in `tl.co_accessibility`, each cell's gene counts are scaled to 10^4, each group's peaks and genes are summed, normalised and log2-transformed, and every peak is correlated with every gene whose TSS lies within 250 kb of its centre. By default it keeps ArchR's links: r >= 0.45, with the peak's and the gene's variance across groups above the lowest quarter. From ArchR's own groups on its test data, with a synthetic expression matrix, it correlates the 17,922 pairs ArchR does, with ArchR's correlations to 1e-6 and its variance quantiles exactly, and keeps ArchR's 597 links. `fdr` comes from decoys matched on the gene's and the peak's variability, as for `tl.co_accessibility`, on both sides, instead of ArchR's t-test, whose cut-off of FDR 1e-4 never decides a link: on synthetic cells where genes and peaks co-vary only through cell type, it gives p < 1e-4 to 86% of the pairs, where no pair has an `fdr` below 0.5, while planted links all pass 5%. On the 10k PBMC multiome (9,631 cells, 107,194 peaks, 29,095 genes) it takes 13 s on four threads, 17 s from disk in 1.0 GB, and two thirds of ArchR's 74,026 default links are expected by chance (`fdr` 0.66); 378 links of 235 genes pass an FDR of 20%, all at r >= 0.947, and the 29,910 negative links at r <= -0.45 all have an `fdr` of 0.76 or more. Genes are found in the annotation by the Ensembl ids 10x writes to `var["gene_ids"]` (29,000 of the 29,095 PBMC genes, where 20,169 are found by name) and anchored at their TSS on either strand, where ArchR anchors a minus-strand gene at its far end. The table has `tl.link_peaks_to_genes`' columns, so `pl.browser_tracks(links=, linked_to=)` draws it.
  - `pl.browser_tracks` gains an expression column beside the coverage, Signac's `ExpressionPlot` in place of the ridges ArchR draws with `useMatrix`: `expression` takes an AnnData, backed AnnData or AnnDataSet of RNA counts for the same cells, matched by name, or a pandas Series of one value per cell, and draws one violin per group, in the group's colour and centred on its coverage row, in a column an eighth as wide as the tracks (Signac's is a tenth), with the gene's name in italics over it. From counts each cell gets log2(10^4 x count / total + 1), ArchR's `log2Norm` of its gene expression matrix, read in chunks of cells, where Signac draws Seurat's natural log; `expression_gene` picks the gene, `gene` by default. The violins are ggplot2's: a Gaussian kernel density at R's `bw.nrd0` bandwidth, equal to R's, from each group's lowest value to its highest, and within 0.1% of R's `density()`. On the 10k PBMC multiome CD3E's violins take 0.7 s from disk for 9,631 cells, their values equal to a direct computation to 1e-15, and they show the gene in 50% to 66% of the cells of each T-cell group and in under 10% of B cells, monocytes and dendritic cells. The fonts and lines of the column scale with `font_size`.
  - Add `tl.tf_regulators`, the ArchR book's "Identification of Positive TF-Regulators", for cells profiled for both accessibility and expression: each motif of `tl.chromvar`'s result is paired with the gene of its factor's name, cells are grouped as for `tl.peak_to_gene_links`, and the motif's mean z-score across the groups is correlated with its factor's log2 mean normalized expression, as ArchR's `correlateMatrices` does. A factor is a regulator when its correlation is above 0.5 and its motif's `max_delta`, the largest difference between two clusters' mean z-scores, is above the 75th percentile. ArchR's Bonferroni-corrected `cor.test`, on groups that share up to 80% of their cells, changed no call on ArchR's test data or on the 10k PBMC multiome; `rank`, the factor's rank among all genes by their correlation with its motif, takes its place. Names are matched exactly, case aside, where ArchR's names cut at "_" and "-" also pair motifs with antisense genes such as WT1-AS. From ArchR's own groups on its test data the correlations equal ArchR's to 1e-15 and the regulators are ArchR's. On the 10k PBMC multiome the table takes 2.6 s from disk and calls 48 regulators, among them SPI1, LEF1, CEBPA, CEBPB, CEBPD, EOMES, ETS1, RUNX3 and IRF8.

### Breaking Changes:
  - `tl.pseudobulk` draws an overlapping replicate's cells without replacement, so it holds the `min_cells` cells it was asked for. ArchR draws them with replacement and collapses the duplicates, which left a 45-cell group asked for two replicates of 40 with 26 and 27. A group of `min_cells` cells or fewer now gets one replicate of all of them and a warning, since every draw would be the whole group.
  - `tl.merge_peaks` with `rank_by` other than `"p_value"` marks every group that held a peak overlapping each survivor, as the default path has always done, instead of only the group whose peak won the contest.
  - `tl.reproducible_peaks` caps a group's peaks on its distinct cells, as ArchR does, instead of the sum over its replicates, which counted twice every cell two overlapping replicates share.
  - `tl.annotate_peaks` leaves `nearest_gene`, `dist_to_gene_start`, `nearest_tss` and `dist_to_tss` null where the annotation has nothing on the peak's chromosome, instead of `""` and `-1`; a `-1` passed a `dist_to_gene_start < 2000` filter.

  - `tl.macs3`'s `selections` argument matched nothing, so passing it returned no peaks at all: it names groups, but the labels it was compared against are indices. It now works, and naming no group in `groupby` raises instead of returning an empty result.
  - `tl.macs3(replicate=...)` used to keep only peaks called in *every* replicate. It now keeps those called in `reproducibility` of them, 2 by default, so it returns more peaks. Requiring every replicate gets stricter as replicates are added, so groups split into different numbers of pseudobulks were held to different standards. Pass `reproducibility="all"` for the old behaviour.
  - igraph is now an optional dependency, as it is GPL-licensed.
    Install it with `pip install snapatac2[leiden]` to use `tl.leiden`, `tl.leiden_sweep`, `tl.aggregate_cells`, `tl.pagerank` and `pp.select_features` with `max_iter > 1`.
  - `pl.coverage` now counts Tn5 insertions, both ends of a paired fragment and the 5' end of a single-end read, in bins of `bin_size` base pairs, as Signac and ArchR do, instead of the span between the two ends of each fragment at single-base resolution. It normalizes to insertions per million insertions of the group, set by the new `normalization` argument. The new `bin_size` argument defaults to 100; pass `bin_size=1` for the old resolution.

### Bugs fixed:
  - Fix `read_gene_annotation` returning its genes in another order on every run, which changed which of two genes sharing a name or an id, such as the pseudoautosomal genes on chrX and chrY, a lookup found first. Genes are now sorted by chromosome name, start, end and id.
  - Fix `snap.read_gene_annotation` having no public name: it was reachable only through the private module.
  - Fix `read_gene_annotation` skipping an Ensembl GFF3, which names a transcript `mRNA`, and pooling a gene id that appears on two sequences into one record spanning both.
  - Fix `read_gene_annotation` aborting the interpreter on a path that does not exist, and `tl.merge_peaks` doing the same on a peak table missing a narrowPeak column; both now raise.
  - Fix `tl.reproducible_peaks` leaving `peak` at `half_width` when a summit within `half_width` of position 0 clamped the start, so `start + peak` no longer named the summit.
  - Fix `nonoverlapping_peak_indices` letting a NaN rank win a contest, since it compares equal to every other rank.
  - `tl.pseudobulk` warns when `max_fragments` leaves a replicate with no cell at all, instead of dropping it silently.
  - Fix `pl.coverage` panicking on a region it cannot read, which raised a `PanicException` that `except Exception` does not catch, and returning empty tracks for a region whose end is not after its start. Both now raise `RuntimeError`.
  - Fix `metrics.tsse` misplacing the profile of a plus-strand TSS within 2 kb of the start of its chromosome. The window's start was clamped at 0 and positions were counted from it, which moved that TSS's insertions off the centre of the profile. The main chromosomes of hg38 and mm10 have no such TSS; chrM has several, and `tsse` leaves chrM out by default.

  - Fix `tl.spectral` with `sample_size` returning complex-valued embeddings with NumPy >= 2.5, which crashed on backed AnnData.
  - Fix `pl.coverage` counting fragments from every chromosome, not just the one the region is on, which gave the same track for the same window on any chromosome.
  - Fix `tl.smooth`, which raised `TypeError` on every input because the arguments of its `isinstance` calls were swapped, and then multiplied the data by the diffusion operator from the right instead of the left. It now also accepts in-memory AnnData, and is listed in the API documentation.
  - Fix the adaptive kernel behind `tl.smooth`. The kernel width came from `int(nnz / 3)`, which is 0 for a cell with fewer than three stored neighbours, and the index then wrapped round to the cell's farthest neighbour instead of a near one. Where the chosen neighbour sat at distance 0, which happens when cells share an embedding, dividing by that width put nan in the row and each diffusion step carried it a hop further. A cell with no neighbours raised `IndexError`. The width is now at least the nearest neighbour, falls back to the nearest neighbour that is not coincident, and an isolated cell raises a message that names it. `make_markov_matrix` and `make_diffuse_operator` take `ka` to set the rank directly.
  - Fix `read_motifs` aborting the interpreter on files it cannot read. Of the fields on MEME's `letter-probability matrix` line only `w=` is required, but the parser read the width as the text between `w=` and `nsites=`, so a valid file that omits `nsites=` but carries `E=` panicked. The parser also split the file on the letters `MOTIF` anywhere in it, so a motif whose own name contained them panicked. A motif now starts only at a line whose first token is `MOTIF`, and an unreadable file raises `RuntimeError` naming the line.
  - Fix the look-ahead bound of the motif scanner, which took the log-odds of the most probable base of each position instead of the largest log-odds. With an uneven background a less probable base can score higher, so the bound was not an upper bound and the scan pruned windows that would have matched. Under the base frequencies of a real peak set, 52% of the human CIS-BP motifs have at least one position where the two disagree.
  - Fix the enrichment p-value of `PyDNAMotifTest.test`, which reported P(X > k) instead of P(X >= k) and so left out the observed count itself. For 5 of 10 target sequences against a background rate of 0.2 it reported 0.0064 where 0.0328 is correct. `tl.motif_enrichment` is unaffected: it runs its own binomial and hypergeometric tests in Python, which already use the `sf(k - 1)` convention.
  - Fix `tl.macs3` with `n_jobs=1` leaving Python's global `tempfile.tempdir` pointing at the deleted temporary directory of the run, so that a second call in the same session, and anything else asking for a temporary file, failed with `FileNotFoundError`.
  - Fix the motif scanner panicking on a sequence holding an IUPAC letter such as `R` or `Y`, which raised a `PanicException` that `except Exception` does not catch. Such letters now score as `N` does.
  - Fix `pl.motif_enrichment` failing whenever a motif it shows has a p-value of 1 in some group, as it has in a group that lacks it: the colour scale took log(0) and the clustering refused the infinite value. Such p-values are now held at the largest p-value below 1, as p-values of 0 were already held at the smallest above 0.

## Release 2.10.0 (released July 28, 2026)

### Features:

  - Add "llms.txt" to the package installation directory.
  - Remove support for python 3.11 and below.
  - Add linux ARM wheel.

## Release 2.9.0 (released March 13, 2026)

### Features:

  - Support python 3.13 and 3.14.
  - Improve the precision of p values in `tl.motif_enrichment`.
  - Add `pl.coverage` for quick visualization of signal coverage.
  - Add `tl.leiden_sweep` for optimizing the resolution parameter in Leiden clustering.
  - Various improvements to AnnData and AnnDataSet.
  - Support new fragment file format from the latest CellRanger. 

### Breaking Changes:

  - `pp.import_data` is removed in favor of `pp.import_fragments`.
  - h5ad files are compressed using zstandard by default as this results in smaller file sizes and faster read/write speeds. hdf5plugin is needed to read/write these files if using the anndata python package. You can change the default compression settings using `snapatac2.set_write_options` and `snapatac2.get_write_options`.
  - `pp.import_fragments` now treats fragment files as paired-end by default. To import single-end data, set `is_paired=False`.
  - Removes `shift_left` and `shift_right` parameters from `pp.import_fragments`.

### Bugs fixed:

  - Fix single-ended reads export in `ex.export_fragments`.
  - Fix extra memory allocation of Nyström method in `tl.spectral`.
  - Various minor bug fixes related to python AnnData conversion.
  - Fix #408.

## Release 2.8.0 (released December 13, 2024)

### Features:

  - Implement `BPM` normalization in `ex.export_coverage`.
  - Add `include_for_norm` and `exclude_for_norm` to `ex.export_coverage`.
  - `ex.export_coverage` is much faster.
  - Add `counting_strategy` to `ex.export_coverage`.
  - Implement broad peak calling in `tl.macs3`.
  - Add `pp.import_values` for importing single base pair values.
  - Add `metrics.summary_by_chrom`.

### Bugs fixed:

  - Fix #364: logarithm of zero in `tl.diff_test`.
  - Fix #366: float32 cannot hold large values in `ex.export_coverage`.

### Other Changes:

  - Rename `pp.import_data` to `pp.import_fragments`. Deprecated `pp.import_data`
    will be removed in v2.9.0.

## Release 2.7.1 (released October 29, 2024)

### Features:

  - Implement barcode correction algorithms.
  - Add `smooth_length` to `ex.export_coverage`.

### Bugs fixed:

  - Fix #335: GTF parsing error when textual attributes contain semicolons.
  - Fix #347: Add file name sanity check in various places.

## Release 2.7.0 (released August 27, 2024)

### Features:

  - Return more QC metrics from `pp.make_fragment_file`.
  - Also compute library-level TSSe in `metrics.tsse`.
  - `pp.make_fragment_file` can now work with 10X BAM files by specifying `source=10x`.
  - Add `pp.call_cells` to identify nonempty barcodes from raw data.
  - Add `pp.recipe_10x_metrics` to compute 10X metrics.
  - Add `pp.import_contacts` to process scHi-C data.
  - Implement pseudo-bulk peak calling in `tl.macs3`.

### Other Changes:

  - Change the default counting strategy from "insertion" to "paired-insertion" in
    `pp.add_tile_matrix`, `pp.make_peak_matrix`, `pp.make_gene_matrix`.
  - Minor changes in TSSe calculation.

## Release 2.6.4 (released May 28, 2024)

### Features:

  - Implement #304: Add some flexibility to `pp.make_gene_matrix` by allowing the user to change
    upstream and downstream distances for TSS calculation.
  - Other minor improvements.

## Release 2.6.3 (released May 15, 2024)

### Bugs fixed:

  - Fixed external sorter issues in version 2.6.2.

## Release 2.6.2 (released May 9, 2024)

### Features:

  - Add the argument `exclude_chroms` to `metrics.tsse` to exclude certains chromosomes
    from TSSe calculation. The default is "chrM".

## Release 2.6.1 (released May 2, 2024)

### Features:

  - Add the argument `inplace` to AnnData `subset` function. As a result, if you
    want to perform out-of-place subset, you need to set `inplace=False` explicitly.
    Before you just need to set the `out` parameter. The benefit of this change
    is that you can save the subset in memory by setting `out=None, inplace=False`,
    which cannot be achieved before.
  - Use only the unique TSSs instead of all TSSs read from the GTF file in `metrics.tsse` calculation.

### Bugs fixed:

  - Fix #252: `tl.spectral` does not raise an error when the input matrix is in
    compressed column format, whereas it should expect a compressed sparse row format.
  - Fix a bug in `pp.import_data` which produces incorrect duplication rates when
    the input data contains mitochondrial reads.

## Release 2.6.0 (released March 9, 2024)

### Features:

  - Add a argument `counting_strategy` to `pp.add_tile_matrix`, `pp.make_peak_matrix`, and `pp.make_gene_matrix`, which allows one to use different strategies
  (insertion-based, fragment-based, or paired insertion counting) to compute feature counts.
  - Fix #233: Add Apple silicon wheel files.

### Bugs fixed:

- Fix #221: 'pp.knn' with 'method=pynndescent' invalid csr matrix.
- Fix #226: Backed AnnData does not support numpy string array. 
- Fix #232: `tempdir` is not respected in `tl.macs3`.
- Fix #242: Change default value of `min_len` to `extsize` in `tl.macs3`, in order to be
  consistent with the `macs3` command line tool.
- Other minor bug fixes.

## Release 2.5.3 (released Jan 16, 2024)

### Features:

- Add `count_frag_as_reads` argument to `pp.make_tile_matrix`, `pp.make_peak_matrix`,
  and `pp.make_gene_matrix`.

### Bugs fixed:

- Fix: `ex.export_coverage` generates empty files in v2.5.2.

## Release 2.5.2 (released Jan 4, 2024)

### Features:

- Support anndata v0.10.
- Make it easier to build custom genome objects.
- Allow customized "gene_id" and "gene_name" keys in `pp.make_gene_matrix`.
- Add `ex.export_coverage` to export coverage tracks as bedGraph or bigWig files.
  This deprecates `ex.export_bigwig`.
- Add `read_10x_mtx` to read 10X mtx files.
- Implement #192: filtering fragments by size before quantification. This adds
  `min_frag_size` and `max_frag_size` parameters to `pp.add_tile_matrix`,
  `pp.make_peak_matrix`, and `pp.make_gene_matrix`.

### Bugs fixed:

- Fix a bug in `pp.add_tile_matrix` that causes the function to fail when the genome
  contains a large number (>1000) of chromosomes.
- Fix memory leak in `tl.macs3`.
- Fix #177: counter overflow in `pp.make_fragment_file` when duplicate reads are more than 2^16.
- Fix #178: issue a warning instead of an error when no cells pass the filter in `pp.import_data`.
- Fix #179: AnnDataSet to AnnData conversion error when `.X` is empty.
- Fix #182: compression type detection problem.

## Release 2.5.1 (released Oct 23, 2023)

### Function renaming:

- `ex.export_bed` is renamed to `ex.export_fragments`.

### Features:

- Add zstandard file support at various places.
- Change the default output format of `ex.export_bed` to `zst`. To restore the old behavior, set `suffix='.bed.gz'`.

### Bugs fixed:

- Fix a bug in `pp.import_data` that causes the function to occasionally fail on small chunk sizes.

## Release 2.5.0 (released Oct 10, 2023)

### Breaking changes:

- Fragments are now stored in `.obms['fragment_single']` or `.obsm['fragment_paired']`, depending on whether the data is single-end or paired-end. As a result, the h5ad files generated prior to this version are no longer compatible.
- `tl.call_peaks` has been renamed to `tl.macs3`, and the underlying algorithm has been significantly improved, see #142. `tl.macs3` doesn't automatically merge returned peaks anymore. Use `tl.merge_peaks` to merge peaks. Please read the updated tutorial for more details.
- `pp.import_data` now doesn't compute the TSS enrichment scores. Use `metrics.tsse` to compute the TSS enrichment scores. `genome` parameter is renamed to `chrom_sizes`.

### Features:

- Add `tl.merge_peaks` to perform peak merging.
- Allow using custom mitochondrial chromosome names in `pp.import_data`.
- Change the default algorithm in `pp.knn` to kd-tree.

### Bugs fixed:

- #165: Fix reproducibility issues in various functions.

## Release 2.4.0 (released Sep 12, 2023)

### Features:

- Add multiprocessing support to various preprocessing functions like `pp.import_data`.
- Add experimental `pp.import_contacts` to import scHi-C data.
- Add `pp.scanorama_integrate` to perform batch correction using Scanorama.

### Bugs fixed:

- #145, #148, and others.

## Release 2.3.1 (released Jun 21, 2023)

### Features:

- Add `pp.add_frip` to calculate the fraction of reads in peaks or other types of feature sets.
- Make `pp.make_fragment_file`'s behavior more deterministic.

### Bugs fixed:

- #119, #127, #131.

## Release 2.3.0 (released Apr 14, 2023)

### Breaking changes:

- Due to a major upgrade of the `anndata-rs` package. The `AnnData` object generated by older versions is no longer compatible with the new version.
- All dataframes in backed mode are now indexless.
- The `pp.call_doublets` and `pl.scrublet` has been removed. `pp.scrublet` now automatically calls doublets.
- Rename the argument `gff_file` to `gene_anno` in `pp.import_data` and `pp.make_gene_matrix`. Because the gene annotation file is no longer required to be a GFF file.

### Features:

- Updates to `tl.spectral`:
  1. Change the default similarity metric to the cosine similarity.
  2. Significantly improve the scalability of the algorithm when using the cosine similarity. Both the time and space complexity are now linear!
  3. The returned eigenvectors are now weighted by eigenvalues so that using the elbow method to select the number of eigenvectors is no longer necessary. To restore the old behavior, set `weighted_by_sd=False`.
- Implement `tl.multi_spectral` to perform dimension reduction on multiple modalities simultaneously.
- Most preprocessing functions can now take a list of `AnnData` objects as input, and process them in parallel.
- `pp.make_tile_matrix`: allow excluding certain chromosomes by setting `exclude_chroms`.

### Bugs fixed:

- Fix a bug in `pp.call_doublets` that leads to incorrect thresholds for certain datasets.
- Fix #80, #97, #102, #103, #109, #110.

## Release 2.2.0 (released Dec 2, 2022)

### Breaking changes:

- `create_dataset` has been removed. Please use the `AnnDataSet` constructor to create the AnnDataSet object.
- Argument `storage` is renamed to `file` in a variety of AnnData IO functions, including `create_dataset`, `read_mtx`, and `read_csv`.
- Argument `no_check` is removed in `read_dataset`.
- `mode` is renamed to `backed` in `.read()`.

### Features:

- Support in-memory AnnData and flexible conversions between backed and in-memory AnnData.

## Release 2.1.3 (released Nov 2, 2022)

### Features:

- Add a low-memory mode in `pp.import_data` for parsing large unsorted fragment files.

### Bugs fixed:

- Minor bug fixes and performance improvements.
- Fix 10X bam file parsing in `pp.make_fragment_file`.

## Release 2.1.2 (released Oct 1, 2022)

### Bugs fixed:

- Minor bug fixes and performance improvements.

## Release 2.1.1 (released Sep 28, 2022)

### Features:

- Add "tl.motif_enrichment" to perform motif enrichment analysis.

### Bugs fixed:

- Fix bugs in "ex.export_bigwig". NOTE: prior to this version, this function does not work as expected. Please update and rerun if you have used this function in 2.1.0.

## Release 2.1.0 (released Sep 17, 2022)

### Breaking changes:

- "pp.make_tile_matrix" has been renamed to "pp.add_tile_matrix".
- "snapatac2.genome" has been redesigned. A new "Genome" class is added for automatic download of gene annotation files. Objects in "snap.genome.*" are now instances of the Genome object.
- Rename each occurrence of "group_by" to "groupby" to be consistent with other packages.

### Features:

- Add "tl.diff_test" to identify differentially accessible regions.
- Add "tl.make_fragment_file" to convert BAM files to fragment files.
- Add various functions to perform transcriptional regulatory network analysis.
- Add "read_10x_mtx" for reading files produced by 10X CellRanger pipeline.
- Add "ex.export_bigwig" to generate bigwig files.

### Bugs fixed:

- Various bug fixes and performance improvements.

## Release 2.0.0 (released Jul 7, 2022)

This is the first official release of SnapATAC2!
