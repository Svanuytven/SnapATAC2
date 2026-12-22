#!/usr/bin/env Rscript
# ArchR reference values for testing the SnapATAC2 fork (checklist item 0).
#
# Runs ArchR on its own test data (inst/testdata/PBSmall.tsv.gz: 150 cells, 50 each of
# B, M and T, chr5 and chr11, hg19) and exports every intermediate result as plain text:
#
#   pseudobulk replicates and their insertions -> peaks per replicate, group and union
#   -> peak matrix -> matched background cells and marker statistics (3 tests)
#   -> motif PWMs, positions and matches -> motif enrichment
#   -> background peaks, chromVAR deviations and z-scores -> browser track values
#
# Groups are the known cell types (first letter of the barcode), not clusters, so no
# dimensionality reduction or clustering is involved.
#
# Usage:
#   Rscript 02_archr_reference.R --out <dir> [--macs <path to macs2 or macs3>]
#       [--archr_src <path to the ArchR fork>] [--fragments <PBSmall.tsv.gz>]
#
# Output:
#   <dir>/reference/  plain-text files to copy into the SnapATAC2 fork (see README.md)
#   <dir>/work/       ArchR project, logs and a browser-track PDF; not for the repository
#
# Coordinates: all exported intervals are 0-based, half-open (BED style). Peaks are named
# chrom:start-end in that convention, as SnapATAC2 names them. ArchR's own GRanges are
# 1-based and closed; the helpers below do the conversion.

t_start <- Sys.time()
suppressPackageStartupMessages({
  library(ArchR)
  library(Matrix)
  library(data.table)
  library(SummarizedExperiment)
  library(GenomicRanges)
})

# ---------------------------------------------------------------------------------------
# Arguments and settings
# ---------------------------------------------------------------------------------------
parse_args <- function(defaults) {
  args <- commandArgs(trailingOnly = TRUE)
  if (length(args) %% 2 != 0) stop("Arguments must come in pairs: --name value")
  out <- defaults
  for (i in seq(1, length(args), by = 2)) {
    key <- sub("^--", "", args[i])
    if (!key %in% names(defaults)) stop("Unknown argument: ", args[i])
    out[[key]] <- args[i + 1]
  }
  out
}
opt <- parse_args(list(
  out = "archr_reference_out",
  macs = "",
  archr_src = "",
  fragments = system.file("testdata", "PBSmall.tsv.gz", package = "ArchR")
))

if (opt$macs == "") {
  opt$macs <- unname(Sys.which("macs2"))
  if (opt$macs == "") opt$macs <- unname(Sys.which("macs3"))
}
if (opt$macs == "" || !file.exists(opt$macs)) stop("MACS2 or MACS3 not found. Pass --macs <path>.")
if (!file.exists(opt$fragments)) stop("Fragment file not found: ", opt$fragments)

# Every parameter that shapes a result. Values that differ from ArchR's defaults are marked
# in the "note" column of metadata.tsv.
P <- list(
  genome = "hg19test2",                  # ArchR's chr5 + chr11 hg19 test annotation
  seed = 1,
  min_tss = 4, min_frags = 100,          # min_frags as in ArchR's own tests (default 1000)
  group_by = "CellType",
  # addGroupCoverages
  cov_min_cells = 20,                    # default 40; see note in metadata.tsv
  cov_max_cells = 500, cov_max_fragments = 25e6,
  cov_min_replicates = 2, cov_max_replicates = 5, cov_sample_ratio = 0.8,
  # addReproduciblePeakSet
  peak_min_cells = 20,                   # default 25; as in ArchR's own tests
  peak_reproducibility = "2", peak_cutoff = 0.1, peak_method = "q",
  peak_shift = -75, peak_extsize = 150, peak_extend_summits = 250,
  peak_genome_size = 2.7e9, peaks_per_cell = 500, peak_max_peaks = 150000,
  peak_exclude_chr = c("chrM", "chrY"), peak_macs_params = "--nomodel --nolambda",
  promoter_region = c(2000, 100),
  # addPeakMatrix
  peak_matrix_ceiling = 4,
  # getMarkerFeatures
  marker_tests = c("wilcoxon", "ttest", "binomial"),
  marker_bias = c("TSSEnrichment", "log10(nFrags)"),
  marker_max_cells = 500, marker_k = 100, marker_buffer_ratio = 0.8, marker_scale_to = 1e4,
  # addMotifAnnotations
  motif_set = "cisbp", motif_version = 2, motif_cutoff = 5e-5, motif_width = 7,
  # peakAnnoEnrichment
  enrich_cutoffs = c(default = "FDR <= 0.1 & Log2FC >= 0.5",
                     relaxed = "Pval <= 0.05 & Log2FC >= 0.5"),
  enrich_backgrounds = c("all", "bgdPeaks"),
  # addBgdPeaks
  bgd_iterations = 50, bgd_w = 0.1, bgd_bin_size = 50,
  # plotBrowserTrack
  track_genes = c("CD3E", "MS4A1", "CD14", "CD74"),
  track_n_regions = 2, track_flank = 50000, track_tile_size = 100,
  track_norm = "ReadsInTSS", track_min_cells = 25, track_max_cells = 500
)

out_dir <- normalizePath(opt$out, mustWork = FALSE)
ref <- file.path(out_dir, "reference")
work <- file.path(out_dir, "work")
dir.create(ref, recursive = TRUE, showWarnings = FALSE)
dir.create(work, recursive = TRUE, showWarnings = FALSE)
setwd(work)                              # ArchR writes logs and QC files to the working directory

addArchRThreads(threads = 1)             # one thread: reproducible, and the data are tiny
addArchRGenome(P$genome)
set.seed(P$seed)

step <- function(...) message(sprintf("[%s] %s", format(Sys.time(), "%H:%M:%S"), paste0(...)))

# ---------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------
sub_dir <- function(...) { d <- file.path(ref, ...); dir.create(d, recursive = TRUE, showWarnings = FALSE); d }
write_tsv <- function(x, path) fwrite(as.data.table(x), path, sep = "\t", na = "NA", quote = FALSE)

# 1-based closed GRanges -> 0-based half-open table, keeping metadata columns.
gr_to_dt <- function(gr) {
  dt <- data.table(chrom = as.character(seqnames(gr)), start = start(gr) - 1L, end = end(gr))
  if (any(as.character(strand(gr)) != "*")) dt[, strand := as.character(strand(gr))]
  mc <- as.data.frame(mcols(gr))
  if (ncol(mc) > 0) dt <- cbind(dt, as.data.table(mc))
  dt
}
peak_name <- function(chrom, start1, end) paste0(chrom, ":", start1 - 1L, "-", end)
gr_name <- function(gr) peak_name(as.character(seqnames(gr)), start(gr), end(gr))

# Sparse matrix in Matrix Market format plus row and column names.
write_mtx <- function(m, dir, prefix, row_name, col_name, rows, cols) {
  m <- as(as(m, "CsparseMatrix"), "generalMatrix")
  if (!is.numeric(m@x)) m <- m * 1
  writeMM(m, file.path(dir, paste0(prefix, ".mtx")))
  fwrite(setnames(data.table(rows), row_name), file.path(dir, paste0(prefix, "_", row_name, "s.tsv")), sep = "\t")
  fwrite(setnames(data.table(cols), col_name), file.path(dir, paste0(prefix, "_", col_name, "s.tsv")), sep = "\t")
}

barcode <- function(cell) sub("^[^#]*#", "", cell)

# ---------------------------------------------------------------------------------------
# 1. Arrow file and project
# ---------------------------------------------------------------------------------------
step("Creating Arrow file")
arrow <- createArrowFiles(
  inputFiles = opt$fragments,
  sampleNames = "PBSmall",
  outputNames = file.path(work, "PBSmall"),
  minTSS = P$min_tss,
  minFrags = P$min_frags,
  addTileMat = FALSE,
  addGeneScoreMat = TRUE,
  nChunk = 1,
  force = TRUE
)
# createArrowFiles catches its own errors; stop here with a clear message instead of later.
if (length(arrow) != 1 || is.na(arrow) || !file.exists(arrow)) {
  stop("createArrowFiles failed; see the newest createArrows log in ", file.path(work, "ArchRLogs"))
}
proj <- ArchRProject(ArrowFiles = arrow, outputDirectory = file.path(work, "ArchRProject"),
                     copyArrows = FALSE, showLogo = FALSE)
proj$CellType <- substr(barcode(getCellNames(proj)), 1, 1)
groups <- sort(unique(proj$CellType))
step("Cells passing QC: ", paste(names(table(proj$CellType)), table(proj$CellType), collapse = ", "))

# Annotation used by every step, so SnapATAC2 tests can use the identical gene models.
d <- sub_dir("annotation")
gene_anno <- getGeneAnnotation(proj)
genome_anno <- getGenomeAnnotation(proj)
write_tsv(gr_to_dt(genome_anno$chromSizes)[, .(chrom, size = end)], file.path(d, "chrom_sizes.tsv"))
write_tsv(gr_to_dt(gene_anno$genes), file.path(d, "genes.tsv"))
write_tsv(gr_to_dt(gene_anno$exons), file.path(d, "exons.tsv"))
write_tsv(gr_to_dt(gene_anno$TSS), file.path(d, "tss.tsv"))
write_tsv(gr_to_dt(genome_anno$blacklist), file.path(d, "blacklist.tsv"))

# QC values of all barcodes before filtering, if ArchR kept them.
pre <- list.files(work, pattern = "Pre-Filter-Metadata.rds$", recursive = TRUE, full.names = TRUE)
if (length(pre) == 1) {
  pre <- as.data.table(as.data.frame(readRDS(pre)))
  if ("cellNames" %in% names(pre)) pre[, barcode := barcode(cellNames)]
  write_tsv(pre, file.path(ref, "cells_prefilter.tsv"))
}

# ---------------------------------------------------------------------------------------
# 2. Pseudobulk replicates (addGroupCoverages)
# ---------------------------------------------------------------------------------------
step("Pseudobulk replicates")
set.seed(P$seed)
proj <- addGroupCoverages(
  ArchRProj = proj, groupBy = P$group_by,
  minCells = P$cov_min_cells, maxCells = P$cov_max_cells, maxFragments = P$cov_max_fragments,
  minReplicates = P$cov_min_replicates, maxReplicates = P$cov_max_replicates,
  sampleRatio = P$cov_sample_ratio, force = TRUE
)
cov_meta <- as.data.table(as.data.frame(proj@projectMetadata$GroupCoverages[[P$group_by]]$coverageMetadata))
d <- sub_dir("pseudobulk")
rep_cells <- rbindlist(lapply(seq_len(nrow(cov_meta)), function(i) {
  cells <- as.character(rhdf5::h5read(cov_meta$File[i], "Coverage/Info/CellNames"))
  data.table(replicate = cov_meta$Name[i], group = cov_meta$Group[i], barcode = barcode(cells))
}))
write_tsv(cov_meta[, .(replicate = Name, group = Group, n_cells = nCells, n_insertions = nInsertions)],
          file.path(d, "replicates.tsv"))
write_tsv(rep_cells, file.path(d, "replicate_cells.tsv"))

# 1 bp Tn5 insertion counts per replicate: what MACS receives. Both fragment ends.
insertions <- rbindlist(lapply(seq_len(nrow(cov_meta)), function(i) {
  chrs <- ArchR:::.availableSeqnames(cov_meta$File[i], "Coverage")
  rbindlist(lapply(chrs, function(chr) {
    pos <- ArchR:::.getCoverageInsertionSites(coverageFile = cov_meta$File[i], chr = chr)
    if (length(pos) == 0 || all(is.na(pos))) return(NULL)
    tab <- data.table(pos = pos)[, .(count = .N), by = pos]
    data.table(replicate = cov_meta$Name[i], chrom = chr, start = tab$pos - 1L, count = tab$count)
  }))
}))
setorder(insertions, replicate, chrom, start)
write_tsv(insertions, file.path(d, "insertions.tsv"))

# ---------------------------------------------------------------------------------------
# 3. Peaks (addReproduciblePeakSet)
# ---------------------------------------------------------------------------------------
step("Calling peaks with ", opt$macs)
set.seed(P$seed)
proj <- addReproduciblePeakSet(
  ArchRProj = proj, groupBy = P$group_by, peakMethod = "Macs2", pathToMacs2 = opt$macs,
  reproducibility = P$peak_reproducibility, peaksPerCell = P$peaks_per_cell,
  maxPeaks = P$peak_max_peaks, minCells = P$peak_min_cells, excludeChr = P$peak_exclude_chr,
  genomeSize = P$peak_genome_size, shift = P$peak_shift, extsize = P$peak_extsize,
  method = P$peak_method, cutOff = P$peak_cutoff, additionalParams = P$peak_macs_params,
  extendSummits = P$peak_extend_summits, promoterRegion = P$promoter_region,
  plot = FALSE, force = TRUE
)
d <- sub_dir("peaks")
peak_dir <- file.path(getOutputDirectory(proj), "PeakCalls", P$group_by)

summits <- rbindlist(lapply(cov_meta$Name, function(nm) {
  f <- file.path(peak_dir, "ReplicateCalls", paste0(make.names(nm), "-summits.rds"))
  if (!file.exists(f)) return(NULL)
  cbind(data.table(replicate = nm), gr_to_dt(readRDS(f)))
}))
write_tsv(summits, file.path(d, "replicate_summits.tsv"))

group_peaks <- rbindlist(lapply(groups, function(g) {
  f <- file.path(peak_dir, paste0(make.names(g), "-reproduciblePeaks.gr.rds"))
  if (!file.exists(f)) return(NULL)
  gr <- readRDS(f)
  cbind(data.table(group = g, peak = gr_name(gr)), gr_to_dt(gr))
}), fill = TRUE)
write_tsv(group_peaks, file.path(d, "group_peaks.tsv"))

peak_set <- getPeakSet(proj)
peaks <- gr_name(peak_set)                # canonical peak order for every later file
write_tsv(cbind(data.table(peak = peaks), gr_to_dt(peak_set)), file.path(d, "peak_set.tsv"))
step("Peaks: ", length(peaks), " in the union set")

# ---------------------------------------------------------------------------------------
# 4. Peak matrix and gene scores
# ---------------------------------------------------------------------------------------
step("Peak matrix")
proj <- addPeakMatrix(proj, ceiling = P$peak_matrix_ceiling, force = TRUE)
pm <- getMatrixFromProject(proj, "PeakMatrix")
pm_peaks <- peak_name(as.character(seqnames(rowRanges(pm))), start(rowRanges(pm)), end(rowRanges(pm)))
stopifnot(setequal(pm_peaks, peaks))
counts <- assay(pm)[match(peaks, pm_peaks), , drop = FALSE]       # peaks x cells, peakSet order
cells <- colnames(pm)
d <- sub_dir("peak_matrix")
write_mtx(t(counts), d, "counts", "cell", "peak", barcode(cells), peaks)   # cells x peaks

gs <- getMatrixFromProject(proj, "GeneScoreMatrix")
d <- sub_dir("gene_scores")
write_mtx(t(assay(gs)[, cells]), d, "gene_scores", "cell", "gene", barcode(cells), rowData(gs)$name)

# Per-cell table: QC, group, and the normalisation factor getMarkerFeatures applies to the
# PeakMatrix (median(ReadsInTSS) / ReadsInTSS, rescaled so the median cell sums to scaleTo).
cd <- as.data.table(as.data.frame(getCellColData(proj)), keep.rownames = "cell")
cd <- cd[match(cells, cell)]
col_sums <- Matrix::colSums(counts)
nf <- median(cd$ReadsInTSS) / cd$ReadsInTSS
nf <- nf * (P$marker_scale_to / median(nf * col_sums))
cd[, `:=`(barcode = barcode(cell), peak_matrix_total = col_sums, peak_norm_factor = nf,
          log10_nFrags = log10(nFrags))]
write_tsv(cd[, c("barcode", setdiff(names(cd), c("barcode", "cell"))), with = FALSE],
          file.path(ref, "cells.tsv"))

# ---------------------------------------------------------------------------------------
# 5. Marker peaks (getMarkerFeatures) with matched background cells
# ---------------------------------------------------------------------------------------
step("Marker peaks")
d <- sub_dir("markers")
markers <- list(); matched <- list(); se_markers <- list()
for (tm in P$marker_tests) {
  set.seed(P$seed)
  se <- getMarkerFeatures(
    ArchRProj = proj, groupBy = P$group_by, useMatrix = "PeakMatrix",
    bias = P$marker_bias, testMethod = tm,
    binarize = (tm == "binomial"),
    normBy = if (tm == "binomial") "none" else NULL,   # ArchR refuses normalisation with binomial
    maxCells = P$marker_max_cells, k = P$marker_k, bufferRatio = P$marker_buffer_ratio,
    scaleTo = P$marker_scale_to, threads = 1
  )
  se_markers[[tm]] <- se
  rd <- rowData(se)
  mpeaks <- peak_name(as.character(rd$seqnames), rd$start, rd$end)
  markers[[tm]] <- rbindlist(lapply(colnames(se), function(g) {
    vals <- as.data.table(lapply(assays(se), function(a) a[, g]))
    cbind(data.table(test = tm, group = g, peak = mpeaks), vals)
  }))
  mi <- S4Vectors::metadata(se)$MatchInfo
  matched[[tm]] <- rbindlist(lapply(names(mi$matchbgd), function(g) {
    m <- mi$matchbgd[[g]]
    rbind(
      data.table(test = tm, group = g, role = "foreground", pair = seq_along(m$cells),
                 barcode = barcode(mi$info$cells[m$cells])),
      data.table(test = tm, group = g, role = "background", pair = seq_along(m$bgd),
                 barcode = barcode(mi$info$cells[m$bgd]))
    )
  }))
}
write_tsv(rbindlist(markers, fill = TRUE), file.path(d, "markers.tsv"))
write_tsv(rbindlist(matched), file.path(d, "matched_cells.tsv"))
mi <- S4Vectors::metadata(se_markers[[1]])$MatchInfo
bias <- data.table(barcode = barcode(mi$info$cells),
                   as.data.table(mi$info$biasNorm), as.data.table(mi$info$biasNormQ))
setnames(bias, c("barcode", paste0("value_", P$marker_bias), paste0("quantile_", P$marker_bias)))
write_tsv(bias, file.path(d, "bias_values.tsv"))
same_match <- all(sapply(matched[-1], function(x)
  identical(x[, .(group, role, pair, barcode)], matched[[1]][, .(group, role, pair, barcode)])))
step("Matched cells identical across tests: ", same_match)

# ---------------------------------------------------------------------------------------
# 6. Motifs (addMotifAnnotations)
# ---------------------------------------------------------------------------------------
step("Motif matches")
set.seed(P$seed)
proj <- addMotifAnnotations(
  ArchRProj = proj, motifSet = P$motif_set, version = P$motif_version, annoName = "Motif",
  cutOff = P$motif_cutoff, width = P$motif_width, force = TRUE
)
d <- sub_dir("motifs")

# All motifs of the set as ArchR names them, including any without a match in these peaks
# (ArchR drops those). Values are written as ArchR passes them to motifmatchr.
data("human_pwms_v2", package = "chromVARmotifs", envir = environment())
all_motifs <- ArchR:::.summarizeChromVARMotifs(human_pwms_v2)$motifs
used <- names(getPeakAnnotation(proj, "Motif")$motifs)
# Each PWM is stored as log, log2 or probability values relative to its own background;
# motifmatchr converts it accordingly (motifmatchr:::convert_pwm). Both the stored values
# and the probabilities they encode are written, so SnapATAC2 can scan the same matrices.
pwm_long <- rbindlist(lapply(names(all_motifs), function(nm) {
  pwm <- all_motifs[[nm]]
  m <- as.matrix(TFBSTools::Matrix(pwm))[c("A", "C", "G", "T"), , drop = FALSE]
  type <- motifmatchr:::pwmType(pwm)
  bgv <- TFBSTools::bg(pwm)[c("A", "C", "G", "T")]
  prob <- switch(type, prob = m, log = exp(m) * bgv, log2 = 2^m * bgv)
  data.table(motif = nm, position = seq_len(ncol(m)) - 1L,
             value_A = m["A", ], value_C = m["C", ], value_G = m["G", ], value_T = m["T", ],
             prob_A = prob["A", ], prob_C = prob["C", ], prob_G = prob["G", ], prob_T = prob["T", ])
}))
pwm_long[, prob_sum := prob_A + prob_C + prob_G + prob_T]
motif_info <- data.table(
  motif = names(all_motifs),
  id = sapply(all_motifs, TFBSTools::ID),
  tf = sapply(all_motifs, TFBSTools::name),
  width = sapply(all_motifs, function(x) ncol(TFBSTools::Matrix(x))),
  stored_as = sapply(all_motifs, motifmatchr:::pwmType),
  bg_A = sapply(all_motifs, function(x) TFBSTools::bg(x)[["A"]]),
  bg_C = sapply(all_motifs, function(x) TFBSTools::bg(x)[["C"]]),
  bg_G = sapply(all_motifs, function(x) TFBSTools::bg(x)[["G"]]),
  bg_T = sapply(all_motifs, function(x) TFBSTools::bg(x)[["T"]]),
  has_match = names(all_motifs) %in% used
)
write_tsv(pwm_long, file.path(d, "pwms.tsv"))
write_tsv(motif_info, file.path(d, "motifs.tsv"))
# matchMotifs scores against the base composition of the peaks themselves (bg = "subject").
peak_seq <- Biostrings::getSeq(validBSgenome(genome_anno$genome), peak_set)
peak_bg <- colSums(Biostrings::letterFrequency(peak_seq, c("A", "C", "G", "T")))
peak_bg <- peak_bg / sum(peak_bg)

positions <- getPositions(proj, "Motif")
pos_dt <- rbindlist(lapply(names(positions), function(nm) {
  gr <- positions[[nm]]
  data.table(motif = nm, chrom = as.character(seqnames(gr)), start = start(gr) - 1L, end = end(gr),
             strand = as.character(strand(gr)), score = mcols(gr)$score)
}))
setorder(pos_dt, chrom, start, motif)
write_tsv(pos_dt, file.path(d, "positions.tsv"))

matches <- getMatches(proj, "Motif")
mpk <- gr_name(rowRanges(matches))
match_mat <- assay(matches)[match(peaks, mpk), , drop = FALSE]
write_mtx(match_mat, d, "matches", "peak", "motif", peaks, colnames(match_mat))

# ---------------------------------------------------------------------------------------
# 7. Background peaks (addBgdPeaks)
# ---------------------------------------------------------------------------------------
step("Background peaks")
set.seed(P$seed)
proj <- addBgdPeaks(proj, nIterations = P$bgd_iterations, w = P$bgd_w, binSize = P$bgd_bin_size,
                    seed = P$seed, method = "chromVAR", force = TRUE)
bgd <- getBgdPeaks(proj, nIterations = P$bgd_iterations, w = P$bgd_w, binSize = P$bgd_bin_size,
                   seed = P$seed, method = "chromVAR")
stopifnot(identical(gr_name(rowRanges(bgd)), peaks))
bgd_idx <- assay(bgd) - 1L                                    # 0-based rows of peak_set.tsv
d <- sub_dir("chromvar")
write_tsv(cbind(data.table(peak = peaks), setnames(as.data.table(bgd_idx), paste0("bg", seq_len(ncol(bgd_idx))))),
          file.path(d, "background_peaks.tsv"))
write_tsv(data.table(peak = peaks, n_insertions = Matrix::rowSums(counts), gc = peak_set$GC),
          file.path(d, "peak_bias.tsv"))

# ---------------------------------------------------------------------------------------
# 8. Motif enrichment (peakAnnoEnrichment)
# ---------------------------------------------------------------------------------------
step("Motif enrichment")
se_w <- se_markers[["wilcoxon"]]
rd <- rowData(se_w)
se_peaks <- peak_name(as.character(rd$seqnames), rd$start, rd$end)
enrich <- list(); sets <- list()
for (label in names(P$enrich_cutoffs)) {
  cutoff <- P$enrich_cutoffs[[label]]
  # The marker peaks ArchR selects with this cutoff, evaluated as peakAnnoEnrichment does.
  env <- list2env(lapply(as.list(assays(se_w)), as.matrix))
  pass <- eval(parse(text = cutoff), envir = env)
  pass[is.na(pass)] <- FALSE
  sets[[label]] <- rbindlist(lapply(colnames(se_w), function(g)
    data.table(cutoff = label, group = g, peak = se_peaks[pass[, g]])))
  for (bg in P$enrich_backgrounds) {
    e <- peakAnnoEnrichment(seMarker = se_w, ArchRProj = proj, peakAnnotation = "Motif",
                            cutOff = cutoff, background = bg)
    tab <- rbindlist(lapply(colnames(e), function(g) {
      x <- as.data.table(lapply(assays(e), function(a) a[, g]))
      x[, motif := rownames(e)]
      x[, group := g]
    }))
    setnames(tab, "mlog10Padj", "mlog10Padj_archr")
    # Unrounded hypergeometric p-value and Benjamini-Hochberg over motifs, per group.
    # ArchR's mlog10Padj subtracts log10(9), the number of columns of its results table
    # (R/AnnotationPeaks.R, line 1325), not log10(number of motifs).
    tab[, pvalue := phyper(CompareFrequency - 1, BackgroundFrequency,
                           nBackground - BackgroundFrequency, nCompare, lower.tail = FALSE)]
    tab[, padj_bh := p.adjust(pvalue, method = "BH"), by = group]
    # ArchR's bgdPeaks background is misaligned. peakAnnoEnrichment reorders the matches to
    # the marker table, whose chromosomes are in text order (chr11 before chr5), but takes
    # the background peaks, rows and values, in peak-set order (R/AnnotationPeaks.R, line
    # 1266). The *_aligned columns use the background peaks of the selected peaks themselves.
    # For background "all" they equal ArchR's columns.
    s <- sets[[label]]
    aligned <- rbindlist(lapply(colnames(se_w), function(g) {
      rows <- match(s[group == g, peak], peaks)
      uni <- if (bg == "all") seq_along(peaks) else c(rows, as.vector(bgd_idx[rows, ]) + 1L)
      data.table(group = g, motif = colnames(match_mat), nBackground_aligned = length(uni),
                 BackgroundFrequency_aligned = Matrix::colSums(match_mat[uni, , drop = FALSE]))
    }))
    tab <- merge(tab, aligned, by = c("group", "motif"), sort = FALSE)
    tab[, pvalue_aligned := phyper(CompareFrequency - 1, BackgroundFrequency_aligned,
                                   nBackground_aligned - BackgroundFrequency_aligned, nCompare,
                                   lower.tail = FALSE)]
    tab[, padj_bh_aligned := p.adjust(pvalue_aligned, method = "BH"), by = group]
    tab[, `:=`(cutoff = label, cutoff_expression = cutoff, background = bg)]
    enrich[[paste(label, bg)]] <- tab
  }
}
d <- sub_dir("motifs")
enrich <- rbindlist(enrich, fill = TRUE)
setcolorder(enrich, c("cutoff", "cutoff_expression", "background", "group", "motif"))
write_tsv(enrich, file.path(d, "enrichment.tsv"))
write_tsv(rbindlist(sets), file.path(d, "enrichment_peak_sets.tsv"))
step("Marker peaks per group and cutoff: ",
     paste(rbindlist(sets)[, .N, by = .(cutoff, group)][, paste0(cutoff, "/", group, "=", N)], collapse = ", "))

# ---------------------------------------------------------------------------------------
# 9. chromVAR deviations (addDeviationsMatrix) and the chromVAR package on the same inputs
# ---------------------------------------------------------------------------------------
step("chromVAR deviations")
set.seed(P$seed)
proj <- addDeviationsMatrix(proj, peakAnnotation = "Motif", bgdPeaks = bgd, force = TRUE)
dev <- getMatrixFromProject(proj, "MotifMatrix")
d <- sub_dir("chromvar")
for (a in c("deviations", "z")) {
  m <- t(as.matrix(assay(dev, a)[, cells]))
  write_tsv(cbind(data.table(barcode = barcode(cells)), as.data.table(m)), file.path(d, paste0(a, ".tsv")))
}
write_tsv(as.data.table(as.data.frame(getVarDeviations(proj, name = "MotifMatrix", plot = FALSE))),
          file.path(d, "variability.tsv"))

if (requireNamespace("chromVAR", quietly = TRUE)) {
  BiocParallel::register(BiocParallel::SerialParam())
  cv_counts <- SummarizedExperiment(assays = list(counts = counts), rowRanges = peak_set)
  cv_matches <- SummarizedExperiment(assays = list(motifMatches = match_mat), rowRanges = peak_set)
  cv <- chromVAR::computeDeviations(object = cv_counts, annotations = cv_matches,
                                    background_peaks = assay(bgd))
  for (a in c("deviations", "z")) {
    m <- t(as.matrix(assay(cv, a)))
    write_tsv(cbind(data.table(barcode = barcode(cells)), as.data.table(m)),
              file.path(d, paste0("chromvar_package_", a, ".tsv")))
  }
}

# ---------------------------------------------------------------------------------------
# 10. Browser track values (plotBrowserTrack)
# ---------------------------------------------------------------------------------------
step("Browser tracks")
d <- sub_dir("tracks")
genes <- gene_anno$genes
track_genes <- head(intersect(P$track_genes, mcols(genes)$symbol), P$track_n_regions)
if (length(track_genes) < P$track_n_regions) {
  stop("Fewer than ", P$track_n_regions, " track genes found in the annotation")
}
# As plotBrowserTrack(geneSymbol = ...): gene start, extended on both sides, strand ignored.
regions <- genes[match(track_genes, mcols(genes)$symbol)]
regions <- GenomicRanges::resize(regions, 1, "start")
strand(regions) <- "*"
regions <- ArchR::extendGR(regions, upstream = P$track_flank, downstream = P$track_flank)
mcols(regions)$symbol <- track_genes
write_tsv(gr_to_dt(regions)[, .(region = track_genes, chrom, start, end)], file.path(d, "regions.tsv"))

ts <- P$track_tile_size
cell_group <- setNames(proj$CellType, getCellNames(proj))
tss_sum <- tapply(proj$ReadsInTSS, proj$CellType, sum)
bins <- list(); archr_df <- list()
for (i in seq_along(regions)) {
  region <- regions[i]
  tiles <- seq(trunc(start(region) / ts), trunc(end(region) / ts) + 1) * ts   # as ArchR
  frags <- ArchR:::.getFragsFromArrow(ArrowFile = getArrowFiles(proj)[1],
                                      chr = as.character(seqnames(region)),
                                      cellNames = getCellNames(proj), out = "GRanges")
  frags <- IRanges::subsetByOverlaps(frags, region, ignore.strand = TRUE)
  # Insertions at both fragment ends (1-based, as ArchR stores them), binned like ArchR.
  ins <- rbind(
    data.table(cell = as.character(mcols(frags)$RG), pos = start(frags), end = "start"),
    data.table(cell = as.character(mcols(frags)$RG), pos = end(frags), end = "end")
  )
  ins[, `:=`(group = cell_group[cell], tile = trunc(pos / ts) * ts)]
  ins <- ins[tile %in% tiles]
  grid <- CJ(group = groups, tile = tiles)
  # ArchR: cells with at least one fragment START in the tile (its known defect: both
  # insertions are taken from the start). Then the same with both ends, and raw counts.
  a <- unique(ins[end == "start", .(cell, group, tile)])[, .(cells_start_only = .N), by = .(group, tile)]
  b <- unique(ins[, .(cell, group, tile)])[, .(cells_both_ends = .N), by = .(group, tile)]
  c2 <- ins[, .(insertions_both_ends = .N), by = .(group, tile)]
  x <- Reduce(function(u, v) merge(u, v, by = c("group", "tile"), all.x = TRUE), list(grid, a, b, c2))
  for (col in c("cells_start_only", "cells_both_ends", "insertions_both_ends")) set(x, which(is.na(x[[col]])), col, 0L)
  x[, `:=`(region = track_genes[i], reads_in_tss = tss_sum[group], scale = 1e4 / tss_sum[group])]
  bins[[i]] <- x
  # ArchR's own values for the plot (nonzero tiles and their neighbours).
  set.seed(P$seed)
  df <- ArchR:::.groupRegionSumArrows(
    ArchRProj = proj, groupBy = P$group_by, sampleLabels = "Sample", region = region,
    tileSize = ts, normMethod = P$track_norm, minCells = P$track_min_cells,
    maxCells = P$track_max_cells, threads = 1, verbose = FALSE
  )
  archr_df[[i]] <- data.table(region = track_genes[i], group = df$group, tile = df$x, value = df$y)
  p <- plotBrowserTrack(ArchRProj = proj, groupBy = P$group_by, region = region,
                        tileSize = ts, normMethod = P$track_norm, minCells = P$track_min_cells,
                        maxCells = P$track_max_cells, verbose = FALSE)
  plotPDF(p, name = paste0("BrowserTrack-", track_genes[i]), width = 6, height = 5,
          ArchRProj = proj, addDOC = FALSE)
}
bins <- rbindlist(bins)
setcolorder(bins, c("region", "group", "tile"))
write_tsv(bins, file.path(d, "bins.tsv"))
write_tsv(rbindlist(archr_df), file.path(d, "archr_plot_values.tsv"))

# Check: ArchR's plotted values must equal cells_start_only x scale for its nonzero tiles.
chk <- merge(rbindlist(archr_df)[value > 0], bins, by.x = c("region", "group", "tile"),
             by.y = c("region", "group", "tile"))
track_ok <- nrow(chk) > 0 && isTRUE(all.equal(chk$value, chk$cells_start_only * chk$scale))
step("Track values reproduce ArchR's plot: ", track_ok)

# ---------------------------------------------------------------------------------------
# 11. Metadata, manifest and checks
# ---------------------------------------------------------------------------------------
git_commit <- function(path) {
  if (path == "" || !dir.exists(path)) return(NA_character_)
  out <- tryCatch(system2("git", c("-C", path, "rev-parse", "HEAD"), stdout = TRUE, stderr = FALSE),
                  error = function(e) NA_character_, warning = function(w) NA_character_)
  if (length(out) == 0) NA_character_ else out[1]
}
desc <- utils::packageDescription("ArchR")
archr_commit <- git_commit(opt$archr_src)
if (is.na(archr_commit)) archr_commit <- c(desc$RemoteSha, desc$GithubSHA1, NA_character_)[1]
macs_version <- paste(suppressWarnings(system2(opt$macs, "--version", stdout = TRUE, stderr = TRUE)), collapse = " ")

notes <- c(
  cov_min_cells = "ArchR default 40; lowered because groups have 33-49 cells. B and T are then split into two disjoint replicates; M gets two overlapping resampled replicates",
  peak_min_cells = "ArchR default 25; 20 as in ArchR's own tests",
  min_frags = "ArchR default 1000; 100 as in ArchR's own tests",
  peak_genome_size = "ArchR's preset for hg19",
  motif_version = "chromVARmotifs human_pwms_v2 (870 motifs)"
)
flat <- sapply(P, function(x) paste(if (is.null(names(x))) x else paste0(names(x), "=", x), collapse = "; "))
meta <- rbind(
  data.table(field = names(flat), value = unname(flat), note = unname(notes[names(flat)])),
  data.table(
    field = c("archr_version", "archr_commit", "r_version", "macs", "macs_version",
            "fragments", "fragments_md5", "bsgenome", "motif_scan_background_ACGT",
            "run_date", "runtime_minutes",
            "matched_cells_identical_across_tests", "track_values_reproduce_archr"),
    value = c(as.character(packageVersion("ArchR")), archr_commit, R.version.string, opt$macs,
              macs_version, basename(opt$fragments), unname(tools::md5sum(opt$fragments)),
              paste(genome_anno$genome, as.character(packageVersion(genome_anno$genome))),
              paste(signif(peak_bg, 6), collapse = ","),
              format(Sys.time(), "%Y-%m-%d %H:%M"),
              round(as.numeric(difftime(Sys.time(), t_start, units = "mins")), 1),
              same_match, track_ok),
    note = NA_character_
  )
)
meta[is.na(note), note := ""]
write_tsv(meta, file.path(ref, "metadata.tsv"))
writeLines(capture.output(sessionInfo()), file.path(ref, "session_info.txt"))

files <- list.files(ref, recursive = TRUE)
files <- files[files != "manifest.tsv"]
write_tsv(data.table(file = files, bytes = file.size(file.path(ref, files)),
                     md5 = unname(tools::md5sum(file.path(ref, files)))),
          file.path(ref, "manifest.tsv"))

problems <- c(
  if (!identical(as.character(packageVersion("ArchR")), "1.0.3")) "ArchR is not version 1.0.3, the version of the fork",
  if (!grepl("^BSgenome.Hsapiens.UCSC.hg19$", genome_anno$genome)) "unexpected BSgenome",
  # Bioconductor's package is version 1.4.x; anything older is not the real hg19 sequence.
  if (packageVersion(genome_anno$genome) < "1.4") "BSgenome.Hsapiens.UCSC.hg19 is not Bioconductor's (version below 1.4)",
  if (length(setdiff(groups, unique(group_peaks$group))) > 0) "a group has no reproducible peaks",
  if (!same_match) "matched background cells differ between tests",
  if (!track_ok) "track values do not reproduce ArchR's plot values"
)
step("Done in ", round(as.numeric(difftime(Sys.time(), t_start, units = "mins")), 1), " min. ",
     length(files), " files, ", round(sum(file.size(file.path(ref, files))) / 1e6, 1), " MB in ", ref)
if (length(problems) > 0) {
  warning("Check before using these values: ", paste(problems, collapse = "; "), call. = FALSE)
  quit(status = 1)
}
