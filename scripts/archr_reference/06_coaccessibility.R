#!/usr/bin/env Rscript
# ArchR's co-accessibility on PBSmall, for tl.co_accessibility (checklist item 8).
#
# Reopens the Arrow file that 02_archr_reference.R made, gives the project the peak set of its
# PeakMatrix and an LSI, and runs addCoAccessibility with k = 20, as ArchR's own example does on
# this data. With the default k = 100, 127 cells leave a single group and ArchR stops.
#
# addIterativeLSI refuses PBSmall: it needs more than 1,000 variable features and fewer than half
# of all features, and there are 1,744 peaks. The LSI is therefore ArchR's own .computeLSI on the
# peak matrix (LSI method 2, 30 dimensions, seed 1), stored with its correlation to
# log10(nFrags + 1) as addIterativeLSI stores it (R/IterativeLSI.R, lines 335 and 611-614).
# getReducedDims then drops the dimensions above corCutOff = 0.75, as it does for any LSI.
#
# addCoAccessibility does not keep its cell groups, so the script repeats its first steps with
# the same seed (set.seed, sample, .computeKNN and determineOverlapCpp; R/IntegrativeAnalysis.R,
# lines 768-791) and checks that correlations recomputed from those groups equal ArchR's.
#
# Usage:
#   Rscript 06_coaccessibility.R --work <02's work directory> --out <reference directory>
#
# Output, in <out>/coaccessibility/:
#   lsi.tsv     one row per cell, in the order ArchR searched them: barcode, nFrags, and the 30
#               LSI dimensions (lsi1 to lsi30)
#   groups.tsv  one row per seed cell, in the order ArchR drew them: the seed's row in lsi.tsv
#               (0-based), whether ArchR kept its group, and its 20 nearest cells (n1 to n20,
#               rows of lsi.tsv, 0-based, nearest first, the seed itself included)
#   pairs.tsv   ArchR's pairs, once each: peak1 and peak2 (0-based half-open names, peak1 first
#               along the chromosome), correlation, and ArchR's TStat, Pval and FDR
#
# Seconds on PBSmall; needs ArchR, data.table, GenomicRanges and Matrix.

suppressPackageStartupMessages({
  library(ArchR)
  library(data.table)
  library(GenomicRanges)
  library(Matrix)
})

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
opt <- parse_args(list(work = "archr_reference_out/work", out = "archr_reference_out/reference"))

P <- list(genome = "hg19test2", seed = 1, k = 20, knn_iteration = 500, overlap_cutoff = 0.8,
          max_dist = 100000, cor_cutoff = 0.75, lsi_dims = 30)

arrow <- normalizePath(file.path(opt$work, "PBSmall.arrow"), mustWork = TRUE)
out <- file.path(opt$out, "coaccessibility")
dir.create(out, recursive = TRUE, showWarnings = FALSE)
out <- normalizePath(out)          # before setwd below
tmp <- file.path(tempdir(), "coaccessibility")
dir.create(tmp, showWarnings = FALSE)
setwd(tmp)                        # ArchR writes logs to the working directory
addArchRThreads(threads = 1)
addArchRGenome(P$genome)
addArchRVerbose(FALSE)

write_tsv <- function(x, path) fwrite(as.data.table(x), path, sep = "\t", quote = FALSE)
barcode <- function(cell) sub("^[^#]*#", "", cell)
peak_name <- function(chrom, start1, end) paste0(chrom, ":", start1 - 1L, "-", end)

# ---------------------------------------------------------------------------------------
# Project, peak set and LSI
# ---------------------------------------------------------------------------------------
proj <- ArchRProject(ArrowFiles = arrow, outputDirectory = file.path(tmp, "project"),
                     copyArrows = FALSE, showLogo = FALSE)
features <- ArchR:::.getFeatureDF(arrow, "PeakMatrix")
peak_set <- GRanges(features$seqnames, IRanges(features$start, features$end))
mcols(peak_set)$idx <- features$idx
proj@peakSet <- peak_set
peaks <- peak_name(as.character(features$seqnames), features$start, features$end)

counts <- ArchR:::.getMatFromArrow(arrow, featureDF = features, useMatrix = "PeakMatrix",
                                   cellNames = getCellNames(proj))         # peaks x cells
lsi <- ArchR:::.computeLSI(mat = counts, LSIMethod = 2, scaleTo = 1e4, nDimensions = P$lsi_dims,
                           binarize = TRUE, outlierQuantiles = NULL, seed = P$seed)
n_frags <- getCellColData(proj)[rownames(lsi$matSVD), "nFrags"]
depth <- log10(n_frags + 1)
proj@reducedDims[["IterativeLSI"]] <- SimpleList(
  matSVD = lsi$matSVD,
  scaleDims = FALSE,
  corToDepth = list(
    scaled = abs(cor(ArchR:::.scaleDims(lsi$matSVD), depth))[, 1],
    none = abs(cor(lsi$matSVD, depth))[, 1]
  )
)
message("LSI: ", ncol(lsi$matSVD), " dimensions; correlation with depth above ", P$cor_cutoff,
        ": dimension(s) ", paste(which(abs(cor(lsi$matSVD, depth)) > P$cor_cutoff), collapse = ", "))

# ---------------------------------------------------------------------------------------
# ArchR's groups, repeated with the same seed (R/IntegrativeAnalysis.R, lines 768-791)
# ---------------------------------------------------------------------------------------
rd <- getReducedDims(proj, reducedDims = "IterativeLSI", corCutOff = P$cor_cutoff,
                     dimsToUse = seq_len(P$lsi_dims))
stopifnot(identical(rownames(rd), rownames(lsi$matSVD)))
set.seed(P$seed)
seeds <- sample(seq_len(nrow(rd)), P$knn_iteration, replace = !nrow(rd) >= P$knn_iteration)
knn <- ArchR:::.computeKNN(data = rd, query = rd[seeds, ], k = P$k)
keep <- ArchR:::determineOverlapCpp(knn, floor(P$overlap_cutoff * P$k)) == 0
groups <- knn[keep, , drop = FALSE]
message("Groups kept: ", sum(keep), " of ", length(keep))

# ---------------------------------------------------------------------------------------
# ArchR's co-accessibility
# ---------------------------------------------------------------------------------------
proj <- addCoAccessibility(proj, reducedDims = "IterativeLSI", corCutOff = P$cor_cutoff,
                           k = P$k, knnIteration = P$knn_iteration,
                           overlapCutoff = P$overlap_cutoff, maxDist = P$max_dist,
                           seed = P$seed, threads = 1, verbose = FALSE)
coa <- getCoAccessibility(proj, corCutOff = -Inf, returnLoops = FALSE)

# Correlations recomputed from the repeated groups must equal ArchR's.
totals <- Matrix::colSums(counts)
group_sums <- sapply(seq_len(nrow(groups)), function(g) {
  Matrix::rowSums(counts[, groups[g, ], drop = FALSE])
})
group_totals <- apply(groups, 1, function(cells) sum(totals[cells]))
norm <- log2(t(t(group_sums) / group_totals) * 1e4 + 1)
mine <- vapply(seq_len(nrow(coa)), function(i) {
  cor(norm[coa$queryHits[i], ], norm[coa$subjectHits[i], ])
}, numeric(1))
worst <- max(abs(mine - coa$correlation))
message("Pairs: ", nrow(coa), " rows (each pair twice); largest difference from the repeated ",
        "groups: ", signif(worst, 3))
if (worst > 1e-12) stop("The repeated groups do not give ArchR's correlations")

# ---------------------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------------------
lsi_out <- data.table(barcode = barcode(rownames(lsi$matSVD)), nFrags = n_frags)
lsi_out <- cbind(lsi_out, setnames(as.data.table(lsi$matSVD), paste0("lsi", seq_len(P$lsi_dims))))
write_tsv(lsi_out, file.path(out, "lsi.tsv"))

groups_out <- data.table(seed = seeds - 1L, kept = keep)
groups_out <- cbind(groups_out, setnames(as.data.table(knn - 1L), paste0("n", seq_len(P$k))))
write_tsv(groups_out, file.path(out, "groups.tsv"))

centre <- start(resize(peak_set, 1, "center"))
first <- centre[coa$queryHits] < centre[coa$subjectHits]
pairs_out <- data.table(
  peak1 = peaks[coa$queryHits[first]],
  peak2 = peaks[coa$subjectHits[first]],
  correlation = coa$correlation[first],
  TStat = coa$TStat[first],
  Pval = coa$Pval[first],
  FDR = coa$FDR[first]
)
stopifnot(nrow(pairs_out) * 2 == nrow(coa))
write_tsv(pairs_out, file.path(out, "pairs.tsv"))
message("Wrote ", nrow(lsi_out), " cells, ", nrow(groups_out), " seed cells (", sum(keep),
        " groups kept) and ", nrow(pairs_out), " pairs to ", out)
message("All checks passed")
