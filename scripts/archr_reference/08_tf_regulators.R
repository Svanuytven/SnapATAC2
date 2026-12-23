#!/usr/bin/env Rscript
# ArchR's TF regulators on PBSmall, for tl.tf_regulators (checklist item 9).
#
# ArchR finds positive TF regulators in two steps (the ArchR book, "Identification of Positive
# TF-Regulators"): correlateMatrices (R/IntegrativeAnalysis.R, line 53) correlates each motif's
# chromVAR z-scores with its TF's expression across groups of cells, and maxDelta, from
# getGroupSE over the clusters, is the range of the motif's mean z across them. A TF is a
# regulator at cor > 0.5, padj < 0.01 and maxDelta above its 75th percentile.
#
# This runs both on 07_peak_to_gene.R's synthetic GeneExpressionMatrix and the MotifMatrix that
# 02_archr_reference.R wrote into its work Arrow file (addDeviationsMatrix: ArchR's z, exported
# by 02 as chromvar/z.tsv). The project, the LSI and the expression are made as in 07 with the
# same seeds, so the groups are 07's (peak_to_gene/groups.tsv); the script repeats them
# (lines 186-197) and checks that correlations recomputed from them equal ArchR's: each
# group's mean NormCounts, log2(x + 1) (lines 242 and 246-262), against its mean z, which has
# negative values and so is not logged. The clusters are the cell types in the barcodes.
#
# Usage:
#   Rscript 08_tf_regulators.R --work <02's work directory> --out <reference directory>
#
# Output, in <out>/tf_regulators/:
#   correlations.tsv   every gene-motif pair correlateMatrices tests, in its order: gene, motif
#                      (the MotifMatrix name), cor, padj (Bonferroni) and pval
#   max_delta.tsv      every motif: motif and maxDelta, the range of its cell types' mean z
#   regulators.tsv     the book's table: correlations.tsv ordered by |cor|, one row per motif
#                      name cut at its first "-", with maxDelta and TFRegulator (YES or NO)
#
# Under a minute on PBSmall; needs ArchR, data.table, GenomicRanges, Matrix, matrixStats and
# SummarizedExperiment.

suppressPackageStartupMessages({
  library(ArchR)
  library(data.table)
  library(GenomicRanges)
  library(Matrix)
  library(SummarizedExperiment)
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
          cor_cutoff = 0.75, lsi_dims = 30, expression_seed = 1, min_cor = 0.5, max_padj = 0.01,
          delta_quantile = 0.75)

source_arrow <- normalizePath(file.path(opt$work, "PBSmall.arrow"), mustWork = TRUE)
out <- file.path(opt$out, "tf_regulators")
dir.create(out, recursive = TRUE, showWarnings = FALSE)
out <- normalizePath(out)          # before setwd below
tmp <- file.path(tempdir(), "tf_regulators")
dir.create(tmp, showWarnings = FALSE)
arrow <- file.path(tmp, "PBSmall.arrow")
stopifnot(file.copy(source_arrow, arrow, overwrite = TRUE))
setwd(tmp)                        # ArchR writes logs to the working directory
addArchRThreads(threads = 1)
addArchRGenome(P$genome)
addArchRVerbose(FALSE)

write_tsv <- function(x, path) fwrite(as.data.table(x), path, sep = "\t", quote = FALSE, na = "NA")
barcode <- function(cell) sub("^[^#]*#", "", cell)

# ---------------------------------------------------------------------------------------
# Project, LSI and synthetic expression, exactly as in 07_peak_to_gene.R
# ---------------------------------------------------------------------------------------
proj <- ArchRProject(ArrowFiles = arrow, outputDirectory = file.path(tmp, "project"),
                     copyArrows = FALSE, showLogo = FALSE)
stopifnot("MotifMatrix" %in% getAvailableMatrices(proj))
features <- ArchR:::.getFeatureDF(arrow, "PeakMatrix")
peak_set <- GRanges(features$seqnames, IRanges(features$start, features$end))
mcols(peak_set)$idx <- features$idx
proj@peakSet <- peak_set

counts <- ArchR:::.getMatFromArrow(arrow, featureDF = features, useMatrix = "PeakMatrix",
                                   cellNames = getCellNames(proj))         # peaks x cells
lsi <- ArchR:::.computeLSI(mat = counts, LSIMethod = 2, scaleTo = 1e4, nDimensions = P$lsi_dims,
                           binarize = TRUE, outlierQuantiles = NULL, seed = P$seed)
cells <- rownames(lsi$matSVD)
depth <- log10(getCellColData(proj)[cells, "nFrags"] + 1)
proj@reducedDims[["IterativeLSI"]] <- SimpleList(
  matSVD = lsi$matSVD,
  scaleDims = FALSE,
  corToDepth = list(
    scaled = abs(cor(ArchR:::.scaleDims(lsi$matSVD), depth))[, 1],
    none = abs(cor(lsi$matSVD, depth))[, 1]
  )
)

genes <- getGeneAnnotation(proj)$genes
genes <- genes[!is.na(mcols(genes)$symbol)]
genes <- genes[!duplicated(mcols(genes)$symbol)]
genes <- sortSeqlevels(genes)
minus <- as.character(strand(genes)) == "-"
genes <- genes[order(as.integer(seqnames(genes)), ifelse(minus, end(genes), start(genes)))]
minus <- as.character(strand(genes)) == "-"
tss1 <- ifelse(minus, end(genes), start(genes))
symbols <- mcols(genes)$symbol

set.seed(P$expression_seed)
cell_type <- sub("\\..*$", "", barcode(cells))
types <- sort(unique(cell_type))
n_genes <- length(genes)
base <- rlnorm(n_genes, log(0.5), 1)
fold <- matrix(sample(c(0.2, 1, 1, 5), n_genes * length(types), replace = TRUE), n_genes,
               dimnames = list(NULL, types))
size <- rlnorm(length(cells), 0, 0.3)
rate <- base * fold[, cell_type, drop = FALSE] * rep(size, each = n_genes)    # genes x cells
expression <- Matrix(rpois(length(rate), rate), nrow = n_genes, sparse = TRUE,
                     dimnames = list(symbols, cells))
ranges <- GRanges(seqnames(genes), IRanges(tss1, width = 1), strand = strand(genes))
names(ranges) <- symbols
se_rna <- SummarizedExperiment(assays = SimpleList(counts = expression), rowRanges = ranges)
proj <- addGeneExpressionMatrix(input = proj, seRNA = se_rna, strictMatch = TRUE, threads = 1,
                                verbose = FALSE)
stopifnot("GeneExpressionMatrix" %in% getAvailableMatrices(proj))
proj$CellType <- sub("\\..*$", "", barcode(getCellNames(proj)))

# ---------------------------------------------------------------------------------------
# ArchR's groups, repeated with the same seed (R/IntegrativeAnalysis.R, lines 186-197)
# ---------------------------------------------------------------------------------------
rd <- getReducedDims(proj, reducedDims = "IterativeLSI", corCutOff = P$cor_cutoff,
                     dimsToUse = seq_len(P$lsi_dims))
stopifnot(identical(rownames(rd), cells))
set.seed(P$seed)
seeds <- sample(seq_len(nrow(rd)), P$knn_iteration, replace = !nrow(rd) >= P$knn_iteration)
knn <- ArchR:::.computeKNN(data = rd, query = rd[seeds, ], k = P$k)
keep <- ArchR:::determineOverlapCpp(knn, floor(P$overlap_cutoff * P$k)) == 0
groups <- knn[keep, , drop = FALSE]
message("Groups kept: ", sum(keep), " of ", length(keep))

# ---------------------------------------------------------------------------------------
# correlateMatrices, as the book runs it, with 07's settings
# ---------------------------------------------------------------------------------------
cm <- correlateMatrices(proj, useMatrix1 = "GeneExpressionMatrix", useMatrix2 = "MotifMatrix",
                        reducedDims = "IterativeLSI", dimsToUse = seq_len(P$lsi_dims),
                        corCutOff = P$cor_cutoff, k = P$k, knnIteration = P$knn_iteration,
                        overlapCutoff = P$overlap_cutoff, seed = P$seed, threads = 1,
                        verbose = FALSE)
gene_col <- "GeneExpressionMatrix_name"
motif_col <- "MotifMatrix_name"
message("correlateMatrices tested ", nrow(cm), " gene-motif pairs, ",
        length(unique(cm[[motif_col]])), " motifs")

# Correlations recomputed from the repeated groups must equal ArchR's.
z <- assay(getMatrixFromProject(proj, "MotifMatrix", verbose = FALSE), "z")[, cells]   # motifs x cells
norm_counts <- t(t(expression) / Matrix::colSums(expression)) * 1e4
group_means <- function(mat) {                 # features x cells -> features x groups, sum / k
  sapply(seq_len(nrow(groups)), function(g) Matrix::rowSums(mat[, groups[g, ], drop = FALSE])) / P$k
}
rna <- log2(group_means(norm_counts) + 1)
zg <- group_means(z)
stopifnot(all(cm[[gene_col]] %in% rownames(rna)), all(cm[[motif_col]] %in% rownames(zg)))
mine <- vapply(seq_len(nrow(cm)), function(i) {
  suppressWarnings(cor(rna[cm[[gene_col]][i], ], zg[cm[[motif_col]][i], ]))
}, numeric(1))
stopifnot(identical(is.na(mine), is.na(cm$cor)))
worst <- max(abs(mine - cm$cor), na.rm = TRUE)
message("Largest correlation difference from the repeated groups: ", signif(worst, 3))
if (worst > 1e-12) stop("The repeated groups do not give ArchR's correlations")

# ---------------------------------------------------------------------------------------
# maxDelta and the book's rule
# ---------------------------------------------------------------------------------------
se <- getGroupSE(proj, useMatrix = "MotifMatrix", groupBy = "CellType", verbose = FALSE)
se_z <- se[rowData(se)$seqnames == "z", ]
max_delta <- matrixStats::rowMaxs(Reduce("cbind", lapply(seq_len(ncol(se_z)), function(x) {
  matrixStats::rowMaxs(assay(se_z) - assay(se_z)[, x])
})))
names(max_delta) <- rowData(se_z)$name
# The range of the cell types' mean z, computed directly.
type_means <- sapply(types, function(t) Matrix::rowMeans(z[, cell_type == t, drop = FALSE]))
direct <- apply(type_means, 1, function(v) max(v) - min(v))
worst <- max(abs(direct[names(max_delta)] - max_delta))
message("Largest maxDelta difference from the cell types' mean z: ", signif(worst, 3))
if (worst > 1e-12) stop("maxDelta is not the range of the cell types' mean z")

book <- as.data.frame(cm)
book$maxDelta <- unname(max_delta[book[[motif_col]]])
book <- book[order(abs(book$cor), decreasing = TRUE), ]
book <- book[which(!duplicated(gsub("\\-.*", "", book[[motif_col]]))), ]
book$TFRegulator <- "NO"
book$TFRegulator[which(book$cor > P$min_cor & book$padj < P$max_padj &
                       book$maxDelta > quantile(book$maxDelta, P$delta_quantile))] <- "YES"
without_padj <- book$cor > P$min_cor & book$maxDelta > quantile(book$maxDelta, P$delta_quantile)
message(sum(book$TFRegulator == "YES"), " regulators of ", nrow(book), " motifs; without padj: ",
        sum(without_padj))

# ---------------------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------------------
write_tsv(data.table(gene = cm[[gene_col]], motif = cm[[motif_col]], cor = cm$cor,
                     padj = cm$padj, pval = cm$pval),
          file.path(out, "correlations.tsv"))
write_tsv(data.table(motif = names(max_delta), maxDelta = unname(max_delta)),
          file.path(out, "max_delta.tsv"))
write_tsv(data.table(gene = book[[gene_col]], motif = book[[motif_col]], cor = book$cor,
                     padj = book$padj, maxDelta = book$maxDelta, TFRegulator = book$TFRegulator),
          file.path(out, "regulators.tsv"))
message("Wrote ", nrow(cm), " pairs, ", length(max_delta), " motifs and ", nrow(book),
        " book rows to ", out)
message("All checks passed")
