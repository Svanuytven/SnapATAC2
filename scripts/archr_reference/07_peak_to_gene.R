#!/usr/bin/env Rscript
# ArchR's peak-to-gene links on PBSmall, for tl.peak_to_gene_links (checklist item 9).
#
# PBSmall has no RNA, so the script makes a synthetic expression matrix for the 127 cells: every
# gene of ArchR's hg19test2 annotation (chr5 and chr11) gets Poisson counts whose mean depends on
# the cell's type (B, M or T, from its barcode) and on a size factor per cell. The values carry no
# biology; they only have to make ArchR's arithmetic visible. Each gene's range is its
# strand-aware TSS, one base wide, because addPeak2GeneLinks anchors a gene at the start of its
# range whatever its strand (R/IntegrativeAnalysis.R, line 1158): this way ArchR and
# tl.peak_to_gene_links, which takes the TSS from the annotation, pair the same peaks and genes.
#
# The Arrow file is copied first, because addGeneExpressionMatrix writes into it. The project, the
# peak set and the LSI are made as in 06_coaccessibility.R, so the seed cells and groups are the
# same; the script repeats them (set.seed, sample, .computeKNN and determineOverlapCpp; lines
# 1162-1173) and checks that correlations and variance quantiles recomputed from them equal
# ArchR's, with each cell's expression divided by its total and multiplied by 10^4 first, as
# ArchR's NormCounts (R/MatrixGeneExpression.R, lines 257 and 268).
#
# Usage:
#   Rscript 07_peak_to_gene.R --work <02's work directory> --out <reference directory>
#
# Output, in <out>/peak_to_gene/:
#   lsi.tsv          one row per cell, in the order ArchR searched them: barcode, nFrags and the
#                    30 LSI dimensions (lsi1 to lsi30)
#   groups.tsv       one row per seed cell, in the order ArchR drew them: the seed's row in
#                    lsi.tsv (0-based), whether ArchR kept its group, and its 20 nearest cells
#                    (n1 to n20, rows of lsi.tsv, 0-based, nearest first, the seed included)
#   genes.tsv        one row per gene of the expression matrix, in its order: gene, chrom, start
#                    and end of the gene (0-based, half-open), strand and tss (0-based)
#   expression.mtx.gz  the synthetic counts, cells x genes, cells in lsi.tsv's order (Matrix
#                    Market, gzipped)
#   pairs.tsv.gz     every pair ArchR tests: peak (0-based half-open name), gene, ArchR's
#                    Correlation (NA where the peak or the gene is constant across groups), FDR,
#                    VarQATAC and VarQRNA
#
# lsi.tsv and groups.tsv are the same as 06_coaccessibility.R's: the same LSI and the same seed.
#
# Seconds on PBSmall; needs ArchR, data.table, GenomicRanges, Matrix and SummarizedExperiment.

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
          max_dist = 250000, cor_cutoff = 0.75, lsi_dims = 30, expression_seed = 1)

source_arrow <- normalizePath(file.path(opt$work, "PBSmall.arrow"), mustWork = TRUE)
out <- file.path(opt$out, "peak_to_gene")
dir.create(out, recursive = TRUE, showWarnings = FALSE)
out <- normalizePath(out)          # before setwd below
tmp <- file.path(tempdir(), "peak_to_gene")
dir.create(tmp, showWarnings = FALSE)
arrow <- file.path(tmp, "PBSmall.arrow")
stopifnot(file.copy(source_arrow, arrow, overwrite = TRUE))
setwd(tmp)                        # ArchR writes logs to the working directory
addArchRThreads(threads = 1)
addArchRGenome(P$genome)
addArchRVerbose(FALSE)

write_tsv <- function(x, path) fwrite(as.data.table(x), path, sep = "\t", quote = FALSE, na = "NA")
barcode <- function(cell) sub("^[^#]*#", "", cell)
peak_name <- function(chrom, start1, end) paste0(chrom, ":", start1 - 1L, "-", end)
quantiles <- function(v) trunc(rank(v)) / length(v)   # ArchR's .getQuantiles, R/HiddenUtils.R:129

# ---------------------------------------------------------------------------------------
# Project, peak set and LSI, as in 06_coaccessibility.R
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
cells <- rownames(lsi$matSVD)
n_frags <- getCellColData(proj)[cells, "nFrags"]
depth <- log10(n_frags + 1)
proj@reducedDims[["IterativeLSI"]] <- SimpleList(
  matSVD = lsi$matSVD,
  scaleDims = FALSE,
  corToDepth = list(
    scaled = abs(cor(ArchR:::.scaleDims(lsi$matSVD), depth))[, 1],
    none = abs(cor(lsi$matSVD, depth))[, 1]
  )
)

# ---------------------------------------------------------------------------------------
# Synthetic expression, one gene per symbol, ranges at the strand-aware TSS
# ---------------------------------------------------------------------------------------
genes <- getGeneAnnotation(proj)$genes
genes <- genes[!is.na(mcols(genes)$symbol)]
genes <- genes[!duplicated(mcols(genes)$symbol)]
genes <- sortSeqlevels(genes)
minus <- as.character(strand(genes)) == "-"
# In the order addGeneExpressionMatrix stores the genes: by TSS (R/MatrixGeneExpression.R:133-134).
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
message("Expression: ", n_genes, " genes, ", sum(expression), " counts, ",
        sum(Matrix::rowSums(expression) == 0), " genes without counts")

# ---------------------------------------------------------------------------------------
# ArchR's groups, repeated with the same seed (R/IntegrativeAnalysis.R, lines 1146-1173)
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
# ArchR's peak-to-gene links
# ---------------------------------------------------------------------------------------
proj <- addPeak2GeneLinks(proj, reducedDims = "IterativeLSI", useMatrix = "GeneExpressionMatrix",
                          dimsToUse = seq_len(P$lsi_dims), corCutOff = P$cor_cutoff, k = P$k,
                          knnIteration = P$knn_iteration, overlapCutoff = P$overlap_cutoff,
                          maxDist = P$max_dist, seed = P$seed, threads = 1, verbose = FALSE)
p2g <- S4Vectors::metadata(proj@peakSet)$Peak2GeneLinks
gene_set <- S4Vectors::metadata(p2g)$geneSet
p2g_peaks <- S4Vectors::metadata(p2g)$peakSet
# idxRNA counts genes in the order of the matrix's feature table, chr11 before chr5.
order_rna <- match(gene_set$name, symbols)
stopifnot(!anyNA(order_rna), !anyDuplicated(order_rna), identical(start(gene_set), tss1[order_rna]),
          identical(start(p2g_peaks), start(peak_set)), identical(end(p2g_peaks), end(peak_set)))
message("ArchR tested ", nrow(p2g), " pairs, ", sum(is.na(p2g$Correlation)), " without a correlation")

# Correlations and variance quantiles recomputed from the repeated groups must equal ArchR's.
group_matrix <- function(mat) {        # features x cells -> features x groups, ArchR's lines 1228-1233
  sums <- sapply(seq_len(nrow(groups)), function(g) Matrix::rowSums(mat[, groups[g, ], drop = FALSE]))
  log2(t(t(sums) / colSums(sums)) * 1e4 + 1)
}
norm_counts <- t(t(expression) / Matrix::colSums(expression)) * 1e4
atac <- group_matrix(counts)
rna <- group_matrix(norm_counts[order_rna, , drop = FALSE])
mine <- vapply(seq_len(nrow(p2g)), function(i) {
  suppressWarnings(cor(atac[p2g$idxATAC[i], ], rna[p2g$idxRNA[i], ]))
}, numeric(1))
stopifnot(identical(is.na(mine), is.na(p2g$Correlation)))
worst <- max(abs(mine - p2g$Correlation), na.rm = TRUE)
message("Largest correlation difference from the repeated groups: ", signif(worst, 3))
if (worst > 1e-12) stop("The repeated groups do not give ArchR's correlations")
stopifnot(all(quantiles(matrixStats::rowVars(atac))[p2g$idxATAC] == p2g$VarQATAC),
          all(quantiles(matrixStats::rowVars(rna))[p2g$idxRNA] == p2g$VarQRNA))

# Every pair has its peak's centre within max_dist of the gene's TSS, and no such pair is missing.
centre <- start(resize(peak_set, 1, "center"))
same_chrom <- outer(as.character(seqnames(peak_set)), as.character(seqnames(genes)), "==")
same_chrom <- same_chrom[, order_rna]
near <- same_chrom & abs(outer(centre, tss1[order_rna], "-")) <= P$max_dist
stopifnot(sum(near) == nrow(p2g), all(near[cbind(p2g$idxATAC, p2g$idxRNA)]))

# ---------------------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------------------
lsi_out <- data.table(barcode = barcode(cells), nFrags = n_frags)
lsi_out <- cbind(lsi_out, setnames(as.data.table(lsi$matSVD), paste0("lsi", seq_len(P$lsi_dims))))
write_tsv(lsi_out, file.path(out, "lsi.tsv"))

groups_out <- data.table(seed = seeds - 1L, kept = keep)
groups_out <- cbind(groups_out, setnames(as.data.table(knn - 1L), paste0("n", seq_len(P$k))))
write_tsv(groups_out, file.path(out, "groups.tsv"))

write_tsv(data.table(gene = symbols, chrom = as.character(seqnames(genes)), start = start(genes) - 1L,
                     end = end(genes), strand = as.character(strand(genes)), tss = tss1 - 1L),
          file.path(out, "genes.tsv"))
plain <- tempfile(fileext = ".mtx")
Matrix::writeMM(t(expression), plain)
gz <- gzfile(file.path(out, "expression.mtx.gz"), "w")
writeLines(readLines(plain), gz)
close(gz)

write_tsv(data.table(peak = peaks[p2g$idxATAC], gene = gene_set$name[p2g$idxRNA],
                     Correlation = p2g$Correlation, FDR = p2g$FDR, VarQATAC = p2g$VarQATAC,
                     VarQRNA = p2g$VarQRNA),
          file.path(out, "pairs.tsv.gz"))
message("Wrote ", length(cells), " cells, ", sum(keep), " groups, ", n_genes, " genes and ",
        nrow(p2g), " pairs to ", out)
message("All checks passed")
