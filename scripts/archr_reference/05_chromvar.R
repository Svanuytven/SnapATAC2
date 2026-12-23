# Reference for tl.background_peaks, tl.chromvar and tl.variable_motifs (item 7), after
# 02_archr_reference.R has exported the peak matrix, the motif matches and ArchR's background.
#
#   Rscript 05_chromvar.R --out OUT/reference
#
# Writes to OUT/reference/chromvar/:
# - bins.tsv: each peak's coordinates after chromVAR's whitening (t1, t2) and its bin (0-based;
#   bin = i * bs + j for grid point (grid1[i], grid2[j])), taken from chromVAR's own
#   get_background_peaks_core while it runs on the input ArchR's .computeBgdPeaks builds (each
#   peak's insertions plus a column of ones, so log10(insertions + 1), and its GC).
# - grid.tsv: the grid on each whitened axis.
# - sampler_draws.tsv: 20,000 draws of chromVAR's sampler (bg_sample_helper) for each of five
#   peaks, as the number of times each peak was drawn, to test that the draw rule is chromVAR's.
# - archr_method_neighbours.tsv: ArchR's own method (.ArchRBdgPeaks) on the same input, each row
#   sorted, because the order within a row comes from R's generator.
# - chromvar_package_variability.tsv: chromVAR's computeVariability, without its bootstrap, on
#   chromVAR's deviations from the same counts, matches and background.
#
# Checks, reported at the end (exit status 1 if one fails, after writing everything):
# - getBackgroundPeaks with set.seed(1) on that input gives ArchR's background_peaks.tsv, which
#   shows the input is the one ArchR used (.computeBgdPeaks calls set.seed(1) itself).
# - computeDeviations on the exported inputs gives the chromvar_package_*.tsv of 02.
#
# Needs chromVAR, ArchR, SummarizedExperiment, Matrix and BiocParallel; seconds on PBSmall.

suppressMessages({
  library(chromVAR); library(SummarizedExperiment); library(Matrix); library(ArchR)
})
args <- commandArgs(trailingOnly = TRUE)
opt <- list(out = NULL)
for (i in seq(1, length(args), by = 2)) opt[[sub("^--", "", args[i])]] <- args[i + 1]
if (is.null(opt$out)) stop("usage: --out OUT/reference")
d <- file.path(opt$out, "chromvar")
problems <- character()
fmt <- function(x) ifelse(is.na(x), "NA", sprintf("%.17g", x))
write_tsv <- function(df, name) {
  write.table(df, file.path(d, name), sep = "\t", quote = FALSE, row.names = FALSE)
}

# The input of ArchR's .computeBgdPeaks (R/MatrixDeviations.R, lines 957-971).
pb <- read.delim(file.path(d, "peak_bias.tsv"))
peaks <- pb$peak
chrom <- sub(":.*", "", peaks)
start <- as.integer(sub(".*:(\\d+)-.*", "\\1", peaks))   # 0-based, as the peak names
end <- as.integer(sub(".*-", "", peaks))
se <- SummarizedExperiment(
  assays = SimpleList(counts = as.matrix(data.frame(pb$n_insertions, 1))),
  rowData = DataFrame(bias = pb$gc, start = start + 1L, end = end)  # 1-based, as ArchR's
)

# chromVAR's own method, with its working values kept at the end of the call.
captured <- new.env()
trace("get_background_peaks_core", where = asNamespace("chromVAR"), print = FALSE,
      exit = quote({
        assign("trans", trans_norm_mat, envir = captured)
        assign("membership", bin_membership, envir = captured)
        assign("grid1", bins1, envir = captured)
        assign("grid2", bins2, envir = captured)
        assign("bin_p", bin_p, envir = captured)
        assign("density", bin_density, envir = captured)
      }))
set.seed(1)
bgd <- chromVAR::getBackgroundPeaks(se, bias = rowData(se)$bias, niterations = 50, w = 0.1, bs = 50)
untrace("get_background_peaks_core", where = asNamespace("chromVAR"))
archr_bgd <- as.matrix(read.delim(file.path(d, "background_peaks.tsv"), row.names = 1)) + 1L
if (!all(dim(bgd) == dim(archr_bgd)) || any(bgd != archr_bgd)) {
  problems <- c(problems, sprintf(
    "getBackgroundPeaks with set.seed(1) differs from ArchR's background in %d of %d entries",
    sum(bgd != archr_bgd), length(bgd)))
}
bs <- length(captured$grid1)
write_tsv(data.frame(peak = peaks, t1 = fmt(captured$trans[, 1]), t2 = fmt(captured$trans[, 2]),
                     bin = captured$membership[, 1] - 1L), "bins.tsv")
write_tsv(data.frame(index = seq_len(bs) - 1L, grid1 = fmt(captured$grid1),
                     grid2 = fmt(captured$grid2)), "grid.tsv")

# chromVAR's sampler, many draws for five peaks: the first peak of the fullest bin, the first
# alone in its bin, the two at the edges of the grid, and one more.
membership <- captured$membership[, 1]
dens <- captured$density
alone <- which(dens[membership] == 1)
sources <- unique(c(
  which(membership == which.max(dens))[1],
  if (length(alone)) alone[1],
  which.min(captured$trans[, 1]),
  which.max(captured$trans[, 2]),
  1000L
))
n_draws <- 20000L
set.seed(2)
draws <- chromVAR:::bg_sample_helper(membership - 1L, captured$bin_p, dens, n_draws)
write_tsv(do.call(rbind, lapply(sources, function(s) {
  n <- tabulate(draws[s, ], nbins = length(peaks))
  data.frame(source = s - 1L, target = which(n > 0) - 1L, n = n[n > 0])
})), "sampler_draws.tsv")
rm(draws)

# ArchR's own method (lines 1037-1080). The neighbour sets do not depend on the shuffle.
set.seed(1)
knn <- ArchR:::.ArchRBdgPeaks(object = se, bias = rowData(se)$bias, nIterations = 50)
if (any(knn == seq_len(nrow(knn)))) problems <- c(problems, ".ArchRBdgPeaks kept a peak as its own background")
knn_sorted <- t(apply(knn, 1, sort)) - 1L
colnames(knn_sorted) <- paste0("n", seq_len(ncol(knn_sorted)))
write_tsv(cbind(data.frame(peak = peaks), knn_sorted), "archr_method_neighbours.tsv")

# chromVAR's deviations and variability on the exported inputs.
counts <- t(readMM(file.path(opt$out, "peak_matrix", "counts.mtx")))      # peaks x cells
counts <- as(counts, "CsparseMatrix")
cells <- read.delim(file.path(opt$out, "peak_matrix", "counts_cells.tsv"))$cell
matches <- as(readMM(file.path(opt$out, "motifs", "matches.mtx")), "CsparseMatrix")
match_peaks <- read.delim(file.path(opt$out, "motifs", "matches_peaks.tsv"))$peak
motifs <- read.delim(file.path(opt$out, "motifs", "matches_motifs.tsv"))$motif
stopifnot(identical(match_peaks, peaks))
matches <- matches != 0
dimnames(counts) <- list(peaks, cells)
dimnames(matches) <- list(peaks, motifs)
ranges <- GenomicRanges::GRanges(chrom, IRanges::IRanges(start + 1L, end))
BiocParallel::register(BiocParallel::SerialParam())
cv <- computeDeviations(
  object = SummarizedExperiment(assays = list(counts = counts), rowRanges = ranges),
  annotations = SummarizedExperiment(assays = list(motifMatches = matches), rowRanges = ranges),
  background_peaks = archr_bgd
)
ref_z <- read.delim(file.path(d, "chromvar_package_z.tsv"), check.names = FALSE)
ours <- t(assay(cv, "z"))
ref <- as.matrix(ref_z[match(rownames(ours), ref_z$barcode), colnames(ours)])
if (any(is.na(ours) != is.na(ref)) || max(abs(ours - ref), na.rm = TRUE) > 1e-12) {
  problems <- c(problems, "computeDeviations does not reproduce chromvar_package_z.tsv")
}
variability <- computeVariability(cv, bootstrap_error = FALSE)
write_tsv(data.frame(motif = rownames(variability), variability = fmt(variability$variability),
                     p_value = fmt(variability$p_value), p_value_adj = fmt(variability$p_value_adj)),
          "chromvar_package_variability.tsv")

cat(sprintf("chromVAR %s, ArchR %s, %s\n", packageVersion("chromVAR"), packageVersion("ArchR"),
            R.version.string))
cat(sprintf("%d peaks, %d occupied bins of %d, sampler sources %s\n", length(peaks),
            length(unique(membership)), bs^2, paste(sources - 1L, collapse = ",")))
if (length(problems)) {
  cat("Check before using these values:\n", paste0("- ", problems, "\n"), sep = "")
  quit(status = 1)
}
cat("All checks passed.\n")
