# DESeq2's likelihood ratio test on the matrices of make_counts.py, as references for
# tests/test_diff_pseudobulk.py. Run from this directory with
#   Rscript make_reference.R
# Made with R 4.5.3 and DESeq2 1.50.2 from bioconda. DESeq2 is LGPL and is used here
# only to make these reference files.
suppressPackageStartupMessages(library(DESeq2))

read_counts <- function(name) {
  tab <- read.delim(gzfile(sprintf("counts_%s.tsv.gz", name)), check.names = FALSE)
  cts <- as.matrix(tab[, -(1:2)])
  rownames(cts) <- tab$feature
  samples <- read.delim(sprintf("samples_%s.tsv", name), row.names = 1)
  samples$condition <- factor(samples$condition, levels = c("ctrl", "case"))
  samples$donor <- factor(samples$donor)
  list(cts = cts[, rownames(samples)], samples = samples)
}

# Numbers to 15 significant digits, unpadded, so that NA stays readable.
signif15 <- function(df) {
  df[] <- lapply(df, function(v) if (is.numeric(v)) signif(v, 15) else v)
  df
}

runs <- list(
  plain7 = list(data = "nb", design = ~condition, reduced = ~1, drop = character(0)),
  paired = list(data = "nb", design = ~donor + condition, reduced = ~donor, drop = character(0)),
  plain6 = list(data = "nb", design = ~condition, reduced = ~1, drop = c("d7_ctrl", "d7_case")),
  poisson = list(data = "poisson", design = ~condition, reduced = ~1, drop = character(0))
)

summary_rows <- list()
lowess_rows <- list()
size_rows <- list()
for (run in names(runs)) {
  spec <- runs[[run]]
  d <- read_counts(spec$data)
  keep_samples <- setdiff(colnames(d$cts), spec$drop)
  cts <- d$cts[, keep_samples]
  samples <- droplevels(d$samples[keep_samples, ])
  # The DESeq2 vignette's pre-filter: 10 or more counts in as many samples as the
  # smaller condition has.
  smallest <- min(table(samples$condition))
  cts <- cts[rowSums(cts >= 10) >= smallest, ]
  dds <- DESeqDataSetFromMatrix(cts, samples, spec$design)
  dds <- DESeq(dds, test = "LRT", reduced = spec$reduced, quiet = TRUE)
  res <- results(dds, contrast = c("condition", "case", "ctrl"))
  out <- data.frame(feature = rownames(res), as.data.frame(res)[, c(
    "baseMean", "log2FoldChange", "lfcSE", "stat", "pvalue", "padj")])
  write.table(signif15(out), gzfile(sprintf("results_%s.tsv.gz", run)),
              sep = "\t", quote = FALSE, row.names = FALSE)
  md <- metadata(res)
  summary_rows[[run]] <- data.frame(
    run = run, n_features = nrow(res), fit_type = attr(dispersionFunction(dds), "fitType"),
    filter_theta = md$filterTheta, filter_threshold = unname(md$filterThreshold),
    n_na_pvalue = sum(is.na(res$pvalue)), n_replaced = sum(mcols(dds)$replace, na.rm = TRUE),
    n_padj_01 = sum(res$padj < 0.1, na.rm = TRUE))
  lowess_rows[[run]] <- data.frame(curve = run, x = md$filterNumRej$theta,
                                   y = md$filterNumRej$numRej, fit = md$lo.fit$y)
  size_rows[[run]] <- data.frame(run = run, sample = colnames(dds), size_factor = sizeFactors(dds))
}

# The null splits: which features each split calls at an FDR of 0.1.
null <- read.delim(gzfile("counts_null.tsv.gz"), check.names = FALSE)
null_cts <- as.matrix(null[, -(1:2)])
rownames(null_cts) <- null$feature
null_samples <- read.delim("samples_null.tsv", row.names = 1)
null_rows <- list()
for (k in grep("^split", colnames(null_samples), value = TRUE)) {
  samples <- data.frame(condition = factor(null_samples[[k]], levels = c("ctrl", "case")),
                        row.names = rownames(null_samples))
  cts <- null_cts[rowSums(null_cts >= 10) >= 4, rownames(samples)]
  dds <- DESeq(DESeqDataSetFromMatrix(cts, samples, ~condition), test = "LRT",
               reduced = ~1, quiet = TRUE)
  res <- results(dds, contrast = c("condition", "case", "ctrl"))
  hit <- which(res$padj <= 0.1)
  null_rows[[k]] <- data.frame(split = rep(k, length(hit)), feature = rownames(res)[hit],
                               padj = res$padj[hit])
  summary_rows[[k]] <- data.frame(
    run = k, n_features = nrow(res), fit_type = attr(dispersionFunction(dds), "fitType"),
    filter_theta = metadata(res)$filterTheta,
    filter_threshold = unname(metadata(res)$filterThreshold),
    n_na_pvalue = sum(is.na(res$pvalue)), n_replaced = sum(mcols(dds)$replace, na.rm = TRUE),
    n_padj_01 = length(hit))
}
write.table(signif15(do.call(rbind, null_rows)), "null_calls.tsv", sep = "\t", quote = FALSE,
            row.names = FALSE)

# Extra curves for lowess alone: a hump with outliers, a step, and a noisy line.
set.seed(1)
x <- seq(0, 0.95, length = 50)
curves <- list(
  hump = round(400 * exp(-((x - 0.4) / 0.3)^2) + rnorm(50, 0, 8)) + c(rep(0, 45), 120, 0, -90, 0, 0),
  step = c(rep(30, 20), rep(80, 30)) + round(rnorm(50, 0, 3)),
  line = round(200 - 100 * x + rnorm(50, 0, 15))
)
for (name in names(curves)) {
  y <- curves[[name]]
  lowess_rows[[name]] <- data.frame(curve = name, x = x, y = y, fit = lowess(x, y, f = 1 / 5)$y)
}

write.table(do.call(rbind, summary_rows), "summary.tsv", sep = "\t", quote = FALSE, row.names = FALSE)
write.table(signif15(do.call(rbind, lowess_rows)), "lowess.tsv", sep = "\t",
            quote = FALSE, row.names = FALSE)
write.table(signif15(do.call(rbind, size_rows)), "size_factors.tsv", sep = "\t",
            quote = FALSE, row.names = FALSE)
cat("DESeq2", as.character(packageVersion("DESeq2")), "\n")
