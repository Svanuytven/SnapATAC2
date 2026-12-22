#!/usr/bin/env Rscript
# Installs what 01_pseudobulk_rules.R and 02_archr_reference.R need, skipping anything
# already installed. Run once on a node with internet access (a login node on most clusters).
#
# Usage:
#   Rscript 00_install.R --archr_src <path to your clone of Svanuytven/ArchR>
#
# ArchR is installed from the fork, so the reference comes from the code the fork holds.
# Its configure script only sends an install-tracking request to plausible.io and fails
# without internet; it is skipped here (--no-configure).

args <- commandArgs(trailingOnly = TRUE)
archr_src <- if (length(args) == 2 && args[1] == "--archr_src") args[2] else ""
if (archr_src == "" || !file.exists(file.path(archr_src, "DESCRIPTION"))) {
  stop("Pass --archr_src <path to your clone of Svanuytven/ArchR>")
}

repos <- c(CRAN = "https://cloud.r-project.org")
have <- function(p) requireNamespace(p, quietly = TRUE)
if (!have("BiocManager")) install.packages("BiocManager", repos = repos)
if (!have("remotes")) install.packages("remotes", repos = repos)

cran <- c("data.table", "Matrix", "ggplot2", "ggrepel", "gridExtra", "gtable", "gtools",
          "magrittr", "matrixStats", "nabor", "plyr", "Rcpp", "RcppArmadillo", "stringr",
          "uwot", "harmony", "Seurat", "SeuratObject", "devtools", "hexbin")
bioc <- c("BiocGenerics", "Biostrings", "BSgenome", "BSgenome.Hsapiens.UCSC.hg19", "chromVAR",
          "ComplexHeatmap", "GenomeInfoDb", "GenomicRanges", "motifmatchr", "rhdf5", "Rsamtools",
          "S4Vectors", "sparseMatrixStats", "SummarizedExperiment", "TFBSTools", "BiocParallel")
github <- c(chromVARmotifs = "GreenleafLab/chromVARmotifs", presto = "immunogenomics/presto")

missing_cran <- cran[!vapply(cran, have, logical(1))]
if (length(missing_cran)) install.packages(missing_cran, repos = repos)
missing_bioc <- bioc[!vapply(bioc, have, logical(1))]
if (length(missing_bioc)) BiocManager::install(missing_bioc, update = FALSE, ask = FALSE)
for (p in names(github)) if (!have(p)) remotes::install_github(github[[p]], upgrade = "never")

want <- read.dcf(file.path(archr_src, "DESCRIPTION"), fields = "Version")[1, 1]
if (!have("ArchR") || as.character(packageVersion("ArchR")) != want) {
  install.packages(archr_src, repos = NULL, type = "source", INSTALL_opts = "--no-configure")
}

pk <- c(cran, bioc, names(github), "ArchR")
ok <- vapply(pk, have, logical(1))
print(data.frame(package = pk, installed = ok,
                 version = vapply(pk, function(p) if (have(p)) as.character(packageVersion(p)) else NA_character_, "")),
      row.names = FALSE)
if (!all(ok)) stop("Not installed: ", paste(pk[!ok], collapse = ", "))
message("All set. ArchR ", packageVersion("ArchR"), " from ", normalizePath(archr_src))
