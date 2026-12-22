#!/usr/bin/env Rscript
# ArchR reference for tl.pseudobulk: how ArchR splits one cell group into replicates.
#
# Calls ArchR's internal .identifyGroupsForPseudoBulk (R/GroupCoverages.R, line 455) on
# synthetic cell groups, one scenario per branch of its rules. Needs no fragments and no
# genome, so it runs in seconds.
#
# Not covered here: the maxFragments cap, which addGroupCoverages applies afterwards.
#
# Usage:
#   Rscript 01_pseudobulk_rules.R --out <dir>
#
# Writes to <dir>/reference/pseudobulk_rules/:
#   scenarios.tsv        one row per scenario: cells per sample and the parameters used
#   replicates.tsv       one row per replicate: size, unique cells, cells per sample
#   replicate_cells.tsv  every cell in every replicate
#
# Cell selection is random. R's random numbers cannot be reproduced in Python, so compare
# structure (number of replicates, sizes, which samples form a replicate), not cell names.

suppressPackageStartupMessages({
  library(ArchR)
  library(data.table)
})

# ---------------------------------------------------------------------------------------
# Arguments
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
opt <- parse_args(list(out = "archr_reference_out"))

out_dir <- file.path(opt$out, "reference", "pseudobulk_rules")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
addArchRLogging(useLogs = FALSE)

# ---------------------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------------------
# ArchR defaults, as in addGroupCoverages.
defaults <- list(minCells = 40, maxCells = 500, minReplicates = 2, maxReplicates = 5,
                 sampleRatio = 0.8, useLabels = TRUE)

scenario <- function(name, samples, description, ...) {
  params <- modifyList(defaults, list(...))
  list(name = name, samples = samples, description = description, params = params)
}

scenarios <- list(
  scenario("all_samples_pass", c(S1 = 100, S2 = 120, S3 = 90),
           "Every sample has more than minCells: each sample is one replicate."),
  scenario("pass_plus_other", c(S1 = 100, S2 = 100, S3 = 25, S4 = 20),
           "Two samples pass; the small ones together reach minCells and form 'Other'."),
  scenario("pass_leftover_too_small", c(S1 = 100, S2 = 100, S3 = 30),
           "Two samples pass; the 30 leftover cells are below minCells and are not used."),
  scenario("two_samples_at_min_cells", c(S1 = 100, S2 = 40, S3 = 40),
           paste("Samples with exactly minCells count as passing (>=) but are not kept",
                 "as their own replicate (>): S2 and S3 are merged into 'Other'.")),
  scenario("merge_small_samples", c(S1 = 30, S2 = 30, S3 = 30),
           "No sample passes, but together they make 2 replicates: cells are shuffled and split."),
  scenario("one_pass_plus_merge", c(S1 = 100, S2 = 30, S3 = 25),
           "One sample passes; the small samples merge into the one missing replicate."),
  scenario("borrow_from_passing", c(S1 = 100, S2 = 20),
           "One sample passes and the rest cannot fill a replicate: cells are moved from S1."),
  scenario("single_sample_large", c(S1 = 300),
           "One sample with enough cells: it is split into two replicates (260 and 40)."),
  scenario("few_cells_resample", c(S1 = 60),
           paste("Fewer than minCells x minReplicates cells: overlapping replicates of minCells",
                 "cells, drawn without replacement.")),
  scenario("very_few_cells_with_replacement", c(S1 = 45),
           "Fewer than minCells / sampleRatio cells: replicates drawn with replacement."),
  scenario("max_cells", c(S1 = 800, S2 = 600),
           "Both samples pass and are downsampled to maxCells."),
  scenario("max_replicates", c(S1 = 60, S2 = 60, S3 = 60, S4 = 60, S5 = 60, S6 = 60, S7 = 60),
           "Seven samples pass; only maxReplicates are kept."),
  scenario("min_replicates_3", c(S1 = 100, S2 = 100),
           "minReplicates = 3 with two passing samples: the third replicate borrows cells.",
           minReplicates = 3),
  scenario("no_labels", c(S1 = 300),
           paste("useLabels = FALSE: sample labels are ignored and overlapping replicates of",
                 "minCells cells are drawn, however many cells there are."),
           useLabels = FALSE)
)

# ---------------------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------------------
scenario_rows <- list()
replicate_rows <- list()
cell_rows <- list()

for (sc in scenarios) {
  cells <- unlist(lapply(names(sc$samples), function(s) paste0(s, "#cell", seq_len(sc$samples[[s]]))))
  sample_of <- sub("#.*", "", cells)
  p <- sc$params

  set.seed(1)
  reps <- ArchR:::.identifyGroupsForPseudoBulk(
    cells = cells,
    sampleLabels = if (p$useLabels) sample_of else NULL,
    useLabels = p$useLabels,
    minCells = p$minCells,
    maxCells = p$maxCells,
    minReplicates = p$minReplicates,
    maxReplicates = p$maxReplicates,
    sampleRatio = p$sampleRatio,
    prefix = sc$name,
    logFile = NULL
  )
  reps <- as.list(reps)
  # addGroupCoverages names unnamed replicates Rep1, Rep2, ...
  if (is.null(names(reps))) names(reps) <- paste0("Rep", seq_along(reps))
  empty <- names(reps) == ""
  names(reps)[empty] <- paste0("Rep", which(empty))

  scenario_rows[[sc$name]] <- data.table(
    scenario = sc$name,
    description = sc$description,
    cells_per_sample = paste0(names(sc$samples), ":", sc$samples, collapse = ";"),
    n_cells = length(cells),
    min_cells = p$minCells, max_cells = p$maxCells,
    min_replicates = p$minReplicates, max_replicates = p$maxReplicates,
    sample_ratio = p$sampleRatio, use_labels = p$useLabels,
    n_replicates = length(reps),
    seed = 1
  )

  all_cells <- unlist(reps, use.names = FALSE)
  for (r in names(reps)) {
    x <- reps[[r]]
    tab <- table(sub("#.*", "", x))
    others <- unlist(reps[names(reps) != r], use.names = FALSE)
    replicate_rows[[paste(sc$name, r)]] <- data.table(
      scenario = sc$name,
      replicate = r,
      n_cells = length(x),
      n_unique_cells = length(unique(x)),
      cells_per_sample = paste0(names(tab), ":", as.integer(tab), collapse = ";"),
      shares_cells_with_other_replicate = any(x %in% others)
    )
    cell_rows[[paste(sc$name, r)]] <- data.table(
      scenario = sc$name, replicate = r, cell = x, sample = sub("#.*", "", x)
    )
  }
}

fwrite(rbindlist(scenario_rows), file.path(out_dir, "scenarios.tsv"), sep = "\t")
fwrite(rbindlist(replicate_rows), file.path(out_dir, "replicates.tsv"), sep = "\t")
fwrite(rbindlist(cell_rows), file.path(out_dir, "replicate_cells.tsv"), sep = "\t")

summary <- rbindlist(replicate_rows)[, .(replicates = paste0(n_cells, collapse = ", ")), by = scenario]
print(summary, row.names = FALSE)
message("Wrote ", out_dir)
