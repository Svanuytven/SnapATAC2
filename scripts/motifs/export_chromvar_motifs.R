# Export chromVARmotifs' CIS-BP motif sets, ArchR's default motifSet = "cisbp", as MEME files
# for snapatac2.datasets.chromvar_motifs(), each with a table of the motifs' CIS-BP ids.
#
#   Rscript export_chromvar_motifs.R --out ../../snapatac2/data/motifs
#
# Needs chromVARmotifs 0.2.0 (MIT, Copyright 2017 Stanford University; the motifs come from
# CIS-BP, Weirauch et al. 2014) and ArchR, whose own function names the motifs, so the ids
# here are the names ArchR gives them (TF_index, the index into chromVARmotifs' list).
# chromVARmotifs stores natural-log odds against 0.25; probabilities are 0.25 * exp(value),
# written with 12 significant digits.

suppressMessages({library(chromVARmotifs); library(TFBSTools); library(ArchR)})
args <- commandArgs(trailingOnly = TRUE)
out <- if (length(args) == 2 && args[1] == "--out") args[2] else stop("usage: --out DIR")
dir.create(out, showWarnings = FALSE, recursive = TRUE)

write_meme <- function(pwms, file) {
  obj <- ArchR:::.summarizeChromVARMotifs(pwms)
  ids <- names(obj$motifs)
  tfs <- obj$motifSummary[ids, "name"]
  con <- gzfile(file, "w")
  on.exit(close(con))
  writeLines(c("MEME version 4", "", "ALPHABET= ACGT", "", "strands: + -", "",
               "Background letter frequencies", "A 0.25 C 0.25 G 0.25 T 0.25", ""), con)
  for (i in seq_along(ids)) {
    m <- obj$motifs[[i]]
    stopifnot(all(abs(TFBSTools::bg(m) - 0.25) < 1e-12))
    p <- 0.25 * exp(as.matrix(m))            # 4 x width, rows A, C, G, T
    stopifnot(max(abs(colSums(p) - 1)) < 1e-6)
    rows <- apply(p, 2, function(col) paste(formatC(col, digits = 12, format = "g"), collapse = " "))
    writeLines(c(sprintf("MOTIF %s %s", ids[i], tfs[i]),
                 sprintf("letter-probability matrix: alength= 4 w= %d nsites= 1 E= 0", ncol(p)),
                 rows, ""), con)
  }
  # MEME has room for one id and one name per motif, so chromVARmotifs' CIS-BP id goes in a
  # table beside the file.
  ids_file <- sub("\\.meme\\.gz$", ".ids.tsv.gz", file)
  con2 <- gzfile(ids_file, "w")
  write.table(data.frame(id = ids, name = tfs, cisbp_id = obj$motifSummary[ids, "ID"]), con2,
              sep = "\t", quote = FALSE, row.names = FALSE)
  close(con2)
  cat(file, ":", length(ids), "motifs\n")
}

data("human_pwms_v2"); data("mouse_pwms_v2")
write_meme(human_pwms_v2, file.path(out, "chromvar_human_pwms_v2.meme.gz"))
write_meme(mouse_pwms_v2, file.path(out, "chromvar_mouse_pwms_v2.meme.gz"))
cat("chromVARmotifs", as.character(packageVersion("chromVARmotifs")),
    "ArchR", as.character(packageVersion("ArchR")), "\n")
