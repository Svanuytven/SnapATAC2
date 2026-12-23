# Reference for tl.match_motifs (item 6), after 02_archr_reference.R has exported the motifs.
#
#   Rscript 04_motif_matching.R --out OUT/reference [--fasta hg19.fa]
#
# Writes to OUT/reference/motifs/:
# - peak_sequences.fa.gz: the 1,744 peaks' hg19 sequences, uppercase as the BSgenome gives
#   them, one record per peak named chrom_start_end (0-based, half-open), so the tests can scan
#   them without a genome.
# - motifmatchr_fixed_counts.tsv and motifmatchr_fixed_positions.tsv: motifmatchr's hits when
#   the background is subtracted from the scores, as in motifmatchr 1.36.1. Up to 1.36.0,
#   motifmatchr scores a log-odds motif as pwm - (log(bg(pwm)) - log(bg)), which adds the
#   background (https://doi.org/10.21203/rs.3.rs-12072330/v1). Storing each motif as log-odds
#   against the peaks' own base frequencies, with bg(pwm) set to them, makes that term zero, so
#   this runs 1.36.1's arithmetic on any version. Counts for all 870 motifs; positions for 40
#   drawn with set.seed(1).
#
# Needs motifmatchr, chromVARmotifs, TFBSTools, Biostrings, SummarizedExperiment, ArchR (for its motif
# names), and
# either BSgenome.Hsapiens.UCSC.hg19 or a FASTA holding hg19 chr5 and chr11.

suppressMessages({
  library(motifmatchr); library(chromVARmotifs); library(TFBSTools); library(Biostrings); library(ArchR)
})
args <- commandArgs(trailingOnly = TRUE)
opt <- list(out = NULL, fasta = NULL)
for (i in seq(1, length(args), by = 2)) opt[[sub("^--", "", args[i])]] <- args[i + 1]
if (is.null(opt$out)) stop("usage: --out OUT/reference [--fasta hg19.fa]")
dir <- file.path(opt$out, "motifs")

peaks <- read.delim(file.path(dir, "matches_peaks.tsv"))$peak
chrom <- sub(":.*", "", peaks)
start <- as.integer(sub(".*:(\\d+)-.*", "\\1", peaks))
end <- as.integer(sub(".*-", "", peaks))
if (is.null(opt$fasta)) {
  suppressMessages(library(BSgenome.Hsapiens.UCSC.hg19))
  seqs <- getSeq(BSgenome.Hsapiens.UCSC.hg19, GenomicRanges::GRanges(chrom, IRanges::IRanges(start + 1, end)))
} else {
  fa <- readDNAStringSet(opt$fasta)
  names(fa) <- sub(" .*", "", names(fa))
  seqs <- DNAStringSet(mapply(function(c, a, b) as.character(subseq(fa[[c]], a + 1, b)), chrom, start, end))
}
seqs <- DNAStringSet(toupper(as.character(seqs)))
names(seqs) <- paste(chrom, start, end, sep = "_")
stopifnot(all(width(seqs) == end - start))
con <- gzfile(file.path(dir, "peak_sequences.fa.gz"), "w")
writeLines(paste0(">", names(seqs), "\n", as.character(seqs)), con)
close(con)

freq <- colSums(letterFrequency(seqs, c("A", "C", "G", "T")))
freq <- freq / sum(freq)
data("human_pwms_v2")
obj <- ArchR:::.summarizeChromVARMotifs(human_pwms_v2)
motifs <- obj$motifs
against_peaks <- do.call(PWMatrixList, lapply(motifs, function(m) {
  p <- 0.25 * exp(as.matrix(m))
  PWMatrix(ID = ID(m), name = name(m), profileMatrix = log(p / freq), bg = freq)
}))
names(against_peaks) <- names(motifs)
# Hits per motif from motifmatchr's count matrix (both strands); its per-hit output takes too long
# in R for all 870 motifs.
scores <- matchMotifs(against_peaks, seqs, bg = "subject", out = "scores")
counts <- data.frame(motif = names(motifs), n_hits = colSums(as.matrix(SummarizedExperiment::assay(scores, "motifCounts"))))
write.table(counts, file.path(dir, "motifmatchr_fixed_counts.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)

set.seed(1)
pick <- sort(sample(length(motifs), 40))
pos <- matchMotifs(against_peaks[pick], seqs, bg = "subject", out = "positions")
rows <- do.call(rbind, lapply(seq_along(pick), function(j) {
  r <- unlist(pos[[j]], use.names = FALSE)
  if (length(r) == 0) return(NULL)
  peak <- strsplit(rep(names(seqs), lengths(pos[[j]])), "_")
  offset <- as.integer(vapply(peak, function(x) x[length(x) - 1], ""))
  data.frame(motif = names(motifs)[pick[j]],
             chrom = vapply(peak, function(x) paste(x[seq_len(length(x) - 2)], collapse = "_"), ""),
             start = offset + start(r) - 1L, end = offset + end(r), strand = mcols(r)$strand,
             score = mcols(r)$score)
}))
stopifnot(all(table(factor(rows$motif, levels = names(motifs)[pick])) == counts$n_hits[pick]))
rows <- rows[order(rows$chrom, rows$start, rows$motif, rows$strand), ]
rows$score <- sprintf("%.15g", rows$score)
write.table(rows, file.path(dir, "motifmatchr_fixed_positions.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
cat("motifmatchr", as.character(packageVersion("motifmatchr")), "| hits, all 870 motifs:", sum(counts$n_hits),
    "| positions for 40 motifs:", nrow(rows), "| background", format(freq, digits = 10), "\n")
