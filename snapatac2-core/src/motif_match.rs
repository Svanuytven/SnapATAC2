//! Motif matching over many regions at once, on both strands.
//!
//! This is the engine of `snapatac2.tl.match_motifs`. It follows ArchR's
//! `addMotifAnnotations`, which calls motifmatchr, which runs MOODS:
//!
//! - a motif is scored as the sum over its positions of `ln(p / bg)`, the log-odds of the
//!   base under the motif against the background;
//! - the background is the base composition of the scanned regions, unless given;
//! - the score cut-off of a motif is set from its p-value as MOODS sets it
//!   ([`ScoreMatrix::threshold`]), once per motif, and serves both strands;
//! - a window holding any letter other than A, C, G or T is skipped;
//! - all motifs are scanned at once through one table of 7-base codes, MOODS' multiple-matrix
//!   look-ahead filter ([`Scanner`]), which finds exactly the hits of testing every window
//!   ([`scan_codes`]).
//!
//! One deliberate difference: motifmatchr up to 1.36.0 scored log-odds motifs as
//! `ln(p / 0.25) + ln(bg / 0.25)`, adding the background where it should be subtracted
//! (Rohland et al. 2026, <https://doi.org/10.21203/rs.3.rs-12072330/v1>, fixed in
//! motifmatchr 1.36.1). ArchR inherits that error; this module does not. Its tests feed
//! ArchR's own matrices through [`MotifInput::Scores`] to reproduce ArchR's hits exactly.

use std::{fs::File, path::Path};

use anyhow::{bail, ensure, Context, Result};
use bed_utils::bed::{BEDLike, GenomicRange};
use noodles::core::{Position, Region};
use noodles::fasta;
use polars::prelude::*;
use rayon::prelude::*;

use crate::motif::DNAMotif;

/// Scores are rounded to 1/2000 before their distribution under the background is
/// computed: MOODS' `DEFAULT_DP_PRECISION` (`moods_tools.h`), which motifmatchr uses.
const DP_PRECISION: f64 = 2000.0;

/// Slack in the look-ahead test, so that rounding in a partial sum can never prune a
/// window whose full score reaches the cut-off. The final comparison is exact.
const LOOKAHEAD_SLACK: f64 = 1e-9;

/// What a zero probability becomes before taking logarithms, as in `DNAMotif::to_scanner`.
const PSEUDOCOUNT: f64 = 0.0001;

/// Bases scored by one table lookup in [`Scanner`]: MOODS' window, motifmatchr's `w = 7`.
const WINDOW: usize = 7;
const WINDOW_CODES: usize = 1 << (2 * WINDOW);

/// Code of a base: A, C, G and T are 0 to 3, any other letter is 4. Case is ignored.
#[inline]
pub fn base_code(b: u8) -> u8 {
    match b {
        b'A' | b'a' => 0,
        b'C' | b'c' => 1,
        b'G' | b'g' => 2,
        b'T' | b't' => 3,
        _ => 4,
    }
}

/// A position-specific score matrix: one row per motif position, columns A, C, G, T.
#[derive(Debug, Clone, PartialEq)]
pub struct ScoreMatrix(pub Vec<[f64; 4]>);

impl ScoreMatrix {
    /// The log-odds `ln(p / bg)` of each base under the motif against the background.
    pub fn log_odds(probability: &[[f64; 4]], bg: &[f64; 4]) -> Self {
        ScoreMatrix(
            probability
                .iter()
                .map(|p| {
                    [
                        (p[0] / bg[0]).ln(),
                        (p[1] / bg[1]).ln(),
                        (p[2] / bg[2]).ln(),
                        (p[3] / bg[3]).ln(),
                    ]
                })
                .collect(),
        )
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// The matrix read on the other strand: positions reversed, A with T and C with G.
    pub fn reverse_complement(&self) -> Self {
        ScoreMatrix(self.0.iter().rev().map(|r| [r[3], r[2], r[1], r[0]]).collect())
    }

    /// The best score a window can reach.
    pub fn max_score(&self) -> f64 {
        self.0.iter().map(|r| r.iter().copied().fold(f64::NEG_INFINITY, f64::max)).sum()
    }

    /// The worst score a window can reach.
    pub fn min_score(&self) -> f64 {
        self.0.iter().map(|r| r.iter().copied().fold(f64::INFINITY, f64::min)).sum()
    }

    /// The smallest gap, over positions, between the best base and the next best one.
    /// Infinite when every position scores its four bases alike.
    fn min_delta(&self) -> f64 {
        self.0
            .iter()
            .map(|row| {
                // Same scan as MOODS' `min_delta` (moods_tools.cpp).
                let (mut best, mut second) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
                for &v in row {
                    if v > best {
                        second = best;
                        best = v;
                    } else if v < best && v > second {
                        second = v;
                    }
                }
                best - second
            })
            .fold(f64::INFINITY, f64::min)
    }

    /// For each position k, the best score the positions after k can still add.
    fn suffix_bound(&self) -> Vec<f64> {
        let best: Vec<f64> = self
            .0
            .iter()
            .map(|r| r.iter().copied().fold(f64::NEG_INFINITY, f64::max))
            .collect();
        let mut bound = vec![0.0; best.len()];
        for k in (0..best.len().saturating_sub(1)).rev() {
            bound[k] = bound[k + 1] + best[k + 1];
        }
        bound
    }

    /// The score cut-off for a p-value under a background, defined as MOODS defines it
    /// (`threshold_from_p_with_precision`, moods_tools.cpp, MOODS 1.9.4.1, which is
    /// licensed GPLv3 or Biopython; this is an independent implementation of the
    /// definition).
    ///
    /// Each score is rounded to the nearest 1/2000, halves away from zero, and the
    /// distribution of the rounded window score is computed exactly under `bg`. The
    /// cut-off lies one step above the highest rounded score whose upper tail exceeds
    /// `pvalue`, so that hits are the windows whose real-valued score is at least the
    /// cut-off. When the best score alone is more likely than `pvalue`, the cut-off is
    /// the best score less half the smallest gap to a second-best base, which keeps
    /// only the best windows. The arithmetic follows MOODS' order, so the cut-offs
    /// agree to the last bit.
    pub fn threshold(&self, bg: &[f64; 4], pvalue: f64) -> f64 {
        let n = self.0.len() as i64;
        let mat: Vec<[i64; 4]> = self
            .0
            .iter()
            .map(|r| {
                let mut out = [0i64; 4];
                for (o, &x) in out.iter_mut().zip(r) {
                    // C's `(long)` truncates toward zero, as Rust's `as` does.
                    *o = if x > 0.0 {
                        (DP_PRECISION * x + 0.5) as i64
                    } else {
                        (DP_PRECISION * x - 0.5) as i64
                    };
                }
                out
            })
            .collect();
        let max_t: i64 = mat.iter().map(|r| *r.iter().max().unwrap()).sum();
        let min_v: i64 = mat.iter().flat_map(|r| r.iter().copied()).min().unwrap();
        let top = (max_t - n * min_v) as usize;

        // table[r] is the probability that the rounded score of the positions seen so
        // far equals r + (positions seen) * min_v. Only [lo, hi] can be non-zero, and
        // skipping the zeros adds nothing, so the sums are MOODS' sums.
        let mut table0 = vec![0.0f64; top + 1];
        let mut table1 = vec![0.0f64; top + 1];
        let shift = |v: i64| (v - min_v) as usize;
        for j in 0..4 {
            table0[shift(mat[0][j])] += bg[j];
        }
        let mut lo = shift(*mat[0].iter().min().unwrap());
        let mut hi = shift(*mat[0].iter().max().unwrap());
        for row in &mat[1..] {
            for j in 0..4 {
                let s = shift(row[j]);
                for r in lo..=hi {
                    table1[r + s] += bg[j] * table0[r];
                }
            }
            let new_lo = lo + shift(*row.iter().min().unwrap());
            let new_hi = hi + shift(*row.iter().max().unwrap());
            for r in lo..=hi {
                table0[r] = 0.0;
            }
            for r in new_lo..=new_hi {
                table0[r] = table1[r];
                table1[r] = 0.0;
            }
            lo = new_lo;
            hi = new_hi;
        }

        let mut sum = table0[top];
        if sum > pvalue {
            return self.max_score() - self.min_delta() / 2.0;
        }
        for r in (lo..top).rev() {
            sum += table0[r];
            if sum > pvalue {
                return (r as i64 + n * min_v + 1) as f64 / DP_PRECISION;
            }
        }
        self.min_score() - 1.0
    }
}

/// A motif made ready for scanning: both strands' matrices, their look-ahead bounds and
/// the cut-off.
#[derive(Debug, Clone)]
pub struct PreparedMotif {
    forward: ScoreMatrix,
    reverse: ScoreMatrix,
    forward_bound: Vec<f64>,
    reverse_bound: Vec<f64>,
    pub threshold: f64,
}

impl PreparedMotif {
    pub fn new(matrix: ScoreMatrix, threshold: f64) -> Self {
        let reverse = matrix.reverse_complement();
        PreparedMotif {
            forward_bound: matrix.suffix_bound(),
            reverse_bound: reverse.suffix_bound(),
            forward: matrix,
            reverse,
            threshold,
        }
    }

    pub fn width(&self) -> usize {
        self.forward.len()
    }
}

/// One hit. `start` is the window's offset in the scanned sequence, on the forward
/// strand for either strand, and `score` is the window's score on its strand.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hit {
    pub motif: u32,
    pub start: u32,
    pub forward: bool,
    pub score: f64,
}

#[inline]
fn window_score(window: &[u8], matrix: &ScoreMatrix, bound: &[f64], threshold: f64) -> Option<f64> {
    let mut score = 0.0;
    for (k, &c) in window.iter().enumerate() {
        score += matrix.0[k][c as usize];
        if score + bound[k] < threshold - LOOKAHEAD_SLACK {
            return None;
        }
    }
    if score >= threshold {
        Some(score)
    } else {
        None
    }
}

/// Scan one base-coded sequence for every motif on both strands, testing every window of
/// every motif. Hits come sorted by start, then motif, forward strand first. [`Scanner`]
/// finds the same hits much faster; this is its reference.
pub fn scan_codes(codes: &[u8], motifs: &[PreparedMotif]) -> Vec<Hit> {
    // invalid[i] counts the letters other than A, C, G, T before position i.
    let mut invalid = Vec::with_capacity(codes.len() + 1);
    invalid.push(0u32);
    for &c in codes {
        invalid.push(invalid.last().unwrap() + (c > 3) as u32);
    }
    let mut hits = Vec::new();
    for (m, motif) in motifs.iter().enumerate() {
        let w = motif.width();
        if w == 0 || codes.len() < w {
            continue;
        }
        for j in 0..=(codes.len() - w) {
            if invalid[j + w] != invalid[j] {
                continue;
            }
            let window = &codes[j..j + w];
            if let Some(score) =
                window_score(window, &motif.forward, &motif.forward_bound, motif.threshold)
            {
                hits.push(Hit { motif: m as u32, start: j as u32, forward: true, score });
            }
            if let Some(score) =
                window_score(window, &motif.reverse, &motif.reverse_bound, motif.threshold)
            {
                hits.push(Hit { motif: m as u32, start: j as u32, forward: false, score });
            }
        }
    }
    hits.sort_by(|a, b| {
        (a.start, a.motif, !a.forward).cmp(&(b.start, b.motif, !b.forward))
    });
    hits
}

/// One strand of one motif, set up for [`Scanner`]: the `WINDOW` consecutive positions
/// with the largest expected loss under the background are scored by table lookup, and
/// the other positions are added in decreasing order of expected loss, until the best
/// the rest can add no longer reaches the cut-off.
#[derive(Debug, Clone)]
struct Strand {
    motif: u32,
    forward: bool,
    matrix: ScoreMatrix,
    window_start: usize,
    window_len: usize,
    /// Positions outside the window, by decreasing expected loss.
    rest: Vec<usize>,
    /// `rest_bound[t]`: the best score `rest[t..]` can add; one longer than `rest`.
    rest_bound: Vec<f64>,
    threshold: f64,
}

impl Strand {
    fn new(motif: u32, forward: bool, matrix: ScoreMatrix, threshold: f64, bg: &[f64; 4]) -> Self {
        let best = |r: &[f64; 4]| r.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        // Expected loss of a position: its best score less its mean score under `bg`.
        let loss: Vec<f64> = matrix
            .0
            .iter()
            .map(|r| best(r) - (0..4).map(|b| bg[b] * r[b]).sum::<f64>())
            .collect();
        let width = matrix.len();
        let window_len = width.min(WINDOW);
        let mut window_start = 0;
        if width > WINDOW {
            let mut current: f64 = loss[..WINDOW].iter().sum();
            let mut most = current;
            for i in 1..=width - WINDOW {
                current += loss[i + WINDOW - 1] - loss[i - 1];
                if current > most {
                    most = current;
                    window_start = i;
                }
            }
        }
        let mut rest: Vec<usize> =
            (0..width).filter(|&j| j < window_start || j >= window_start + window_len).collect();
        rest.sort_by(|&a, &b| loss[b].total_cmp(&loss[a]));
        let mut rest_bound = vec![0.0; rest.len() + 1];
        for t in (0..rest.len()).rev() {
            rest_bound[t] = rest_bound[t + 1] + best(&matrix.0[rest[t]]);
        }
        Strand { motif, forward, matrix, window_start, window_len, rest, rest_bound, threshold }
    }

    /// Every window code that can still reach the cut-off, with the window's score summed
    /// in window order. A strand narrower than `WINDOW` matches whatever follows it.
    fn window_codes(&self) -> Vec<(u32, f64)> {
        let rows = &self.matrix.0[self.window_start..self.window_start + self.window_len];
        let best: Vec<f64> =
            rows.iter().map(|r| r.iter().copied().fold(f64::NEG_INFINITY, f64::max)).collect();
        // ahead[d]: the best the window positions from d on can add.
        let mut ahead = vec![0.0; rows.len() + 1];
        for d in (0..rows.len()).rev() {
            ahead[d] = ahead[d + 1] + best[d];
        }
        let floor = self.threshold - LOOKAHEAD_SLACK - self.rest_bound[0];
        let mut out = Vec::new();
        let mut stack = vec![(0usize, 0usize, 0.0f64)];
        while let Some((depth, code, score)) = stack.pop() {
            if depth == rows.len() {
                let free = 2 * (WINDOW - rows.len());
                for tail in 0..(1usize << free) {
                    out.push((((code << free) | tail) as u32, score));
                }
                continue;
            }
            for b in 0..4 {
                let s = score + rows[depth][b];
                if s + ahead[depth + 1] >= floor {
                    stack.push((depth + 1, (code << 2) | b, s));
                }
            }
        }
        out
    }

    /// The score of the motif starting at `start`, given its window's score, if it reaches
    /// the cut-off.
    #[inline]
    fn finish(&self, codes: &[u8], start: usize, window_score: f64) -> Option<f64> {
        let mut score = window_score;
        for (t, &j) in self.rest.iter().enumerate() {
            if score + self.rest_bound[t] < self.threshold - LOOKAHEAD_SLACK {
                return None;
            }
            score += self.matrix.0[j][codes[start + j] as usize];
        }
        if score >= self.threshold {
            Some(score)
        } else {
            None
        }
    }
}

/// Scans sequences for many motifs at once, as MOODS does with its multiple-matrix
/// look-ahead filter: one table, indexed by the code of `WINDOW` bases, lists each strand
/// of each motif whose window could start a hit there. Each position of a sequence costs
/// one lookup and a check of the few strands listed, about 2% of the 1,740 strands of the
/// 870 CIS-BP motifs under a peak background, instead of a test of every strand. It finds
/// exactly the hits of [`scan_codes`].
#[derive(Debug, Clone)]
pub struct Scanner {
    strands: Vec<Strand>,
    /// Entries of window code `c`: `offsets[c]..offsets[c + 1]`.
    offsets: Vec<u32>,
    entry_strand: Vec<u32>,
    entry_score: Vec<f64>,
    /// Strands narrower than `WINDOW`, scored directly where fewer than `WINDOW` bases
    /// remain before the end of a stretch of A, C, G and T.
    narrow: Vec<usize>,
}

impl Scanner {
    pub fn new(motifs: &[PreparedMotif], bg: &[f64; 4]) -> Self {
        let mut strands = Vec::with_capacity(2 * motifs.len());
        for (m, motif) in motifs.iter().enumerate() {
            let m = m as u32;
            strands.push(Strand::new(m, true, motif.forward.clone(), motif.threshold, bg));
            strands.push(Strand::new(m, false, motif.reverse.clone(), motif.threshold, bg));
        }
        let lists: Vec<Vec<(u32, f64)>> = strands.par_iter().map(|s| s.window_codes()).collect();
        let mut counts = vec![0u32; WINDOW_CODES + 1];
        for list in &lists {
            for &(code, _) in list {
                counts[code as usize + 1] += 1;
            }
        }
        for c in 0..WINDOW_CODES {
            counts[c + 1] += counts[c];
        }
        let offsets = counts;
        let total = offsets[WINDOW_CODES] as usize;
        let mut fill = offsets.clone();
        let mut entry_strand = vec![0u32; total];
        let mut entry_score = vec![0.0f64; total];
        for (k, list) in lists.iter().enumerate() {
            for &(code, score) in list {
                let at = fill[code as usize] as usize;
                entry_strand[at] = k as u32;
                entry_score[at] = score;
                fill[code as usize] += 1;
            }
        }
        let narrow = (0..strands.len()).filter(|&k| strands[k].matrix.len() < WINDOW).collect();
        Scanner { strands, offsets, entry_strand, entry_score, narrow }
    }

    /// Scan one base-coded sequence on both strands. Hits come sorted by start, then
    /// motif, forward strand first.
    pub fn scan(&self, codes: &[u8]) -> Vec<Hit> {
        let mut hits = Vec::new();
        let mut a = 0;
        while a < codes.len() {
            if codes[a] > 3 {
                a += 1;
                continue;
            }
            let mut b = a;
            while b < codes.len() && codes[b] <= 3 {
                b += 1;
            }
            self.scan_stretch(codes, a, b, &mut hits);
            a = b;
        }
        hits.sort_by(|x, y| (x.start, x.motif, !x.forward).cmp(&(y.start, y.motif, !y.forward)));
        hits
    }

    /// Scan `codes[a..b]`, which holds only A, C, G and T.
    fn scan_stretch(&self, codes: &[u8], a: usize, b: usize, hits: &mut Vec<Hit>) {
        if b - a >= WINDOW {
            let mask = WINDOW_CODES - 1;
            let mut code = 0usize;
            for &c in &codes[a..a + WINDOW - 1] {
                code = (code << 2) | c as usize;
            }
            for i in a..=b - WINDOW {
                code = ((code << 2) | codes[i + WINDOW - 1] as usize) & mask;
                for e in self.offsets[code] as usize..self.offsets[code + 1] as usize {
                    let strand = &self.strands[self.entry_strand[e] as usize];
                    if i < a + strand.window_start {
                        continue;
                    }
                    let start = i - strand.window_start;
                    if start + strand.matrix.len() > b {
                        continue;
                    }
                    if let Some(score) = strand.finish(codes, start, self.entry_score[e]) {
                        hits.push(Hit { motif: strand.motif, start: start as u32, forward: strand.forward, score });
                    }
                }
            }
        }
        // Narrow strands can also start where the table's window would pass the end.
        let tail = if b - a >= WINDOW { b - WINDOW + 1 } else { a };
        for &k in &self.narrow {
            let strand = &self.strands[k];
            let w = strand.matrix.len();
            if b - tail < w {
                continue;
            }
            for start in tail..=b - w {
                let mut score = 0.0;
                for j in 0..w {
                    score += strand.matrix.0[j][codes[start + j] as usize];
                }
                if score >= strand.threshold {
                    hits.push(Hit { motif: strand.motif, start: start as u32, forward: strand.forward, score });
                }
            }
        }
    }
}

/// The motifs to match: probabilities, scored against the background (zeros first get the
/// pseudocount `DNAMotif::to_scanner` gives them), or score matrices used as they are,
/// for reproducing another tool's scores.
pub enum MotifInput {
    Probabilities(Vec<Vec<[f64; 4]>>),
    Scores(Vec<ScoreMatrix>),
}

/// The background: the base composition of the scanned regions, or given frequencies.
pub enum BackgroundInput {
    Regions,
    Given([f64; 4]),
}

/// The result of [`match_motifs`]: a regions x motifs boolean matrix in CSR form, in
/// the order the regions and motifs were given, with what produced it.
#[derive(Debug, Clone)]
pub struct MatchOutput {
    pub indptr: Vec<u64>,
    pub indices: Vec<u32>,
    /// The score cut-off of each motif.
    pub thresholds: Vec<f64>,
    /// The best score each motif can reach, on either strand.
    pub max_scores: Vec<f64>,
    /// The G + C share of each region over its whole length, N included, as ArchR's
    /// peak `GC`. NaN for an empty region.
    pub gc: Vec<f64>,
    /// The background used, A, C, G, T.
    pub background: [f64; 4],
    /// Hits over both strands, all motifs.
    pub n_hits: u64,
}

type FastaReader = fasta::io::IndexedReader<fasta::io::BufReader<File>>;

/// Open an indexed FASTA. Without a `.fai` beside it, the index is built and, where the
/// folder allows, saved for next time.
pub fn open_fasta(path: &Path) -> Result<FastaReader> {
    let fai = {
        let mut s = path.as_os_str().to_owned();
        s.push(".fai");
        std::path::PathBuf::from(s)
    };
    let builder = fasta::io::indexed_reader::Builder::default();
    if fai.exists() {
        return builder
            .build_from_path(path)
            .with_context(|| format!("cannot open the FASTA file {}", path.display()));
    }
    let index = fasta::fs::index(path).with_context(|| {
        format!(
            "cannot index the FASTA file {}; a compressed FASTA needs its index made \
             beforehand, for example with `samtools faidx`",
            path.display()
        )
    })?;
    let _ = fasta::fai::fs::write(&fai, &index);
    builder
        .set_index(index)
        .build_from_path(path)
        .with_context(|| format!("cannot open the FASTA file {}", path.display()))
}

/// The sequence of a 0-based, half-open region.
pub fn read_region(reader: &mut FastaReader, region: &GenomicRange) -> Result<Vec<u8>> {
    if region.end() <= region.start() {
        return Ok(Vec::new());
    }
    let start = Position::try_from(region.start() as usize + 1)?;
    let end = Position::try_from(region.end() as usize)?;
    let query = Region::new(region.chrom(), start..=end);
    let record = reader
        .query(&query)
        .with_context(|| format!("cannot read {} from the FASTA file", region.pretty_show()))?;
    let seq = record.sequence().as_ref();
    ensure!(
        seq.len() as u64 == region.end() - region.start(),
        "{} runs past the end of {} in the FASTA file",
        region.pretty_show(),
        region.chrom()
    );
    Ok(seq.to_vec())
}

fn positions_schema() -> Schema {
    Schema::from_iter([
        Field::new("chrom".into(), DataType::String),
        Field::new("start".into(), DataType::UInt64),
        Field::new("end".into(), DataType::UInt64),
        Field::new("strand".into(), DataType::String),
        Field::new("score".into(), DataType::Float64),
        Field::new("motif".into(), DataType::String),
        Field::new("peak".into(), DataType::UInt32),
    ])
}

/// Scan `regions` of the genome in `fasta_path` for `motifs` on both strands.
///
/// Regions are read twice: once for the background and each region's GC, once to scan,
/// in batches of `batch_size`, so memory holds one batch of sequence and hits at a time.
/// They are scanned sorted by chromosome and start, and if `positions_file` is given,
/// every hit is written there as Parquet in that order (`chrom, start, end, strand,
/// score, motif, peak`, 0-based half-open, `peak` the region's index in `regions`).
pub fn match_motifs(
    fasta_path: &Path,
    regions: &[GenomicRange],
    motifs: MotifInput,
    motif_ids: &[String],
    background: BackgroundInput,
    pvalue: f64,
    positions_file: Option<&Path>,
    batch_size: usize,
) -> Result<MatchOutput> {
    ensure!(pvalue > 0.0 && pvalue < 1.0, "pvalue must lie strictly between 0 and 1, not {}", pvalue);
    ensure!(batch_size > 0, "batch_size must be positive");
    let n_motifs = match &motifs {
        MotifInput::Probabilities(p) => p.len(),
        MotifInput::Scores(s) => s.len(),
    };
    ensure!(n_motifs == motif_ids.len(), "{} motifs but {} motif ids", n_motifs, motif_ids.len());
    let widths: Vec<usize> = match &motifs {
        MotifInput::Probabilities(p) => p.iter().map(|x| x.len()).collect(),
        MotifInput::Scores(s) => s.iter().map(|x| x.len()).collect(),
    };
    if let Some(i) = widths.iter().position(|w| *w == 0) {
        bail!("motif {} has no positions", motif_ids[i]);
    }

    let mut order: Vec<usize> = (0..regions.len()).collect();
    order.sort_by(|&a, &b| {
        let (x, y) = (&regions[a], &regions[b]);
        x.chrom().cmp(y.chrom()).then(x.start().cmp(&y.start())).then(x.end().cmp(&y.end()))
    });

    // Pass 1: base composition and GC.
    let mut reader = open_fasta(fasta_path)?;
    let mut counts = [0u64; 4];
    let mut gc = vec![f64::NAN; regions.len()];
    for &i in &order {
        let seq = read_region(&mut reader, &regions[i])?;
        let mut here = [0u64; 5];
        for &b in &seq {
            here[base_code(b) as usize] += 1;
        }
        for k in 0..4 {
            counts[k] += here[k];
        }
        if !seq.is_empty() {
            gc[i] = (here[1] + here[2]) as f64 / seq.len() as f64;
        }
    }
    let bg = match background {
        BackgroundInput::Given(bg) => {
            ensure!(
                bg.iter().all(|x| x.is_finite() && *x > 0.0),
                "background frequencies must be positive, not {:?}",
                bg
            );
            let total: f64 = bg.iter().sum();
            [bg[0] / total, bg[1] / total, bg[2] / total, bg[3] / total]
        }
        BackgroundInput::Regions => {
            let total: u64 = counts.iter().sum();
            ensure!(total > 0, "the regions hold no A, C, G or T, so they give no background");
            ensure!(
                counts.iter().all(|c| *c > 0),
                "the regions lack one of A, C, G and T, so they give no usable background"
            );
            let t = total as f64;
            [counts[0] as f64 / t, counts[1] as f64 / t, counts[2] as f64 / t, counts[3] as f64 / t]
        }
    };

    let matrices: Vec<ScoreMatrix> = match motifs {
        MotifInput::Probabilities(p) => p
            .into_iter()
            .map(|probability| {
                // Zero probabilities get the pseudocount `DNAMotif::to_scanner` gives them.
                let mut motif = DNAMotif { id: String::new(), name: None, family: None, probability };
                motif.add_pseudocount(PSEUDOCOUNT);
                ScoreMatrix::log_odds(&motif.probability, &bg)
            })
            .collect(),
        MotifInput::Scores(s) => s,
    };
    if let Some(i) = matrices.iter().position(|m| m.0.iter().flatten().any(|x| !x.is_finite())) {
        bail!("motif {} has a score that is not finite", motif_ids[i]);
    }
    let prepared: Vec<PreparedMotif> = matrices
        .into_par_iter()
        .map(|m| {
            let t = m.threshold(&bg, pvalue);
            PreparedMotif::new(m, t)
        })
        .collect();

    let scanner = Scanner::new(&prepared, &bg);

    // Pass 2: scan in batches.
    let mut writer = match positions_file {
        Some(path) => {
            let file = File::create(path)
                .with_context(|| format!("cannot create {}", path.display()))?;
            Some(
                ParquetWriter::new(file)
                    .with_compression(ParquetCompression::Zstd(None))
                    .batched(&positions_schema())?,
            )
        }
        None => None,
    };
    let mut rows: Vec<Vec<u32>> = vec![Vec::new(); regions.len()];
    let mut n_hits = 0u64;
    for batch in order.chunks(batch_size) {
        let seqs = batch
            .iter()
            .map(|&i| {
                read_region(&mut reader, &regions[i])
                    .map(|s| s.into_iter().map(base_code).collect::<Vec<u8>>())
            })
            .collect::<Result<Vec<_>>>()?;
        let hits: Vec<Vec<Hit>> = seqs.par_iter().map(|s| scanner.scan(s)).collect();
        for (&i, h) in batch.iter().zip(&hits) {
            let mut row: Vec<u32> = h.iter().map(|x| x.motif).collect();
            row.sort_unstable();
            row.dedup();
            rows[i] = row;
            n_hits += h.len() as u64;
        }
        if let Some(w) = writer.as_mut() {
            let n: usize = hits.iter().map(|h| h.len()).sum();
            let (mut chrom, mut start, mut end, mut strand, mut score, mut motif, mut peak) = (
                Vec::with_capacity(n),
                Vec::with_capacity(n),
                Vec::with_capacity(n),
                Vec::with_capacity(n),
                Vec::with_capacity(n),
                Vec::with_capacity(n),
                Vec::with_capacity(n),
            );
            for (&i, h) in batch.iter().zip(&hits) {
                let r = &regions[i];
                for x in h {
                    let s = r.start() + x.start as u64;
                    chrom.push(r.chrom());
                    start.push(s);
                    end.push(s + widths[x.motif as usize] as u64);
                    strand.push(if x.forward { "+" } else { "-" });
                    score.push(x.score);
                    motif.push(motif_ids[x.motif as usize].as_str());
                    peak.push(i as u32);
                }
            }
            let df = DataFrame::new(
                n,
                vec![
                    Column::new("chrom".into(), chrom),
                    Column::new("start".into(), start),
                    Column::new("end".into(), end),
                    Column::new("strand".into(), strand),
                    Column::new("score".into(), score),
                    Column::new("motif".into(), motif),
                    Column::new("peak".into(), peak),
                ],
            )?;
            w.write_batch(&df)?;
        }
    }
    if let Some(w) = writer.as_mut() {
        w.finish()?;
    }

    let mut indptr = Vec::with_capacity(regions.len() + 1);
    indptr.push(0u64);
    let mut indices = Vec::new();
    for row in rows {
        indices.extend_from_slice(&row);
        indptr.push(indices.len() as u64);
    }
    Ok(MatchOutput {
        indptr,
        indices,
        thresholds: prepared.iter().map(|m| m.threshold).collect(),
        max_scores: prepared.iter().map(|m| m.forward.max_score()).collect(),
        gc,
        background: bg,
        n_hits,
    })
}

/// Which regions of `peaks` overlap at least one region of each set, by one base or
/// more, strand ignored: a peaks x sets boolean matrix in CSR form.
pub fn overlap_regions(peaks: &[GenomicRange], sets: &[Vec<GenomicRange>]) -> (Vec<u64>, Vec<u32>) {
    let maps: Vec<bed_utils::bed::map::GIntervalMap<()>> = sets
        .iter()
        .map(|s| s.iter().map(|r| (r.clone(), ())).collect())
        .collect();
    let rows: Vec<Vec<u32>> = peaks
        .par_iter()
        .map(|p| {
            maps.iter()
                .enumerate()
                .filter(|(_, m)| m.is_overlapped(p))
                .map(|(j, _)| j as u32)
                .collect()
        })
        .collect();
    let mut indptr = Vec::with_capacity(peaks.len() + 1);
    indptr.push(0u64);
    let mut indices = Vec::new();
    for row in rows {
        indices.extend_from_slice(&row);
        indptr.push(indices.len() as u64);
    }
    (indptr, indices)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn codes(s: &str) -> Vec<u8> {
        s.bytes().map(base_code).collect()
    }

    /// The MOODS cut-off computed by enumerating every sequence of a short motif.
    fn brute_threshold(m: &ScoreMatrix, bg: &[f64; 4], p: f64) -> f64 {
        let n = m.len();
        let round = |x: f64| -> i64 {
            if x > 0.0 { (2000.0 * x + 0.5) as i64 } else { (2000.0 * x - 0.5) as i64 }
        };
        let mut dist: std::collections::BTreeMap<i64, f64> = Default::default();
        for code in 0..4usize.pow(n as u32) {
            let (mut c, mut s, mut pr) = (code, 0i64, 1.0);
            for i in 0..n {
                let b = c % 4;
                c /= 4;
                s += round(m.0[i][b]);
                pr *= bg[b];
            }
            *dist.entry(s).or_default() += pr;
        }
        let mut tail = 0.0;
        for (k, (s, pr)) in dist.iter().rev().enumerate() {
            tail += pr;
            if tail > p {
                if k == 0 {
                    return m.max_score() - m.min_delta() / 2.0;
                }
                return (*s + 1) as f64 / 2000.0;
            }
        }
        m.min_score() - 1.0
    }

    #[test]
    fn threshold_is_one_step_above_the_score_whose_tail_exceeds_p() {
        let probs = vec![
            [0.7, 0.1, 0.1, 0.1],
            [0.05, 0.05, 0.85, 0.05],
            [0.2, 0.3, 0.3, 0.2],
            [0.1, 0.6, 0.1, 0.2],
            [0.4, 0.1, 0.1, 0.4],
        ];
        let bg = [0.3, 0.2, 0.2, 0.3];
        let m = ScoreMatrix::log_odds(&probs, &bg);
        for p in [0.2, 0.05, 0.01, 1e-3, 1e-4] {
            let t = m.threshold(&bg, p);
            assert!((t - brute_threshold(&m, &bg, p)).abs() < 1e-12, "p = {}", p);
        }
    }

    #[test]
    fn a_motif_whose_best_score_is_likely_keeps_only_the_best_windows() {
        let m = ScoreMatrix::log_odds(&[[0.4, 0.2, 0.2, 0.2]], &[0.25; 4]);
        let t = m.threshold(&[0.25; 4], 1e-3);
        let gap = (0.4f64 / 0.25).ln() - (0.2f64 / 0.25).ln();
        assert!((t - (m.max_score() - gap / 2.0)).abs() < 1e-12);
        let motifs = [PreparedMotif::new(m, t)];
        let hits = scan_codes(&codes("ACGT"), &motifs);
        // A on the forward strand at 0; T read on the reverse strand at 3.
        assert_eq!(
            hits.iter().map(|h| (h.start, h.forward)).collect::<Vec<_>>(),
            vec![(0, true), (3, false)]
        );
        assert_eq!(Scanner::new(&motifs, &[0.25; 4]).scan(&codes("ACGT")), hits);
    }

    #[test]
    fn reverse_complement_reads_the_other_strand() {
        let m = ScoreMatrix(vec![[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]);
        assert_eq!(m.reverse_complement().0, vec![[8.0, 7.0, 6.0, 5.0], [4.0, 3.0, 2.0, 1.0]]);
    }

    #[test]
    fn scanning_finds_both_strands_and_skips_windows_with_other_letters() {
        // A sharp motif for GATTACA.
        let probs: Vec<[f64; 4]> = "GATTACA"
            .bytes()
            .map(|b| {
                let mut row = [0.01; 4];
                row[base_code(b) as usize] = 0.97;
                row
            })
            .collect();
        let bg = [0.25; 4];
        let m = ScoreMatrix::log_odds(&probs, &bg);
        let t = m.threshold(&bg, 1e-4);
        let motif = PreparedMotif::new(m.clone(), t);
        // Forward at 2, its reverse complement (TGTAATC) at 11, lowercase at 20, and
        // one with an N inside at 31.
        let seq = "CCGATTACACCTGTAATCCCgattacaCCCCGATNACACC";
        let motifs = [motif];
        let hits = scan_codes(&codes(seq), &motifs);
        let found: Vec<(u32, bool)> = hits.iter().map(|h| (h.start, h.forward)).collect();
        assert_eq!(found, vec![(2, true), (11, false), (20, true)]);
        assert_eq!(Scanner::new(&motifs, &bg).scan(&codes(seq)), hits);
        for h in &hits {
            assert!((h.score - m.max_score()).abs() < 1e-9);
        }
    }

    #[test]
    fn the_window_filter_finds_exactly_the_hits_of_testing_every_window() {
        use rand::{rngs::StdRng, Rng, SeedableRng};
        let mut rng = StdRng::seed_from_u64(7);
        for round in 0..6 {
            let mut bg = [0.0; 4];
            for b in bg.iter_mut() {
                *b = rng.random_range(0.1..0.4);
            }
            let total: f64 = bg.iter().sum();
            bg.iter_mut().for_each(|b| *b /= total);
            // Widths 1 to 24, so some motifs are narrower than the window and some wider.
            let motifs: Vec<PreparedMotif> = (1..=24)
                .map(|w| {
                    let probs: Vec<[f64; 4]> = (0..w)
                        .map(|_| {
                            let mut row = [0.0; 4];
                            for v in row.iter_mut() {
                                *v = rng.random_range(0.01f64..1.0).powi(3);
                            }
                            let s: f64 = row.iter().sum();
                            row.map(|v| v / s)
                        })
                        .collect();
                    let m = ScoreMatrix::log_odds(&probs, &bg);
                    let t = m.threshold(&bg, [1e-2, 1e-3, 5e-5][round % 3]);
                    PreparedMotif::new(m, t)
                })
                .collect();
            let scanner = Scanner::new(&motifs, &bg);
            let mut n_hits = 0;
            for _ in 0..20 {
                // Stretches of A, C, G and T broken by N, R and n, some shorter than the window.
                let seq: Vec<u8> = (0..400)
                    .map(|_| match rng.random_range(0..200) {
                        0 => b'N',
                        1 => b'R',
                        2 => b'n',
                        k => b"ACGTacgt"[k % 8],
                    })
                    .collect();
                let coded: Vec<u8> = seq.iter().copied().map(base_code).collect();
                let expected = scan_codes(&coded, &motifs);
                let found = scanner.scan(&coded);
                assert_eq!(found.len(), expected.len(), "round {}", round);
                for (x, y) in found.iter().zip(&expected) {
                    assert_eq!((x.motif, x.start, x.forward), (y.motif, y.start, y.forward));
                    assert!((x.score - y.score).abs() < 1e-9);
                }
                n_hits += found.len();
            }
            assert!(n_hits > 0, "round {} found nothing to compare", round);
        }
    }

    #[test]
    fn regions_overlap_by_one_base_or_more() {
        use std::str::FromStr;
        let r = |s: &str| GenomicRange::from_str(s).unwrap();
        let peaks = vec![r("chr1:100-200"), r("chr1:300-400"), r("chr2:100-200")];
        let sets = vec![vec![r("chr1:199-250")], vec![r("chr1:200-300")], vec![r("chr2:0-1000")]];
        let (indptr, indices) = overlap_regions(&peaks, &sets);
        assert_eq!(indptr, vec![0, 1, 1, 2]);
        assert_eq!(indices, vec![0, 2]);
    }
}
