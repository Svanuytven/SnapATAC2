use itertools::Itertools;
use std::{
    default::Default,
    io::{Error, ErrorKind},
    str::FromStr,
};

/// Background nucleotide probabilities in A/C/G/T order.
///
/// These probabilities define the null model used by motif scanners. Match
/// scores are computed as natural-log likelihood ratios against this
/// background, i.e. each aligned base contributes `ln(P_motif(base) /
/// P_background(base))`.
#[derive(Debug, Clone)]
pub struct BackgroundProb(pub [f64; 4]);

impl Default for BackgroundProb {
    fn default() -> Self {
        BackgroundProb([0.25, 0.25, 0.25, 0.25])
    }
}

/// A DNA motif represented by position-specific A/C/G/T probabilities.
///
/// The rows of `probability` are expected to be ordered as A, C, G, T. When a
/// motif is converted to a [`DNAMotifScanner`], pseudocounts are added to zero
/// probabilities and rows are normalized before constructing the score
/// distribution.
#[derive(Debug, Clone)]
pub struct DNAMotif {
    pub id: String,
    pub name: Option<String>,
    pub family: Option<String>,
    pub probability: Vec<[f64; 4]>,
}

impl FromStr for DNAMotif {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let mut lines = s.lines();
        // Not `&first_line[..5]`: that panics on a line shorter than five
        // bytes, and on one whose fifth byte is inside a character.
        let first_line = lines.next().unwrap_or("").trim();
        let id = match first_line.strip_prefix("MOTIF") {
            Some(rest) if rest.starts_with(char::is_whitespace) => rest.trim().to_string(),
            _ => return Err(Error::new(ErrorKind::Other, "MOTIF not found")),
        };
        // skip
        lines.next();
        let pwm = lines
            .map(|x| {
                x.trim()
                    .split_ascii_whitespace()
                    .map(|v| v.parse().unwrap())
                    .collect::<Vec<_>>()
                    .try_into()
                    .unwrap()
            })
            .collect();

        Ok(DNAMotif {
            id,
            name: None,
            family: None,
            probability: pwm,
        })
    }
}

impl DNAMotif {
    pub fn size(&self) -> usize {
        self.probability.len()
    }

    pub fn info_content(&self) -> f64 {
        self.probability
            .iter()
            .map(|row| {
                let entropy: f64 = row
                    .into_iter()
                    .map(|p| if *p == 0.0 { 0.0 } else { -1.0 * *p * p.log2() })
                    .sum();
                2.0 - entropy
            })
            .sum()
    }

    /// Create a scanner using the supplied background probabilities.
    ///
    /// The scanner reports motif hit scores on the natural-log likelihood-ratio
    /// scale, not p-values. The p-value supplied to [`DNAMotifScanner::find`] is
    /// used only to derive the minimum score threshold from the scanner's score
    /// distribution under the background model.
    pub fn to_scanner(mut self, bg: BackgroundProb) -> DNAMotifScanner {
        self.add_pseudocount(0.0001);
        let cdf = ScoreCDF::new(&self, &bg);
        DNAMotifScanner {
            motif: self,
            cdf,
            background: bg,
        }
    }

    pub fn revcomp(&self) -> Self {
        todo!()
    }

    pub(crate) fn add_pseudocount(&mut self, pseudocount: f64) {
        self.probability.iter_mut().for_each(|ps| {
            ps.iter_mut().for_each(|p| {
                if *p == 0.0 {
                    *p = pseudocount;
                }
            });
            let s: f64 = ps.iter().sum();
            if s != 1.0 {
                ps.iter_mut().for_each(|p| *p /= s);
            }
        });
    }

    fn optimal_scores_suffix(&self, bg: &BackgroundProb) -> Vec<f64> {
        let mut scores: Vec<f64> = self
            .probability
            .iter()
            .scan(0.0, |state, prob| {
                // The most a position can contribute is the largest log-odds, not
                // the log-odds of the most probable base: with an uneven background
                // a less probable base can score higher, and the look-ahead search
                // needs a true upper bound or it prunes windows that would match.
                let best = prob
                    .iter()
                    .zip(bg.0.iter())
                    .map(|(p, b)| (p / b).ln())
                    .max_by(|a, b| a.partial_cmp(b).unwrap())
                    .unwrap();
                *state = *state + best;
                Some(*state)
            })
            .collect();
        let max = *scores.last().unwrap();
        scores.iter_mut().for_each(|x| *x = max - *x);
        scores
    }

    // This function does not do bound checks on seq.
    // Returned scores are natural-log likelihood ratios, not p-values.
    fn look_ahead_search(
        &self,
        bg: &BackgroundProb,
        remain_best: &Vec<f64>, // best possible match score of suffixes
        seq: &[u8],
        start: usize,
        thres: f64,
    ) -> Option<(usize, f64)> {
        let n = self.size();
        let mut cur_pos = 0;
        let mut cur_match = 0.0;
        loop {
            let sc = match seq[cur_pos + start] {
                b'A' | b'a' => (self.probability[cur_pos][0] / bg.0[0]).ln(),
                b'C' | b'c' => (self.probability[cur_pos][1] / bg.0[1]).ln(),
                b'G' | b'g' => (self.probability[cur_pos][2] / bg.0[2]).ln(),
                b'T' | b't' => (self.probability[cur_pos][3] / bg.0[3]).ln(),
                // N and every other letter (IUPAC codes such as R or Y, which some
                // assemblies hold) say nothing about the base, so they score 0. A panic
                // here used to stop the caller with a PanicException.
                _ => 0.0,
            };
            cur_match += sc;
            let cur_best = cur_match + remain_best[cur_pos];

            if cur_best < thres {
                return None;
            } else if cur_pos >= n - 1 {
                return Some((start, cur_best));
            } else {
                cur_pos += 1;
            }
        }
    }
}

/// Scanner for finding motif hits in DNA sequences.
///
/// Hits are filtered by a p-value threshold but reported as `(position, score)`.
/// The reported `score` is the natural-log likelihood ratio of the aligned
/// sequence window under the motif model versus the background model:
///
/// `sum_i ln(P_motif_i(base_i) / P_background(base_i))`
///
/// It is not a p-value and it is not a log-transformed p-value. The p-value
/// argument to [`find`](DNAMotifScanner::find) controls the minimum score by
/// converting the upper-tail probability into a score threshold through the
/// precomputed score CDF.
#[derive(Debug, Clone)]
pub struct DNAMotifScanner {
    pub motif: DNAMotif,
    cdf: ScoreCDF,
    background: BackgroundProb,
}

/// A motif scan hit.
///
/// `position` is the zero-based start position of the hit in the scanned
/// sequence. `score` is the natural-log likelihood-ratio motif score. When
/// requested by [`DNAMotifScanner::find`], `log10_p_value` contains the
/// upper-tail p-value estimated from the scanner's score CDF on a log10 scale.
/// Otherwise it is `None`.
#[derive(Debug, Clone)]
pub struct MotifScanResult {
    pub position: usize,
    pub score: f64,
    pub log10_p_value: Option<f64>,
}

impl DNAMotifScanner {
    /// Find forward-strand motif hits in `seq` at or above the p-value cutoff.
    ///
    /// The `pvalue` argument is interpreted as an upper-tail probability under
    /// the scanner's background model. Internally it is converted to a score
    /// cutoff with `cdf.inverse(1 - pvalue)`, and only windows with scores at or
    /// above that cutoff are returned.
    ///
    /// Returned items contain the zero-based position in `seq`, the natural-log
    /// likelihood-ratio motif match score, and an optional log10 p-value. The
    /// score is not a p-value and is not on a log p-value scale.
    ///
    /// # Notes
    ///
    /// For long or information-rich motifs, returned hits will usually have
    /// reported p-values below the user-defined cutoff. For short or degenerate
    /// motifs, the best possible motif score may still have an estimated p-value
    /// larger than the requested cutoff. In this case, `find` may return exact
    /// or best-possible matches whose reported p-value is larger than `pvalue`.
    /// This behavior is intentional: the `pvalue` argument is used to derive a
    /// score cutoff, and the scanner keeps best-possible matches reachable even
    /// when they are not statistically significant under the motif score CDF. If
    /// strict p-value filtering is required, call `find` with `report_pvalue` set
    /// to `true` and filter returned hits by the reported log10 p-value.
    pub fn find<'a>(&'a self, seq: &'a [u8], pvalue: f64, report_pvalue: bool) -> MotifSites<'a> {
        let thres = self.cdf.prob_inverse(1.0 - pvalue);
        MotifSites {
            motif: &self.motif,
            cdf: &self.cdf,
            sigma: self.motif.optimal_scores_suffix(&self.background),
            background: &self.background,
            seq: seq,
            cur_pos: 0,
            thres,
            report_pvalue,
        }
    }
}

/// Approximate CDF of motif match scores under the background model.
///
/// Scores in this CDF use the same natural-log likelihood-ratio scale returned
/// by [`DNAMotifScanner::find`]. The CDF maps score thresholds to cumulative
/// background probability `P(score <= threshold)`.
#[derive(Debug, Clone)]
struct ScoreCDF(Vec<(f64, f64)>);

impl ScoreCDF {
    /// Approximate the CDF of motif matching scores using dynamic programming.
    ///
    /// The score for a sequence window is a natural-log likelihood ratio against
    /// the background model. For each motif position, the possible base scores
    /// are `ln(P_motif(base) / P_background(base))`; dynamic programming then
    /// accumulates the background probability mass for binned total scores.
    fn new(motif: &DNAMotif, bg: &BackgroundProb) -> Self {
        struct ScoreGetter {
            lowest: f64,
            step: f64,
        }
        impl ScoreGetter {
            fn get_sc(&self, i: usize) -> f64 {
                (i as f64 + 0.5) * self.step + self.lowest
            }
        }

        let precision = 1e-5;
        let init = (
            vec![1.0],
            ScoreGetter {
                lowest: 0.0,
                step: 0.0,
            },
        );
        let (accum, getter) = motif
            .probability
            .iter()
            .fold(init, |(accum, getter), probs| {
                let normalized_probs: Vec<f64> = probs
                    .iter()
                    .zip(bg.0.iter())
                    .map(|(p_fg, p_bg)| (p_fg / p_bg).ln())
                    .collect();
                let (min_prob, max_prob) = normalized_probs.iter().minmax().into_option().unwrap();
                let lowest = getter.get_sc(
                    accum
                        .iter()
                        .enumerate()
                        .skip_while(|(_, x)| **x == 0.0)
                        .next()
                        .unwrap()
                        .0,
                ) + min_prob;
                let highest = getter.get_sc(
                    accum
                        .iter()
                        .enumerate()
                        .rev()
                        .skip_while(|(_, x)| **x == 0.0)
                        .next()
                        .unwrap()
                        .0,
                ) + max_prob;
                if lowest < highest {
                    let num_bins = ((highest - lowest) / precision).ceil().min(200000.0) as usize;
                    let step = (highest - lowest) / num_bins as f64;
                    let mut new_accum = vec![0.0; num_bins];
                    accum.into_iter().enumerate().for_each(|(i, v)| {
                        if v != 0.0 {
                            let sc = getter.get_sc(i);
                            normalized_probs
                                .iter()
                                .zip(bg.0.iter())
                                .for_each(|(p_norm, p_bg)| {
                                    let idx = (((sc + p_norm - lowest) / step).floor() as usize)
                                        .min(num_bins - 1);
                                    new_accum[idx] += v * p_bg;
                                });
                        }
                    });
                    (new_accum, ScoreGetter { lowest, step })
                } else {
                    (accum, getter)
                }
            });

        // TODO: compress CDF
        let cdf = accum
            .into_iter()
            .scan(0.0, |state, x| {
                *state += x;
                Some(*state)
            })
            .enumerate()
            .map(|(i, x)| (getter.get_sc(i), x))
            .chunk_by(|x| x.1)
            .into_iter()
            .flat_map(|(_, mut groups)| {
                let a = groups.next().unwrap();
                match groups.last() {
                    None => vec![a],
                    Some(b) => vec![a, b],
                }
            })
            .collect();
        ScoreCDF(cdf)
    }

    /// Return the score threshold corresponding to cumulative probability `p`.
    ///
    /// Callers that want an upper-tail p-value cutoff should pass `1 - pvalue`.
    /// The returned value is a natural-log likelihood-ratio score threshold.
    fn prob_inverse(&self, p: f64) -> f64 {
        if p > 1.0 || p < 0.0 {
            panic!("p must be in [0,1]");
        }
        let cdf = &self.0;
        let n = cdf.len();
        let i = cdf
            .binary_search_by(|x| x.1.partial_cmp(&p).unwrap())
            .unwrap_or_else(|x| x);
        if i >= n {
            panic!("impossible");
        } else if i == 0 {
            if p == cdf[0].1 {
                cdf[0].0
            } else {
                panic!("impossible");
            }
        } else {
            let (ix_a, p_a) = cdf[i - 1];
            let (ix_b, p_b) = cdf[i];
            let w1 = (p_b - p) / (p_b - p_a);
            let w2 = (p - p_a) / (p_b - p_a);
            w1 * ix_a + w2 * ix_b
        }
    }

    /// Return `log10(P(score >= threshold))` estimated from the score CDF.
    fn log10_upper_tail_prob(&self, threshold: f64) -> f64 {
        let cdf = &self.0;
        let n = cdf.len();
        if n == 0 {
            panic!("empty score CDF");
        }
        let upper_tail = match cdf.binary_search_by(|x| x.0.partial_cmp(&threshold).unwrap()) {
            Ok(i) => 1.0 - if i == 0 { 0.0 } else { cdf[i - 1].1 },
            Err(0) => 1.0,
            Err(i) if i >= n => {
                if n == 1 {
                    1.0
                } else {
                    1.0 - cdf[n - 2].1
                }
            }
            Err(i) => {
                let (score_a, p_a) = cdf[i - 1];
                let (score_b, p_b) = cdf[i];
                let w1 = (score_b - threshold) / (score_b - score_a);
                let w2 = (threshold - score_a) / (score_b - score_a);
                1.0 - (w1 * p_a + w2 * p_b)
            }
        };
        let upper_tail = upper_tail.clamp(0.0, 1.0);
        if upper_tail == 0.0 {
            f64::NEG_INFINITY
        } else {
            upper_tail.log10()
        }
    }
}

pub struct MotifSites<'a> {
    motif: &'a DNAMotif,
    cdf: &'a ScoreCDF,
    sigma: Vec<f64>,
    background: &'a BackgroundProb,
    seq: &'a [u8],
    cur_pos: usize,
    thres: f64,
    report_pvalue: bool,
}

impl<'a> Iterator for MotifSites<'a> {
    type Item = MotifScanResult;

    /// Return the next motif hit.
    ///
    /// `score` is the natural-log likelihood-ratio match score for the motif
    /// window. It is not the p-value used to filter hits. `log10_p_value` is
    /// populated only when requested by `DNAMotifScanner::find`.
    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if self.cur_pos + self.motif.size() >= self.seq.len() + 1 {
                return None;
            }
            let search_result = self.motif.look_ahead_search(
                self.background,
                &self.sigma,
                self.seq,
                self.cur_pos,
                self.thres,
            );
            self.cur_pos += 1;
            if let Some((position, score)) = search_result {
                let log10_p_value = if self.report_pvalue {
                    Some(self.cdf.log10_upper_tail_prob(score))
                } else {
                    None
                };
                return Some(MotifScanResult {
                    position,
                    score,
                    log10_p_value,
                });
            }
        }
    }
}

/// Parse motifs from a string in MEME's minimal format.
///
/// A motif starts at a line whose first whitespace-delimited token is exactly
/// `MOTIF`, so a motif whose own name contains `MOTIF` does not start a second
/// one. Of the fields on the `letter-probability matrix` line only `w=` is
/// read, and it is read as a token of its own: every other field of that line
/// is optional in the format, so the text between two field names is not a
/// reliable place to look for it.
pub fn parse_meme(content: &str) -> Result<Vec<DNAMotif>, Error> {
    let lines: Vec<&str> = content.lines().collect();
    let mut motifs = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        let mut header = lines[i].split_ascii_whitespace();
        if header.next() != Some("MOTIF") {
            i += 1;
            continue;
        }
        let motif_line = i;
        let id = header
            .next()
            .ok_or_else(|| parse_error(motif_line, "MOTIF line carries no identifier"))?
            .to_string();
        let name = header.next().map(|x| x.to_string());

        // The matrix line of this motif, stopping at the next one so that a
        // motif without a matrix is reported instead of borrowing the next
        // motif's.
        i += 1;
        while i < lines.len()
            && !lines[i].trim_start().starts_with("letter-probability matrix")
            && !starts_motif(lines[i])
        {
            i += 1;
        }
        if i == lines.len() || starts_motif(lines[i]) {
            return Err(parse_error(
                motif_line,
                &format!("motif {} has no letter-probability matrix", id),
            ));
        }
        let width = parse_width(lines[i]).ok_or_else(|| {
            parse_error(
                i,
                "letter-probability matrix line carries no readable w= field",
            )
        })?;
        i += 1;

        let mut probability = Vec::with_capacity(width);
        while probability.len() < width {
            if i == lines.len() || starts_motif(lines[i]) {
                return Err(parse_error(
                    motif_line,
                    &format!(
                        "motif {} declares w= {} but carries {} rows",
                        id,
                        width,
                        probability.len()
                    ),
                ));
            }
            let row = lines[i];
            let row_line = i;
            i += 1;
            if row.trim().is_empty() {
                continue;
            }
            probability.push(parse_probability_row(row, row_line)?);
        }

        motifs.push(DNAMotif {
            id,
            name,
            family: None,
            probability,
        });
    }
    Ok(motifs)
}

fn starts_motif(line: &str) -> bool {
    line.split_ascii_whitespace().next() == Some("MOTIF")
}

/// Read the `w=` field of a `letter-probability matrix` line. MEME writes
/// `w= 19`, but `w=19` also occurs.
fn parse_width(line: &str) -> Option<usize> {
    let mut tokens = line.split_ascii_whitespace();
    while let Some(token) = tokens.next() {
        if let Some(rest) = token.strip_prefix("w=") {
            return if rest.is_empty() {
                tokens.next().and_then(|x| x.parse().ok())
            } else {
                rest.parse().ok()
            };
        }
    }
    None
}

fn parse_probability_row(line: &str, line_index: usize) -> Result<[f64; 4], Error> {
    let values = line
        .split_ascii_whitespace()
        .map(|v| {
            v.parse::<f64>()
                .map_err(|_| parse_error(line_index, &format!("'{}' is not a number", v)))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let found = values.len();
    values.try_into().map_err(|_: Vec<f64>| {
        parse_error(
            line_index,
            &format!("expected 4 probabilities in A/C/G/T order, found {}", found),
        )
    })
}

fn parse_error(line_index: usize, message: &str) -> Error {
    Error::new(
        ErrorKind::InvalidData,
        format!("line {}: {}", line_index + 1, message),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Of the fields on the matrix line only `w=` is required by MEME's
    /// minimal format, and a motif's name may contain anything, `MOTIF`
    /// included.
    #[test]
    fn parse_meme_reads_optional_fields_and_awkward_names() {
        let content = "MEME version 4

ALPHABET= ACGT

MOTIF plain
letter-probability matrix: alength= 4 w= 2 nsites= 20 E= 0
0.7 0.1 0.1 0.1
0.1 0.7 0.1 0.1

MOTIF no_nsites_but_an_e
letter-probability matrix: alength= 4 w= 2 E= 1e-9
0.7 0.1 0.1 0.1
0.1 0.7 0.1 0.1

MOTIF A_MOTIF_IN_THE_NAME second_name
letter-probability matrix: w=2
0.7 0.1 0.1 0.1
0.1 0.7 0.1 0.1
";
        let motifs = parse_meme(content).unwrap();
        let ids: Vec<&str> = motifs.iter().map(|x| x.id.as_str()).collect();
        assert_eq!(
            ids,
            vec!["plain", "no_nsites_but_an_e", "A_MOTIF_IN_THE_NAME"]
        );
        assert_eq!(motifs[2].name.as_deref(), Some("second_name"));
        for motif in &motifs {
            assert_eq!(motif.size(), 2);
            assert_eq!(motif.probability[0], [0.7, 0.1, 0.1, 0.1]);
            assert_eq!(motif.probability[1], [0.1, 0.7, 0.1, 0.1]);
        }
    }

    #[test]
    fn parse_meme_reports_where_a_file_goes_wrong() {
        let truncated = "MOTIF truncated
letter-probability matrix: alength= 4 w= 3
0.7 0.1 0.1 0.1
0.1 0.7 0.1 0.1
";
        let err = parse_meme(truncated).unwrap_err().to_string();
        assert!(
            err.contains("truncated") && err.contains("2 rows"),
            "unhelpful message: {}",
            err
        );

        let three_columns = "MOTIF three_columns
letter-probability matrix: alength= 4 w= 1
0.7 0.1 0.2
";
        let err = parse_meme(three_columns).unwrap_err().to_string();
        assert!(err.contains("line 3") && err.contains("found 3"), "{}", err);

        let no_width = "MOTIF no_width
letter-probability matrix: alength= 4 nsites= 20
0.7 0.1 0.1 0.1
";
        let err = parse_meme(no_width).unwrap_err().to_string();
        assert!(err.contains("w="), "{}", err);
    }

    #[test]
    fn it_works() {
        let bg = BackgroundProb::default();
        let motif1_str = "MOTIF 1_ASCCAGGCKGG
letter-probability matrix: alength= 4 w= 11 nsites= 14 E= 3.2e-035
0.768791 0.07577 0.120456 0.034983
0.057276 0.532522375 0.282802875 0.12739862500000002
0.048894125 0.796682375 0.09644475 0.05797825
0.044861750000000006 0.6375725 0.263928 0.05363775
0.61916725 0.104690625 0.17939824999999998 0.096743875
0.086404375 0.0745045 0.807213125 0.031878125
0.08837187499999999 0.07052475 0.828965875 0.012137499999999999
0.039856875 0.80558425 0.08105799999999999 0.07350025
0.079739875 0.110598625 0.40112975 0.40853125
0.03881925 0.12873025 0.781449 0.05100175
0.136913 0.15827100000000002 0.5818685 0.1229465";
        let scores = vec![7.009906220318511];

        let motif1: DNAMotif = motif1_str.parse().unwrap();
        let cdf = ScoreCDF::new(&motif1, &Default::default());
        assert!((cdf.prob_inverse(1.0 - 1e-4) - scores[0]).abs() < 1e-3);
        for pvalue in [1e-2_f64, 1e-4_f64] {
            let score = cdf.prob_inverse(1.0 - pvalue);
            let log10_pvalue = cdf.log10_upper_tail_prob(score);
            assert!((log10_pvalue - pvalue.log10()).abs() < 1e-10);
        }

        let seq = b"ACCCAGGCTGG";
        let hits = motif1
            .clone()
            .to_scanner(bg.clone())
            .find(seq, 0.9, true)
            .collect::<Vec<_>>();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].position, 0);
        assert!(hits[0].log10_p_value.is_some());

        let hits = motif1
            .to_scanner(bg)
            .find(seq, 0.9, false)
            .collect::<Vec<_>>();
        assert_eq!(hits.len(), 1);
        assert!(hits[0].log10_p_value.is_none());
    }

    #[test]
    fn look_ahead_bound_uses_the_best_scoring_base() {
        // A GC-rich background, as ArchR's own peak background is, and a motif whose
        // last two positions prefer G weakly. G is the most probable base there, but
        // because G is common in the background it is not the best-scoring one: A is.
        let bg = BackgroundProb([0.1, 0.4, 0.4, 0.1]);
        let motif = DNAMotif {
            id: "weak_tail".to_string(),
            name: None,
            family: None,
            probability: vec![
                [0.90, 0.04, 0.03, 0.03],
                [0.03, 0.90, 0.04, 0.03],
                [0.03, 0.04, 0.90, 0.03],
                [0.30, 0.10, 0.35, 0.25],
                [0.30, 0.10, 0.35, 0.25],
            ],
        };
        let scanner = motif.to_scanner(bg);
        let n = scanner.motif.size();
        let seq: &[u8] = b"ACGAAACGTTACGGGACGATACGCCGTTAGCATACGAT";

        // The score of the window at `start`, straight from the definition.
        let score_at = |start: usize| -> f64 {
            (0..n)
                .map(|i| {
                    let j = match seq[start + i] {
                        b'A' => 0,
                        b'C' => 1,
                        b'G' => 2,
                        b'T' => 3,
                        c => panic!("invalid nucleotide: {}", c as char),
                    };
                    (scanner.motif.probability[i][j] / scanner.background.0[j]).ln()
                })
                .sum()
        };

        // The look-ahead bound only prunes windows that cannot reach the threshold,
        // so the scan must find exactly the windows that score above it. With the
        // bound built from the most probable base instead of the best-scoring one it
        // is not an upper bound, and windows that do reach the threshold are lost.
        let mut found_any = false;
        for pvalue in [1e-1_f64, 1e-2, 1e-3] {
            let thres = scanner.cdf.prob_inverse(1.0 - pvalue);
            let expected: Vec<usize> = (0..=seq.len() - n)
                .filter(|&start| score_at(start) >= thres)
                .collect();
            let hits: Vec<usize> = scanner
                .find(seq, pvalue, false)
                .map(|hit| hit.position)
                .collect();
            assert_eq!(hits, expected, "p-value {}, threshold {}", pvalue, thres);
            for position in &hits {
                let hit = scanner
                    .find(&seq[*position..*position + n], pvalue, false)
                    .next()
                    .unwrap();
                assert!((hit.score - score_at(*position)).abs() < 1e-12);
            }
            found_any |= !expected.is_empty();
        }
        assert!(found_any, "the test sequence must contain at least one hit");
    }

    #[test]
    fn log10_upper_tail_prob_uses_cdf() {
        let cdf = ScoreCDF(vec![(0.0, 0.25), (1.0, 0.75), (2.0, 1.0)]);

        assert_eq!(cdf.log10_upper_tail_prob(-1.0), 0.0);
        assert_eq!(cdf.log10_upper_tail_prob(0.0), 0.0);
        assert!((cdf.log10_upper_tail_prob(1.0) - 0.75_f64.log10()).abs() < 1e-12);
        assert!((cdf.log10_upper_tail_prob(0.5) - 0.5_f64.log10()).abs() < 1e-12);
        assert!((cdf.log10_upper_tail_prob(2.0) - 0.25_f64.log10()).abs() < 1e-12);
        assert!((cdf.log10_upper_tail_prob(3.0) - 0.25_f64.log10()).abs() < 1e-12);
    }
}
