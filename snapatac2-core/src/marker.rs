//! Two-sample tests of every feature between a group's cells and a background,
//! the tests of ArchR's `getMarkerFeatures` (`R/MarkerFeatures.R`, lines
//! 465-587), with two of its errors corrected: the t-test reports each set's
//! own variance, and Fisher's exact test replaces its binomial test.

use crate::utils::CsrMatrix;
use rayon::prelude::*;
use statrs::distribution::{ContinuousCDF, StudentsT};
use statrs::function::factorial::ln_binomial;
use std::str::FromStr;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MarkerTest {
    /// Mann-Whitney U, normal approximation with tie and continuity
    /// correction, as R's `wilcox.test(exact = FALSE)` and presto give it.
    Wilcoxon,
    /// Student's t-test with a pooled variance.
    TTest,
    /// Fisher's exact test, two-sided, of accessible or not by group or
    /// background.
    Fisher,
}

impl FromStr for MarkerTest {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "wilcoxon" => Ok(MarkerTest::Wilcoxon),
            "ttest" => Ok(MarkerTest::TTest),
            "fisher" => Ok(MarkerTest::Fisher),
            _ => Err(format!(
                "unknown test '{}': expected 'wilcoxon', 'ttest' or 'fisher'",
                s
            )),
        }
    }
}

/// The statistics of each feature, in the order of the matrix's rows. `auc`
/// is filled for the Wilcoxon test only, `var` and `var_bg` for the t-test
/// only; the others are empty.
#[derive(Debug, Default)]
pub struct MarkerStats {
    pub log2fc: Vec<f64>,
    pub mean: Vec<f64>,
    pub mean_bg: Vec<f64>,
    pub pvalue: Vec<f64>,
    pub auc: Vec<f64>,
    pub var: Vec<f64>,
    pub var_bg: Vec<f64>,
}

#[derive(Debug, Clone, Copy)]
struct Row {
    log2fc: f64,
    mean: f64,
    mean_bg: f64,
    pvalue: f64,
    auc: f64,
    var: f64,
    var_bg: f64,
}

/// Test every feature of `mat`, features by cells, whose first `n_group` cells
/// are the group's and the rest its background.
///
/// The fold change is ArchR's, `log2((sum + 1) / (sum_bg + 1))` (line 479),
/// which compares sums because ArchR always tests as many background cells as
/// group cells. With Fisher's test each cell counts as accessible or not, so
/// the sums and means are of those.
pub fn marker_test(mat: &CsrMatrix<f64>, n_group: usize, test: MarkerTest) -> MarkerStats {
    let n_cells = mat.cols();
    assert!(n_group <= n_cells, "more group cells than cells");
    let n_bg = n_cells - n_group;
    let rows: Vec<Row> = (0..mat.rows())
        .into_par_iter()
        .map(|i| {
            let mut group = Vec::new();
            let mut background = Vec::new();
            if let Some(row) = mat.outer_view(i) {
                for (cell, &value) in row.iter() {
                    if value != 0.0 {
                        if cell < n_group {
                            group.push(value);
                        } else {
                            background.push(value);
                        }
                    }
                }
            }
            test_feature(&group, &background, n_group, n_bg, test)
        })
        .collect();

    let mut stats = MarkerStats::default();
    for row in rows {
        stats.log2fc.push(row.log2fc);
        stats.mean.push(row.mean);
        stats.mean_bg.push(row.mean_bg);
        stats.pvalue.push(row.pvalue);
        match test {
            MarkerTest::Wilcoxon => stats.auc.push(row.auc),
            MarkerTest::TTest => {
                stats.var.push(row.var);
                stats.var_bg.push(row.var_bg);
            }
            MarkerTest::Fisher => {}
        }
    }
    stats
}

/// One feature, from the non-zero values of the group and of the background.
fn test_feature(group: &[f64], background: &[f64], n1: usize, n2: usize, test: MarkerTest) -> Row {
    let mut row = Row {
        log2fc: f64::NAN,
        mean: f64::NAN,
        mean_bg: f64::NAN,
        pvalue: f64::NAN,
        auc: f64::NAN,
        var: f64::NAN,
        var_bg: f64::NAN,
    };
    // Fisher's test counts the cells with a positive value, as ArchR's
    // `binarize` sets `x[x > 0] <- 1` (line 387).
    let accessible = |values: &[f64]| values.iter().filter(|&&v| v > 0.0).count();
    let (sum, sum_bg) = match test {
        MarkerTest::Fisher => (accessible(group) as f64, accessible(background) as f64),
        _ => (group.iter().sum::<f64>(), background.iter().sum::<f64>()),
    };
    row.log2fc = ((sum + 1.0) / (sum_bg + 1.0)).log2();
    row.mean = sum / n1 as f64;
    row.mean_bg = sum_bg / n2 as f64;
    if n1 == 0 || n2 == 0 {
        return row;
    }
    match test {
        MarkerTest::Wilcoxon => {
            let (pvalue, auc) = wilcoxon(group, background, n1, n2);
            row.pvalue = pvalue;
            row.auc = auc;
        }
        MarkerTest::TTest => {
            row.var = variance(group, row.mean, n1);
            row.var_bg = variance(background, row.mean_bg, n2);
            row.pvalue = ttest(row.mean, row.mean_bg, row.var, row.var_bg, n1, n2);
        }
        MarkerTest::Fisher => {
            row.pvalue = fisher(sum as usize, n1, sum_bg as usize, n2);
        }
    }
    row
}

/// Sample variance of `n` values whose non-zero ones are `values`, summed as
/// ArchR's `computeSparseRowVariances` does: the squared deviations of the
/// non-zero values, plus `mean^2` for every zero.
fn variance(values: &[f64], mean: f64, n: usize) -> f64 {
    let deviations: f64 = values.iter().map(|x| (x - mean) * (x - mean)).sum();
    let zeros = (n - values.len()) as f64;
    (deviations + zeros * mean * mean) / (n as f64 - 1.0)
}

/// Two-sided p-value of Student's t-test with a pooled variance
/// (`.sparseMatTTest`, lines 498-539).
fn ttest(m1: f64, m2: f64, v1: f64, v2: f64, n1: usize, n2: usize) -> f64 {
    if n1 + n2 <= 2 {
        return f64::NAN;
    }
    let (n1, n2) = (n1 as f64, n2 as f64);
    let se = ((1.0 / n1 + 1.0 / n2) * ((n1 - 1.0) * v1 + (n2 - 1.0) * v2) / (n1 + n2 - 2.0)).sqrt();
    let t = (m1 - m2) / se;
    if t.is_nan() {
        f64::NAN
    } else if t.is_infinite() {
        0.0
    } else {
        let dist = StudentsT::new(0.0, 1.0, n1 + n2 - 2.0).unwrap();
        2.0 * dist.cdf(-t.abs())
    }
}

/// Two-sided p-value of the Mann-Whitney U test, and the area under the ROC
/// curve, `U / (n1 n2)`, of the group's values against the background's.
///
/// All values are ranked together, ties taking their average rank; the zeros
/// form one tied block. The p-value is the normal approximation with the tie
/// correction of the variance and a continuity correction of 0.5, which is R's
/// `wilcox.test(exact = FALSE, correct = TRUE)` and what ArchR's presto gives.
/// With every value tied the p-value is 1, as presto has it.
fn wilcoxon(group: &[f64], background: &[f64], n1: usize, n2: usize) -> (f64, f64) {
    let mut values: Vec<(f64, bool)> = group
        .iter()
        .map(|&v| (v, true))
        .chain(background.iter().map(|&v| (v, false)))
        .collect();
    values.sort_by(|a, b| a.0.total_cmp(&b.0));
    let n = (n1 + n2) as f64;
    let n_zero = n - values.len() as f64;
    let n_zero_group = (n1 - group.len()) as f64;
    let n_negative = values.iter().take_while(|v| v.0 < 0.0).count() as f64;

    // The zeros come after any negative value.
    let mut rank_sum = n_zero_group * (n_negative + (n_zero + 1.0) / 2.0);
    let mut ties = n_zero * n_zero * n_zero - n_zero;
    let mut i = 0;
    while i < values.len() {
        let mut j = i + 1;
        while j < values.len() && values[j].0 == values[i].0 {
            j += 1;
        }
        let below = i as f64 + if values[i].0 > 0.0 { n_zero } else { 0.0 };
        let t = (j - i) as f64;
        let in_group = values[i..j].iter().filter(|v| v.1).count() as f64;
        rank_sum += in_group * (below + (t + 1.0) / 2.0);
        ties += t * t * t - t;
        i = j;
    }

    let (n1, n2) = (n1 as f64, n2 as f64);
    let u = rank_sum - n1 * (n1 + 1.0) / 2.0;
    let auc = u / (n1 * n2);
    let mut z = u - n1 * n2 / 2.0;
    // R's sign(0) is 0, Rust's signum(0.0) is 1, so spell it out.
    if z > 0.0 {
        z -= 0.5;
    } else if z < 0.0 {
        z += 0.5;
    }
    let sigma = (n1 * n2 * (n * n * n - n - ties) / (12.0 * (n * n - n))).sqrt();
    // Every value tied, as for a feature with no count in any cell: there is
    // no evidence either way. R gives NaN; ArchR's presto gives 1, kept here.
    if !(sigma > 0.0) {
        return (1.0, auc);
    }
    let z = z / sigma;
    // statrs's erfc is off by 5e-11 here; libm's is R's to the last bit.
    (libm::erfc(z.abs() / std::f64::consts::SQRT_2), auc)
}

/// Two-sided p-value of Fisher's exact test of the table
/// `[[s1, n1 - s1], [s2, n2 - s2]]`, as R's `fisher.test` computes it: the
/// probability, given the margins, of every table no more likely than the
/// one observed, with a relative tolerance of 1e-7.
fn fisher(s1: usize, n1: usize, s2: usize, n2: usize) -> f64 {
    let n = n1 + n2;
    let k = s1 + s2;
    let lo = k.saturating_sub(n2);
    let hi = k.min(n1);
    let log_d: Vec<f64> = (lo..=hi)
        .map(|x| ln_binomial(k as u64, x as u64) + ln_binomial((n - k) as u64, (n1 - x) as u64))
        .collect();
    let max = log_d.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let d: Vec<f64> = log_d.iter().map(|x| (x - max).exp()).collect();
    let total: f64 = d.iter().sum();
    let observed = d[s1 - lo] * (1.0 + 1e-7);
    let p: f64 = d.iter().filter(|&&x| x <= observed).sum::<f64>() / total;
    p.min(1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Expected values from R 4.5.3, printed with options(digits = 17).

    #[test]
    fn test_fisher_matches_r() {
        // fisher.test(matrix(c(3, 1, 1, 3), 2))$p.value
        assert!((fisher(3, 4, 1, 4) - 0.4857142857142856).abs() < 1e-14);
        // fisher.test(matrix(c(10, 2, 3, 15), 2))$p.value
        assert!((fisher(10, 12, 3, 18) - 0.00053672411914343582).abs() < 1e-15);
        assert_eq!(fisher(0, 5, 0, 5), 1.0);
    }

    #[test]
    fn test_wilcoxon_of_tied_values_is_one() {
        assert_eq!(wilcoxon(&[], &[], 5, 5), (1.0, 0.5));
        assert_eq!(wilcoxon(&[2.0; 5], &[2.0; 5], 5, 5), (1.0, 0.5));
    }

    #[test]
    fn test_wilcoxon_and_ttest_match_r() {
        // Group c(1, 2, 0, 0, 5) against background c(0, 0, 0, 1, 0).
        // wilcox.test(..., exact = FALSE): W = 18.5, p = 0.19381570220352948
        let (p, auc) = wilcoxon(&[1.0, 2.0, 5.0], &[1.0], 5, 5);
        assert!((auc - 18.5 / 25.0).abs() < 1e-15);
        assert!((p - 0.19381570220352948).abs() < 1e-14, "{p}");
        // t.test(..., var.equal = TRUE)$p.value
        let (v1, v2) = (variance(&[1.0, 2.0, 5.0], 1.6, 5), variance(&[1.0], 0.2, 5));
        assert!((v1 - 4.3).abs() < 1e-12 && (v2 - 0.2).abs() < 1e-12);
        let p = ttest(1.6, 0.2, v1, v2, 5, 5);
        assert!((p - 0.1782559761205835).abs() < 1e-12, "{p}");
    }
}
