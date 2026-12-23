//! chromVAR's bias-corrected deviations (Schep et al. 2017) as ArchR computes
//! them (`addDeviationsMatrix`, `R/MatrixDeviations.R`, line 44, and
//! `src/chromVAR.cpp`), and the two ways ArchR chooses background peaks:
//! chromVAR's sampling (`getBackgroundPeaks`, called from `.computeBgdPeaks`,
//! line 916) and ArchR's own nearest neighbours (`.ArchRBdgPeaks`, line 1037).
//!
//! Random draws come from ChaCha8, keyed by this module's own expansion of the
//! seed, and every bin or peak draws from its own stream. A seed therefore
//! gives the same draws on every platform, with any number of threads and any
//! version of `rand`.

use anyhow::{anyhow, ensure, Result};
use kdtree::distance::squared_euclidean;
use kdtree::KdTree;
use rand_chacha::rand_core::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

/// Where chromVAR's sampling puts each peak.
#[derive(Debug, Clone)]
pub struct Bins {
    /// Each peak's (log10(count + 1), GC) after whitening.
    pub coords: Vec<[f64; 2]>,
    /// The grid on each whitened axis: `bin_size` evenly spaced points from
    /// the lowest value to the highest.
    pub grid: [Vec<f64>; 2],
    /// Each peak's nearest grid point, `i * bin_size + j` for the point
    /// `(grid[0][i], grid[1][j])`, as chromVAR numbers its bins.
    pub bin: Vec<usize>,
}

/// chromVAR's bins (`get_background_peaks_core`). Each peak's intensity is
/// log10(count + 1), as ArchR builds chromVAR's input with a column of ones
/// beside the counts (`.computeBgdPeaks`, line 969). Intensity and GC are
/// whitened with the Cholesky factor of their covariance, a grid of
/// `bin_size` x `bin_size` points spans the whitened values, and each peak
/// goes to its nearest grid point.
pub fn chromvar_bins(totals: &[f64], gc: &[f64], bin_size: usize) -> Result<Bins> {
    ensure!(
        totals.len() == gc.len(),
        "{} peak totals but {} GC values",
        totals.len(),
        gc.len()
    );
    ensure!(totals.len() >= 2, "chromVAR's method needs at least two peaks");
    ensure!(bin_size >= 2, "bin_size must be at least 2, not {}", bin_size);
    ensure!(
        totals.iter().all(|t| t.is_finite() && *t >= 0.0),
        "peak totals must be finite and non-negative"
    );
    ensure!(gc.iter().all(|g| g.is_finite()), "GC values must be finite");

    let intensity: Vec<f64> = totals.iter().map(|t| (t + 1.0).log10()).collect();
    let a = r_cov(&intensity, &intensity);
    let b = r_cov(&intensity, gc);
    let c = r_cov(gc, gc);
    // The upper Cholesky factor of [[a, b], [b, c]], as R's chol(), then
    // forwardsolve(t(U), x) for each peak.
    let u11 = a.sqrt();
    let u12 = b / u11;
    let rest = c - u12 * u12;
    // Below 1e-12 of GC's own variance, GC is a function of the counts as far
    // as doubles can tell, and the whitened GC would be rounding error.
    ensure!(
        a > 0.0 && c > 0.0 && rest > 1e-12 * c && rest.is_finite(),
        "the peaks' counts and GC are constant or collinear, so chromVAR's method \
         cannot whiten them; use method=\"archr\""
    );
    let u22 = rest.sqrt();
    let coords: Vec<[f64; 2]> = intensity
        .iter()
        .zip(gc)
        .map(|(&x1, &x2)| {
            let y1 = x1 / u11;
            [y1, (x2 - y1 * u12) / u22]
        })
        .collect();
    let grid = [
        axis_grid(coords.iter().map(|c| c[0]), bin_size),
        axis_grid(coords.iter().map(|c| c[1]), bin_size),
    ];
    let bin = coords
        .iter()
        .map(|c| nearest(&grid[0], c[0]) * bin_size + nearest(&grid[1], c[1]))
        .collect();
    Ok(Bins { coords, grid, bin })
}

/// chromVAR's background peaks: `n_iterations` draws for each peak, with
/// replacement, where a peak in bin `a` draws peak `k` with probability
/// proportional to N(d(a, bin(k)); 0, w) / (peaks in bin(k)), d being the
/// distance between grid points (`bg_sample_helper`). A peak can draw itself.
///
/// Returns peaks x `n_iterations` 0-based peak indices, row-major.
pub fn chromvar_background(
    totals: &[f64],
    gc: &[f64],
    n_iterations: usize,
    w: f64,
    bin_size: usize,
    seed: u64,
) -> Result<Vec<u32>> {
    ensure!(n_iterations > 0, "n_iterations must be positive");
    ensure!(w.is_finite() && w > 0.0, "w must be positive, not {}", w);
    ensure!(totals.len() < u32::MAX as usize, "too many peaks");
    let bins = chromvar_bins(totals, gc, bin_size)?;
    Ok(sample_bins(&bins, bin_size, n_iterations, w, seed))
}

/// The draws of [`chromvar_background`] from given bins. Drawing a bin with
/// probability proportional to N(d; 0, w), then a peak of it uniformly, gives
/// each peak chromVAR's probability, since a bin's weight is shared by its
/// peaks.
pub fn sample_bins(bins: &Bins, bin_size: usize, n_iterations: usize, w: f64, seed: u64) -> Vec<u32> {
    let n_peaks = bins.bin.len();
    let mut members: Vec<Vec<u32>> = vec![Vec::new(); bin_size * bin_size];
    for (peak, &b) in bins.bin.iter().enumerate() {
        members[b].push(peak as u32);
    }
    let occupied: Vec<usize> = (0..members.len()).filter(|&b| !members[b].is_empty()).collect();
    let drawn: Vec<(usize, Vec<u32>)> = occupied
        .par_iter()
        .map(|&source| {
            let (si, sj) = (source / bin_size, source % bin_size);
            let mut cumulative = Vec::with_capacity(occupied.len());
            let mut total = 0.0;
            for &target in &occupied {
                let d1 = bins.grid[0][si] - bins.grid[0][target / bin_size];
                let d2 = bins.grid[1][sj] - bins.grid[1][target % bin_size];
                // dnorm(euc_dist, 0, w) without its constant factor
                let z = (d1 * d1 + d2 * d2).sqrt() / w;
                total += (-0.5 * z * z).exp();
                cumulative.push(total);
            }
            let last = cumulative.partition_point(|&c| c < total);
            let mut rng = stream(seed, source as u64);
            let mut out = Vec::with_capacity(members[source].len() * n_iterations);
            for _ in &members[source] {
                for _ in 0..n_iterations {
                    let u = unit(&mut rng) * total;
                    let t = cumulative.partition_point(|&c| c <= u).min(last);
                    let pool = &members[occupied[t]];
                    out.push(pool[below(&mut rng, pool.len() as u64) as usize]);
                }
            }
            (source, out)
        })
        .collect();
    let mut background = vec![0u32; n_peaks * n_iterations];
    for (source, out) in drawn {
        for (r, &peak) in members[source].iter().enumerate() {
            let peak = peak as usize;
            background[peak * n_iterations..(peak + 1) * n_iterations]
                .copy_from_slice(&out[r * n_iterations..(r + 1) * n_iterations]);
        }
    }
    background
}

/// ArchR's background peaks (`.ArchRBdgPeaks`): each peak's count + 1, GC and
/// width become R's `trunc(rank(x))`, the numerator of ArchR's quantiles
/// (`.getQuantiles`, `R/HiddenUtils.R`, line 136), and each peak gets its
/// `n_iterations` nearest other peaks in that space, in a random order.
/// Neighbours at the same distance as the last one are chosen at random,
/// where ArchR keeps the ones its tree finds first. Ranks are whole numbers,
/// so distances, and ties, are exact.
///
/// Returns peaks x `n_iterations` 0-based peak indices, row-major.
pub fn archr_background(
    totals: &[f64],
    gc: &[f64],
    widths: &[f64],
    n_iterations: usize,
    seed: u64,
) -> Result<Vec<u32>> {
    let n = totals.len();
    ensure!(
        gc.len() == n && widths.len() == n,
        "{} peak totals, {} GC values and {} widths",
        n,
        gc.len(),
        widths.len()
    );
    ensure!(n_iterations > 0, "n_iterations must be positive");
    ensure!(
        n > n_iterations,
        "ArchR's method needs more peaks ({}) than n_iterations ({})",
        n,
        n_iterations
    );
    ensure!(n < u32::MAX as usize, "too many peaks");
    for (name, x) in [("peak totals", totals), ("GC values", gc), ("widths", widths)] {
        ensure!(x.iter().all(|v| v.is_finite()), "{} must be finite", name);
    }
    let shifted: Vec<f64> = totals.iter().map(|t| t + 1.0).collect();
    let ranks = [trunc_ranks(&shifted), trunc_ranks(gc), trunc_ranks(widths)];
    let points: Vec<[f64; 3]> = (0..n)
        .map(|i| [ranks[0][i] as f64, ranks[1][i] as f64, ranks[2][i] as f64])
        .collect();
    let mut tree = KdTree::with_capacity(3, 32);
    for (i, p) in points.iter().enumerate() {
        tree.add(*p, i).map_err(|e| anyhow!("k-d tree: {:?}", e))?;
    }
    let k = n_iterations;
    let rows: Vec<Vec<u32>> = (0..n)
        .into_par_iter()
        .map(|i| -> Result<Vec<u32>> {
            let point = &points[i][..];
            let near = tree
                .nearest(point, k + 1, &squared_euclidean)
                .map_err(|e| anyhow!("k-d tree: {:?}", e))?;
            // At most one of the k + 1 is the peak itself.
            let radius = near.iter().filter(|(_, j)| **j != i).nth(k - 1).unwrap().0;
            let mut closer = Vec::with_capacity(k);
            let mut tied = Vec::new();
            for (d, &j) in tree
                .within(point, radius, &squared_euclidean)
                .map_err(|e| anyhow!("k-d tree: {:?}", e))?
            {
                if j == i {
                    continue;
                } else if d < radius {
                    closer.push(j as u32);
                } else {
                    tied.push(j as u32);
                }
            }
            closer.sort_unstable();
            tied.sort_unstable();
            let mut rng = stream(seed, i as u64);
            let need = k - closer.len();
            for t in 0..need {
                let r = t + below(&mut rng, (tied.len() - t) as u64) as usize;
                tied.swap(t, r);
            }
            closer.extend_from_slice(&tied[..need]);
            // ArchR shuffles each row (line 1076).
            for t in (1..closer.len()).rev() {
                let r = below(&mut rng, t as u64 + 1) as usize;
                closer.swap(t, r);
            }
            Ok(closer)
        })
        .collect::<Result<_>>()?;
    Ok(rows.concat())
}

/// R's `trunc(rank(x))`: 1-based ranks with ties given their mean rank, then
/// truncated.
pub fn trunc_ranks(x: &[f64]) -> Vec<u64> {
    let mut order: Vec<usize> = (0..x.len()).collect();
    order.sort_by(|&a, &b| x[a].total_cmp(&x[b]));
    let mut ranks = vec![0u64; x.len()];
    let mut lo = 0;
    while lo < order.len() {
        let mut hi = lo;
        while hi + 1 < order.len() && x[order[hi + 1]] == x[order[lo]] {
            hi += 1;
        }
        // The mean of the 1-based ranks lo + 1 to hi + 1, truncated.
        let rank = ((lo + hi + 2) / 2) as u64;
        for &i in &order[lo..=hi] {
            ranks[i] = rank;
        }
        lo = hi + 1;
    }
    ranks
}

/// Deviations and z-scores of cells, one chunk at a time. Built once from the
/// peaks' motif matches, their background peaks and their expected shares of
/// the counts, then applied to chunks of the cells x peaks count matrix.
pub struct Deviations {
    n_peaks: usize,
    n_motifs: usize,
    n_iterations: usize,
    /// The motifs each peak matches (CSR, peaks x motifs, sorted).
    motif_ptr: Vec<usize>,
    motif_idx: Vec<u32>,
    /// Background peaks, peaks x iterations, row-major.
    background: Vec<u32>,
    /// For each peak q, the (peak, iteration) pairs it stands in for.
    inverse_ptr: Vec<usize>,
    inverse: Vec<(u32, u32)>,
    /// Each motif's share of the expected counts, and each background set's,
    /// as `iteration * n_motifs + motif`.
    expected: Vec<f64>,
    expected_background: Vec<f64>,
}

impl Deviations {
    /// `motif_ptr` and `motif_idx` hold the peaks x motifs matches as CSR;
    /// `background` the peaks x `n_iterations` background peaks, row-major and
    /// 0-based; `expectation` each peak's share of all counts.
    pub fn new(
        motif_ptr: &[usize],
        motif_idx: &[u32],
        n_motifs: usize,
        background: &[u32],
        n_iterations: usize,
        expectation: &[f64],
    ) -> Result<Self> {
        let n_peaks = expectation.len();
        ensure!(
            motif_ptr.len() == n_peaks + 1,
            "the matches cover {} peaks but the expectation {}",
            motif_ptr.len().saturating_sub(1),
            n_peaks
        );
        ensure!(
            motif_ptr[0] == 0 && motif_ptr.windows(2).all(|w| w[0] <= w[1])
                && motif_ptr[n_peaks] == motif_idx.len(),
            "the matches' index pointer is not valid"
        );
        ensure!(
            motif_idx.iter().all(|&m| (m as usize) < n_motifs),
            "a match names a motif beyond the {} motifs",
            n_motifs
        );
        ensure!(n_iterations >= 2, "the background needs at least two iterations");
        ensure!(
            background.len() == n_peaks * n_iterations,
            "the background holds {} values, not peaks x iterations = {}",
            background.len(),
            n_peaks * n_iterations
        );
        ensure!(
            background.iter().all(|&q| (q as usize) < n_peaks),
            "a background peak lies beyond the {} peaks",
            n_peaks
        );
        ensure!(
            expectation.iter().all(|e| e.is_finite() && *e >= 0.0),
            "the expectation must be finite and non-negative"
        );

        // Sorted, unique motifs per peak.
        let mut ptr = Vec::with_capacity(n_peaks + 1);
        let mut idx = Vec::with_capacity(motif_idx.len());
        ptr.push(0);
        for p in 0..n_peaks {
            let mut row = motif_idx[motif_ptr[p]..motif_ptr[p + 1]].to_vec();
            row.sort_unstable();
            row.dedup();
            idx.extend(row);
            ptr.push(idx.len());
        }

        let mut inverse_ptr = vec![0usize; n_peaks + 1];
        for &q in background {
            inverse_ptr[q as usize + 1] += 1;
        }
        for q in 0..n_peaks {
            inverse_ptr[q + 1] += inverse_ptr[q];
        }
        let mut fill = inverse_ptr.clone();
        let mut inverse = vec![(0u32, 0u32); background.len()];
        for p in 0..n_peaks {
            for j in 0..n_iterations {
                let q = background[p * n_iterations + j] as usize;
                inverse[fill[q]] = (p as u32, j as u32);
                fill[q] += 1;
            }
        }

        let mut expected = vec![0.0; n_motifs];
        let mut expected_background = vec![0.0; n_motifs * n_iterations];
        for p in 0..n_peaks {
            let motifs = &idx[ptr[p]..ptr[p + 1]];
            for &m in motifs {
                expected[m as usize] += expectation[p];
            }
            for j in 0..n_iterations {
                let e = expectation[background[p * n_iterations + j] as usize];
                let row = &mut expected_background[j * n_motifs..(j + 1) * n_motifs];
                for &m in motifs {
                    row[m as usize] += e;
                }
            }
        }
        Ok(Self {
            n_peaks,
            n_motifs,
            n_iterations,
            motif_ptr: ptr,
            motif_idx: idx,
            background: background.to_vec(),
            inverse_ptr,
            inverse,
            expected,
            expected_background,
        })
    }

    pub fn n_motifs(&self) -> usize {
        self.n_motifs
    }

    /// The number of peaks each motif matches.
    pub fn n_peaks_per_motif(&self) -> Vec<usize> {
        let mut n = vec![0; self.n_motifs];
        for &m in &self.motif_idx {
            n[m as usize] += 1;
        }
        n
    }

    /// chromVAR's `fractionBackgroundOverlap`: for each motif, the share of its
    /// peaks' background draws that are themselves peaks of the motif, over all
    /// iterations. NaN for a motif without peaks.
    pub fn background_overlap(&self) -> Vec<f64> {
        let (m, k) = (self.n_motifs, self.n_iterations);
        let counts = (0..self.n_peaks)
            .into_par_iter()
            .fold(
                || vec![0u64; m],
                |mut acc, p| {
                    let own = self.motifs(p);
                    if !own.is_empty() {
                        for j in 0..k {
                            let other = self.motifs(self.background[p * k + j] as usize);
                            let (mut a, mut b) = (0, 0);
                            while a < own.len() && b < other.len() {
                                if own[a] == other[b] {
                                    acc[own[a] as usize] += 1;
                                    a += 1;
                                    b += 1;
                                } else if own[a] < other[b] {
                                    a += 1;
                                } else {
                                    b += 1;
                                }
                            }
                        }
                    }
                    acc
                },
            )
            .reduce(
                || vec![0u64; m],
                |mut a, b| {
                    a.iter_mut().zip(b).for_each(|(x, y)| *x += y);
                    a
                },
            );
        counts
            .iter()
            .zip(self.n_peaks_per_motif())
            .map(|(&c, n)| if n == 0 { f64::NAN } else { c as f64 / (n * k) as f64 })
            .collect()
    }

    fn motifs(&self, peak: usize) -> &[u32] {
        &self.motif_idx[self.motif_ptr[peak]..self.motif_ptr[peak + 1]]
    }

    /// The z-scores and bias-corrected deviations of the cells of a CSR chunk
    /// of the cells x peaks count matrix, each as cells x motifs, row-major.
    ///
    /// For a cell with N counts in peaks and a motif matching peak set P:
    /// expected = N x the sum of the expectation over P, deviation =
    /// (observed - expected) / expected, the same for each background set,
    /// corrected deviation = deviation - mean(background deviations) and
    /// z = corrected / sd(background deviations), sd over k - 1. Both are NaN
    /// where expected < 1 (chromVAR's threshold), and where the background
    /// deviations are all equal, where z would be infinite.
    pub fn compute(&self, indptr: &[i64], indices: &[i64], data: &[f64]) -> Result<(Vec<f32>, Vec<f32>)> {
        ensure!(!indptr.is_empty(), "the chunk's index pointer is empty");
        let n_cells = indptr.len() - 1;
        ensure!(
            indptr[0] == 0 && indptr.windows(2).all(|w| w[0] <= w[1])
                && indptr[n_cells] as usize == indices.len()
                && indices.len() == data.len(),
            "the chunk is not a valid CSR matrix"
        );
        ensure!(
            indices.iter().all(|&q| q >= 0 && (q as usize) < self.n_peaks),
            "the chunk has a column beyond the {} peaks",
            self.n_peaks
        );
        ensure!(
            data.iter().all(|v| v.is_finite() && *v >= 0.0),
            "counts must be finite and non-negative"
        );
        let (m, k) = (self.n_motifs, self.n_iterations);
        let mut z = vec![0f32; n_cells * m];
        let mut dev = vec![0f32; n_cells * m];
        if m == 0 {
            return Ok((z, dev));
        }
        z.par_chunks_mut(m)
            .zip(dev.par_chunks_mut(m))
            .enumerate()
            .for_each_init(
                || (vec![0f64; m], vec![0f64; k * m], vec![0f64; k]),
                |(observed, sampled, deviations), (cell, (z_row, dev_row))| {
                    observed.fill(0.0);
                    sampled.fill(0.0);
                    let mut total = 0.0;
                    for e in indptr[cell] as usize..indptr[cell + 1] as usize {
                        let (q, count) = (indices[e] as usize, data[e]);
                        if count == 0.0 {
                            continue;
                        }
                        total += count;
                        for &motif in self.motifs(q) {
                            observed[motif as usize] += count;
                        }
                        for &(p, j) in &self.inverse[self.inverse_ptr[q]..self.inverse_ptr[q + 1]] {
                            let row = &mut sampled[j as usize * m..(j as usize + 1) * m];
                            for &motif in self.motifs(p as usize) {
                                row[motif as usize] += count;
                            }
                        }
                    }
                    for motif in 0..m {
                        let (zv, dv) = self.score(motif, observed[motif], sampled, total, deviations);
                        z_row[motif] = zv as f32;
                        dev_row[motif] = dv as f32;
                    }
                },
            );
        Ok((z, dev))
    }

    fn score(&self, motif: usize, observed: f64, sampled: &[f64], total: f64, deviations: &mut [f64]) -> (f64, f64) {
        let (m, k) = (self.n_motifs, self.n_iterations);
        let expected = self.expected[motif] * total;
        if !(expected >= 1.0) {
            return (f64::NAN, f64::NAN);
        }
        let deviation = (observed - expected) / expected;
        let mut sum = 0.0;
        for j in 0..k {
            let e = self.expected_background[j * m + motif] * total;
            deviations[j] = (sampled[j * m + motif] - e) / e;
            sum += deviations[j];
        }
        let mean = sum / k as f64;
        let squares: f64 = deviations.iter().map(|d| (d - mean) * (d - mean)).sum();
        let sd = (squares / (k - 1) as f64).sqrt();
        if !(sd > 0.0) || !sd.is_finite() {
            return (f64::NAN, f64::NAN);
        }
        let corrected = deviation - mean;
        (corrected / sd, corrected)
    }
}

/// R's mean (`cov.c`): the sum over n, corrected by the mean residual. The sums
/// are compensated, standing in for R's long double.
fn r_mean(x: &[f64]) -> f64 {
    let n = x.len() as f64;
    let mean = compensated_sum(x.iter().copied()) / n;
    if mean.is_finite() {
        mean + compensated_sum(x.iter().map(|v| v - mean)) / n
    } else {
        mean
    }
}

/// R's `cov` of two columns, with n - 1 in the denominator.
fn r_cov(x: &[f64], y: &[f64]) -> f64 {
    let (mx, my) = (r_mean(x), r_mean(y));
    compensated_sum(x.iter().zip(y).map(|(a, b)| (a - mx) * (b - my))) / (x.len() as f64 - 1.0)
}

/// Neumaier's compensated sum.
fn compensated_sum(values: impl Iterator<Item = f64>) -> f64 {
    let (mut sum, mut compensation) = (0.0f64, 0.0f64);
    for v in values {
        let t = sum + v;
        compensation += if sum.abs() >= v.abs() { (sum - t) + v } else { (v - t) + sum };
        sum = t;
    }
    sum + compensation
}

/// R's `seq(lo, hi, length.out = n)` over the values' range.
fn axis_grid(values: impl Iterator<Item = f64>, n: usize) -> Vec<f64> {
    let (lo, hi) = values.fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), v| (l.min(v), h.max(v)));
    if lo == hi {
        return vec![lo; n];
    }
    let by = (hi - lo) / (n - 1) as f64;
    (0..n).map(|i| if i == n - 1 { hi } else { lo + i as f64 * by }).collect()
}

/// The index of the grid point nearest to x, the lower one on a tie.
fn nearest(grid: &[f64], x: f64) -> usize {
    let above = grid.partition_point(|&g| g < x).min(grid.len() - 1);
    if above > 0 && (x - grid[above - 1]).abs() <= (grid[above] - x).abs() {
        above - 1
    } else {
        above
    }
}

/// A ChaCha8 generator for one bin or peak: the key expands the seed with
/// SplitMix64, and the stream is the bin's or peak's number.
fn stream(seed: u64, id: u64) -> ChaCha8Rng {
    let mut state = seed;
    let mut key = [0u8; 32];
    for chunk in key.chunks_mut(8) {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        chunk.copy_from_slice(&(z ^ (z >> 31)).to_le_bytes());
    }
    let mut rng = ChaCha8Rng::from_seed(key);
    rng.set_stream(id);
    rng
}

/// A uniform draw from [0, 1) with 53 random bits.
fn unit(rng: &mut ChaCha8Rng) -> f64 {
    (rng.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
}

/// A uniform draw from 0..n, n > 0, without bias (Lemire 2019).
fn below(rng: &mut ChaCha8Rng, n: u64) -> u64 {
    let mut m = rng.next_u64() as u128 * n as u128;
    if (m as u64) < n {
        let threshold = n.wrapping_neg() % n;
        while (m as u64) < threshold {
            m = rng.next_u64() as u128 * n as u128;
        }
    }
    (m >> 64) as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    // Expected values from R 4.5.3 and chromVAR 1.32.0, printed with "%.17g":
    // chromVAR's get_background_peaks_core on these totals and GC with bs = 5.
    const TOTALS: [f64; 8] = [0.0, 3.0, 10.0, 7.0, 120.0, 45.0, 2.0, 9.0];
    const GC: [f64; 8] = [0.41, 0.55, 0.62, 0.38, 0.71, 0.49, 0.44, 0.58];

    #[test]
    fn test_bins_match_chromvar() {
        let bins = chromvar_bins(&TOTALS, &GC, 5).unwrap();
        let t1 = [
            0.0, 0.9124100293013957, 1.5782100522635154, 1.3686150439520934, 3.1564201045270308,
            2.5198766630870271, 0.7230678408623018, 1.515480255196654,
        ];
        let t2 = [
            4.8166643138600627, 5.6630326292776418, 5.9028240140553478, 3.2667059691171256,
            5.5792283053159784, 3.5516435496628551, 4.5364286695904497, 5.487793261070216,
        ];
        for i in 0..8 {
            assert!((bins.coords[i][0] - t1[i]).abs() < 1e-14, "{i}: {}", bins.coords[i][0]);
            assert!((bins.coords[i][1] - t2[i]).abs() < 1e-14, "{i}: {}", bins.coords[i][1]);
        }
        let grid2 = [
            3.2667059691171256, 3.9257354803516811, 4.584764991586237, 5.2437945028207924,
            5.9028240140553478,
        ];
        for (a, b) in bins.grid[1].iter().zip(grid2) {
            assert!((a - b).abs() < 1e-14);
        }
        assert_eq!(bins.bin, vec![2, 9, 14, 10, 24, 15, 7, 13]);
    }

    #[test]
    fn test_trunc_ranks_match_r() {
        // trunc(rank(c(3, 1, 3, 2, 3, 0.5, 2)))
        assert_eq!(trunc_ranks(&[3.0, 1.0, 3.0, 2.0, 3.0, 0.5, 2.0]), vec![6, 2, 6, 3, 6, 1, 3]);
    }

    #[test]
    fn test_collinear_input_is_refused() {
        let gc: Vec<f64> = TOTALS.iter().map(|t| (t + 1.0f64).log10() * 0.1 + 0.3).collect();
        let err = chromvar_bins(&TOTALS, &gc, 5).unwrap_err().to_string();
        assert!(err.contains("method=\"archr\""), "{err}");
    }

    #[test]
    fn test_draws_are_seeded_and_stay_near_with_a_narrow_kernel() {
        // With w = 1 the draws spread over the bins, so the seed shows.
        let a = chromvar_background(&TOTALS, &GC, 40, 1.0, 5, 7).unwrap();
        assert_eq!(a, chromvar_background(&TOTALS, &GC, 40, 1.0, 5, 7).unwrap());
        assert_ne!(a, chromvar_background(&TOTALS, &GC, 40, 1.0, 5, 8).unwrap());
        assert!((0..8).all(|p| a[p * 40..(p + 1) * 40].iter().any(|&q| q as usize != p)));
        // With w far below the grid spacing, a peak only draws from its own bin.
        let bins = chromvar_bins(&TOTALS, &GC, 5).unwrap();
        let narrow = chromvar_background(&TOTALS, &GC, 40, 1e-3, 5, 7).unwrap();
        for p in 0..8 {
            for &q in &narrow[p * 40..(p + 1) * 40] {
                assert_eq!(bins.bin[q as usize], bins.bin[p]);
            }
        }
    }

    #[test]
    fn test_archr_neighbours_exclude_self_and_take_the_nearest() {
        let totals: Vec<f64> = (0..40).map(|i| ((i * 7) % 13) as f64).collect();
        let gc: Vec<f64> = (0..40).map(|i| ((i * 11) % 17) as f64 / 17.0).collect();
        let widths = vec![500.0; 40];
        let bg = archr_background(&totals, &gc, &widths, 5, 3).unwrap();
        assert_eq!(bg, archr_background(&totals, &gc, &widths, 5, 3).unwrap());
        let ranks = [trunc_ranks(&totals.iter().map(|t| t + 1.0).collect::<Vec<_>>()), trunc_ranks(&gc)];
        let dist = |a: usize, b: usize| {
            (0..2).map(|d| (ranks[d][a] as i64 - ranks[d][b] as i64).pow(2)).sum::<i64>()
        };
        for p in 0..40 {
            let row = &bg[p * 5..(p + 1) * 5];
            assert!(row.iter().all(|&q| q as usize != p));
            let mut chosen: Vec<i64> = row.iter().map(|&q| dist(p, q as usize)).collect();
            let mut all: Vec<i64> = (0..40).filter(|&q| q != p).map(|q| dist(p, q)).collect();
            chosen.sort_unstable();
            all.sort_unstable();
            assert_eq!(chosen, all[..5].to_vec(), "peak {p}");
        }
    }

    #[test]
    fn test_deviations_match_a_direct_computation() {
        // 6 peaks, 2 motifs, 3 iterations, 2 cells.
        let matches = vec![vec![0u32], vec![0, 1], vec![1], vec![], vec![0], vec![1]];
        let mut ptr = vec![0usize];
        let mut idx = vec![];
        for m in &matches {
            idx.extend(m);
            ptr.push(idx.len());
        }
        let bg: Vec<u32> = vec![1, 2, 3, 0, 2, 4, 5, 3, 1, 4, 0, 5, 3, 4, 0, 2, 1, 3];
        let counts = [[5.0, 0.0, 3.0, 1.0, 2.0, 4.0], [1.0, 2.0, 0.0, 0.0, 6.0, 1.0]];
        let totals: Vec<f64> = (0..6).map(|p| counts[0][p] + counts[1][p]).collect();
        let sum: f64 = totals.iter().sum();
        let e: Vec<f64> = totals.iter().map(|t| t / sum).collect();
        let dev = Deviations::new(&ptr, &idx, 2, &bg, 3, &e).unwrap();

        let mut indptr = vec![0i64];
        let (mut indices, mut data) = (vec![], vec![]);
        for row in &counts {
            for (p, &c) in row.iter().enumerate() {
                if c > 0.0 {
                    indices.push(p as i64);
                    data.push(c);
                }
            }
            indptr.push(indices.len() as i64);
        }
        let (z, d) = dev.compute(&indptr, &indices, &data).unwrap();
        for cell in 0..2 {
            let n: f64 = counts[cell].iter().sum();
            for motif in 0..2 {
                let peaks: Vec<usize> = (0..6).filter(|&p| matches[p].contains(&(motif as u32))).collect();
                let obs: f64 = peaks.iter().map(|&p| counts[cell][p]).sum();
                let exp: f64 = peaks.iter().map(|&p| e[p]).sum::<f64>() * n;
                let base = (obs - exp) / exp;
                let devs: Vec<f64> = (0..3)
                    .map(|j| {
                        let o: f64 = peaks.iter().map(|&p| counts[cell][bg[p * 3 + j] as usize]).sum();
                        let x: f64 = peaks.iter().map(|&p| e[bg[p * 3 + j] as usize]).sum::<f64>() * n;
                        (o - x) / x
                    })
                    .collect();
                let mean = devs.iter().sum::<f64>() / 3.0;
                let sd = (devs.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / 2.0).sqrt();
                let (zv, dv) = (z[cell * 2 + motif] as f64, d[cell * 2 + motif] as f64);
                assert!((dv - (base - mean)).abs() < 1e-6, "{cell} {motif}: {dv}");
                assert!((zv - (base - mean) / sd).abs() < 1e-5, "{cell} {motif}: {zv}");
            }
        }
        // Peak 1 is in both motifs' sets; peak 3 in none.
        assert_eq!(dev.n_peaks_per_motif(), vec![3, 3]);
        let overlap = dev.background_overlap();
        // Motif 0 = {0, 1, 4}, whose draws are 1,2,3 | 0,2,4 | 3,4,0: 1 + 2 + 2 of 9.
        assert!((overlap[0] - 5.0 / 9.0).abs() < 1e-15);
    }

    #[test]
    fn test_low_expectation_and_flat_background_are_missing() {
        // One motif on peak 0, background always peak 1: every background
        // deviation is the same, so z would be infinite.
        let ptr = vec![0usize, 1, 1];
        let idx = vec![0u32];
        let bg = vec![1u32, 1, 1, 1];
        let e = vec![0.5, 0.5];
        let dev = Deviations::new(&ptr, &idx, 1, &bg, 2, &e).unwrap();
        let (z, d) = dev.compute(&[0, 2, 3], &[0, 1, 0], &[3.0, 1.0, 1.0]).unwrap();
        assert!(z[0].is_nan() && d[0].is_nan());
        // The second cell has 1 count, so expected = 0.5 < 1.
        assert!(z[1].is_nan() && d[1].is_nan());
    }
}
