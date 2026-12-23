//! ArchR's peak co-accessibility (`addCoAccessibility`, `R/IntegrativeAnalysis.R`,
//! line 727) and peak-to-gene links (`addPeak2GeneLinks`, line 1054), with false
//! discovery rates from decoys matched on variability in place of ArchR's t-tests
//! (lines 875-877 and 1276-1278).
//!
//! Cells are pooled into groups: a seed cell and its k - 1 nearest cells, where
//! a group is kept only if it shares at most a set number of cells with every
//! group kept before it. Each feature's values (a peak's counts, or a gene's
//! counts scaled per cell) are summed per group, divided by the group's total,
//! multiplied by 10^4 and log2-transformed (lines 825-853 and 1228-1233), and
//! nearby features are correlated across the groups (lines 857 and 1273).
//!
//! How far correlations across groups spread by chance depends on how variable
//! the two features are. The features of the pairs are binned by their variance
//! across groups, each pair falls in the stratum of its two bins, and the decoys
//! of a stratum are all pairs on different chromosomes between a sample of each
//! of its bins. A pair's false discovery rate is the number of chance pairs
//! expected at least as correlated, summed over strata, over the number of pairs
//! at least as correlated (the target-decoy rule), made monotone.
//!
//! Random draws come from ChaCha8, keyed by this module's own expansion of the
//! seed. Stream 0 draws the seed cells, and streams 1 + bin and 65 + bin the
//! decoy samples, so a seed gives the same result on every platform and with
//! any number of threads.

use std::collections::HashMap;

use anyhow::{anyhow, bail, ensure, Result};
use ndarray::{linalg::general_mat_mul, Array2};
use rand_chacha::rand_core::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

/// ArchR's `scaleTo`: each group's counts are scaled to this total.
const SCALE_TO: f64 = 1e4;
/// The most variance bins on each side of a pair.
pub const MAX_BINS: usize = 20;
/// The features sampled from each bin for the first and the second side of
/// the decoys.
pub const FIRST_SAMPLE: usize = 300;
pub const SECOND_SAMPLE: usize = 3000;
/// The decoys every stratum holding pairs needs, or the bins are made fewer.
pub const MIN_DECOYS: u64 = 1000;
/// The bin of a feature that is in no pair, and the chromosome of a gene
/// without a TSS.
pub const NONE: u32 = u32::MAX;

/// `n_seeds` cells drawn at random from `n_cells`, in the order drawn: without
/// replacement when there are at least `n_seeds` cells and with replacement
/// otherwise, as ArchR's `sample` (line 780).
pub fn seed_cells(n_cells: usize, n_seeds: usize, seed: u64) -> Result<Vec<u32>> {
    ensure!(n_cells > 0, "there are no cells");
    ensure!(n_cells <= u32::MAX as usize, "more than {} cells", u32::MAX);
    let mut rng = stream(seed, 0);
    if n_cells >= n_seeds {
        let mut cells: Vec<u32> = (0..n_cells as u32).collect();
        for i in 0..n_seeds {
            let j = i + below(&mut rng, (n_cells - i) as u64) as usize;
            cells.swap(i, j);
        }
        cells.truncate(n_seeds);
        Ok(cells)
    } else {
        Ok((0..n_seeds).map(|_| below(&mut rng, n_cells as u64) as u32).collect())
    }
}

/// Each seed cell's `k` nearest cells by Euclidean distance, the seed itself
/// included (`.computeKNN`, `R/HiddenUtils.R:75`), as a seeds x `k` row-major
/// array. Each row runs from the nearest cell out; equal distances go by cell
/// number. `embedding` is cells x `n_dims`, row-major.
pub fn nearest_cells(embedding: &[f64], n_dims: usize, seeds: &[u32], k: usize) -> Result<Vec<u32>> {
    ensure!(n_dims > 0, "the embedding has no dimensions");
    ensure!(embedding.len() % n_dims == 0, "the embedding is not cells x {n_dims}");
    let n_cells = embedding.len() / n_dims;
    ensure!(n_cells <= u32::MAX as usize, "more than {} cells", u32::MAX);
    ensure!(
        k >= 1 && k <= n_cells,
        "k = {k} must lie between 1 and the number of cells ({n_cells})"
    );
    ensure!(
        embedding.iter().all(|v| v.is_finite()),
        "the embedding has missing or infinite values"
    );
    if let Some(&s) = seeds.iter().find(|&&s| s as usize >= n_cells) {
        bail!("seed cell {s} is beyond the {n_cells} cells");
    }
    let mut out = vec![0u32; seeds.len() * k];
    out.par_chunks_mut(k)
        .zip(seeds.par_iter())
        .for_each_init(Vec::new, |distances: &mut Vec<(f64, u32)>, (row, &seed)| {
            let query = &embedding[seed as usize * n_dims..(seed as usize + 1) * n_dims];
            distances.clear();
            distances.extend(embedding.chunks_exact(n_dims).enumerate().map(|(cell, x)| {
                let mut d = 0.0;
                for (a, b) in x.iter().zip(query) {
                    d += (a - b) * (a - b);
                }
                (d, cell as u32)
            }));
            let order = |a: &(f64, u32), b: &(f64, u32)| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1));
            if k < distances.len() {
                distances.select_nth_unstable_by(k - 1, order);
                distances.truncate(k);
            }
            distances.sort_unstable_by(order);
            for (o, &(_, cell)) in row.iter_mut().zip(distances.iter()) {
                *o = cell;
            }
        });
    Ok(out)
}

/// ArchR's filter on overlapping groups (`determineOverlapCpp`,
/// `src/KNN_Utils.cpp:6`): the first group is kept, and each later group is
/// kept unless it shares more than `max_shared` cells with a group kept before
/// it. `groups` is groups x `k`, row-major.
pub fn non_overlapping(groups: &[u32], k: usize, max_shared: usize) -> Result<Vec<bool>> {
    ensure!(k > 0 && groups.len() % k == 0, "the groups are not groups x {k}");
    let rows: Vec<Vec<u32>> = groups
        .chunks_exact(k)
        .map(|row| {
            let mut row = row.to_vec();
            row.sort_unstable();
            row.dedup();
            row
        })
        .collect();
    let mut kept: Vec<usize> = Vec::new();
    let mut keep = vec![false; rows.len()];
    for (i, row) in rows.iter().enumerate() {
        if kept.iter().all(|&j| shared(row, &rows[j]) <= max_shared) {
            keep[i] = true;
            kept.push(i);
        }
    }
    Ok(keep)
}

/// The number of values two sorted, duplicate-free lists share.
fn shared(a: &[u32], b: &[u32]) -> usize {
    let (mut i, mut j, mut n) = (0, 0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                n += 1;
                i += 1;
                j += 1;
            }
        }
    }
    n
}

/// What group sums accumulate in: float32 for counts, which it holds exactly
/// up to 2^24, and float64 for values scaled per cell, such as normalised
/// expression, so that their variances rank as in R.
pub trait GroupValue: Copy + Default + Send + Sync + std::ops::AddAssign + 'static {
    fn from_f64(v: f64) -> Self;
    fn to_f64(self) -> f64;
    /// The sums as the buffer of the float32 group matrix, when they are one.
    fn reuse(sums: Vec<Self>) -> std::result::Result<Vec<f32>, Vec<Self>>;
}

impl GroupValue for f32 {
    fn from_f64(v: f64) -> Self {
        v as f32
    }
    fn to_f64(self) -> f64 {
        self as f64
    }
    fn reuse(sums: Vec<Self>) -> std::result::Result<Vec<f32>, Vec<Self>> {
        Ok(sums)
    }
}

impl GroupValue for f64 {
    fn from_f64(v: f64) -> Self {
        v
    }
    fn to_f64(self) -> f64 {
        self
    }
    fn reuse(sums: Vec<Self>) -> std::result::Result<Vec<f32>, Vec<Self>> {
        Err(sums)
    }
}

/// Each group's sum of each feature's values, built from chunks of cells (rows
/// of a cells x features CSR matrix) that arrive in order. The sums are stored
/// feature by feature, `n_features` x groups, so no cells x features matrix is
/// ever held.
pub struct GroupSums<T: GroupValue = f32> {
    n_groups: usize,
    n_cells: usize,
    n_features: usize,
    /// The groups of each cell, as CSR over cells.
    cell_ptr: Vec<usize>,
    cell_groups: Vec<u32>,
    sums: Vec<T>,
    totals: Vec<f64>,
    next_row: usize,
}

impl<T: GroupValue> GroupSums<T> {
    /// `groups` is groups x `k`, row-major, listing each group's cells.
    pub fn new(groups: &[u32], k: usize, n_cells: usize, n_features: usize) -> Result<Self> {
        ensure!(k > 0 && groups.len() % k == 0, "the groups are not groups x {k}");
        let n_groups = groups.len() / k;
        ensure!(n_groups > 0, "there are no groups");
        ensure!(n_cells <= u32::MAX as usize, "more than {} cells", u32::MAX);
        let size = n_features
            .checked_mul(n_groups)
            .ok_or_else(|| anyhow!("{n_features} features x {n_groups} groups is too large"))?;
        let mut cell_ptr = vec![0usize; n_cells + 1];
        for row in groups.chunks_exact(k) {
            let mut sorted = row.to_vec();
            sorted.sort_unstable();
            ensure!(
                sorted.windows(2).all(|w| w[0] != w[1]),
                "a group lists the same cell twice"
            );
            for &cell in row {
                ensure!((cell as usize) < n_cells, "cell {cell} is beyond the {n_cells} cells");
                cell_ptr[cell as usize + 1] += 1;
            }
        }
        for c in 0..n_cells {
            cell_ptr[c + 1] += cell_ptr[c];
        }
        let mut fill = cell_ptr.clone();
        let mut cell_groups = vec![0u32; groups.len()];
        for (g, row) in groups.chunks_exact(k).enumerate() {
            for &cell in row {
                cell_groups[fill[cell as usize]] = g as u32;
                fill[cell as usize] += 1;
            }
        }
        Ok(Self {
            n_groups,
            n_cells,
            n_features,
            cell_ptr,
            cell_groups,
            sums: vec![T::default(); size],
            totals: vec![0f64; n_groups],
            next_row: 0,
        })
    }

    pub fn n_groups(&self) -> usize {
        self.n_groups
    }

    /// Add the rows `first_row..first_row + n`, given as a CSR chunk with `n`
    /// rows. Chunks must arrive in order and cover every cell once.
    pub fn add_rows(&mut self, first_row: usize, indptr: &[i64], indices: &[i64], data: &[f64]) -> Result<()> {
        ensure!(
            first_row == self.next_row,
            "chunks must arrive in order: expected row {}, got row {first_row}",
            self.next_row
        );
        ensure!(!indptr.is_empty(), "the chunk's index pointer is empty");
        let n_rows = indptr.len() - 1;
        ensure!(
            first_row + n_rows <= self.n_cells,
            "the chunk ends beyond the {} cells",
            self.n_cells
        );
        ensure!(
            indptr[0] == 0
                && indptr.windows(2).all(|w| w[0] <= w[1])
                && indptr[n_rows] as usize == indices.len()
                && indices.len() == data.len(),
            "the chunk is not a valid CSR matrix"
        );
        ensure!(
            indices.iter().all(|&p| p >= 0 && (p as usize) < self.n_features),
            "the chunk has a column beyond the {} features",
            self.n_features
        );
        ensure!(
            data.iter().all(|v| v.is_finite() && *v >= 0.0),
            "counts must be finite and non-negative"
        );

        // Transpose the rows of grouped cells to feature order, keeping cell
        // order within each feature, so every sum adds its cells in the same
        // order whatever the chunk size.
        let groups_of = |cell: usize| &self.cell_groups[self.cell_ptr[cell]..self.cell_ptr[cell + 1]];
        let mut col_ptr = vec![0usize; self.n_features + 1];
        for r in 0..n_rows {
            if groups_of(first_row + r).is_empty() {
                continue;
            }
            for e in indptr[r] as usize..indptr[r + 1] as usize {
                col_ptr[indices[e] as usize + 1] += 1;
            }
        }
        for p in 0..self.n_features {
            col_ptr[p + 1] += col_ptr[p];
        }
        let mut fill = col_ptr.clone();
        let mut entries = vec![(0u32, T::default()); col_ptr[self.n_features]];
        for r in 0..n_rows {
            let cell = first_row + r;
            let groups = groups_of(cell);
            if groups.is_empty() {
                continue;
            }
            let mut total = 0.0;
            for e in indptr[r] as usize..indptr[r + 1] as usize {
                let p = indices[e] as usize;
                entries[fill[p]] = (cell as u32, T::from_f64(data[e]));
                fill[p] += 1;
                total += data[e];
            }
            for &g in groups {
                self.totals[g as usize] += total;
            }
        }

        let n_groups = self.n_groups;
        let block = (self.n_features / (rayon::current_num_threads() * 16)).max(1);
        let (cell_ptr, cell_groups) = (&self.cell_ptr, &self.cell_groups);
        self.sums
            .par_chunks_mut(n_groups * block)
            .enumerate()
            .for_each(|(b, out)| {
                for (offset, row) in out.chunks_exact_mut(n_groups).enumerate() {
                    let p = b * block + offset;
                    for &(cell, value) in &entries[col_ptr[p]..col_ptr[p + 1]] {
                        let c = cell as usize;
                        for &g in &cell_groups[cell_ptr[c]..cell_ptr[c + 1]] {
                            row[g as usize] += value;
                        }
                    }
                }
            });
        self.next_row += n_rows;
        Ok(())
    }

    /// The normalised group matrix: each group's sums divided by its total,
    /// times 10^4, log2(x + 1) (lines 849-853 and 1228-1233), then centred and
    /// scaled to unit length for each feature.
    pub fn finish(self) -> Result<GroupMatrix> {
        ensure!(
            self.next_row == self.n_cells,
            "only {} of the {} cells were added",
            self.next_row,
            self.n_cells
        );
        if let Some(g) = self.totals.iter().position(|&t| !(t > 0.0)) {
            bail!("group {g} has no counts in any feature");
        }
        let n_groups = self.n_groups;
        let n_features = self.n_features;
        let totals = self.totals;
        let (mut values, sums) = match T::reuse(self.sums) {
            Ok(values) => (values, None),
            Err(sums) => (vec![0f32; sums.len()], Some(sums)),
        };
        let mut norms = vec![0f64; n_features];
        let mut variances = vec![0f64; n_features];
        values
            .par_chunks_mut(n_groups)
            .zip(norms.par_iter_mut())
            .zip(variances.par_iter_mut())
            .enumerate()
            .for_each_init(
                || vec![0f64; n_groups],
                |x, (p, ((row, norm), variance))| {
                    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
                    for g in 0..n_groups {
                        let sum = match &sums {
                            Some(sums) => sums[p * n_groups + g].to_f64(),
                            None => row[g] as f64,
                        };
                        let v = (sum / totals[g] * SCALE_TO + 1.0).log2();
                        x[g] = v;
                        lo = lo.min(v);
                        hi = hi.max(v);
                    }
                    if lo == hi {
                        // Constant across groups: its correlations are undefined
                        // and ArchR drops them (line 873).
                        row.fill(0.0);
                        *norm = 0.0;
                        *variance = 0.0;
                        return;
                    }
                    let mean = x.iter().sum::<f64>() / n_groups as f64;
                    let mut squares = 0.0;
                    for v in x.iter_mut() {
                        *v -= mean;
                        squares += *v * *v;
                    }
                    // matrixStats::rowVars, as ArchR's variance quantiles take it
                    // (lines 1274-1275).
                    *variance = squares / (n_groups - 1) as f64;
                    let scale = 1.0 / squares.sqrt();
                    let mut stored = 0.0;
                    for g in 0..n_groups {
                        let z = (x[g] * scale) as f32;
                        row[g] = z;
                        stored += z as f64 * z as f64;
                    }
                    *norm = stored.sqrt();
                },
            );
        Ok(GroupMatrix { n_groups, values, norms, variances })
    }
}

/// The normalised features x groups matrix, each feature centred and scaled to
/// unit length and stored as float32.
pub struct GroupMatrix {
    n_groups: usize,
    values: Vec<f32>,
    /// The length of each stored row, 0 for a feature that is constant across
    /// groups.
    norms: Vec<f64>,
    /// Each feature's variance across groups (log2 values, n - 1 denominator).
    variances: Vec<f64>,
}

/// Pairs of peaks on the same chromosome with their correlation.
pub struct Pairs {
    pub peak1: Vec<u32>,
    pub peak2: Vec<u32>,
    pub distance: Vec<u64>,
    pub correlation: Vec<f64>,
}

/// Pairs of a gene and a peak with their correlation.
pub struct GenePairs {
    pub gene: Vec<u32>,
    pub peak: Vec<u32>,
    pub distance: Vec<u64>,
    pub correlation: Vec<f64>,
}

/// Pearson's correlation of row `a` of `x` and row `b` of `y` across groups,
/// NaN if either is constant.
fn correlate(x: &GroupMatrix, a: usize, y: &GroupMatrix, b: usize) -> f64 {
    let (na, nb) = (x.norms[a], y.norms[b]);
    if na == 0.0 || nb == 0.0 {
        return f64::NAN;
    }
    let g = x.n_groups;
    let u = &x.values[a * g..(a + 1) * g];
    let v = &y.values[b * g..(b + 1) * g];
    let mut acc = [0f64; 4];
    let mut us = u.chunks_exact(4);
    let mut vs = v.chunks_exact(4);
    for (p, q) in (&mut us).zip(&mut vs) {
        for t in 0..4 {
            acc[t] += p[t] as f64 * q[t] as f64;
        }
    }
    let mut dot = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    for (p, q) in us.remainder().iter().zip(vs.remainder()) {
        dot += *p as f64 * *q as f64;
    }
    (dot / (na * nb)).clamp(-1.0, 1.0)
}

impl GroupMatrix {
    pub fn n_groups(&self) -> usize {
        self.n_groups
    }

    pub fn n_features(&self) -> usize {
        self.norms.len()
    }

    /// Whether a feature is constant across groups, so that it has no
    /// correlations.
    pub fn is_constant(&self, feature: usize) -> bool {
        self.norms[feature] == 0.0
    }

    /// Each feature's variance across groups, 0 where it is constant.
    pub fn variances(&self) -> &[f64] {
        &self.variances
    }

    /// Pearson's correlation of two features across groups, NaN if either is
    /// constant.
    pub fn correlation(&self, a: usize, b: usize) -> f64 {
        correlate(self, a, self, b)
    }

    /// Pearson's correlation of feature `a` with feature `b` of another group
    /// matrix over the same groups, NaN if either is constant.
    pub fn correlation_with(&self, a: usize, other: &GroupMatrix, b: usize) -> f64 {
        correlate(self, a, other, b)
    }

    /// Every pair of peaks on the same chromosome whose centres are at most
    /// `max_distance` apart (lines 811-816), each listed once with the peak
    /// whose centre comes first as `peak1`, ordered by chromosome code and then
    /// by the two centres. Peaks constant across groups are left out (line 873).
    /// `chrom` holds each peak's chromosome code and `centre` its centre.
    pub fn pairs(&self, chrom: &[u32], centre: &[i64], max_distance: u64) -> Result<Pairs> {
        let n_peaks = self.n_features();
        ensure!(
            chrom.len() == n_peaks && centre.len() == n_peaks,
            "need a chromosome and a centre for each of the {n_peaks} peaks"
        );
        ensure!(n_peaks <= u32::MAX as usize, "more than {} peaks", u32::MAX);

        // Peaks that vary across groups, by chromosome and centre.
        let mut order: Vec<u32> = (0..n_peaks as u32).filter(|&p| !self.is_constant(p as usize)).collect();
        order.sort_unstable_by_key(|&p| (chrom[p as usize], centre[p as usize], p));
        let n_valid = order.len();
        // The end of the block of `order` that holds each position's chromosome.
        let mut block_end = vec![0usize; n_valid];
        let mut lo = 0;
        while lo < n_valid {
            let c = chrom[order[lo] as usize];
            let hi = lo + order[lo..].partition_point(|&p| chrom[p as usize] == c);
            block_end[lo..hi].fill(hi);
            lo = hi;
        }

        // Each peak pairs with the later peaks of its chromosome up to
        // `max_distance` away; count them first, so that every pair is written
        // straight into its place in the output.
        let ends: Vec<usize> = (0..n_valid)
            .into_par_iter()
            .map(|a| {
                let c = centre[order[a] as usize];
                a + 1 + order[a + 1..block_end[a]].partition_point(|&q| ((centre[q as usize] - c) as u64) <= max_distance)
            })
            .collect();
        let chunk = 1024;
        let n_chunks = n_valid.div_ceil(chunk);
        let lens: Vec<usize> = (0..n_chunks)
            .map(|part| (part * chunk..((part + 1) * chunk).min(n_valid)).map(|a| ends[a] - a - 1).sum())
            .collect();
        let total: usize = lens.iter().sum();
        let mut pairs = Pairs {
            peak1: vec![0; total],
            peak2: vec![0; total],
            distance: vec![0; total],
            correlation: vec![0.0; total],
        };
        let parts: Vec<_> = split_mut(&mut pairs.peak1, &lens)
            .into_iter()
            .zip(split_mut(&mut pairs.peak2, &lens))
            .zip(split_mut(&mut pairs.distance, &lens))
            .zip(split_mut(&mut pairs.correlation, &lens))
            .enumerate()
            .collect();
        parts.into_par_iter().for_each(|(part, (((peak1, peak2), distance), correlation))| {
            let mut i = 0;
            for a in part * chunk..((part + 1) * chunk).min(n_valid) {
                let p = order[a];
                for &q in &order[a + 1..ends[a]] {
                    peak1[i] = p;
                    peak2[i] = q;
                    distance[i] = (centre[q as usize] - centre[p as usize]) as u64;
                    correlation[i] = self.correlation(p as usize, q as usize);
                    i += 1;
                }
            }
        });
        Ok(pairs)
    }
}

/// Every pair of a gene and a peak on the same chromosome whose centre is at
/// most `max_distance` from the gene's TSS (lines 1259-1266), among the genes
/// and peaks that are kept and vary across groups, ordered by gene and then by
/// the peak's centre. A gene whose chromosome is [`NONE`] has no TSS and no
/// pairs. `peaks` and `genes` must share their groups.
pub fn gene_peak_pairs(
    peaks: &GroupMatrix,
    genes: &GroupMatrix,
    peak_chrom: &[u32],
    peak_centre: &[i64],
    peak_kept: &[bool],
    gene_chrom: &[u32],
    gene_tss: &[i64],
    gene_kept: &[bool],
    max_distance: u64,
) -> Result<GenePairs> {
    let (n_peaks, n_genes) = (peaks.n_features(), genes.n_features());
    ensure!(
        peaks.n_groups == genes.n_groups,
        "the peaks have {} groups and the genes {}",
        peaks.n_groups,
        genes.n_groups
    );
    ensure!(
        peak_chrom.len() == n_peaks && peak_centre.len() == n_peaks && peak_kept.len() == n_peaks,
        "need a chromosome, a centre and a flag for each of the {n_peaks} peaks"
    );
    ensure!(
        gene_chrom.len() == n_genes && gene_tss.len() == n_genes && gene_kept.len() == n_genes,
        "need a chromosome, a TSS and a flag for each of the {n_genes} genes"
    );
    ensure!(n_peaks <= u32::MAX as usize && n_genes <= u32::MAX as usize, "too many features");
    ensure!(max_distance <= i64::MAX as u64 / 2, "max_distance is too large");
    let reach = max_distance as i64;

    let mut order: Vec<u32> = (0..n_peaks as u32)
        .filter(|&p| peak_kept[p as usize] && !peaks.is_constant(p as usize))
        .collect();
    order.sort_unstable_by_key(|&p| (peak_chrom[p as usize], peak_centre[p as usize], p));
    let mut blocks: HashMap<u32, (usize, usize)> = HashMap::new();
    let mut lo = 0;
    while lo < order.len() {
        let c = peak_chrom[order[lo] as usize];
        let hi = lo + order[lo..].partition_point(|&p| peak_chrom[p as usize] == c);
        blocks.insert(c, (lo, hi));
        lo = hi;
    }
    let ranges: Vec<(usize, usize)> = (0..n_genes)
        .into_par_iter()
        .map(|g| {
            if !gene_kept[g] || genes.is_constant(g) || gene_chrom[g] == NONE {
                return (0, 0);
            }
            let Some(&(lo, hi)) = blocks.get(&gene_chrom[g]) else {
                return (0, 0);
            };
            let block = &order[lo..hi];
            let tss = gene_tss[g];
            let a = block.partition_point(|&p| peak_centre[p as usize] < tss - reach);
            let b = block.partition_point(|&p| peak_centre[p as usize] <= tss + reach);
            (lo + a, lo + b)
        })
        .collect();
    let chunk = 256;
    let lens: Vec<usize> = ranges
        .chunks(chunk)
        .map(|part| part.iter().map(|&(a, b)| b - a).sum())
        .collect();
    let total: usize = lens.iter().sum();
    let mut out = GenePairs {
        gene: vec![0; total],
        peak: vec![0; total],
        distance: vec![0; total],
        correlation: vec![0.0; total],
    };
    let parts: Vec<_> = split_mut(&mut out.gene, &lens)
        .into_iter()
        .zip(split_mut(&mut out.peak, &lens))
        .zip(split_mut(&mut out.distance, &lens))
        .zip(split_mut(&mut out.correlation, &lens))
        .enumerate()
        .collect();
    parts.into_par_iter().for_each(|(part, (((gene, peak), distance), correlation))| {
        let mut i = 0;
        for g in part * chunk..((part + 1) * chunk).min(n_genes) {
            let (a, b) = ranges[g];
            for &p in &order[a..b] {
                gene[i] = g as u32;
                peak[i] = p;
                distance[i] = (peak_centre[p as usize] - gene_tss[g]).unsigned_abs();
                correlation[i] = genes.correlation_with(g, peaks, p as usize);
                i += 1;
            }
        }
    });
    Ok(out)
}

/// The decoys matched on variability, and each pair's false discovery rate.
pub struct MatchedFdr {
    /// Each pair's false discovery rate, in the order given; empty when no
    /// stratum has a decoy, as when every feature lies on one chromosome.
    pub fdr: Vec<f64>,
    /// Variance bins on each side.
    pub n_bins: usize,
    /// Each feature's bin, [`NONE`] for a feature in no pair.
    pub first_bin: Vec<u32>,
    pub second_bin: Vec<u32>,
    /// The features sampled from each bin.
    pub first_sample: Vec<Vec<u32>>,
    pub second_sample: Vec<Vec<u32>>,
    /// The pairs and the decoys of each stratum, first bin x second bin.
    pub stratum_pairs: Vec<u64>,
    pub stratum_decoys: Vec<u64>,
}

/// False discovery rates for pairs (`first[i]` of `x`, `second[i]` of `y`)
/// with correlation `correlation[i]`, from decoys matched on variability.
///
/// The features that appear in the pairs are binned by their variance across
/// groups into equal-count bins, `n_bins` per side, as many as
/// [`MAX_BINS`] while every stratum (first bin x second bin) holding pairs has
/// at least [`MIN_DECOYS`] decoys. With `shared`, `x` and `y` are the same
/// features (co-accessibility), binned once from both sides of the pairs. The
/// decoys of a stratum are all pairs on different chromosomes between a sample
/// of [`FIRST_SAMPLE`] features of its first bin and [`SECOND_SAMPLE`] of its
/// second, correlated across the same groups.
///
/// For a pair with correlation r, the chance pairs expected at least as
/// correlated are, over strata, the stratum's pairs times the share of its
/// decoys at or above r; the rate is that over the pairs at or above r, and
/// the reported rate the lowest of these over every cut-off that keeps the
/// pair, capped at 1. With `two_sided`, pairs with r < 0 are measured from
/// below instead, against the pairs at or below r.
pub fn matched_fdr(
    x: &GroupMatrix,
    y: &GroupMatrix,
    shared: bool,
    x_chrom: &[u32],
    y_chrom: &[u32],
    first: &[u32],
    second: &[u32],
    correlation: &[f64],
    two_sided: bool,
    seed: u64,
) -> Result<MatchedFdr> {
    let (nx, ny) = (x.n_features(), y.n_features());
    let n = first.len();
    ensure!(x.n_groups == y.n_groups, "the two sides have different groups");
    ensure!(x_chrom.len() == nx && y_chrom.len() == ny, "need a chromosome for each feature");
    ensure!(second.len() == n && correlation.len() == n, "the pairs differ in length");
    ensure!(!shared || nx == ny, "shared features need one matrix");
    ensure!(
        first.iter().all(|&i| (i as usize) < nx) && second.iter().all(|&j| (j as usize) < ny),
        "a pair names a feature out of range"
    );
    ensure!(correlation.iter().all(|r| r.is_finite()), "a pair has no correlation");

    // The pools: features in pairs, by variance, then by index.
    let mut in_x = vec![false; nx];
    let mut in_y = vec![false; ny];
    first.iter().for_each(|&i| in_x[i as usize] = true);
    second.iter().for_each(|&j| in_y[j as usize] = true);
    if shared {
        for i in 0..nx {
            let both = in_x[i] || in_y[i];
            in_x[i] = both;
            in_y[i] = both;
        }
    }
    let pool = |inside: &[bool], m: &GroupMatrix| -> Vec<u32> {
        let mut p: Vec<u32> = (0..inside.len() as u32).filter(|&i| inside[i as usize]).collect();
        p.sort_unstable_by(|&a, &b| m.variances[a as usize].total_cmp(&m.variances[b as usize]).then(a.cmp(&b)));
        p
    };
    let x_pool = pool(&in_x, x);
    let y_pool = pool(&in_y, y);

    let mut design = None;
    let most = MAX_BINS.min(x_pool.len()).min(y_pool.len()).max(1);
    for n_bins in (1..=most).rev() {
        let d = Design::new(&x_pool, &y_pool, nx, ny, n_bins, shared, x_chrom, y_chrom, first, second, seed);
        let enough = (0..n_bins * n_bins).all(|s| d.pairs[s] == 0 || d.decoys[s] >= MIN_DECOYS);
        if enough || n_bins == 1 {
            design = Some(d);
            break;
        }
    }
    let d = design.ok_or_else(|| anyhow!("there are no pairs"))?;
    let mut out = MatchedFdr {
        fdr: Vec::new(),
        n_bins: d.n_bins,
        first_bin: d.x_bin.clone(),
        second_bin: d.y_bin.clone(),
        first_sample: d.x_sample.clone(),
        second_sample: d.y_sample.clone(),
        stratum_pairs: d.pairs.clone(),
        stratum_decoys: d.decoys.clone(),
    };
    if n == 0 || (0..d.pairs.len()).any(|s| d.pairs[s] > 0 && d.decoys[s] == 0) {
        return Ok(out);
    }

    // Pairs by correlation, lowest first.
    let mut order: Vec<u32> = (0..n as u32).collect();
    order.par_sort_unstable_by(|&a, &b| correlation[a as usize].total_cmp(&correlation[b as usize]).then(a.cmp(&b)));
    let sorted: Vec<f64> = order.iter().map(|&i| correlation[i as usize]).collect();
    let mut above = vec![0f64; n];
    let mut below = if two_sided { vec![0f64; n] } else { Vec::new() };

    let strata: Vec<usize> = (0..d.pairs.len()).filter(|&s| d.pairs[s] > 0).collect();
    let threads = rayon::current_num_threads().max(1);
    for batch in strata.chunks(threads) {
        let decoys: Vec<Vec<f32>> = batch
            .par_iter()
            .map(|&s| stratum_decoys(x, y, &d.x_sample[s / d.n_bins], &d.y_sample[s % d.n_bins], x_chrom, y_chrom))
            .collect();
        for (&s, values) in batch.iter().zip(&decoys) {
            let weight = d.pairs[s] as f64 / values.len() as f64;
            tail_counts(&sorted, values, weight, &mut above, &mut below);
        }
    }

    // The rate at each pair, then the lowest over the cut-offs that keep it.
    let mut fdr = vec![f64::NAN; n];
    let mut start = 0;
    let mut ties = Vec::with_capacity(n); // (first, end) of each pair's run of equal values
    while start < n {
        let end = start + sorted[start..].partition_point(|&r| r == sorted[start]);
        for _ in start..end {
            ties.push((start, end));
        }
        start = end;
    }
    let first_positive = if two_sided { sorted.partition_point(|&r| r < 0.0) } else { 0 };
    let mut running = f64::INFINITY;
    for i in first_positive..n {
        let at_or_above = (n - ties[i].0) as f64;
        running = running.min(above[i] / at_or_above);
        fdr[order[i] as usize] = running.min(1.0);
    }
    if two_sided {
        let mut running = f64::INFINITY;
        for i in (0..first_positive).rev() {
            let at_or_below = ties[i].1 as f64;
            running = running.min(below[i] / at_or_below);
            fdr[order[i] as usize] = running.min(1.0);
        }
    }
    out.fdr = fdr;
    Ok(out)
}

/// The bins, samples and stratum sizes for one number of bins.
struct Design {
    n_bins: usize,
    x_bin: Vec<u32>,
    y_bin: Vec<u32>,
    x_sample: Vec<Vec<u32>>,
    y_sample: Vec<Vec<u32>>,
    pairs: Vec<u64>,
    decoys: Vec<u64>,
}

impl Design {
    #[allow(clippy::too_many_arguments)]
    fn new(
        x_pool: &[u32],
        y_pool: &[u32],
        nx: usize,
        ny: usize,
        n_bins: usize,
        shared: bool,
        x_chrom: &[u32],
        y_chrom: &[u32],
        first: &[u32],
        second: &[u32],
        seed: u64,
    ) -> Self {
        let bins = |pool: &[u32], size: usize| -> (Vec<u32>, Vec<Vec<u32>>) {
            let mut bin = vec![NONE; size];
            let mut members = vec![Vec::new(); n_bins];
            for (rank, &f) in pool.iter().enumerate() {
                let b = rank * n_bins / pool.len();
                bin[f as usize] = b as u32;
                members[b].push(f);
            }
            members.iter_mut().for_each(|m| m.sort_unstable());
            (bin, members)
        };
        let (x_bin, x_members) = bins(x_pool, nx);
        let (y_bin, y_members) = if shared { (x_bin.clone(), x_members.clone()) } else { bins(y_pool, ny) };
        let mut x_sample = Vec::with_capacity(n_bins);
        let mut y_sample = Vec::with_capacity(n_bins);
        for b in 0..n_bins {
            if shared {
                // One shuffle per bin; the first side takes its head.
                let drawn = partial_shuffle(&x_members[b], FIRST_SAMPLE.max(SECOND_SAMPLE), seed, 1 + b as u64);
                x_sample.push(drawn[..drawn.len().min(FIRST_SAMPLE)].to_vec());
                y_sample.push(drawn[..drawn.len().min(SECOND_SAMPLE)].to_vec());
            } else {
                x_sample.push(partial_shuffle(&x_members[b], FIRST_SAMPLE, seed, 1 + b as u64));
                y_sample.push(partial_shuffle(&y_members[b], SECOND_SAMPLE, seed, 65 + b as u64));
            }
        }
        let mut pairs = vec![0u64; n_bins * n_bins];
        for (&i, &j) in first.iter().zip(second) {
            pairs[x_bin[i as usize] as usize * n_bins + y_bin[j as usize] as usize] += 1;
        }
        let histogram = |sample: &[u32], chrom: &[u32]| -> HashMap<u32, u64> {
            let mut h = HashMap::new();
            for &f in sample {
                *h.entry(chrom[f as usize]).or_insert(0) += 1;
            }
            h
        };
        let x_hist: Vec<_> = x_sample.iter().map(|s| histogram(s, x_chrom)).collect();
        let y_hist: Vec<_> = y_sample.iter().map(|s| histogram(s, y_chrom)).collect();
        let mut decoys = vec![0u64; n_bins * n_bins];
        for a in 0..n_bins {
            for b in 0..n_bins {
                let same: u64 = x_hist[a].iter().map(|(c, k)| k * y_hist[b].get(c).copied().unwrap_or(0)).sum();
                decoys[a * n_bins + b] = x_sample[a].len() as u64 * y_sample[b].len() as u64 - same;
            }
        }
        Design { n_bins, x_bin, y_bin, x_sample, y_sample, pairs, decoys }
    }
}

/// Up to `count` of `items`, drawn without replacement in the order drawn: the
/// head of a Fisher-Yates shuffle.
fn partial_shuffle(items: &[u32], count: usize, seed: u64, id: u64) -> Vec<u32> {
    let mut items = items.to_vec();
    let take = count.min(items.len());
    let mut rng = stream(seed, id);
    for i in 0..take {
        let j = i + below(&mut rng, (items.len() - i) as u64) as usize;
        items.swap(i, j);
    }
    items.truncate(take);
    items
}

/// The correlations of every pair on different chromosomes between `xs` of
/// `x` and `ys` of `y`, computed as one float32 matrix product of the stored
/// unit-length rows, clamped to [-1, 1] and sorted.
pub fn stratum_decoys(x: &GroupMatrix, y: &GroupMatrix, xs: &[u32], ys: &[u32], x_chrom: &[u32], y_chrom: &[u32]) -> Vec<f32> {
    let g = x.n_groups;
    let gather = |m: &GroupMatrix, rows: &[u32]| -> Array2<f32> {
        let mut out = Array2::<f32>::zeros((rows.len(), g));
        for (k, &r) in rows.iter().enumerate() {
            let r = r as usize;
            let scale = (1.0 / m.norms[r]) as f32;
            for (o, &v) in out.row_mut(k).iter_mut().zip(&m.values[r * g..(r + 1) * g]) {
                *o = v * scale;
            }
        }
        out
    };
    let a = gather(x, xs);
    let b = gather(y, ys);
    let mut c = Array2::<f32>::zeros((xs.len(), ys.len()));
    general_mat_mul(1.0, &a, &b.t(), 0.0, &mut c);
    let mut out = Vec::with_capacity(xs.len() * ys.len());
    for (k, &i) in xs.iter().enumerate() {
        let ci = x_chrom[i as usize];
        for (l, &j) in ys.iter().enumerate() {
            if y_chrom[j as usize] != ci {
                out.push(c[[k, l]].clamp(-1.0, 1.0));
            }
        }
    }
    out.sort_unstable_by(|a, b| a.total_cmp(b));
    out
}

/// How close a decoy must come to a pair's correlation to count as tied with
/// it. Decoys are float32 matrix products, off from the float64 correlation by
/// about 1e-6 at 500 groups, so a decoy and a pair of features with the same
/// profile across groups, both exactly 1, would otherwise fall either side of
/// each other by rounding.
pub const TIE: f64 = 1e-5;

/// Add `weight` x (the decoys at or above each sorted correlation) to `above`
/// and, when `below` is not empty, `weight` x (the decoys at or below it) to
/// `below`, a decoy within [`TIE`] of the correlation counting as at it.
/// `sorted` and `decoys` are sorted.
fn tail_counts(sorted: &[f64], decoys: &[f32], weight: f64, above: &mut [f64], below: &mut [f64]) {
    let n = sorted.len();
    if n == 0 {
        return;
    }
    let chunk = (n / (rayon::current_num_threads() * 4)).max(4096);
    let count = decoys.len();
    let walk = |start: usize, up: &mut [f64], mut down: Option<&mut [f64]>| {
        let mut lt = decoys.partition_point(|&d| (d as f64) < sorted[start] - TIE);
        let mut le = decoys.partition_point(|&d| (d as f64) <= sorted[start] + TIE);
        for k in 0..up.len() {
            let r = sorted[start + k];
            while lt < count && (decoys[lt] as f64) < r - TIE {
                lt += 1;
            }
            up[k] += weight * (count - lt) as f64;
            if let Some(down) = down.as_deref_mut() {
                while le < count && (decoys[le] as f64) <= r + TIE {
                    le += 1;
                }
                down[k] += weight * le as f64;
            }
        }
    };
    if below.is_empty() {
        above.par_chunks_mut(chunk).enumerate().for_each(|(c, up)| walk(c * chunk, up, None));
    } else {
        above
            .par_chunks_mut(chunk)
            .zip(below.par_chunks_mut(chunk))
            .enumerate()
            .for_each(|(c, (up, down))| walk(c * chunk, up, Some(down)));
    }
}

/// `values` cut into consecutive pieces of the given lengths.
fn split_mut<'a, T>(mut values: &'a mut [T], lens: &[usize]) -> Vec<&'a mut [T]> {
    let mut out = Vec::with_capacity(lens.len());
    for &n in lens {
        let (head, tail) = std::mem::take(&mut values).split_at_mut(n);
        out.push(head);
        values = tail;
    }
    out
}

/// A ChaCha8 generator for one stream of a seed: the key expands the seed with
/// SplitMix64.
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

    /// A small deterministic generator for test data.
    fn lcg(state: &mut u64) -> f64 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*state >> 11) as f64 / (1u64 << 53) as f64
    }

    fn pearson(x: &[f64], y: &[f64]) -> f64 {
        let n = x.len() as f64;
        let (mx, my) = (x.iter().sum::<f64>() / n, y.iter().sum::<f64>() / n);
        let (mut sxy, mut sxx, mut syy) = (0.0, 0.0, 0.0);
        for (a, b) in x.iter().zip(y) {
            sxy += (a - mx) * (b - my);
            sxx += (a - mx) * (a - mx);
            syy += (b - my) * (b - my);
        }
        sxy / (sxx * syy).sqrt()
    }

    #[test]
    fn test_seed_cells_are_seeded_and_distinct_when_there_are_enough() {
        let a = seed_cells(1000, 500, 7).unwrap();
        assert_eq!(a, seed_cells(1000, 500, 7).unwrap());
        assert_ne!(a, seed_cells(1000, 500, 8).unwrap());
        let mut sorted = a.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), 500);
        // Fewer cells than seeds: drawn with replacement, all in range.
        let b = seed_cells(10, 50, 7).unwrap();
        assert_eq!(b.len(), 50);
        assert!(b.iter().all(|&c| c < 10));
        // Exactly as many cells as seeds: a permutation.
        let mut c = seed_cells(20, 20, 1).unwrap();
        c.sort_unstable();
        assert_eq!(c, (0..20).collect::<Vec<u32>>());
    }

    #[test]
    fn test_nearest_cells_match_a_full_sort() {
        let mut state = 3;
        let (n, d, k) = (300, 5, 17);
        let emb: Vec<f64> = (0..n * d).map(|_| lcg(&mut state)).collect();
        let seeds = vec![0u32, 7, 299, 150];
        let got = nearest_cells(&emb, d, &seeds, k).unwrap();
        for (s, row) in seeds.iter().zip(got.chunks_exact(k)) {
            let q = &emb[*s as usize * d..(*s as usize + 1) * d];
            let mut all: Vec<(f64, u32)> = (0..n)
                .map(|c| {
                    let x = &emb[c * d..(c + 1) * d];
                    (x.iter().zip(q).map(|(a, b)| (a - b) * (a - b)).sum(), c as u32)
                })
                .collect();
            all.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            let want: Vec<u32> = all[..k].iter().map(|x| x.1).collect();
            assert_eq!(row, &want[..]);
            assert_eq!(row[0], *s);
        }
        assert!(nearest_cells(&emb, d, &seeds, n + 1).is_err());
        assert!(nearest_cells(&emb, d, &[n as u32], k).is_err());
    }

    #[test]
    fn test_overlap_counts_only_kept_groups() {
        // Group 1 shares 3 cells with group 0 and is dropped; group 2 shares 3
        // with the dropped group 1 but only 1 with group 0, so it is kept, as in
        // determineOverlapCpp, where a dropped group's overlap counts as 0.
        let k = 4;
        let groups = vec![0, 1, 2, 3, /**/ 1, 2, 3, 4, /**/ 3, 4, 5, 6, /**/ 9, 8, 7, 6];
        assert_eq!(non_overlapping(&groups, k, 2).unwrap(), vec![true, false, true, true]);
        assert_eq!(non_overlapping(&groups, k, 0).unwrap(), vec![true, false, false, true]);
        assert_eq!(non_overlapping(&groups, k, 4).unwrap(), vec![true; 4]);
    }

    /// A cells x peaks count matrix as CSR arrays.
    fn csr(dense: &[Vec<f64>]) -> (Vec<i64>, Vec<i64>, Vec<f64>) {
        let (mut indptr, mut indices, mut data) = (vec![0i64], Vec::new(), Vec::new());
        for row in dense {
            for (p, &v) in row.iter().enumerate() {
                if v != 0.0 {
                    indices.push(p as i64);
                    data.push(v);
                }
            }
            indptr.push(indices.len() as i64);
        }
        (indptr, indices, data)
    }

    fn group_matrix_of<T: GroupValue>(dense: &[Vec<f64>], groups: &[u32], k: usize, chunk: usize) -> GroupMatrix {
        let n_peaks = dense[0].len();
        let mut sums = GroupSums::<T>::new(groups, k, dense.len(), n_peaks).unwrap();
        for start in (0..dense.len()).step_by(chunk) {
            let end = (start + chunk).min(dense.len());
            let (indptr, indices, data) = csr(&dense[start..end]);
            sums.add_rows(start, &indptr, &indices, &data).unwrap();
        }
        sums.finish().unwrap()
    }

    fn group_matrix(dense: &[Vec<f64>], groups: &[u32], k: usize, chunk: usize) -> GroupMatrix {
        group_matrix_of::<f32>(dense, groups, k, chunk)
    }

    /// Direct log2 group values: sums, / total * 1e4, log2(x + 1), features x groups.
    fn logged(dense: &[Vec<f64>], groups: &[u32], k: usize) -> Vec<Vec<f64>> {
        let n_groups = groups.len() / k;
        let n_features = dense[0].len();
        let mut out = vec![vec![0f64; n_groups]; n_features];
        for (g, row) in groups.chunks_exact(k).enumerate() {
            let total: f64 = row.iter().map(|&c| dense[c as usize].iter().sum::<f64>()).sum();
            for p in 0..n_features {
                let s: f64 = row.iter().map(|&c| dense[c as usize][p]).sum();
                out[p][g] = (s / total * 1e4 + 1.0).log2();
            }
        }
        out
    }

    fn variance(x: &[f64]) -> f64 {
        let n = x.len() as f64;
        let m = x.iter().sum::<f64>() / n;
        x.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / (n - 1.0)
    }

    #[test]
    fn test_group_matrix_and_correlations_match_a_direct_computation() {
        let mut state = 11;
        let (n_cells, n_peaks, k) = (60, 9, 5);
        let mut dense: Vec<Vec<f64>> = (0..n_cells)
            .map(|_| (0..n_peaks).map(|_| (lcg(&mut state) * 4.0).floor().max(0.0) - 1.0).map(|v| v.max(0.0)).collect())
            .collect();
        for row in dense.iter_mut() {
            row[8] = 0.0; // a peak with no counts: constant across groups
        }
        let groups: Vec<u32> = (0..8).flat_map(|g| (0..k as u32).map(move |i| (g * 7 + i * 3) % n_cells as u32)).collect();
        let m = group_matrix(&dense, &groups, k, 7);
        let direct = logged(&dense, &groups, k);
        for a in 0..n_peaks - 1 {
            for b in 0..n_peaks - 1 {
                let want = pearson(&direct[a], &direct[b]);
                assert!((m.correlation(a, b) - want).abs() < 1e-6, "{a} {b}");
            }
            assert!(m.correlation(a, 8).is_nan());
            assert!((m.variances()[a] - variance(&direct[a])).abs() < 1e-12 * variance(&direct[a]).max(1.0));
        }
        assert!(m.is_constant(8) && m.variances()[8] == 0.0);
        // Another chunk size gives the same values, bit for bit.
        let other = group_matrix(&dense, &groups, k, 60);
        assert_eq!(m.values, other.values);
        assert_eq!(m.norms, other.norms);
        assert_eq!(m.variances, other.variances);
        // Counts sum exactly in float32, so float64 sums give the same matrix.
        let wide = group_matrix_of::<f64>(&dense, &groups, k, 7);
        assert_eq!(m.values, wide.values);
        assert_eq!(m.variances, wide.variances);
    }

    #[test]
    fn test_float64_sums_keep_scaled_values_exact() {
        // Values scaled per cell, as normalised expression is: float64 sums give
        // the variances of a direct float64 computation to rounding.
        let mut state = 21;
        let (n_cells, n_genes, k) = (80, 12, 8);
        let dense: Vec<Vec<f64>> = (0..n_cells)
            .map(|_| {
                let row: Vec<f64> = (0..n_genes).map(|_| (lcg(&mut state) * 6.0).floor()).collect();
                let total: f64 = row.iter().sum::<f64>().max(1.0);
                row.iter().map(|v| v / total * 1e4).collect()
            })
            .collect();
        let groups: Vec<u32> = (0..10).flat_map(|g| (0..k as u32).map(move |i| g * 8 + i)).collect();
        let m = group_matrix_of::<f64>(&dense, &groups, k, 13);
        let direct = logged(&dense, &groups, k);
        for g in 0..n_genes {
            let want = variance(&direct[g]);
            assert!((m.variances()[g] - want).abs() <= 1e-13 * want, "{g}");
        }
    }

    #[test]
    fn test_rows_must_arrive_in_order_and_cover_every_cell() {
        let dense = vec![vec![1.0, 0.0], vec![0.0, 2.0], vec![3.0, 1.0]];
        let mut sums = GroupSums::<f32>::new(&[0, 1, 2], 3, 3, 2).unwrap();
        let (indptr, indices, data) = csr(&dense[1..]);
        assert!(sums.add_rows(1, &indptr, &indices, &data).is_err());
        let (indptr, indices, data) = csr(&dense[..2]);
        sums.add_rows(0, &indptr, &indices, &data).unwrap();
        assert!(sums.finish().is_err());
        assert!(GroupSums::<f32>::new(&[0, 0, 1], 3, 3, 2).is_err());
        let mut sums = GroupSums::<f64>::new(&[0, 1, 2], 3, 3, 2).unwrap();
        assert!(sums.add_rows(0, &[0, 1, 1, 1], &[0], &[-1.0]).is_err());
    }

    /// Random 0/1 counts, `n_cells` cells in groups of `k` consecutive cells.
    fn random_counts(state: &mut u64, n_cells: usize, n_features: usize, rate: f64) -> Vec<Vec<f64>> {
        (0..n_cells)
            .map(|_| (0..n_features).map(|_| if lcg(state) < rate { 1.0 } else { 0.0 }).collect())
            .collect()
    }

    #[test]
    fn test_pairs_are_the_close_peaks_of_each_chromosome() {
        let mut state = 5;
        let (n_cells, n_peaks, k) = (200, 40, 10);
        let dense = random_counts(&mut state, n_cells, n_peaks, 0.3);
        let groups: Vec<u32> = (0..20).flat_map(|g| (0..k as u32).map(move |i| g * 10 + i)).collect();
        let m = group_matrix(&dense, &groups, k, 64);
        // Two chromosomes, 20 peaks each, 1 kb apart.
        let chrom: Vec<u32> = (0..n_peaks).map(|p| (p / 20) as u32).collect();
        let centre: Vec<i64> = (0..n_peaks).map(|p| (p % 20) as i64 * 1000).collect();
        let pairs = m.pairs(&chrom, &centre, 2500).unwrap();
        // Each peak pairs with the next two on its chromosome.
        assert_eq!(pairs.peak1.len(), 2 * (19 + 18));
        for i in 0..pairs.peak1.len() {
            let (p, q) = (pairs.peak1[i] as usize, pairs.peak2[i] as usize);
            assert_eq!(chrom[p], chrom[q]);
            assert!(centre[p] < centre[q] && pairs.distance[i] <= 2500);
            assert_eq!(pairs.distance[i] as i64, centre[q] - centre[p]);
            assert_eq!(pairs.correlation[i], m.correlation(p, q));
        }
    }

    #[test]
    fn test_gene_peak_pairs_match_a_direct_search() {
        let mut state = 8;
        let (n_cells, n_peaks, n_genes, k) = (240, 120, 30, 12);
        let groups: Vec<u32> = (0..20).flat_map(|g| (0..k as u32).map(move |i| g * 12 + i)).collect();
        let mut peak_counts = random_counts(&mut state, n_cells, n_peaks, 0.2);
        for row in peak_counts.iter_mut() {
            row[3] = 0.0; // constant
        }
        let gene_counts = random_counts(&mut state, n_cells, n_genes, 0.4);
        let peaks = group_matrix(&peak_counts, &groups, k, 50);
        let genes = group_matrix_of::<f64>(&gene_counts, &groups, k, 50);
        let peak_chrom: Vec<u32> = (0..n_peaks).map(|p| (p % 3) as u32).collect();
        let peak_centre: Vec<i64> = (0..n_peaks).map(|_| (lcg(&mut state) * 1e6) as i64).collect();
        let mut gene_chrom: Vec<u32> = (0..n_genes).map(|g| (g % 4) as u32).collect(); // chromosome 3 has no peaks
        gene_chrom[5] = NONE;
        let gene_tss: Vec<i64> = (0..n_genes).map(|_| (lcg(&mut state) * 1e6) as i64).collect();
        let peak_kept: Vec<bool> = (0..n_peaks).map(|p| p % 11 != 0).collect();
        let gene_kept: Vec<bool> = (0..n_genes).map(|g| g != 7).collect();
        let d = 150_000;
        let got = gene_peak_pairs(&peaks, &genes, &peak_chrom, &peak_centre, &peak_kept, &gene_chrom, &gene_tss, &gene_kept, d).unwrap();
        let mut want = Vec::new();
        for g in 0..n_genes {
            let mut row: Vec<usize> = (0..n_peaks)
                .filter(|&p| {
                    gene_kept[g] && peak_kept[p] && !peaks.is_constant(p) && gene_chrom[g] != NONE
                        && peak_chrom[p] == gene_chrom[g] && (peak_centre[p] - gene_tss[g]).abs() <= d as i64
                })
                .collect();
            row.sort_by_key(|&p| (peak_centre[p], p));
            want.extend(row.into_iter().map(|p| (g as u32, p as u32)));
        }
        let have: Vec<(u32, u32)> = got.gene.iter().copied().zip(got.peak.iter().copied()).collect();
        assert_eq!(have, want);
        assert!(!want.is_empty());
        for i in 0..got.gene.len() {
            let (g, p) = (got.gene[i] as usize, got.peak[i] as usize);
            assert_eq!(got.distance[i] as i64, (peak_centre[p] - gene_tss[g]).abs());
            assert_eq!(got.correlation[i], genes.correlation_with(g, &peaks, p));
        }
    }

    #[test]
    fn test_stratum_decoys_are_the_trans_correlations() {
        let mut state = 13;
        let (n_cells, n_peaks, k) = (200, 60, 10);
        let dense = random_counts(&mut state, n_cells, n_peaks, 0.3);
        let groups: Vec<u32> = (0..20).flat_map(|g| (0..k as u32).map(move |i| g * 10 + i)).collect();
        let m = group_matrix(&dense, &groups, k, 64);
        let chrom: Vec<u32> = (0..n_peaks).map(|p| (p % 3) as u32).collect();
        let xs: Vec<u32> = vec![0, 4, 8, 13];
        let ys: Vec<u32> = (20..60).collect();
        let got = stratum_decoys(&m, &m, &xs, &ys, &chrom, &chrom);
        let mut want: Vec<f64> = Vec::new();
        for &i in &xs {
            for &j in &ys {
                if chrom[i as usize] != chrom[j as usize] {
                    want.push(m.correlation(i as usize, j as usize));
                }
            }
        }
        want.sort_by(|a, b| a.total_cmp(b));
        assert_eq!(got.len(), want.len());
        for (a, b) in got.iter().zip(&want) {
            assert!((*a as f64 - b).abs() < 1e-5);
        }
    }

    /// The rates `matched_fdr` must give, from its own design and decoys:
    /// each stratum's tail by binary search, each pair's rate, then the lowest
    /// rate over the cut-offs that keep the pair.
    fn direct_fdr(x: &GroupMatrix, y: &GroupMatrix, x_chrom: &[u32], y_chrom: &[u32], r: &[f64], two_sided: bool, fit: &MatchedFdr) -> Vec<f64> {
        let b = fit.n_bins;
        let decoys: Vec<Vec<f64>> = (0..b * b)
            .map(|s| {
                stratum_decoys(x, y, &fit.first_sample[s / b], &fit.second_sample[s % b], x_chrom, y_chrom)
                    .into_iter()
                    .map(|d| d as f64)
                    .collect()
            })
            .collect();
        let expected = |t: f64, up: bool| -> f64 {
            (0..b * b)
                .filter(|&s| fit.stratum_pairs[s] > 0)
                .map(|s| {
                    let d = &decoys[s];
                    let hits = if up {
                        d.len() - d.partition_point(|&v| v < t - TIE)
                    } else {
                        d.partition_point(|&v| v <= t + TIE)
                    };
                    fit.stratum_pairs[s] as f64 * hits as f64 / d.len() as f64
                })
                .sum()
        };
        let n = r.len();
        let positive = |i: usize| !two_sided || r[i] >= 0.0;
        let rate: Vec<f64> = (0..n)
            .map(|j| {
                if positive(j) {
                    expected(r[j], true) / r.iter().filter(|&&v| v >= r[j]).count() as f64
                } else {
                    expected(r[j], false) / r.iter().filter(|&&v| v <= r[j]).count() as f64
                }
            })
            .collect();
        (0..n)
            .map(|i| {
                let mut best = f64::INFINITY;
                for j in 0..n {
                    let keeps = if positive(i) { positive(j) && r[j] <= r[i] } else { !positive(j) && r[j] >= r[i] };
                    if keeps {
                        best = best.min(rate[j]);
                    }
                }
                best.min(1.0)
            })
            .collect()
    }

    #[test]
    fn test_matched_fdr_equals_a_direct_count() {
        let mut state = 17;
        let (n_cells, n_peaks, n_genes, k) = (600, 900, 150, 10);
        let groups: Vec<u32> = (0..60).flat_map(|g| (0..k as u32).map(move |i| g * 10 + i)).collect();
        let peaks = group_matrix(&random_counts(&mut state, n_cells, n_peaks, 0.15), &groups, k, 100);
        let genes = group_matrix_of::<f64>(&random_counts(&mut state, n_cells, n_genes, 0.35), &groups, k, 100);
        let peak_chrom: Vec<u32> = (0..n_peaks).map(|p| (p % 4) as u32).collect();
        let peak_centre: Vec<i64> = (0..n_peaks).map(|_| (lcg(&mut state) * 2e6) as i64).collect();
        let gene_chrom: Vec<u32> = (0..n_genes).map(|g| (g % 4) as u32).collect();
        let gene_tss: Vec<i64> = (0..n_genes).map(|_| (lcg(&mut state) * 2e6) as i64).collect();
        let pairs = gene_peak_pairs(&peaks, &genes, &peak_chrom, &peak_centre, &vec![true; n_peaks], &gene_chrom, &gene_tss, &vec![true; n_genes], 200_000).unwrap();
        assert!(pairs.gene.len() > 1000, "{}", pairs.gene.len());
        for two_sided in [true, false] {
            let fit = matched_fdr(&genes, &peaks, false, &gene_chrom, &peak_chrom, &pairs.gene, &pairs.peak, &pairs.correlation, two_sided, 3).unwrap();
            assert!(fit.n_bins >= 2, "{}", fit.n_bins);
            // Equal-count bins by variance, each sample drawn from its own bin.
            for (bins, sample, m, side) in [(&fit.first_bin, &fit.first_sample, &genes, &pairs.gene), (&fit.second_bin, &fit.second_sample, &peaks, &pairs.peak)] {
                let mut pool: Vec<u32> = side.clone();
                pool.sort_unstable();
                pool.dedup();
                let mut by_variance = pool.clone();
                by_variance.sort_by(|&a, &b| m.variances[a as usize].total_cmp(&m.variances[b as usize]).then(a.cmp(&b)));
                for (rank, &f) in by_variance.iter().enumerate() {
                    assert_eq!(bins[f as usize] as usize, rank * fit.n_bins / pool.len());
                }
                assert_eq!(bins.iter().filter(|&&b| b != NONE).count(), pool.len());
                for (b, s) in sample.iter().enumerate() {
                    assert!(s.iter().all(|&f| bins[f as usize] as usize == b));
                }
            }
            assert!((0..fit.stratum_pairs.len()).all(|s| fit.stratum_pairs[s] == 0 || fit.stratum_decoys[s] >= MIN_DECOYS));
            assert_eq!(fit.stratum_pairs.iter().sum::<u64>() as usize, pairs.gene.len());
            let want = direct_fdr(&genes, &peaks, &gene_chrom, &peak_chrom, &pairs.correlation, two_sided, &fit);
            for (i, (a, b)) in fit.fdr.iter().zip(&want).enumerate() {
                assert!((a - b).abs() <= 1e-12, "pair {i}: {a} vs {b}");
            }
            // The same seed gives the same rates with one thread; another seed other samples.
            let one = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
            let again = one.install(|| matched_fdr(&genes, &peaks, false, &gene_chrom, &peak_chrom, &pairs.gene, &pairs.peak, &pairs.correlation, two_sided, 3).unwrap());
            assert_eq!(again.fdr, fit.fdr);
            let other = matched_fdr(&genes, &peaks, false, &gene_chrom, &peak_chrom, &pairs.gene, &pairs.peak, &pairs.correlation, two_sided, 4).unwrap();
            assert_ne!(other.first_sample, fit.first_sample);
        }
    }

    #[test]
    fn test_a_decoy_within_tie_of_a_pair_counts_as_tied() {
        // A float32 product of two equal profiles can come out just under 1.
        let decoys = [-0.5f32, 0.2, 0.999_999_94, 1.0];
        let sorted = [-0.5 - 5e-6, 0.2 + 5e-6, 1.0];
        let (mut above, mut below) = (vec![0.0; 3], vec![0.0; 3]);
        tail_counts(&sorted, &decoys, 2.0, &mut above, &mut below);
        assert_eq!(above, vec![8.0, 6.0, 4.0]);
        assert_eq!(below, vec![2.0, 4.0, 8.0]);
        let (mut above, mut below) = (vec![0.0; 1], vec![0.0; 1]);
        tail_counts(&[0.2 + 2e-5], &decoys, 1.0, &mut above, &mut below);
        assert_eq!((above[0], below[0]), (2.0, 2.0));
    }

    #[test]
    fn test_shared_features_are_binned_once() {
        let mut state = 23;
        let (n_cells, n_peaks, k) = (400, 2000, 10);
        let groups: Vec<u32> = (0..40).flat_map(|g| (0..k as u32).map(move |i| g * 10 + i)).collect();
        let m = group_matrix(&random_counts(&mut state, n_cells, n_peaks, 0.1), &groups, k, 100);
        let chrom: Vec<u32> = (0..n_peaks).map(|p| (p % 5) as u32).collect();
        let centre: Vec<i64> = (0..n_peaks).map(|p| (p / 5) as i64 * 300).collect();
        let pairs = m.pairs(&chrom, &centre, 2000).unwrap();
        let fit = matched_fdr(&m, &m, true, &chrom, &chrom, &pairs.peak1, &pairs.peak2, &pairs.correlation, false, 1).unwrap();
        assert_eq!(fit.first_bin, fit.second_bin);
        for (a, b) in fit.first_sample.iter().zip(&fit.second_sample) {
            assert_eq!(&b[..a.len()], &a[..]);
        }
        let want = direct_fdr(&m, &m, &chrom, &chrom, &pairs.correlation, false, &fit);
        for (a, b) in fit.fdr.iter().zip(&want) {
            assert!((a - b).abs() <= 1e-12);
        }
        // Every feature on one chromosome: no decoys, no rates.
        let one = vec![0u32; n_peaks];
        let pairs = m.pairs(&one, &centre, 2000).unwrap();
        let fit = matched_fdr(&m, &m, true, &one, &one, &pairs.peak1, &pairs.peak2, &pairs.correlation, false, 1).unwrap();
        assert!(fit.fdr.is_empty() && fit.stratum_decoys.iter().all(|&d| d == 0));
    }
}
