//! ArchR's peak co-accessibility (`addCoAccessibility`, `R/IntegrativeAnalysis.R`,
//! line 727), with p-values from decoy pairs on other chromosomes in place of
//! ArchR's t-test (lines 875-877).
//!
//! Cells are pooled into groups: a seed cell and its k - 1 nearest cells, where
//! a group is kept only if it shares at most a set number of cells with every
//! group kept before it. Each peak's counts are summed per group, divided by the
//! group's total, multiplied by 10^4 and log2-transformed (lines 825-853), and
//! peaks whose centres are close are correlated across the groups (line 857).
//! Each pair (i, j) gets a decoy (i, j'), where j' is drawn from the peaks on
//! other chromosomes; a pair's p-value is the share of decoys whose correlation
//! is at or above its own.
//!
//! Random draws come from ChaCha8, keyed by this module's own expansion of the
//! seed. Stream 0 draws the seed cells and stream 1 + i the decoys of peak i, so
//! a seed gives the same result on every platform and with any number of
//! threads.

use anyhow::{anyhow, bail, ensure, Result};
use rand_chacha::rand_core::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

/// ArchR's `scaleTo`: each group's counts are scaled to this total.
const SCALE_TO: f64 = 1e4;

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

/// Each group's sum of each peak's counts, built from chunks of cells (rows of
/// a cells x peaks CSR matrix) that arrive in order. The sums are stored peak
/// by peak, `n_peaks` x groups, so no cells x peaks matrix is ever held.
pub struct GroupSums {
    n_groups: usize,
    n_cells: usize,
    n_peaks: usize,
    /// The groups of each cell, as CSR over cells.
    cell_ptr: Vec<usize>,
    cell_groups: Vec<u32>,
    sums: Vec<f32>,
    totals: Vec<f64>,
    next_row: usize,
}

impl GroupSums {
    /// `groups` is groups x `k`, row-major, listing each group's cells.
    pub fn new(groups: &[u32], k: usize, n_cells: usize, n_peaks: usize) -> Result<Self> {
        ensure!(k > 0 && groups.len() % k == 0, "the groups are not groups x {k}");
        let n_groups = groups.len() / k;
        ensure!(n_groups > 0, "there are no groups");
        ensure!(n_cells <= u32::MAX as usize, "more than {} cells", u32::MAX);
        let size = n_peaks
            .checked_mul(n_groups)
            .ok_or_else(|| anyhow!("{n_peaks} peaks x {n_groups} groups is too large"))?;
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
            n_peaks,
            cell_ptr,
            cell_groups,
            sums: vec![0f32; size],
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
            indices.iter().all(|&p| p >= 0 && (p as usize) < self.n_peaks),
            "the chunk has a column beyond the {} peaks",
            self.n_peaks
        );
        ensure!(
            data.iter().all(|v| v.is_finite() && *v >= 0.0),
            "counts must be finite and non-negative"
        );

        // Transpose the rows of grouped cells to peak order, keeping cell order
        // within each peak, so every sum adds its cells in the same order
        // whatever the chunk size.
        let groups_of = |cell: usize| &self.cell_groups[self.cell_ptr[cell]..self.cell_ptr[cell + 1]];
        let mut col_ptr = vec![0usize; self.n_peaks + 1];
        for r in 0..n_rows {
            if groups_of(first_row + r).is_empty() {
                continue;
            }
            for e in indptr[r] as usize..indptr[r + 1] as usize {
                col_ptr[indices[e] as usize + 1] += 1;
            }
        }
        for p in 0..self.n_peaks {
            col_ptr[p + 1] += col_ptr[p];
        }
        let mut fill = col_ptr.clone();
        let mut entries = vec![(0u32, 0f32); col_ptr[self.n_peaks]];
        for r in 0..n_rows {
            let cell = first_row + r;
            let groups = groups_of(cell);
            if groups.is_empty() {
                continue;
            }
            let mut total = 0.0;
            for e in indptr[r] as usize..indptr[r + 1] as usize {
                let p = indices[e] as usize;
                entries[fill[p]] = (cell as u32, data[e] as f32);
                fill[p] += 1;
                total += data[e];
            }
            for &g in groups {
                self.totals[g as usize] += total;
            }
        }

        let n_groups = self.n_groups;
        let block = (self.n_peaks / (rayon::current_num_threads() * 16)).max(1);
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
    /// times 10^4, log2(x + 1) (lines 849-853), then centred and scaled to unit
    /// length for each peak.
    pub fn finish(self) -> Result<GroupMatrix> {
        ensure!(
            self.next_row == self.n_cells,
            "only {} of the {} cells were added",
            self.next_row,
            self.n_cells
        );
        if let Some(g) = self.totals.iter().position(|&t| !(t > 0.0)) {
            bail!("group {g} has no counts in any peak");
        }
        let n_groups = self.n_groups;
        let totals = self.totals;
        let mut values = self.sums;
        let mut norms = vec![0f64; self.n_peaks];
        values
            .par_chunks_mut(n_groups)
            .zip(norms.par_iter_mut())
            .for_each_init(
                || vec![0f64; n_groups],
                |x, (row, norm)| {
                    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
                    for g in 0..n_groups {
                        let v = (row[g] as f64 / totals[g] * SCALE_TO + 1.0).log2();
                        x[g] = v;
                        lo = lo.min(v);
                        hi = hi.max(v);
                    }
                    if lo == hi {
                        // Constant across groups: its correlations are undefined
                        // and ArchR drops them (line 873).
                        row.fill(0.0);
                        *norm = 0.0;
                        return;
                    }
                    let mean = x.iter().sum::<f64>() / n_groups as f64;
                    let mut squares = 0.0;
                    for v in x.iter_mut() {
                        *v -= mean;
                        squares += *v * *v;
                    }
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
        Ok(GroupMatrix { n_groups, values, norms })
    }
}

/// The normalised peaks x groups matrix, each peak centred and scaled to unit
/// length and stored as float32.
pub struct GroupMatrix {
    n_groups: usize,
    values: Vec<f32>,
    /// The length of each stored row, 0 for a peak that is constant across
    /// groups.
    norms: Vec<f64>,
}

/// Pairs of peaks with their correlation and, where there are decoys, their
/// decoy, p-value and false discovery rate.
pub struct Pairs {
    pub peak1: Vec<u32>,
    pub peak2: Vec<u32>,
    pub distance: Vec<u64>,
    pub correlation: Vec<f64>,
    /// Empty when no peak has a decoy on another chromosome.
    pub decoy: Vec<u32>,
    pub decoy_correlation: Vec<f64>,
    pub p_value: Vec<f64>,
    pub fdr: Vec<f64>,
}

impl GroupMatrix {
    pub fn n_groups(&self) -> usize {
        self.n_groups
    }

    pub fn n_peaks(&self) -> usize {
        self.norms.len()
    }

    /// Whether a peak is constant across groups, so that it has no correlations.
    pub fn is_constant(&self, peak: usize) -> bool {
        self.norms[peak] == 0.0
    }

    /// Pearson's correlation of two peaks across groups, NaN if either is
    /// constant.
    pub fn correlation(&self, a: usize, b: usize) -> f64 {
        let (na, nb) = (self.norms[a], self.norms[b]);
        if na == 0.0 || nb == 0.0 {
            return f64::NAN;
        }
        let g = self.n_groups;
        let x = &self.values[a * g..(a + 1) * g];
        let y = &self.values[b * g..(b + 1) * g];
        let mut acc = [0f64; 4];
        let mut xs = x.chunks_exact(4);
        let mut ys = y.chunks_exact(4);
        for (u, v) in (&mut xs).zip(&mut ys) {
            for t in 0..4 {
                acc[t] += u[t] as f64 * v[t] as f64;
            }
        }
        let mut dot = (acc[0] + acc[1]) + (acc[2] + acc[3]);
        for (u, v) in xs.remainder().iter().zip(ys.remainder()) {
            dot += *u as f64 * *v as f64;
        }
        (dot / (na * nb)).clamp(-1.0, 1.0)
    }

    /// Every pair of peaks on the same chromosome whose centres are at most
    /// `max_distance` apart (lines 811-816), each listed once with the peak
    /// whose centre comes first as `peak1`, ordered by chromosome code and then
    /// by the two centres. Peaks constant across groups are left out (line 873).
    /// `chrom` holds each peak's chromosome code and `centre` its centre.
    pub fn pairs(&self, chrom: &[u32], centre: &[i64], max_distance: u64, seed: u64) -> Result<Pairs> {
        let n_peaks = self.n_peaks();
        ensure!(
            chrom.len() == n_peaks && centre.len() == n_peaks,
            "need a chromosome and a centre for each of the {n_peaks} peaks"
        );
        ensure!(n_peaks <= u32::MAX as usize, "more than {} peaks", u32::MAX);

        // Peaks that vary across groups, by chromosome and centre.
        let mut order: Vec<u32> = (0..n_peaks as u32).filter(|&p| !self.is_constant(p as usize)).collect();
        order.sort_unstable_by_key(|&p| (chrom[p as usize], centre[p as usize], p));
        let n_valid = order.len();
        // The block of `order` that holds each position's chromosome.
        let mut block_of = vec![(0usize, 0usize); n_valid];
        let mut lo = 0;
        while lo < n_valid {
            let c = chrom[order[lo] as usize];
            let hi = lo + order[lo..].partition_point(|&p| chrom[p as usize] == c);
            block_of[lo..hi].fill((lo, hi));
            lo = hi;
        }
        let with_decoys = n_valid > 0 && block_of.iter().any(|&(lo, hi)| hi - lo < n_valid);

        // Each peak pairs with the later peaks of its chromosome up to
        // `max_distance` away; count them first, so that every pair is written
        // straight into its place in the output.
        let ends: Vec<usize> = (0..n_valid)
            .into_par_iter()
            .map(|a| {
                let (_, hi) = block_of[a];
                let c = centre[order[a] as usize];
                a + 1 + order[a + 1..hi].partition_point(|&q| ((centre[q as usize] - c) as u64) <= max_distance)
            })
            .collect();
        let chunk = 1024;
        let n_chunks = n_valid.div_ceil(chunk);
        let lens: Vec<usize> = (0..n_chunks)
            .map(|part| (part * chunk..((part + 1) * chunk).min(n_valid)).map(|a| ends[a] - a - 1).sum())
            .collect();
        let total: usize = lens.iter().sum();
        let decoy_lens: Vec<usize> = if with_decoys { lens.clone() } else { vec![0; n_chunks] };
        let n_decoys = if with_decoys { total } else { 0 };
        let mut pairs = Pairs {
            peak1: vec![0; total],
            peak2: vec![0; total],
            distance: vec![0; total],
            correlation: vec![0.0; total],
            decoy: vec![0; n_decoys],
            decoy_correlation: vec![0.0; n_decoys],
            p_value: Vec::new(),
            fdr: Vec::new(),
        };
        let parts: Vec<_> = split_mut(&mut pairs.peak1, &lens)
            .into_iter()
            .zip(split_mut(&mut pairs.peak2, &lens))
            .zip(split_mut(&mut pairs.distance, &lens))
            .zip(split_mut(&mut pairs.correlation, &lens))
            .zip(split_mut(&mut pairs.decoy, &decoy_lens))
            .zip(split_mut(&mut pairs.decoy_correlation, &decoy_lens))
            .enumerate()
            .collect();
        parts
            .into_par_iter()
            .for_each(|(part, (((((peak1, peak2), distance), correlation), decoy), decoy_correlation))| {
                let mut i = 0;
                for a in part * chunk..((part + 1) * chunk).min(n_valid) {
                    let p = order[a];
                    let (lo, hi) = block_of[a];
                    let others = n_valid - (hi - lo);
                    let mut rng = stream(seed, 1 + p as u64);
                    for &q in &order[a + 1..ends[a]] {
                        peak1[i] = p;
                        peak2[i] = q;
                        distance[i] = (centre[q as usize] - centre[p as usize]) as u64;
                        correlation[i] = self.correlation(p as usize, q as usize);
                        if with_decoys {
                            let mut u = below(&mut rng, others as u64) as usize;
                            if u >= lo {
                                u += hi - lo;
                            }
                            let d = order[u];
                            decoy[i] = d;
                            decoy_correlation[i] = self.correlation(p as usize, d as usize);
                        }
                        i += 1;
                    }
                }
            });
        if with_decoys {
            pairs.p_value = decoy_p_values(&pairs.correlation, &pairs.decoy_correlation);
            pairs.fdr = benjamini_hochberg(&pairs.p_value);
        }
        Ok(pairs)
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

/// One-sided empirical p-values: (1 + decoys at or above r) / (1 + decoys).
pub fn decoy_p_values(correlation: &[f64], decoys: &[f64]) -> Vec<f64> {
    let mut sorted = decoys.to_vec();
    sorted.par_sort_unstable_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    correlation
        .par_iter()
        .map(|&r| {
            let at_or_above = n - sorted.partition_point(|&d| d < r);
            (1 + at_or_above) as f64 / (1 + n) as f64
        })
        .collect()
}

/// Benjamini-Hochberg adjusted p-values, as R's `p.adjust(p, "BH")`.
pub fn benjamini_hochberg(p: &[f64]) -> Vec<f64> {
    let n = p.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.par_sort_unstable_by(|&a, &b| p[b].total_cmp(&p[a]).then(a.cmp(&b)));
    let mut out = vec![0f64; n];
    let mut running = f64::INFINITY;
    for (i, &o) in order.iter().enumerate() {
        let rank = n - i;
        running = running.min(n as f64 / rank as f64 * p[o]);
        out[o] = running.min(1.0);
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

    fn group_matrix(dense: &[Vec<f64>], groups: &[u32], k: usize, chunk: usize) -> GroupMatrix {
        let n_peaks = dense[0].len();
        let mut sums = GroupSums::new(groups, k, dense.len(), n_peaks).unwrap();
        for start in (0..dense.len()).step_by(chunk) {
            let end = (start + chunk).min(dense.len());
            let (indptr, indices, data) = csr(&dense[start..end]);
            sums.add_rows(start, &indptr, &indices, &data).unwrap();
        }
        sums.finish().unwrap()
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
        // Direct: sums, / total * 1e4, log2(x + 1), Pearson across groups.
        let n_groups = groups.len() / k;
        let mut logged = vec![vec![0f64; n_groups]; n_peaks];
        for (g, row) in groups.chunks_exact(k).enumerate() {
            let total: f64 = row.iter().map(|&c| dense[c as usize].iter().sum::<f64>()).sum();
            for p in 0..n_peaks {
                let s: f64 = row.iter().map(|&c| dense[c as usize][p]).sum();
                logged[p][g] = (s / total * 1e4 + 1.0).log2();
            }
        }
        for a in 0..n_peaks - 1 {
            for b in 0..n_peaks - 1 {
                let want = pearson(&logged[a], &logged[b]);
                assert!((m.correlation(a, b) - want).abs() < 1e-6, "{a} {b}");
            }
            assert!(m.correlation(a, 8).is_nan());
        }
        assert!(m.is_constant(8));
        // Another chunk size gives the same values, bit for bit.
        let other = group_matrix(&dense, &groups, k, 60);
        assert_eq!(m.values, other.values);
        assert_eq!(m.norms, other.norms);
    }

    #[test]
    fn test_rows_must_arrive_in_order_and_cover_every_cell() {
        let dense = vec![vec![1.0, 0.0], vec![0.0, 2.0], vec![3.0, 1.0]];
        let mut sums = GroupSums::new(&[0, 1, 2], 3, 3, 2).unwrap();
        let (indptr, indices, data) = csr(&dense[1..]);
        assert!(sums.add_rows(1, &indptr, &indices, &data).is_err());
        let (indptr, indices, data) = csr(&dense[..2]);
        sums.add_rows(0, &indptr, &indices, &data).unwrap();
        assert!(sums.finish().is_err());
        assert!(GroupSums::new(&[0, 0, 1], 3, 3, 2).is_err());
        let mut sums = GroupSums::new(&[0, 1, 2], 3, 3, 2).unwrap();
        assert!(sums.add_rows(0, &[0, 1, 1, 1], &[0], &[-1.0]).is_err());
    }

    #[test]
    fn test_pairs_decoys_and_p_values() {
        let mut state = 5;
        let (n_cells, n_peaks, k) = (200, 40, 10);
        let dense: Vec<Vec<f64>> = (0..n_cells)
            .map(|_| (0..n_peaks).map(|_| if lcg(&mut state) < 0.3 { 1.0 } else { 0.0 }).collect())
            .collect();
        let groups: Vec<u32> = (0..20).flat_map(|g| (0..k as u32).map(move |i| g * 10 + i)).collect();
        let m = group_matrix(&dense, &groups, k, 64);
        // Two chromosomes, 20 peaks each, 1 kb apart.
        let chrom: Vec<u32> = (0..n_peaks).map(|p| (p / 20) as u32).collect();
        let centre: Vec<i64> = (0..n_peaks).map(|p| (p % 20) as i64 * 1000).collect();
        let pairs = m.pairs(&chrom, &centre, 2500, 9).unwrap();
        // Each peak pairs with the next two on its chromosome.
        assert_eq!(pairs.peak1.len(), 2 * (19 + 18));
        for i in 0..pairs.peak1.len() {
            let (p, q) = (pairs.peak1[i] as usize, pairs.peak2[i] as usize);
            assert_eq!(chrom[p], chrom[q]);
            assert!(centre[p] < centre[q] && pairs.distance[i] <= 2500);
            assert_eq!(pairs.distance[i] as i64, centre[q] - centre[p]);
            assert_eq!(pairs.correlation[i], m.correlation(p, q));
            let d = pairs.decoy[i] as usize;
            assert_ne!(chrom[d], chrom[p]);
            assert_eq!(pairs.decoy_correlation[i], m.correlation(p, d));
            let above = pairs.decoy_correlation.iter().filter(|&&x| x >= pairs.correlation[i]).count();
            let want = (1 + above) as f64 / (1 + pairs.decoy.len()) as f64;
            assert_eq!(pairs.p_value[i], want);
        }
        // The same seed gives the same decoys with any number of threads.
        let one = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let again = one.install(|| m.pairs(&chrom, &centre, 2500, 9).unwrap());
        assert_eq!(again.decoy, pairs.decoy);
        assert_ne!(m.pairs(&chrom, &centre, 2500, 10).unwrap().decoy, pairs.decoy);
        // One chromosome: no decoys, no p-values.
        let single = m.pairs(&vec![0; n_peaks], &centre, 0, 9).unwrap();
        assert!(single.p_value.is_empty() && single.decoy.is_empty());
    }

    #[test]
    fn test_benjamini_hochberg_matches_r() {
        // p.adjust(c(0.01, 0.04, 0.03, 0.2, 0.04, 0.5), "BH") in R 4.5.3.
        let p = [0.01, 0.04, 0.03, 0.2, 0.04, 0.5];
        let want = [0.06, 0.06, 0.06, 0.24, 0.06, 0.5];
        for (a, b) in benjamini_hochberg(&p).iter().zip(want) {
            assert!((a - b).abs() < 1e-15);
        }
    }
}
