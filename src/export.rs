use crate::utils::{read_genomic_ranges, AnnDataLike};
use snapatac2_core::{
    export::{CoverageOutputFormat, Exporter, Normalization},
    preprocessing::Fragment,
    utils, SnapData,
};

use anndata::Backend;
use anndata_hdf5::H5;
use anyhow::{anyhow, bail, ensure, Result};
use bed_utils::bed::{io::Reader, map::GIntervalMap, BEDLike, GenomicRange, Strand};
use pyo3::{prelude::*, pybacked::PyBackedStr};
use std::ops::Deref;
use std::str::FromStr;
use std::{
    collections::{HashMap, HashSet},
    path::PathBuf,
};

#[pyfunction]
#[pyo3(signature = (anndata, barcodes, group_by, dir, prefix, suffix, selections=None,
       min_frag_length=None, max_frag_length=None, compression=None, compression_level=None))]
pub fn export_fragments(
    anndata: AnnDataLike,
    barcodes: Vec<PyBackedStr>,
    group_by: Vec<PyBackedStr>,
    dir: PathBuf,
    prefix: &str,
    suffix: &str,
    selections: Option<HashSet<PyBackedStr>>,
    min_frag_length: Option<u64>,
    max_frag_length: Option<u64>,
    compression: Option<&str>,
    compression_level: Option<u32>,
) -> Result<HashMap<String, PathBuf>> {
    let barcodes = barcodes.iter().map(|x| x.as_ref()).collect();
    let group_by = group_by.iter().map(|x| x.as_ref()).collect();
    let selections = selections
        .as_ref()
        .map(|s| s.iter().map(|x| x.as_ref()).collect());
    macro_rules! run {
        ($data:expr) => {
            $data.export_fragments(
                Some(&barcodes),
                &group_by,
                selections,
                min_frag_length,
                max_frag_length,
                dir,
                prefix,
                suffix,
                compression.map(|x| utils::Compression::from_str(x).unwrap()),
                compression_level,
            )
        };
    }
    crate::with_anndata!(&anndata, run)
}

#[pyfunction]
#[pyo3(signature = (anndata, group_by, resolution, dir, prefix, suffix, output_format,
       strategy, selections=None, blacklist=None, normalization=None, include_for_norm=None,
       exclude_for_norm=None, min_frag_length=None, max_frag_length=None, smooth_base=None,
       compression=None, compression_level=None, temp_dir=None, num_threads=None))]
pub fn export_coverage(
    anndata: AnnDataLike,
    group_by: Vec<PyBackedStr>,
    resolution: usize,
    dir: PathBuf,
    prefix: &str,
    suffix: &str,
    output_format: &str,
    strategy: &str,
    selections: Option<HashSet<PyBackedStr>>,
    blacklist: Option<PathBuf>,
    normalization: Option<&str>,
    include_for_norm: Option<&Bound<'_, PyAny>>,
    exclude_for_norm: Option<&Bound<'_, PyAny>>,
    min_frag_length: Option<u64>,
    max_frag_length: Option<u64>,
    smooth_base: Option<u64>,
    compression: Option<&str>,
    compression_level: Option<u32>,
    temp_dir: Option<PathBuf>,
    num_threads: Option<usize>,
) -> Result<HashMap<String, PathBuf>> {
    let group_by = group_by.iter().map(|x| x.as_ref()).collect();
    let selections = selections
        .as_ref()
        .map(|s| s.iter().map(|x| x.as_ref()).collect());
    let include_for_norm = include_for_norm.as_ref().map(|s| {
        read_genomic_ranges(s)
            .unwrap()
            .into_iter()
            .map(|x| (x, ()))
            .collect()
    });
    let exclude_for_norm = exclude_for_norm.as_ref().map(|s| {
        read_genomic_ranges(s)
            .unwrap()
            .into_iter()
            .map(|x| (x, ()))
            .collect()
    });

    let black: Option<GIntervalMap<()>> = blacklist.map(|black| {
        Reader::new(utils::open_file_for_read(black), None)
            .into_records::<GenomicRange>()
            .map(|x| (x.unwrap(), ()))
            .collect()
    });

    let normalization = normalization.map(|x| Normalization::from_str(x).unwrap());
    let output_format = CoverageOutputFormat::from_str(output_format).unwrap();

    macro_rules! run {
        ($data:expr) => {
            $data.export_coverage(
                &group_by,
                selections,
                resolution,
                black.as_ref(),
                normalization,
                include_for_norm.as_ref(),
                exclude_for_norm.as_ref(),
                min_frag_length,
                max_frag_length,
                strategy.try_into()?,
                smooth_base,
                dir,
                prefix,
                suffix,
                output_format,
                compression.map(|x| utils::Compression::from_str(x).unwrap()),
                compression_level,
                temp_dir,
                num_threads,
            )
        };
    }
    crate::with_anndata!(&anndata, run)
}

#[pyfunction]
#[pyo3(signature = (adata, region, groups, bin_size=100, normalization=Some("cpm".to_owned())))]
pub fn get_coverage(
    adata: AnnDataLike,
    region: &str,
    groups: Vec<String>,
    bin_size: u64,
    normalization: Option<String>,
) -> Result<HashMap<String, Vec<f64>>> {
    let normalization = match normalization.as_deref() {
        None => None,
        Some(x) if x.eq_ignore_ascii_case("cpm") => Some(Normalization::CPM),
        Some(x) => bail!("unknown normalization method for get_coverage: {}", x),
    };
    macro_rules! run {
        ($data:expr) => {
            get_coverage_helper($data, region, &groups, bin_size, normalization)
        };
    }
    crate::with_anndata!(&adata, run)
}

/// Tn5 insertion positions of a fragment: both ends of a paired fragment, the 5' end
/// of a single-end read. The definition is `Fragment::to_insertions`; it is repeated
/// here to avoid allocating a `GenomicRange` per insertion of every fragment read.
fn insertion_positions(fragment: &Fragment) -> (u64, Option<u64>) {
    match fragment {
        Fragment::Paired(x) => (x.start, Some(x.end - 1)),
        Fragment::Single(x) => match x.strand {
            Strand::Forward => (x.start, None),
            Strand::Reverse => (x.end - 1, None),
        },
    }
}

fn get_coverage_helper<A: SnapData>(
    adata: &A,
    region: &str,
    groups: &[String],
    bin_size: u64,
    normalization: Option<Normalization>,
) -> Result<HashMap<String, Vec<f64>>> {
    ensure!(
        adata.n_obs()? == groups.len(),
        "Length of groups must match number of cells"
    );
    ensure!(bin_size >= 1, "bin_size must be at least 1");

    // A malformed or inverted region used to abort the interpreter here: the
    // first through `unwrap`, the second through `region.len()` underflowing
    // into an allocation of 2^64 bins.
    let region = GenomicRange::from_str(region)
        .map_err(|_| anyhow!("could not read '{}' as chrom:start-end", region))?;
    ensure!(
        region.end() > region.start(),
        "region {} is empty: its end must be after its start",
        region.pretty_show()
    );
    let n_bins = region.len().div_ceil(bin_size) as usize;
    let mut total_insertions = HashMap::new();
    let mut counts = HashMap::new();
    adata
        .get_fragment_iter(1000)?
        .into_fragment_groups(|i| &groups[i])
        .try_for_each(|frags| {
            frags?.into_iter().for_each(|(k, frags)| {
                let total = total_insertions.entry(k.to_string()).or_insert(0u64);
                let count = counts.entry(k.to_string()).or_insert(vec![0.0; n_bins]);

                frags.iter().for_each(|(_, f)| {
                    let (first, second) = insertion_positions(f);
                    // The total is the group's library size in insertions, the
                    // denominator of the CPM scaling below, so it counts every
                    // insertion of the group. Only the track is restricted to
                    // the region, and only fragments on its own chromosome count.
                    let in_region = f.chrom() == region.chrom();
                    std::iter::once(first)
                        .chain(second)
                        .for_each(|pos| {
                            *total += 1;
                            if in_region && pos >= region.start() && pos < region.end() {
                                count[((pos - region.start()) / bin_size) as usize] += 1.0;
                            }
                        });
                });
            });
            anyhow::Ok(())
        })?;

    if let Some(Normalization::CPM) = normalization {
        counts.iter_mut().for_each(|(k, v)| {
            let total = *total_insertions.get(k).unwrap() as f64 / 1e6;
            if total > 0.0 {
                v.iter_mut().for_each(|x| *x /= total);
            }
        });
    }
    Ok(counts)
}


/// Centred window sums of each group's insertions over one region.
///
/// For each group, the largest sum of a window reaching `left` bases left and
/// `right` bases right of each base, over each stretch of `step` bases of the
/// region, the last cut at its end (`snapatac2_core::export::window_maxima`).
/// Only the insertions within reach of the region are kept, so memory grows
/// with them, not with the width of the region. `normalization="cpm"` divides
/// each group by its insertions over the whole genome, per million, as
/// `get_coverage` does.
#[pyfunction]
#[pyo3(signature = (adata, region, groups, left, right, step, normalization=Some("cpm".to_owned())))]
pub fn get_window_coverage(
    adata: AnnDataLike,
    region: &str,
    groups: Vec<String>,
    left: u64,
    right: u64,
    step: u64,
    normalization: Option<String>,
) -> Result<HashMap<String, Vec<f64>>> {
    let normalization = match normalization.as_deref() {
        None => None,
        Some(x) if x.eq_ignore_ascii_case("cpm") => Some(Normalization::CPM),
        Some(x) => bail!("unknown normalization method for get_window_coverage: {}", x),
    };
    macro_rules! run {
        ($data:expr) => {
            get_window_coverage_helper($data, region, &groups, left, right, step, normalization)
        };
    }
    crate::with_anndata!(&adata, run)
}

fn get_window_coverage_helper<A: SnapData>(
    adata: &A,
    region: &str,
    groups: &[String],
    left: u64,
    right: u64,
    step: u64,
    normalization: Option<Normalization>,
) -> Result<HashMap<String, Vec<f64>>> {
    ensure!(
        adata.n_obs()? == groups.len(),
        "Length of groups must match number of cells"
    );
    ensure!(step >= 1, "step must be at least 1");
    let region = GenomicRange::from_str(region)
        .map_err(|_| anyhow!("could not read '{}' as chrom:start-end", region))?;
    ensure!(
        region.end() > region.start(),
        "region {} is empty: its end must be after its start",
        region.pretty_show()
    );
    // Insertions this far outside the region still reach a window inside it.
    let lo = region.start().saturating_sub(left);
    let hi = region.end() + right;
    let mut totals: HashMap<String, u64> = HashMap::new();
    let mut found: HashMap<String, Vec<u64>> = HashMap::new();
    adata
        .get_fragment_iter(1000)?
        .into_fragment_groups(|i| &groups[i])
        .try_for_each(|frags| {
            frags?.into_iter().for_each(|(k, frags)| {
                let total = totals.entry(k.to_string()).or_insert(0);
                let positions = found.entry(k.to_string()).or_default();
                frags.iter().for_each(|(_, f)| {
                    let (first, second) = insertion_positions(f);
                    // As in `get_coverage`, the total counts every insertion of
                    // the group, the CPM denominator.
                    let here = f.chrom() == region.chrom();
                    std::iter::once(first).chain(second).for_each(|pos| {
                        *total += 1;
                        if here && pos >= lo && pos < hi {
                            positions.push(pos);
                        }
                    });
                });
            });
            anyhow::Ok(())
        })?;

    Ok(found
        .into_iter()
        .map(|(k, mut positions)| {
            positions.sort_unstable();
            // One entry per position, holding its number of insertions.
            let mut bases: Vec<(u64, f64)> = Vec::new();
            for pos in positions {
                match bases.last_mut() {
                    Some((at, n)) if *at == pos => *n += 1.0,
                    _ => bases.push((pos, 1.0)),
                }
            }
            let mut sums = snapatac2_core::export::window_maxima(
                &bases,
                region.start(),
                region.end(),
                left,
                right,
                step,
            );
            if let Some(Normalization::CPM) = normalization {
                let total = totals[&k] as f64 / 1e6;
                if total > 0.0 {
                    sums.iter_mut().for_each(|x| *x /= total);
                }
            }
            (k, sums)
        })
        .collect())
}

/// Centred window sums of stored bigWig tracks over one region, one vector
/// per file: for each stretch of `step` bases, the largest sum of a window
/// reaching `left` bases left and `right` bases right of a base
/// (`snapatac2_core::export::window_maxima`). Memory grows with the values
/// stored near the region, not with its width.
#[pyfunction]
#[pyo3(signature = (files, region, left, right, step))]
pub fn read_coverage_window(
    files: Vec<String>,
    region: &str,
    left: u64,
    right: u64,
    step: u64,
) -> Result<Vec<Vec<f64>>> {
    let region = GenomicRange::from_str(region)
        .map_err(|_| anyhow!("could not read '{}' as chrom:start-end", region))?;
    snapatac2_core::export::read_coverage_window(&files, &region, left, right, step)
}


/// Read binned coverage of one region from stored bigWig tracks.
///
/// One vector per file, in the order the files are given, each holding
/// `ceil((end - start) / bin_size)` values. A base with no data counts as 0,
/// and so does a whole chromosome the file does not carry, which is not an
/// error: a track of one group need not reach every chromosome.
///
/// A bin's value is the sum over its bases, so for the 1 bp insertion tracks
/// that `ex.pseudobulk_coverage` writes it is the number of insertions in the
/// bin. Reading costs the size of the region, not the number of fragments
/// behind it, which is what `pl.coverage` pays.
#[pyfunction]
#[pyo3(signature = (files, region, bin_size=100))]
pub fn read_coverage_region(
    files: Vec<String>,
    region: &str,
    bin_size: u64,
) -> Result<Vec<Vec<f64>>> {
    let region = GenomicRange::from_str(region)
        .map_err(|_| anyhow!("could not read '{}' as chrom:start-end", region))?;
    snapatac2_core::export::read_coverage_region(&files, &region, bin_size)
}

/// The total signal of each stored track, read from its header.
///
/// For the 1 bp insertion tracks that `ex.pseudobulk_coverage` writes this is
/// the group's total number of insertions.
#[pyfunction]
pub fn read_coverage_totals(files: Vec<String>) -> Result<Vec<f64>> {
    snapatac2_core::export::read_coverage_totals(&files)
}
