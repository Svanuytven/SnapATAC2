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
