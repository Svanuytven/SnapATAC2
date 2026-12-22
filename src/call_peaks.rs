use crate::utils::AnnDataLike;

use anyhow::{bail, Context};
use bed_utils::bed::{BroadPeak, NarrowPeak, Strand};
use bed_utils::extsort::{ExternalChunk, ExternalChunkBuilder};
use indicatif::{ProgressIterator, ProgressStyle};
use itertools::Itertools;
use polars::prelude::Column;
use pyo3::ffi::c_str;
use snapatac2_core::utils;
use snapatac2_core::{
    preprocessing::Fragment,
    utils::{clip_peak, merge_peaks},
    SnapData,
};

use anndata::Backend;
use anndata_hdf5::H5;
use anyhow::{ensure, Result};
use bed_utils::bed::{
    io::Reader,
    map::{GIntervalIndexSet, GIntervalMap},
    BEDLike, GenomicRange,
};
use polars::prelude::{DataFrame, DataType};
use pyo3::{prelude::*, pybacked::PyBackedStr};
use pyo3_polars::PyDataFrame;
use rayon::iter::{IntoParallelIterator, ParallelIterator};
use std::collections::HashSet;
use std::sync::{Arc, Mutex};
use std::{collections::HashMap, ops::Deref, path::PathBuf};

#[pyfunction]
pub fn py_merge_peaks<'py>(
    peaks: HashMap<String, PyDataFrame>,
    chrom_sizes: HashMap<String, u64>,
    half_width: u64,
) -> Result<PyDataFrame> {
    let peak_list: Vec<_> = peaks
        .into_iter()
        .map(|(key, peaks)| {
            let ps = dataframe_to_narrow_peaks(&peaks.into())?;
            Ok((key, ps))
        })
        .collect::<Result<_>>()?;

    let chrom_sizes = chrom_sizes.into_iter().collect();
    let peaks: Vec<_> = merge_peaks(peak_list.iter().flat_map(|x| x.1.clone()), half_width)
        .flatten()
        .map(|x| clip_peak(x, &chrom_sizes))
        .collect();

    let n = peaks.len();
    let peaks_str = Column::new(
        "Peaks".into(),
        peaks
            .iter()
            .map(|x| x.to_genomic_range().pretty_show())
            .collect::<Vec<_>>(),
    );
    let peaks_index: GIntervalIndexSet = peaks.into_iter().collect();
    let iter = peak_list.iter().map(|(key, ps)| {
        let mut values = vec![false; n];
        ps.into_iter().for_each(|bed| {
            peaks_index
                .find_index_of(bed)
                .for_each(|i| values[i] = true);
        });
        Column::new(key.into(), values)
    });
    Ok(PyDataFrame(DataFrame::new_infer_height(
        std::iter::once(peaks_str).chain(iter).collect(),
    )?))
}

/// Count the replicates a peak was called in, or None if it is dropped.
///
/// ArchR keeps a peak found in `reproducibility` of the replicates
/// (`R/ReproduciblePeakSet.R`, line 697). Requiring every replicate, as this
/// module used to, gets stricter as replicates are added, so groups split into
/// different numbers of pseudobulks end up held to different standards.
fn count_replicates<B: BEDLike>(
    peak: &B,
    blacklist: &GIntervalMap<()>,
    replicates: &[GIntervalMap<()>],
    min_replicates: usize,
) -> Option<u32> {
    if blacklist.is_overlapped(peak) {
        return None;
    }
    let n = replicates.iter().filter(|x| x.is_overlapped(peak)).count();
    (n >= min_replicates).then_some(n as u32)
}

#[pyfunction]
#[pyo3(signature = (peaks, replicates, blacklist=None, min_replicates=None))]
pub fn find_reproducible_peaks<'py>(
    peaks: &Bound<'py, PyAny>,
    replicates: Vec<Bound<'py, PyAny>>,
    blacklist: Option<PathBuf>,
    min_replicates: Option<usize>,
) -> Result<PyDataFrame> {
    let black: GIntervalMap<_> = if let Some(black) = blacklist {
        Reader::new(utils::open_file_for_read(black), None)
            .into_records::<GenomicRange>()
            .map(|x| (x.unwrap(), ()))
            .collect()
    } else {
        GIntervalMap::new()
    };
    let replicates = replicates
        .into_iter()
        .map(|x| {
            GIntervalMap::from_iter(get_genomic_ranges(&x).unwrap().into_iter().map(|x| (x, ())))
        })
        .collect::<Vec<_>>();

    // None keeps the old rule, every replicate, for any caller that does not ask.
    let min_replicates = min_replicates.unwrap_or(replicates.len());
    ensure!(
        min_replicates <= replicates.len(),
        "min_replicates is {} but {} replicates were given",
        min_replicates,
        replicates.len(),
    );

    if let Ok(peaks) = get_narrow_peaks(peaks) {
        let kept: Vec<_> = peaks
            .into_iter()
            .filter_map(|x| {
                count_replicates(&x, &black, &replicates, min_replicates).map(|n| (x, n))
            })
            .collect();
        let counts: Vec<u32> = kept.iter().map(|(_, n)| *n).collect();
        let mut df = narrow_peak_to_dataframe(kept.into_iter().map(|(x, _)| x))?;
        df.with_column(Column::new("n_replicates".into(), counts))?;
        Ok(PyDataFrame(df))
    } else {
        let peaks = get_broad_peaks(peaks)?;
        let kept: Vec<_> = peaks
            .into_iter()
            .filter_map(|x| {
                count_replicates(&x, &black, &replicates, min_replicates).map(|n| (x, n))
            })
            .collect();
        let counts: Vec<u32> = kept.iter().map(|(_, n)| *n).collect();
        let mut df = broad_peak_to_dataframe(kept.into_iter().map(|(x, _)| x))?;
        df.with_column(Column::new("n_replicates".into(), counts))?;
        Ok(PyDataFrame(df))
    }
}

/// Keep the best of any overlapping set of peaks, ranked by `rank_by`.
///
/// Each summit is extended by `half_width` on both sides, giving peaks of
/// `2 * half_width + 1` bp, then the best-ranked peak is kept, everything
/// overlapping it is dropped, and the same is done to what remains. This is
/// ArchR's `nonOverlappingGR` (`R/GRangesUtils.R`, line 98).
///
/// `rank_by` names the column to rank by. `p_value` is `-log10(p)`, so higher
/// is better, and reproduces what `merge_peaks` does. A quantile column
/// reproduces ArchR's second pass, which ranks the peaks of different
/// replicates against each other by their within-replicate quantile rather than
/// by raw significance, so that a deeply sequenced replicate does not win every
/// contest.
///
/// Returns the row indices that survive, so the caller keeps every column of
/// its own table. Extending is symmetric about the summit and therefore
/// idempotent: a table that has already been extended can be passed again.
#[pyfunction]
#[pyo3(signature = (peaks, half_width=250, rank_by="p_value"))]
pub fn nonoverlapping_peak_indices(peaks: PyDataFrame, half_width: u64, rank_by: &str) -> Result<Vec<u64>> {
    let df: DataFrame = peaks.into();
    let chroms = df.column("chrom")?.str()?;
    // Cast rather than demand u64, so a table built by hand works too.
    let starts = df.column("start")?.cast(&DataType::UInt64)?;
    let starts = starts.u64()?;
    let summits = df.column("peak")?.cast(&DataType::UInt64)?;
    let summits = summits.u64()?;
    let ranks = df
        .column(rank_by)
        .with_context(|| {
            format!(
                "peak table has no column '{}'; it has {:?}",
                rank_by,
                df.get_column_names()
            )
        })?
        .cast(&DataType::Float64)
        .with_context(|| format!("column '{}' is not numeric", rank_by))?;
    let ranks = ranks.f64()?;

    // (row, chrom, start, end, rank). Ranked in memory: this is one group's
    // peaks, already a materialized table, so there is nothing to stream.
    let mut items: Vec<(u64, &str, u64, u64, f64)> = Vec::with_capacity(df.height());
    for i in 0..df.height() {
        let summit = starts.get(i).context("start is null")? + summits.get(i).context("peak is null")?;
        items.push((
            i as u64,
            chroms.get(i).context("chrom is null")?,
            summit.saturating_sub(half_width),
            summit + half_width + 1,
            // A null or NaN rank loses every contest rather than aborting the
            // call or, in the case of NaN, comparing equal to every other rank
            // and so evicting better peaks.
            ranks
                .get(i)
                .filter(|x| !x.is_nan())
                .unwrap_or(f64::NEG_INFINITY),
        ));
    }
    items.sort_unstable_by(|a, b| a.1.cmp(b.1).then(a.2.cmp(&b.2)).then(a.0.cmp(&b.0)));

    let mut kept = Vec::new();
    let mut cluster: Vec<(u64, u64, u64, f64)> = Vec::new();
    let mut cluster_chrom = "";
    let mut cluster_end = 0;
    for (row, chrom, start, end, rank) in items {
        // A new cluster starts where nothing can reach: the peaks are sorted by
        // start, so an interval beginning at or after every end seen so far
        // cannot overlap any of them.
        if chrom != cluster_chrom || start >= cluster_end {
            resolve_cluster(&mut cluster, &mut kept);
            cluster_chrom = chrom;
            cluster_end = end;
        } else {
            cluster_end = cluster_end.max(end);
        }
        cluster.push((row, start, end, rank));
    }
    resolve_cluster(&mut cluster, &mut kept);
    kept.sort_unstable();
    Ok(kept)
}

/// Greedily keep the best of one overlapping cluster, then its survivors.
///
/// Ties go to the earlier row, as ArchR's `order(..., decreasing = TRUE)` keeps
/// the input order within ties.
fn resolve_cluster(cluster: &mut Vec<(u64, u64, u64, f64)>, kept: &mut Vec<u64>) {
    while !cluster.is_empty() {
        let best = cluster
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| {
                a.3.partial_cmp(&b.3)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(b.0.cmp(&a.0))
            })
            .map(|(i, _)| i)
            .unwrap();
        let (row, start, end, _) = cluster.swap_remove(best);
        kept.push(row);
        cluster.retain(|(_, s, e, _)| *e <= start || *s >= end);
    }
}

#[pyfunction]
#[pyo3(signature = (peaks, blacklist=None))]
pub fn fetch_peaks<'py>(
    peaks: HashMap<String, Bound<'py, PyAny>>,
    blacklist: Option<PathBuf>,
) -> Result<HashMap<String, PyDataFrame>> {
    let black: GIntervalMap<_> = if let Some(black) = blacklist {
        Reader::new(utils::open_file_for_read(black), None)
            .into_records::<GenomicRange>()
            .map(|x| (x.unwrap(), ()))
            .collect()
    } else {
        GIntervalMap::new()
    };
    peaks
        .into_iter()
        .map(|(key, peaks)| {
            let ps = get_narrow_peaks(&peaks)?
                .into_iter()
                .filter(|x| !black.is_overlapped(x))
                .collect::<Vec<_>>();
            Ok((key, PyDataFrame(narrow_peak_to_dataframe(ps)?)))
        })
        .collect::<Result<_>>()
}

/// Convert dataframe to narrowpeak
fn dataframe_to_narrow_peaks(df: &DataFrame) -> Result<Vec<NarrowPeak>> {
    let chroms = df.column("chrom")?.str()?;
    let starts = df.column("start")?.u64()?;
    let ends = df.column("end")?.u64()?;
    let names = df.column("name")?.str()?;
    let scores = df.column("score")?.u16()?;
    let strands = df.column("strand")?.str()?;
    let signal_values = df.column("signal_value")?.f64()?;
    let p_values = df.column("p_value")?.f64()?;
    let q_values = df.column("q_value")?.f64()?;
    let peaks = df.column("peak")?.u64()?;

    let mut narrow_peaks = Vec::with_capacity(df.height());
    for i in 0..df.height() {
        narrow_peaks.push(NarrowPeak {
            chrom: chroms.get(i).map(|x| x.to_string()).unwrap(),
            start: starts.get(i).unwrap(),
            end: ends.get(i).unwrap(),
            name: names
                .get(i)
                .and_then(|x| if x == "." { None } else { Some(x.to_string()) }),
            score: scores.get(i).map(|x| (x as u16).try_into().unwrap()),
            strand: strands.get(i).and_then(|x| {
                if x == "." {
                    None
                } else {
                    Some(x.parse().unwrap())
                }
            }),
            signal_value: signal_values.get(i).unwrap(),
            p_value: p_values.get(i),
            q_value: q_values.get(i),
            peak: peaks.get(i).unwrap(),
        });
    }

    Ok(narrow_peaks)
}

fn narrow_peak_to_dataframe<I: IntoIterator<Item = NarrowPeak>>(
    narrow_peaks: I,
) -> Result<DataFrame> {
    // Separate Vec collections for each column
    let mut chroms = Vec::new();
    let mut starts = Vec::new();
    let mut ends = Vec::new();
    let mut names = Vec::new();
    let mut scores = Vec::new();
    let mut strands = Vec::new();
    let mut signal_values = Vec::new();
    let mut p_values = Vec::new();
    let mut q_values = Vec::new();
    let mut peaks = Vec::new();

    for narrow_peak in narrow_peaks {
        chroms.push(narrow_peak.chrom);
        starts.push(narrow_peak.start);
        ends.push(narrow_peak.end);
        names.push(narrow_peak.name.unwrap_or(".".to_string()));
        scores.push(narrow_peak.score.map(|x| u16::from(x)));
        strands.push(
            narrow_peak
                .strand
                .map_or(".".to_string(), |x| x.to_string()),
        );
        signal_values.push(narrow_peak.signal_value);
        p_values.push(narrow_peak.p_value);
        q_values.push(narrow_peak.q_value);
        peaks.push(narrow_peak.peak);
    }

    // Create a DataFrame from the collected Vecs
    let df = DataFrame::new_infer_height(vec![
        Column::new("chrom".into(), chroms),
        Column::new("start".into(), starts),
        Column::new("end".into(), ends),
        Column::new("name".into(), names),
        Column::new("score".into(), scores),
        Column::new("strand".into(), strands),
        Column::new("signal_value".into(), signal_values),
        Column::new("p_value".into(), p_values),
        Column::new("q_value".into(), q_values),
        Column::new("peak".into(), peaks),
    ])?;

    Ok(df)
}

fn broad_peak_to_dataframe<I: IntoIterator<Item = BroadPeak>>(peaks: I) -> Result<DataFrame> {
    // Separate Vec collections for each column
    let mut chroms = Vec::new();
    let mut starts = Vec::new();
    let mut ends = Vec::new();
    let mut names = Vec::new();
    let mut scores = Vec::new();
    let mut strands = Vec::new();
    let mut signal_values = Vec::new();
    let mut p_values = Vec::new();
    let mut q_values = Vec::new();

    for peak in peaks {
        chroms.push(peak.chrom);
        starts.push(peak.start);
        ends.push(peak.end);
        names.push(peak.name.unwrap_or(".".to_string()));
        scores.push(peak.score.map(|x| u16::from(x)));
        strands.push(peak.strand.map_or(".".to_string(), |x| x.to_string()));
        signal_values.push(peak.signal_value);
        p_values.push(peak.p_value);
        q_values.push(peak.q_value);
    }

    // Create a DataFrame from the collected Vecs
    let df = DataFrame::new_infer_height(vec![
        Column::new("chrom".into(), chroms),
        Column::new("start".into(), starts),
        Column::new("end".into(), ends),
        Column::new("name".into(), names),
        Column::new("score".into(), scores),
        Column::new("strand".into(), strands),
        Column::new("signal_value".into(), signal_values),
        Column::new("p_value".into(), p_values),
        Column::new("q_value".into(), q_values),
    ])?;

    Ok(df)
}

fn get_genomic_ranges<'py>(peak_io_obj: &Bound<'py, PyAny>) -> Result<Vec<GenomicRange>> {
    peak_io_obj
        .getattr("peaks")?
        .cast::<pyo3::types::PyDict>()
        .unwrap()
        .iter()
        .flat_map(|(chr, peaks)| {
            let chrom = String::from_utf8(chr.extract().unwrap()).unwrap();
            peaks
                .cast::<pyo3::types::PyList>()
                .unwrap()
                .iter()
                .map(|peak| {
                    let start = peak.get_item("start")?.extract::<u64>()?;
                    let end = peak.get_item("end")?.extract::<u64>()?;
                    Ok(GenomicRange::new(chrom.clone(), start, end))
                })
                .collect::<Vec<_>>()
        })
        .collect()
}

fn get_narrow_peaks<'py>(peak_io_obj: &Bound<'py, PyAny>) -> Result<Vec<NarrowPeak>> {
    peak_io_obj
        .getattr("peaks")?
        .cast::<pyo3::types::PyDict>()
        .unwrap()
        .iter()
        .flat_map(|(chr, peaks)| {
            let chrom = String::from_utf8(chr.extract().unwrap()).unwrap();
            peaks
                .cast::<pyo3::types::PyList>()
                .unwrap()
                .iter()
                .map(|peak| {
                    let start = peak.get_item("start")?.extract::<u64>()?;
                    let end = peak.get_item("end")?.extract::<u64>()?;
                    let fc = peak.get_item("fc")?.extract::<f64>()?;
                    let score = peak.get_item("score")?.extract::<f64>()? * 10.0;
                    let p_value = peak.get_item("pscore")?.extract::<f64>()?;
                    let q_value = peak.get_item("qscore")?.extract::<f64>()?;
                    let peak = peak.get_item("summit")?.extract::<u64>()? - start;
                    Ok(NarrowPeak {
                        chrom: chrom.clone(),
                        start,
                        end,
                        name: None,
                        score: Some((score as u16).min(1000).try_into().unwrap()),
                        strand: None,
                        signal_value: fc,
                        p_value: if p_value < 0.0 { None } else { Some(p_value) },
                        q_value: if q_value < 0.0 { None } else { Some(q_value) },
                        peak,
                    })
                })
                .collect::<Vec<_>>()
        })
        .collect()
}

fn get_broad_peaks<'py>(peak_io_obj: &Bound<'py, PyAny>) -> Result<Vec<BroadPeak>> {
    peak_io_obj
        .getattr("peaks")?
        .cast::<pyo3::types::PyDict>()
        .unwrap()
        .iter()
        .flat_map(|(chr, peaks)| {
            let chrom = String::from_utf8(chr.extract().unwrap()).unwrap();
            peaks
                .cast::<pyo3::types::PyList>()
                .unwrap()
                .iter()
                .map(|peak| {
                    let start = peak.get_item("start")?.extract::<u64>()?;
                    let end = peak.get_item("end")?.extract::<u64>()?;
                    let fc = peak.get_item("fc")?.extract::<f64>()?;
                    let score = peak.get_item("score")?.extract::<f64>()? * 10.0;
                    let p_value = peak.get_item("pscore")?.extract::<f64>()?;
                    let q_value = peak.get_item("qscore")?.extract::<f64>()?;
                    Ok(BroadPeak {
                        chrom: chrom.clone(),
                        start,
                        end,
                        name: None,
                        score: Some((score as u16).min(1000).try_into().unwrap()),
                        strand: None,
                        signal_value: fc,
                        p_value: if p_value < 0.0 { None } else { Some(p_value) },
                        q_value: if q_value < 0.0 { None } else { Some(q_value) },
                    })
                })
                .collect::<Vec<_>>()
        })
        .collect()
}

#[pyfunction]
pub fn create_fwtrack_obj<'py>(
    py: Python<'py>,
    files: Vec<PathBuf>,
) -> Result<(Bound<'py, PyAny>, Vec<Bound<'py, PyAny>>)> {
    let macs = py.import("MACS3.Signal.FixWidthTrack")?;
    let merged = macs.getattr("FWTrack")?.call1((1000000,))?;
    let has_replicate = files.len() > 1;
    let replicates = files
        .into_iter()
        .map(|fl| {
            let kwargs = pyo3::types::PyDict::new(py);
            kwargs.set_item("buffer_size", 100000)?;
            let fwt = macs.getattr("FWTrack")?.call((), Some(&kwargs))?;
            let mut reader: ExternalChunk<Fragment> =
                ExternalChunk::open(std::fs::File::open(fl)?)?;
            reader.try_for_each(|x| {
                let x = x?;
                let chr = x.chrom().as_bytes();
                if x.is_single() {
                    match x.strand().unwrap() {
                        Strand::Forward => {
                            fwt.call_method1("add_loc", (chr, x.start(), 0))?;
                            if has_replicate {
                                merged.call_method1("add_loc", (chr, x.start(), 0))?;
                            }
                        }
                        Strand::Reverse => {
                            fwt.call_method1("add_loc", (chr, x.end() - 1, 1))?;
                            if has_replicate {
                                merged.call_method1("add_loc", (chr, x.end() - 1, 1))?;
                            }
                        }
                    }
                } else {
                    fwt.call_method1("add_loc", (chr, x.start(), 0))?;
                    fwt.call_method1("add_loc", (chr, x.end() - 1, 1))?;
                    if has_replicate {
                        merged.call_method1("add_loc", (chr, x.start(), 0))?;
                        merged.call_method1("add_loc", (chr, x.end() - 1, 1))?;
                    }
                }
                anyhow::Ok(())
            })?;
            fwt.call_method0("finalize")?;
            Ok(fwt)
        })
        .collect::<Result<Vec<_>>>()?;
    if has_replicate {
        merged.call_method0("finalize")?;
        Ok((merged, replicates))
    } else {
        Ok((replicates.into_iter().next().unwrap(), Vec::new()))
    }
}

#[pyfunction]
#[pyo3(signature = (anndata, dir, group_by, replicates=None, max_frag_size=None, selections=None, exclude_chroms=None))]
pub fn export_tags(
    anndata: AnnDataLike,
    dir: PathBuf,
    group_by: Vec<PyBackedStr>,
    replicates: Option<Vec<PyBackedStr>>,
    max_frag_size: Option<u64>,
    selections: Option<HashSet<String>>,
    exclude_chroms: Option<HashSet<String>>,
) -> Result<HashMap<String, Vec<PathBuf>>> {
    macro_rules! run {
        ($data:expr) => {
            _export_tags(
                $data,
                dir,
                &group_by,
                replicates.as_ref(),
                max_frag_size,
                selections,
                exclude_chroms.as_ref(),
            )
        };
    }

    crate::with_anndata!(&anndata, run)
}

fn _export_tags<D: SnapData, P: AsRef<std::path::Path>>(
    data: &D,
    dir: P,
    group_by: &Vec<PyBackedStr>,
    replicates: Option<&Vec<PyBackedStr>>,
    max_frag_size: Option<u64>,
    selections: Option<HashSet<String>>,
    exclude_chroms: Option<&HashSet<String>>,
) -> Result<HashMap<String, Vec<PathBuf>>> {
    // Get keys
    ensure!(data.n_obs()? == group_by.len(), "lengths differ");
    let keys: Vec<(&str, &str)> = match replicates {
        Some(rep) => group_by
            .iter()
            .zip(rep.iter())
            .map(|(x, y)| (x.as_ref(), y.as_ref()))
            .collect(),
        None => group_by.iter().map(|x| (x.as_ref(), "")).collect(),
    };
    let mut unique_keys: HashSet<(&str, &str)> = keys.iter().cloned().unique().collect();

    // Create output files
    if let Some(select) = selections {
        unique_keys.retain(|x| select.contains(x.0));
    }
    std::fs::create_dir_all(dir.as_ref())
        .with_context(|| format!("cannot create directory: {}", dir.as_ref().display()))?;
    let files = unique_keys
        .into_iter()
        .map(|(a, b)| {
            let filename = format!("{}_{}.bin", a, b);
            if !sanitize_filename::is_sanitized(&filename) {
                bail!("invalid filename: {}", filename);
            }
            let filename = dir.as_ref().join(&filename);
            let writer = ExternalChunkBuilder::new(std::fs::File::create(&filename)?, 1)?;
            let val = (filename, Arc::new(Mutex::new(writer)));
            Ok(((a, b), val))
        })
        .collect::<Result<HashMap<_, _>>>()?;

    // Export
    let style = ProgressStyle::with_template(
        "[{elapsed}] {bar:40.cyan/blue} {pos:>7}/{len:7} (eta: {eta})",
    )?;
    let mut fragments = data.get_fragment_iter(1000)?;
    if let Some(max_size) = max_frag_size {
        fragments = fragments.max_fragment_size(max_size);
    }
    fragments
        .into_fragment_groups(|x| keys[x])
        .progress_with_style(style)
        .try_for_each(|vals| {
            vals?.into_par_iter().for_each(|(i, beds)| {
                if let Some((_, fl)) = files.get(&i) {
                    let mut fl = fl.lock().unwrap();
                    // ArchR leaves chrM and chrY out when it writes the
                    // insertions, not after calling, so the excluded reads do
                    // not count toward the background rate either
                    // (`R/ReproduciblePeakSet.R`, line 744).
                    beds.into_iter()
                        .filter(|bed| {
                            exclude_chroms
                                .map_or(true, |ex| !ex.contains(bed.1.chrom()))
                        })
                        .for_each(|bed| fl.add(bed.1).unwrap());
                }
            });
            anyhow::Ok(())
        })?;
    let mut result = HashMap::new();
    files.into_iter().for_each(|((a, _), (filename, builder))| {
        Arc::into_inner(builder)
            .unwrap()
            .into_inner()
            .unwrap()
            .finish()
            .unwrap();
        result
            .entry(a.to_owned())
            .or_insert_with(Vec::new)
            .push(filename);
    });
    Ok(result)
}

#[pyfunction]
#[pyo3(signature = (anndata, macs3_options, max_frag_size=None))]
pub fn call_peaks_bulk<'py>(
    py: Python<'py>,
    anndata: AnnDataLike,
    macs3_options: &Bound<'_, PyAny>,
    max_frag_size: Option<u64>,
) -> Result<PyDataFrame> {
    macro_rules! run {
        ($data:expr) => {
            _call_peaks_bulk(py, $data, macs3_options, max_frag_size)
        };
    }
    let peaks = crate::with_anndata!(&anndata, run)?;

    Ok(PyDataFrame(narrow_peak_to_dataframe(peaks)?))
}

fn _call_peaks_bulk<'py, D: SnapData>(
    py: Python<'py>,
    data: &D,
    macs3_options: &Bound<'_, PyAny>,
    max_frag_size: Option<u64>,
) -> Result<Vec<NarrowPeak>> {
    let macs = py.import("MACS3.Signal.FixWidthTrack")?;
    let kwargs = pyo3::types::PyDict::new(py);
    kwargs.set_item("buffer_size", 100000)?;
    let fwt = macs.getattr("FWTrack")?.call((), Some(&kwargs))?;

    let style = ProgressStyle::with_template(
        "[{elapsed}] {bar:40.cyan/blue} {pos:>7}/{len:7} (eta: {eta})",
    )?;
    let mut fragments = data.get_fragment_iter(1000)?;
    if let Some(max_size) = max_frag_size {
        fragments = fragments.max_fragment_size(max_size);
    }
    fragments
        .into_fragments()
        .progress_with_style(style)
        .try_for_each(|vals| {
            vals?.0.into_iter().flatten().try_for_each(|x| {
                let chr = x.chrom().as_bytes();
                if x.is_single() {
                    match x.strand().unwrap() {
                        Strand::Forward => {
                            fwt.call_method1("add_loc", (chr, x.start(), 0))?;
                        }
                        Strand::Reverse => {
                            fwt.call_method1("add_loc", (chr, x.end() - 1, 1))?;
                        }
                    }
                } else {
                    fwt.call_method1("add_loc", (chr, x.start(), 0))?;
                    fwt.call_method1("add_loc", (chr, x.end() - 1, 1))?;
                }
                anyhow::Ok(())
            })
        })?;
    fwt.call_method0("finalize")?;

    let outputs = pyo3::types::PyDict::new(py);
    let inputs = pyo3::types::PyDict::new(py);
    inputs.set_item("fwt", fwt)?;
    inputs.set_item("options", macs3_options)?;
    py.run(
        c_str!(
            r#"
from MACS3.Signal.PeakDetect import PeakDetect
peakdetect = PeakDetect(treat=fwt, opt=options)
peakdetect.call_peaks()
peakdetect.peaks.filter_fc(fc_low=options.fecutoff)
peaks = peakdetect.peaks
"#
        ),
        Some(&inputs),
        Some(&outputs),
    )?;
    get_narrow_peaks(&outputs.get_item("peaks")?.unwrap())
}
