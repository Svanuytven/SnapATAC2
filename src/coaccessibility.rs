use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};
use snapatac2_core::coaccessibility::{self, GroupMatrix, GroupSums, MatchedFdr};

fn value_error(e: anyhow::Error) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn pool(n_jobs: usize) -> PyResult<rayon::ThreadPool> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(n_jobs.max(1))
        .build()
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

fn to_u32(values: impl Iterator<Item = i64>, what: &str) -> PyResult<Vec<u32>> {
    values
        .map(u32::try_from)
        .collect::<Result<_, _>>()
        .map_err(|_| PyValueError::new_err(format!("{what} out of range")))
}

fn rows<'py>(py: Python<'py>, values: Vec<u32>, n_cols: usize) -> PyResult<Bound<'py, PyArray2<i64>>> {
    let n_rows = if n_cols == 0 { 0 } else { values.len() / n_cols };
    let values: Vec<i64> = values.into_iter().map(i64::from).collect();
    let array = ndarray::Array2::from_shape_vec((n_rows, n_cols), values)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(array.into_pyarray(py))
}

/// The seed cells of the co-accessibility groups, 0-based, in the order drawn.
#[pyfunction]
pub fn coaccessibility_seed_cells<'py>(
    py: Python<'py>,
    n_cells: usize,
    n_seeds: usize,
    seed: u64,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let cells = coaccessibility::seed_cells(n_cells, n_seeds, seed).map_err(value_error)?;
    let cells: Vec<i64> = cells.into_iter().map(i64::from).collect();
    Ok(cells.into_pyarray(py))
}

/// Each seed cell's `k` nearest cells by Euclidean distance, itself included,
/// as seeds x `k`, 0-based, nearest first. `embedding` is cells x dimensions,
/// C-contiguous.
#[pyfunction]
#[pyo3(signature = (embedding, seeds, k, n_jobs=8))]
pub fn coaccessibility_nearest_cells<'py>(
    py: Python<'py>,
    embedding: PyReadonlyArray2<'py, f64>,
    seeds: PyReadonlyArray1<'py, i64>,
    k: usize,
    n_jobs: usize,
) -> PyResult<Bound<'py, PyArray2<i64>>> {
    let n_dims = embedding.as_array().ncols();
    let values = embedding
        .as_slice()
        .map_err(|_| PyValueError::new_err("the embedding must be C-contiguous"))?;
    let seeds = to_u32(seeds.as_array().iter().copied(), "seed cell")?;
    let pool = pool(n_jobs)?;
    let out = py
        .detach(|| pool.install(|| coaccessibility::nearest_cells(values, n_dims, &seeds, k)))
        .map_err(value_error)?;
    rows(py, out, k)
}

/// Which groups ArchR's overlap filter keeps (`determineOverlapCpp`): groups
/// is groups x k, 0-based.
#[pyfunction]
pub fn coaccessibility_non_overlapping<'py>(
    py: Python<'py>,
    groups: PyReadonlyArray2<'py, i64>,
    max_shared: usize,
) -> PyResult<Bound<'py, PyArray1<bool>>> {
    let groups = groups.as_array();
    let k = groups.ncols();
    let values = to_u32(groups.iter().copied(), "cell")?;
    let keep = coaccessibility::non_overlapping(&values, k, max_shared).map_err(value_error)?;
    Ok(keep.into_pyarray(py))
}

/// Chromosome codes for features; a negative code marks a gene without a TSS.
fn chrom_codes(values: PyReadonlyArray1<'_, i64>) -> PyResult<Vec<u32>> {
    values
        .as_array()
        .iter()
        .map(|&c| {
            if c < 0 {
                Ok(coaccessibility::NONE)
            } else {
                u32::try_from(c)
                    .ok()
                    .filter(|&c| c != coaccessibility::NONE)
                    .ok_or_else(|| PyValueError::new_err("chromosome code out of range"))
            }
        })
        .collect()
}

/// The decoy design and rates, added to a dict of pairs.
fn add_fdr(py: Python<'_>, out: &Bound<'_, PyDict>, fit: MatchedFdr) -> PyResult<()> {
    let bins = |b: Vec<u32>| -> Vec<i64> {
        b.into_iter().map(|v| if v == coaccessibility::NONE { -1 } else { v as i64 }).collect()
    };
    let flat = |samples: Vec<Vec<u32>>| -> (Vec<i64>, Vec<i64>) {
        let mut offsets = vec![0i64];
        let mut values = Vec::new();
        for s in samples {
            values.extend(s.into_iter().map(i64::from));
            offsets.push(values.len() as i64);
        }
        (values, offsets)
    };
    out.set_item("fdr", fit.fdr.into_pyarray(py))?;
    out.set_item("n_bins", fit.n_bins)?;
    out.set_item("first_bin", bins(fit.first_bin).into_pyarray(py))?;
    out.set_item("second_bin", bins(fit.second_bin).into_pyarray(py))?;
    let (values, offsets) = flat(fit.first_sample);
    out.set_item("first_sample", values.into_pyarray(py))?;
    out.set_item("first_sample_offsets", offsets.into_pyarray(py))?;
    let (values, offsets) = flat(fit.second_sample);
    out.set_item("second_sample", values.into_pyarray(py))?;
    out.set_item("second_sample_offsets", offsets.into_pyarray(py))?;
    out.set_item("stratum_pairs", fit.stratum_pairs.into_pyarray(py))?;
    out.set_item("stratum_decoys", fit.stratum_decoys.into_pyarray(py))?;
    Ok(())
}

enum Sums {
    Counts(GroupSums<f32>),
    Scaled(GroupSums<f64>),
}

/// The engine of `snapatac2.tl.co_accessibility` and
/// `snapatac2.tl.peak_to_gene_links`: built from the groups kept, fed a cells x
/// features matrix as CSR chunks of rows in order, finished, then asked for
/// pairs. With `scaled`, sums are kept in float64, for values scaled per cell
/// such as normalised expression.
#[pyclass]
pub struct CoAccessibilityKernel {
    sums: Option<Sums>,
    matrix: Option<GroupMatrix>,
    pool: rayon::ThreadPool,
}

impl CoAccessibilityKernel {
    fn matrix(&self) -> PyResult<&GroupMatrix> {
        self.matrix
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("finish the group sums first"))
    }
}

#[pymethods]
impl CoAccessibilityKernel {
    #[new]
    #[pyo3(signature = (groups, n_cells, n_features, n_jobs=8, scaled=false))]
    fn new(
        groups: PyReadonlyArray2<'_, i64>,
        n_cells: usize,
        n_features: usize,
        n_jobs: usize,
        scaled: bool,
    ) -> PyResult<Self> {
        let groups = groups.as_array();
        let values = to_u32(groups.iter().copied(), "cell")?;
        let k = groups.ncols();
        let sums = if scaled {
            Sums::Scaled(GroupSums::new(&values, k, n_cells, n_features).map_err(value_error)?)
        } else {
            Sums::Counts(GroupSums::new(&values, k, n_cells, n_features).map_err(value_error)?)
        };
        Ok(Self { sums: Some(sums), matrix: None, pool: pool(n_jobs)? })
    }

    /// Add the CSR chunk whose first row is cell `first_row`.
    fn add(
        &mut self,
        py: Python<'_>,
        first_row: usize,
        indptr: PyReadonlyArray1<'_, i64>,
        indices: PyReadonlyArray1<'_, i64>,
        data: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<()> {
        let sums = self
            .sums
            .as_mut()
            .ok_or_else(|| PyValueError::new_err("the group sums are already finished"))?;
        let (indptr, indices, data) = (
            indptr.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?,
            indices.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?,
            data.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?,
        );
        let pool = &self.pool;
        py.detach(|| {
            pool.install(|| match sums {
                Sums::Counts(s) => s.add_rows(first_row, indptr, indices, data),
                Sums::Scaled(s) => s.add_rows(first_row, indptr, indices, data),
            })
        })
        .map_err(value_error)
    }

    /// Normalise the group matrix once every cell is in. Returns the number of
    /// features that are constant across groups.
    fn finish(&mut self, py: Python<'_>) -> PyResult<usize> {
        let sums = self
            .sums
            .take()
            .ok_or_else(|| PyValueError::new_err("the group sums are already finished"))?;
        let pool = &self.pool;
        let matrix = py
            .detach(|| {
                pool.install(|| match sums {
                    Sums::Counts(s) => s.finish(),
                    Sums::Scaled(s) => s.finish(),
                })
            })
            .map_err(value_error)?;
        let constant = (0..matrix.n_features()).filter(|&p| matrix.is_constant(p)).count();
        self.matrix = Some(matrix);
        Ok(constant)
    }

    /// Each feature's variance across groups (log2 values, n - 1 denominator),
    /// 0 where it is constant.
    fn variances<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(self.matrix()?.variances().to_vec().into_pyarray(py))
    }

    /// The pairs of peaks within `max_distance`, as a dict of arrays: peak1,
    /// peak2, distance, correlation and fdr, which is empty when no stratum
    /// has a decoy on another chromosome, and the decoy design.
    fn pairs<'py>(
        &self,
        py: Python<'py>,
        chrom: PyReadonlyArray1<'py, i64>,
        centre: PyReadonlyArray1<'py, i64>,
        max_distance: u64,
        seed: u64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let matrix = self.matrix()?;
        let chrom = to_u32(chrom.as_array().iter().copied(), "chromosome code")?;
        let centre = centre.as_array().to_vec();
        let pool = &self.pool;
        let (pairs, fit) = py
            .detach(|| {
                pool.install(|| -> anyhow::Result<_> {
                    let pairs = matrix.pairs(&chrom, &centre, max_distance)?;
                    let fit = coaccessibility::matched_fdr(
                        matrix, matrix, true, &chrom, &chrom, &pairs.peak1, &pairs.peak2, &pairs.correlation, false, seed,
                    )?;
                    Ok((pairs, fit))
                })
            })
            .map_err(value_error)?;
        let out = PyDict::new(py);
        out.set_item("peak1", pairs.peak1.into_pyarray(py))?;
        out.set_item("peak2", pairs.peak2.into_pyarray(py))?;
        out.set_item("distance", pairs.distance.into_pyarray(py))?;
        out.set_item("correlation", pairs.correlation.into_pyarray(py))?;
        add_fdr(py, &out, fit)?;
        Ok(out)
    }

    /// The pairs of a gene of `genes` and a peak of this matrix whose centre
    /// is within `max_distance` of the gene's TSS, among the kept ones, as a
    /// dict of arrays: gene, peak, distance, correlation and fdr (two-sided),
    /// and the decoy design. A negative gene chromosome marks a gene without a
    /// TSS.
    #[allow(clippy::too_many_arguments)]
    fn gene_links<'py>(
        &self,
        py: Python<'py>,
        genes: PyRef<'py, CoAccessibilityKernel>,
        peak_chrom: PyReadonlyArray1<'py, i64>,
        peak_centre: PyReadonlyArray1<'py, i64>,
        peak_kept: PyReadonlyArray1<'py, bool>,
        gene_chrom: PyReadonlyArray1<'py, i64>,
        gene_tss: PyReadonlyArray1<'py, i64>,
        gene_kept: PyReadonlyArray1<'py, bool>,
        max_distance: u64,
        seed: u64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let peaks = self.matrix()?;
        let gene_matrix = genes.matrix()?;
        let peak_chrom = chrom_codes(peak_chrom)?;
        let gene_chrom = chrom_codes(gene_chrom)?;
        let peak_centre = peak_centre.as_array().to_vec();
        let gene_tss = gene_tss.as_array().to_vec();
        let peak_kept = peak_kept.as_array().to_vec();
        let gene_kept = gene_kept.as_array().to_vec();
        let pool = &self.pool;
        let (pairs, fit) = py
            .detach(|| {
                pool.install(|| -> anyhow::Result<_> {
                    let pairs = coaccessibility::gene_peak_pairs(
                        peaks, gene_matrix, &peak_chrom, &peak_centre, &peak_kept, &gene_chrom, &gene_tss, &gene_kept,
                        max_distance,
                    )?;
                    let fit = coaccessibility::matched_fdr(
                        gene_matrix, peaks, false, &gene_chrom, &peak_chrom, &pairs.gene, &pairs.peak, &pairs.correlation,
                        true, seed,
                    )?;
                    Ok((pairs, fit))
                })
            })
            .map_err(value_error)?;
        let out = PyDict::new(py);
        out.set_item("gene", pairs.gene.into_pyarray(py))?;
        out.set_item("peak", pairs.peak.into_pyarray(py))?;
        out.set_item("distance", pairs.distance.into_pyarray(py))?;
        out.set_item("correlation", pairs.correlation.into_pyarray(py))?;
        add_fdr(py, &out, fit)?;
        Ok(out)
    }

    /// The correlations across groups of the features `a[i]` and `b[i]`, NaN
    /// where a feature is constant; with `other`, `b` indexes its features.
    #[pyo3(signature = (a, b, other=None))]
    fn correlations<'py>(
        &self,
        py: Python<'py>,
        a: PyReadonlyArray1<'py, i64>,
        b: PyReadonlyArray1<'py, i64>,
        other: Option<PyRef<'py, CoAccessibilityKernel>>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let matrix = self.matrix()?;
        let second = match &other {
            Some(o) => o.matrix()?,
            None => matrix,
        };
        if matrix.n_groups() != second.n_groups() {
            return Err(PyValueError::new_err("the two matrices have different groups"));
        }
        let (a, b) = (a.as_array(), b.as_array());
        if a.len() != b.len() {
            return Err(PyValueError::new_err("a and b differ in length"));
        }
        let (n, m) = (matrix.n_features() as i64, second.n_features() as i64);
        let mut out = Vec::with_capacity(a.len());
        for (&x, &y) in a.iter().zip(b.iter()) {
            if x < 0 || x >= n || y < 0 || y >= m {
                return Err(PyValueError::new_err("feature index out of range"));
            }
            out.push(matrix.correlation_with(x as usize, second, y as usize));
        }
        Ok(out.into_pyarray(py))
    }
}
