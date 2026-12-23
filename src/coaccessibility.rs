use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};
use snapatac2_core::coaccessibility;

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

/// The engine of `snapatac2.tl.co_accessibility`: built from the groups kept,
/// fed the cells x peaks matrix as CSR chunks of rows in order, finished, then
/// asked for the pairs.
#[pyclass]
pub struct CoAccessibilityKernel {
    sums: Option<coaccessibility::GroupSums>,
    matrix: Option<coaccessibility::GroupMatrix>,
    pool: rayon::ThreadPool,
}

#[pymethods]
impl CoAccessibilityKernel {
    #[new]
    #[pyo3(signature = (groups, n_cells, n_peaks, n_jobs=8))]
    fn new(groups: PyReadonlyArray2<'_, i64>, n_cells: usize, n_peaks: usize, n_jobs: usize) -> PyResult<Self> {
        let groups = groups.as_array();
        let values = to_u32(groups.iter().copied(), "cell")?;
        let sums = coaccessibility::GroupSums::new(&values, groups.ncols(), n_cells, n_peaks)
            .map_err(value_error)?;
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
        py.detach(|| pool.install(|| sums.add_rows(first_row, indptr, indices, data)))
            .map_err(value_error)
    }

    /// Normalise the group matrix once every cell is in. Returns the number of
    /// peaks that are constant across groups.
    fn finish(&mut self, py: Python<'_>) -> PyResult<usize> {
        let sums = self
            .sums
            .take()
            .ok_or_else(|| PyValueError::new_err("the group sums are already finished"))?;
        let pool = &self.pool;
        let matrix = py.detach(|| pool.install(|| sums.finish())).map_err(value_error)?;
        let constant = (0..matrix.n_peaks()).filter(|&p| matrix.is_constant(p)).count();
        self.matrix = Some(matrix);
        Ok(constant)
    }

    /// The pairs of peaks within `max_distance`, as a dict of arrays: peak1,
    /// peak2, distance, correlation, and decoy, decoy_correlation, p_value and
    /// fdr, which are empty when no peak has a decoy on another chromosome.
    fn pairs<'py>(
        &self,
        py: Python<'py>,
        chrom: PyReadonlyArray1<'py, i64>,
        centre: PyReadonlyArray1<'py, i64>,
        max_distance: u64,
        seed: u64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let matrix = self
            .matrix
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("finish the group sums first"))?;
        let chrom = to_u32(chrom.as_array().iter().copied(), "chromosome code")?;
        let centre = centre.as_array().to_vec();
        let pool = &self.pool;
        let pairs = py
            .detach(|| pool.install(|| matrix.pairs(&chrom, &centre, max_distance, seed)))
            .map_err(value_error)?;
        let out = PyDict::new(py);
        out.set_item("peak1", pairs.peak1.into_pyarray(py))?;
        out.set_item("peak2", pairs.peak2.into_pyarray(py))?;
        out.set_item("distance", pairs.distance.into_pyarray(py))?;
        out.set_item("correlation", pairs.correlation.into_pyarray(py))?;
        out.set_item("decoy", pairs.decoy.into_pyarray(py))?;
        out.set_item("decoy_correlation", pairs.decoy_correlation.into_pyarray(py))?;
        out.set_item("p_value", pairs.p_value.into_pyarray(py))?;
        out.set_item("fdr", pairs.fdr.into_pyarray(py))?;
        Ok(out)
    }

    /// The correlations across groups of the peaks `a[i]` and `b[i]`, NaN where
    /// a peak is constant.
    fn correlations<'py>(
        &self,
        py: Python<'py>,
        a: PyReadonlyArray1<'py, i64>,
        b: PyReadonlyArray1<'py, i64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let matrix = self
            .matrix
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("finish the group sums first"))?;
        let (a, b) = (a.as_array(), b.as_array());
        if a.len() != b.len() {
            return Err(PyValueError::new_err("a and b differ in length"));
        }
        let n = matrix.n_peaks() as i64;
        let mut out = Vec::with_capacity(a.len());
        for (&x, &y) in a.iter().zip(b.iter()) {
            if x < 0 || x >= n || y < 0 || y >= n {
                return Err(PyValueError::new_err("peak index out of range"));
            }
            out.push(matrix.correlation(x as usize, y as usize));
        }
        Ok(out.into_pyarray(py))
    }
}
