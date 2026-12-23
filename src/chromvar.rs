use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::{exceptions::PyValueError, prelude::*};
use snapatac2_core::chromvar;

fn value_error(e: anyhow::Error) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn pool(n_jobs: usize) -> PyResult<rayon::ThreadPool> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(n_jobs.max(1))
        .build()
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

fn peaks_by_iterations<'py>(py: Python<'py>, values: Vec<u32>, n_iterations: usize) -> PyResult<Bound<'py, PyArray2<i64>>> {
    let n_peaks = values.len() / n_iterations.max(1);
    let values: Vec<i64> = values.into_iter().map(i64::from).collect();
    let array = ndarray::Array2::from_shape_vec((n_peaks, n_iterations), values)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(array.into_pyarray(py))
}

/// chromVAR's bins: each peak's whitened (log10(total + 1), GC) as an n x 2
/// array, the grid on each axis as a `bin_size` x 2 array, and each peak's bin.
#[pyfunction]
pub fn chromvar_bins<'py>(
    py: Python<'py>,
    totals: Vec<f64>,
    gc: Vec<f64>,
    bin_size: usize,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<i64>>)> {
    let bins = chromvar::chromvar_bins(&totals, &gc, bin_size).map_err(value_error)?;
    let coords = ndarray::Array2::from_shape_fn((bins.coords.len(), 2), |(i, j)| bins.coords[i][j]);
    let grid = ndarray::Array2::from_shape_fn((bin_size, 2), |(i, j)| bins.grid[j][i]);
    let bin: Vec<i64> = bins.bin.iter().map(|&b| b as i64).collect();
    Ok((coords.into_pyarray(py), grid.into_pyarray(py), bin.into_pyarray(py)))
}

/// chromVAR's background peaks, peaks x `n_iterations`, 0-based.
#[pyfunction]
#[pyo3(signature = (totals, gc, n_iterations, w, bin_size, seed, n_jobs=8))]
pub fn chromvar_background<'py>(
    py: Python<'py>,
    totals: Vec<f64>,
    gc: Vec<f64>,
    n_iterations: usize,
    w: f64,
    bin_size: usize,
    seed: u64,
    n_jobs: usize,
) -> PyResult<Bound<'py, PyArray2<i64>>> {
    let pool = pool(n_jobs)?;
    let out = py
        .detach(|| pool.install(|| chromvar::chromvar_background(&totals, &gc, n_iterations, w, bin_size, seed)))
        .map_err(value_error)?;
    peaks_by_iterations(py, out, n_iterations)
}

/// ArchR's background peaks (`.ArchRBdgPeaks`), peaks x `n_iterations`, 0-based.
#[pyfunction]
#[pyo3(signature = (totals, gc, widths, n_iterations, seed, n_jobs=8))]
pub fn archr_background<'py>(
    py: Python<'py>,
    totals: Vec<f64>,
    gc: Vec<f64>,
    widths: Vec<f64>,
    n_iterations: usize,
    seed: u64,
    n_jobs: usize,
) -> PyResult<Bound<'py, PyArray2<i64>>> {
    let pool = pool(n_jobs)?;
    let out = py
        .detach(|| pool.install(|| chromvar::archr_background(&totals, &gc, &widths, n_iterations, seed)))
        .map_err(value_error)?;
    peaks_by_iterations(py, out, n_iterations)
}

/// The engine of `snapatac2.tl.chromvar`: built once from the peaks x motifs
/// matches (CSR arrays), the peaks x iterations background and each peak's
/// share of all counts, then called on CSR chunks of the cells x peaks matrix.
#[pyclass]
pub struct ChromVarKernel {
    inner: chromvar::Deviations,
    pool: rayon::ThreadPool,
}

#[pymethods]
impl ChromVarKernel {
    #[new]
    #[pyo3(signature = (match_indptr, match_indices, n_motifs, background, expectation, n_jobs=8))]
    fn new(
        py: Python<'_>,
        match_indptr: PyReadonlyArray1<'_, i64>,
        match_indices: PyReadonlyArray1<'_, i64>,
        n_motifs: usize,
        background: PyReadonlyArray2<'_, i64>,
        expectation: PyReadonlyArray1<'_, f64>,
        n_jobs: usize,
    ) -> PyResult<Self> {
        let ptr: Vec<usize> = match_indptr
            .as_array()
            .iter()
            .map(|&v| usize::try_from(v))
            .collect::<Result<_, _>>()
            .map_err(|_| PyValueError::new_err("negative index pointer"))?;
        let idx: Vec<u32> = match_indices
            .as_array()
            .iter()
            .map(|&v| u32::try_from(v))
            .collect::<Result<_, _>>()
            .map_err(|_| PyValueError::new_err("motif index out of range"))?;
        let n_iterations = background.as_array().ncols();
        let bg: Vec<u32> = background
            .as_array()
            .iter()
            .map(|&v| u32::try_from(v))
            .collect::<Result<_, _>>()
            .map_err(|_| PyValueError::new_err("background index out of range"))?;
        let expectation = expectation.as_array().to_vec();
        let inner = py
            .detach(|| chromvar::Deviations::new(&ptr, &idx, n_motifs, &bg, n_iterations, &expectation))
            .map_err(value_error)?;
        Ok(Self { inner, pool: pool(n_jobs)? })
    }

    /// Z-scores and bias-corrected deviations, both cells x motifs float32, of
    /// a CSR chunk given as its `indptr`, `indices` and `data`.
    fn compute<'py>(
        &self,
        py: Python<'py>,
        indptr: PyReadonlyArray1<'py, i64>,
        indices: PyReadonlyArray1<'py, i64>,
        data: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<(Bound<'py, PyArray2<f32>>, Bound<'py, PyArray2<f32>>)> {
        let (indptr, indices, data) = (
            indptr.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?,
            indices.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?,
            data.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?,
        );
        let n_cells = indptr.len().saturating_sub(1);
        let m = self.inner.n_motifs();
        let (z, dev) = py
            .detach(|| self.pool.install(|| self.inner.compute(indptr, indices, data)))
            .map_err(value_error)?;
        let z = ndarray::Array2::from_shape_vec((n_cells, m), z).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let dev =
            ndarray::Array2::from_shape_vec((n_cells, m), dev).map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((z.into_pyarray(py), dev.into_pyarray(py)))
    }

    /// The number of peaks each motif matches.
    fn n_peaks<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        let n: Vec<i64> = self.inner.n_peaks_per_motif().into_iter().map(|v| v as i64).collect();
        n.into_pyarray(py)
    }

    /// chromVAR's `fractionBackgroundOverlap` of each motif.
    fn background_overlap<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        let out = py.detach(|| self.pool.install(|| self.inner.background_overlap()));
        out.into_pyarray(py)
    }
}
