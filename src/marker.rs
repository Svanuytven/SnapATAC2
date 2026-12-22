use crate::utils::cast_pyarray;

use numpy::IntoPyArray;
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};
use snapatac2_core::marker::{self, MarkerTest};
use snapatac2_core::utils::CsrMatrix;

/// Test every feature between a group's cells and its background.
///
/// `mat` is a SciPy CSR matrix of features by cells whose first `n_group`
/// columns are the group's cells. `test` is "wilcoxon", "ttest" or "fisher".
/// Returns a dict of NumPy arrays, one value per feature: "log2fc", "mean",
/// "mean_bg" and "pvalue", plus "auc" for the Wilcoxon test and "var" and
/// "var_bg" for the t-test.
#[pyfunction]
pub fn marker_test<'py>(
    py: Python<'py>,
    mat: &Bound<'py, PyAny>,
    n_group: usize,
    test: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let test: MarkerTest = test.parse().map_err(PyValueError::new_err)?;
    let shape: (usize, usize) = mat.getattr("shape")?.extract()?;
    if n_group > shape.1 {
        return Err(PyValueError::new_err(format!(
            "n_group is {} but the matrix has {} cells",
            n_group, shape.1
        )));
    }
    let indptr = cast_pyarray(&mat.getattr("indptr")?)?;
    let indices = cast_pyarray(&mat.getattr("indices")?)?;
    let data = cast_pyarray(&mat.getattr("data")?)?;
    let mat: CsrMatrix<f64> = CsrMatrix::try_new(shape, indptr, indices, data)
        .map_err(|(_, _, _, e)| PyValueError::new_err(format!("not a valid CSR matrix: {}", e)))?;

    let stats = py.detach(|| marker::marker_test(&mat, n_group, test));

    let out = PyDict::new(py);
    out.set_item("log2fc", stats.log2fc.into_pyarray(py))?;
    out.set_item("mean", stats.mean.into_pyarray(py))?;
    out.set_item("mean_bg", stats.mean_bg.into_pyarray(py))?;
    out.set_item("pvalue", stats.pvalue.into_pyarray(py))?;
    match test {
        MarkerTest::Wilcoxon => out.set_item("auc", stats.auc.into_pyarray(py))?,
        MarkerTest::TTest => {
            out.set_item("var", stats.var.into_pyarray(py))?;
            out.set_item("var_bg", stats.var_bg.into_pyarray(py))?;
        }
        MarkerTest::Fisher => {}
    }
    Ok(out)
}
