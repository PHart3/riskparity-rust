// a helper for loading the returns DataFrame

use pyo3::{exceptions::PyValueError, types::IntoPyDict, prelude::*};
use crate::lin_alg::core::Matrix;

// loads the `returns` DataFrame as a column-major matrix with its row count and asset labels
pub(crate) fn returns_from_dataframe(path: &str) -> PyResult<(Matrix, usize, Vec<String>)> {
    Python::with_gil(|py| {
	// retrieve the returns DataFrame while enforcing reverse chronological order
        let dataframe = py
            .import("runpy")?
            .call_method1("run_path", (path,))?
            .get_item("returns")?
	    .call_method("sort_index", (), Some(&[("ascending", false)].into_py_dict(py)?))?;
        let (rows, columns): (usize, usize) = dataframe.getattr("shape")?.extract()?;
        if rows < 2 {
            return Err(PyValueError::new_err(
                "returns DataFrame must have at least two rows",
            ));
        }
        if columns == 0 {
            return Err(PyValueError::new_err(
                "returns DataFrame must have at least one asset column",
            ));
        }

        let returns: Matrix = dataframe
            .call_method1("to_numpy", ("float64",))?
            .call_method1("ravel", ("F",))?
            .extract()?;

        for (asset, history) in returns.chunks_exact(rows).enumerate() {
            if let Some(row) = history.iter().position(|value| !value.is_finite()) {
                return Err(PyValueError::new_err(format!(
                    "nonfinite return for asset {asset} at row {row}"
                )));
            }
            if history.iter().all(|value| *value == history[0]) {
                return Err(PyValueError::new_err(format!("asset {asset} has zero return variance")));
            }
        }

        let tickers = dataframe.getattr("columns")?.try_iter()?
            .map(|label| Ok(label?.str()?.to_str()?.to_owned()))
            .collect::<PyResult<Vec<_>>>()?;
        Ok((returns, rows, tickers))
    })
}
