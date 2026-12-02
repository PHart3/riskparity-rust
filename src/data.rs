// a helper for loading the returns DataFrame

use pyo3::{exceptions::PyValueError, prelude::*};
use crate::lin_alg::core::Matrix;

// loads the `returns` DataFrame as a column-major matrix with its row and column counts
pub fn returns_from_dataframe(path: &str) -> PyResult<(Matrix, usize, usize)> {
    Python::with_gil(|py| {
        let dataframe = py
            .import("runpy")?
            .call_method1("run_path", (path,))?
            .get_item("returns")?;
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

        let returns = dataframe
            .call_method1("to_numpy", ("float64",))?
            .call_method1("ravel", ("F",))?
            .extract()?;
        Ok((returns, rows, columns))
    })
}
