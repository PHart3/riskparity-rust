// a helper for loading the returns DataFrame

use pyo3::{exceptions::PyValueError, prelude::*};
use crate::lin_alg::core::Matrix;

// loads the `returns` DataFrame defined by a Python file into a column-major matrix
pub fn returns_from_dataframe(path: &str, expected_rows: usize) -> PyResult<(Matrix, usize)> {
    Python::with_gil(|py| {
        let dataframe = py
            .import("runpy")?
            .call_method1("run_path", (path,))?
            .get_item("returns")?;
        let (rows, columns): (usize, usize) = dataframe.getattr("shape")?.extract()?;
        if rows != expected_rows {
            return Err(PyValueError::new_err(format!(
                "returns DataFrame has {rows} rows, but --window-size + --time-steps requires {expected_rows}"
            )));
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
        Ok((returns, columns))
    })
}
