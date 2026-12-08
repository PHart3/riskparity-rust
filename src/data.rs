// a helper for loading the returns DataFrame
// as well as a data structure for risk-free rates

use pyo3::{exceptions::PyValueError, types::IntoPyDict, prelude::*};
use crate::lin_alg::core::Matrix;

// daily (non-annualized) risk-free rates may be supplied as either a single value or a vector of values
// if the latter, the vector must have the same length and order as the returns DataFrame
use crate::lin_alg::core::Vector;
pub(crate) enum RiskFreeRate {
    Constant(f64),
    Daily(Vector),
}
impl RiskFreeRate {
    pub(crate) fn at(&self, t: usize) -> f64 {
        match self {
            Self::Constant(r) => *r,
            Self::Daily(r) => r[t],
        }
    }
    pub(crate) fn slice_from(&self, start: usize) -> Self {
        match self {
            Self::Constant(r) => Self::Constant(*r),
            Self::Daily(r) => Self::Daily(r[start..].to_vec()),
        }
    }
}

// loads the `returns` DataFrame as a column-major matrix with its row count and asset labels
// also returns the risk-free rate, which may be a single value or a vector of values
pub(crate) fn returns_from_dataframe(path: &str) -> PyResult<(Matrix, usize, Vec<String>, RiskFreeRate)> {
    Python::with_gil(|py| {
        let data = py.import("runpy")?.call_method1("run_path", (path,))?;
        // retrieve the returns DataFrame while enforcing reverse chronological order
        let sort_options = [("ascending", false)].into_py_dict(py)?;
        sort_options.set_item("kind", "stable")?;
        let dataframe = data
            .get_item("returns")?
            .call_method("sort_index", (), Some(&sort_options))?;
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
        let returns_index = dataframe.getattr("index")?;
        if !returns_index.getattr("is_unique")?.is_truthy()? {
            return Err(PyValueError::new_err(
                "returns DataFrame index contains duplicate timestamps",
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

        let rf = data.get_item("rf")?;
        let rf = if rf.is_instance(&py.import("pandas")?.getattr("Series")?)? {
            let rf = rf.call_method("sort_index", (), Some(&sort_options))?;
            let rf_index = rf.getattr("index")?;
            if !rf_index.getattr("is_unique")?.is_truthy()? {
                return Err(PyValueError::new_err(
                    "risk-free rate Series index contains duplicate timestamps",
                ));
            }
            if !rf_index.call_method1("equals", (returns_index,))?.is_truthy()? {
                return Err(PyValueError::new_err(
                    "risk-free rate Series index must match the returns index"));
            }
            let rates: Vector = rf
                .call_method1("to_numpy", ("float64",))?
                .extract()?;
            if rates.iter().any(|rate| !rate.is_finite()) {
                return Err(PyValueError::new_err(
                    "risk-free rates must be finite for every time index"));
            }
            RiskFreeRate::Daily(rates)
        } else {
            let rate: f64 = rf.extract()?;
            if !rate.is_finite() {
                return Err(PyValueError::new_err("risk-free rate must be finite"));
            }
            RiskFreeRate::Constant(rate)
        };
        Ok((returns, rows, tickers, rf))
    })
}
