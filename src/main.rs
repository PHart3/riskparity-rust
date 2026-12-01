#![forbid(unsafe_code)]

use pyo3::prelude::*;
use riskparity_rust::riskparity::{Matrix, Tensor, riskpar_portfolio};

// runner for the risk parity portfolio optimization
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let returns : Matrix = returns_from_dataframe("data/returns.py")?;
    let features = features_from_returns(&returns);
    let weights = riskpar_portfolio(&returns, &features)?;
    println!("Risk Parity Weights: {:?}", weights);
    Ok(())
}

// Load the `returns` DataFrame defined by a Python file into a column-major Matrix.
fn returns_from_dataframe(path: &str) -> PyResult<Matrix> {
    Python::with_gil(|py| {
        py.import("runpy")?
            .call_method1("run_path", (path,))?
            .get_item("returns")?
            .call_method1("to_numpy", ("float64",))?
            .call_method1("ravel", ("F",))?
            .extract()
    })
}

// compute features matrix from returns matrix
fn features_from_returns(returns: &Matrix) -> Tensor {
    //TODO
}
