#![forbid(unsafe_code)]

use std::{io, num::NonZeroUsize};

use clap::Parser;
use pyo3::{exceptions::PyValueError, prelude::*};
use riskparity_rust::riskparity::{Matrix, NNParams, Tensor, riskpar_portfolio};

#[derive(Parser)]
#[command(about = "Compute risk parity portfolio weights")]
struct Args {
    /// Number of observations in each lookback window
    #[arg(long, default_value = "30")]
    window_size: NonZeroUsize,

    /// Number of time steps to predict
    #[arg(long, default_value = "150")]
    time_steps: NonZeroUsize,

    /// Number of training steps
    #[arg(long, default_value_t = 10)]
    train_steps: usize,

    /// Initial learning rate for the budget neural network parameters
    #[arg(long, default_value_t = 150.0)]
    lr_theta: f64,

    /// Initial learning rate for gamma
    #[arg(long, default_value_t = 10.0)]
    lr_gamma: f64,

    /// Learning rate decay factor (0 < decay < 1)
    #[arg(long, default_value_t = 0.9, value_parser = parse_decay)]
    decay: f64,

    /// Number of training steps between learning rate reductions
    #[arg(long, default_value = "3")]
    decay_period: NonZeroUsize,

    /// Initial gamma for each asset
    #[arg(long, default_value_t = 0.5)]
    gamma_init: f64,
}

fn parse_decay(value: &str) -> Result<f64, String> {
    let decay = value.parse::<f64>().map_err(|err| err.to_string())?;
    if decay > 0.0 && decay < 1.0 {
        Ok(decay)
    } else {
        Err("decay must be greater than 0 and less than 1".into())
    }
}

// runner for the risk parity portfolio optimization
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let window_size = args.window_size.get();
    let time_steps = args.time_steps.get();
    window_size.checked_add(time_steps).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "--window-size + --time-steps is too large",
        )
    })?;
    let params = NNParams::new(
        window_size,
        time_steps,
        args.train_steps,
        args.lr_theta,
        args.lr_gamma,
        args.decay,
        args.decay_period.get(),
    );
    let (returns, n_assets) = returns_from_dataframe("data/returns.py", params.total_obs())?;
    let gamma = vec![args.gamma_init; n_assets];

    let features = features_from_returns(&returns)?;

    let weights = riskpar_portfolio(&returns, &features, &gamma, &params)?;
    println!("Risk Parity Weights: {:?}", weights);
    Ok(())
}

// load the `returns` DataFrame defined by a Python file into a column-major Matrix
fn returns_from_dataframe(path: &str, expected_rows: usize) -> PyResult<(Matrix, usize)> {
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

// compute features matrix from returns matrix
fn features_from_returns(_returns: &Matrix) -> io::Result<Tensor> {
    //TODO: compute the features from returns
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "Computing features from returns is not implemented yet",
    ))
}
