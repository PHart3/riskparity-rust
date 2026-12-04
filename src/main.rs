#![forbid(unsafe_code)]

mod ccd;
mod data;
mod hyperparameter;
mod lin_alg;
mod neural;
mod riskparity;

use std::{io, num::NonZeroUsize};

use clap::Parser;
use crate::data::returns_from_dataframe;
use crate::hyperparameter::hyperparam_optimize;
use crate::neural::NNParams;
use crate::riskparity::riskpar_portfolio;

// CLI argument parser
#[derive(Parser)]
#[command(about = "Compute risk parity portfolio weights")]
struct Args {
    /// Python file containing the returns DataFrame
    #[arg(long, default_value = concat!(env!("CARGO_MANIFEST_DIR"), "/data/returns.py"))]
    returns_path: String,

    /// Number of observations in each lookback window
    #[arg(long, default_value = "30")]
    window_size: NonZeroUsize,

    /// Search for training hyperparameters using the historical returns
    #[arg(
        long,
        conflicts_with_all = ["window_size", "train_steps", "lr_theta", "lr_gamma", "decay", "decay_period", "gamma_init", "hidden_width", "lambda_reg"]
    )]
    search_hyperparameters: bool,

    /// Number of training steps
    #[arg(long, default_value = "10")]
    train_steps: NonZeroUsize,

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

    /// Number of units in the hidden layer
    #[arg(long, default_value = "32")]
    hidden_width: NonZeroUsize,

    /// L2 regularization coefficient in (0, 1 / (2 * lr_theta)). Defaults to min(1e-4, 1 / (4 * lr_theta)).
    #[arg(long)]
    lambda_reg: Option<f64>,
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
    let (returns, rows, n_assets) = returns_from_dataframe(&args.returns_path)?;
    let (gamma_init, params, lambda_reg) = if args.search_hyperparameters {
        hyperparam_optimize(&returns, rows, n_assets)?
    } else {
        let window_size = args.window_size.get();
        if window_size >= rows {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("--window-size must be less than the number of returns rows ({rows})"),
            ).into());
        }
        let params = NNParams::new(
            window_size,
            rows,
            args.train_steps.get(),
            args.lr_theta,
            args.lr_gamma,
            args.decay,
            args.decay_period.get(),
            args.hidden_width.get(),
        );
        let lambda_reg = args.lambda_reg.unwrap_or(1e-4_f64.min(0.25 / args.lr_theta));
        (args.gamma_init, params, lambda_reg)
    };
    let gamma = vec![gamma_init; n_assets];

    let (weights, active) = riskpar_portfolio(&returns, &gamma, &params, lambda_reg)?;
    assert_eq!(weights.len(), active.len());
    for (w, a) in weights.iter().zip(active.iter()) {
	println!("Weight: {:.6}, Asset: {}", w, a);
    } 
    Ok(())
}
