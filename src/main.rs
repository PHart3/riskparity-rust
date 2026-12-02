#![forbid(unsafe_code)]

use std::{io, num::NonZeroUsize};

use clap::Parser;
use riskparity_rust::data::*;
use riskparity_rust::hyperparameter::hyperparam_optimize;
use riskparity_rust::riskparity::{NNParams, riskpar_portfolio};

#[derive(Parser)]
#[command(about = "Compute risk parity portfolio weights")]
struct Args {
    /// Number of observations in each lookback window
    #[arg(long, default_value = "30")]  // TODO: make default bigger
    window_size: NonZeroUsize,

    /// Number of time steps to predict
    #[arg(long, default_value = "150")] // TODO: make default bigger
    time_steps: NonZeroUsize,

    /// Search for training hyperparameters using the historical returns
    #[arg(
        long,
        conflicts_with_all = ["train_steps", "lr_theta", "lr_gamma", "decay", "decay_period", "gamma_init", "hidden_width"]
    )]
    search_hyperparameters: bool,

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

    /// Number of units in the hidden layer
    #[arg(long, default_value = "32")]
    hidden_width: NonZeroUsize,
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

    let (gamma_init, train_steps, lr_theta, lr_gamma, decay, decay_period, hidden_width) =
	// case 1: run the hyperparameter search to find the best training parameters
        if args.search_hyperparameters {
            hyperparam_optimize(window_size, time_steps)?
        } else {
	    // case 2: use the supplied training parameters from the command line
            (
                args.gamma_init,
                args.train_steps,
                args.lr_theta,
                args.lr_gamma,
                args.decay,
                args.decay_period.get(),
                args.hidden_width.get(),
            )
        };
    let params = NNParams::new(
        window_size,
        time_steps,
        train_steps,
        lr_theta,
        lr_gamma,
        decay,
        decay_period,
        hidden_width,
    );

    // fetch the supplied daily returns (which are stored in reverse chronological order)
    let returns_path = concat!(env!("CARGO_MANIFEST_DIR"), "/data/returns.py");
    let (returns, n_assets) = returns_from_dataframe(returns_path, params.total_obs())?;
    let gamma = vec![gamma_init; n_assets];

    let weights = riskpar_portfolio(&returns, &gamma, &params)?;
    println!("Risk Parity Weights: {:?}", weights);
    Ok(())
}
