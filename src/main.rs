#![forbid(unsafe_code)]

mod ccd;
mod data;
mod hyperparameter;
mod lin_alg;
mod neural;
mod riskparity;

use std::{fs::{self, File}, io, num::NonZeroUsize, path::Path};

use clap::{CommandFactory, FromArgMatches, Parser, parser::ValueSource};
use crate::data::returns_from_dataframe;
use crate::hyperparameter::hyperparam_optimize;
use crate::neural::NNParams;
use crate::riskparity::{PORTFOLIO_TRAINING_START, riskpar_portfolio};

const HYPERPARAMETER_NAMES: [&str; 9] = [
    "window_size", "train_steps", "lr_theta", "lr_gamma", "decay", "decay_period",
    "gamma_init", "hidden_widths", "lambda_reg",
];

/// Compute risk parity portfolio weights.
///
/// Use --search-hyperparameters to find and save training settings. For example,
/// if --returns-path points to data/returns.py, the settings are saved to
/// data/returns.hyperparameters.csv.
///
/// A regular run loads those saved settings if the CSV exists. If the CSV is
/// missing or you pass a training option such as --train-steps, the run uses
/// the training options you supply and the defaults shown below for the rest.
/// Each returns DataFrame needs at least the selected window size plus three
/// rows for a regular run (33 rows with the default window size).
#[derive(Parser)]
struct Args {
    /// Python file containing the returns DataFrame
    #[arg(long, default_value = concat!(env!("CARGO_MANIFEST_DIR"), "/data/returns.py"))]
    returns_path: String,

    /// Number of observations in each lookback window
    #[arg(long, default_value = "30")]
    window_size: NonZeroUsize,

    /// Search for training settings and save them beside the returns file
    #[arg(long, conflicts_with_all = HYPERPARAMETER_NAMES)]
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

    /// Comma-separated neuron counts for one to three hidden layers
    #[arg(long, default_value = "32", value_parser = parse_hidden_widths)]
    hidden_widths: HiddenWidths,

    /// L2 regularization coefficient in (0, 1 / (2 * lr_theta)). Defaults to min(1e-4, 1 / (4 * lr_theta)).
    #[arg(long)]
    lambda_reg: Option<f64>,
}

#[derive(Clone)]
struct HiddenWidths(Vec<usize>);

fn parse_hidden_widths(value: &str) -> Result<HiddenWidths, String> {
    let widths: Vec<usize> = value.split(',')
        .map(|width| width.trim().parse::<NonZeroUsize>().map(NonZeroUsize::get))
        .collect::<Result<_, _>>()
        .map_err(|_| "hidden widths must be positive integers")?;
    if !(1..=3).contains(&widths.len()) {
        return Err("specify one to three hidden widths".into());
    }
    Ok(HiddenWidths(widths))
}

fn parse_decay(value: &str) -> Result<f64, String> {
    let decay = value.parse::<f64>().map_err(|err| err.to_string())?;
    if decay > 0.0 && decay < 1.0 {
        Ok(decay)
    } else {
        Err("decay must be greater than 0 and less than 1".into())
    }
}

fn hyperparameter_values(gamma_init: f64, params: &NNParams, lambda_reg: f64) -> [String; HYPERPARAMETER_NAMES.len()] {
    [
        params.window_size.to_string(),
        params.train_steps.to_string(),
        params.lr_theta.to_string(),
        params.lr_gamma.to_string(),
        params.decay.to_string(),
        params.decay_period.to_string(),
        gamma_init.to_string(),
        params.hidden_widths.iter().map(usize::to_string).collect::<Vec<_>>().join(","),
        lambda_reg.to_string(),
    ]
}

fn save_hyperparameters(path: &Path, gamma_init: f64, params: &NNParams, lambda_reg: f64) -> Result<(), Box<dyn std::error::Error>> {
    let directory = path.parent().filter(|parent| !parent.as_os_str().is_empty());
    let mut file = tempfile::NamedTempFile::new_in(directory.unwrap_or(Path::new(".")))?;
    {
        let mut writer = csv::Writer::from_writer(file.as_file_mut());
        writer.write_record(HYPERPARAMETER_NAMES)?;
        writer.write_record(hyperparameter_values(gamma_init, params, lambda_reg))?;
        writer.flush()?;
    }
    file.persist(path)?;
    Ok(())
}

fn load_hyperparameters(path: &Path) -> Result<Option<Args>, Box<dyn std::error::Error>> {
    let file = match File::open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    let mut reader = csv::Reader::from_reader(file);
    if !reader.headers()?.iter().eq(HYPERPARAMETER_NAMES) {
        return Err("unexpected hyperparameter columns".into());
    }
    let mut records = reader.records();
    let values = records.next().transpose()?.ok_or("missing hyperparameter row")?;
    if records.next().is_some() {
        return Err("expected exactly one hyperparameter row".into());
    }
    // Pass the saved values through the same parsers used for explicit flags.
    let flags = HYPERPARAMETER_NAMES.iter().zip(values.iter()).map(|(name, value)| {
        format!("--{}={value}", name.replace('_', "-"))
    });
    Ok(Some(Args::try_parse_from(std::iter::once(String::from("riskparity-rust")).chain(flags))?))
}

fn save_portfolio(path: &Path, weights: &[f64], active: &[usize]) -> Result<(), Box<dyn std::error::Error>> {
    let directory = path.parent().filter(|parent| !parent.as_os_str().is_empty());
    let directory = directory.unwrap_or(Path::new("."));
    fs::create_dir_all(directory)?;
    let mut file = tempfile::NamedTempFile::new_in(directory)?;
    {
        let mut writer = csv::Writer::from_writer(file.as_file_mut());
        writer.write_record(["asset_index", "weight"])?;
        for (asset, weight) in active.iter().zip(weights) {
            writer.write_record([asset.to_string(), weight.to_string()])?;
        }
        writer.flush()?;
    }
    file.persist_noclobber(path)?;
    Ok(())
}

// runner for the risk parity portfolio optimization
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let matches = Args::command().get_matches();
    let args = Args::from_arg_matches(&matches).unwrap_or_else(|error| error.exit());
    let has_manual_settings = HYPERPARAMETER_NAMES.iter().any(|name| {
        matches.value_source(name) == Some(ValueSource::CommandLine)
    });
    let saved_path = Path::new(&args.returns_path).with_extension("hyperparameters.csv");
    let (returns, rows, tickers, rf) = returns_from_dataframe(&args.returns_path)?;
    let n_assets = tickers.len();
    let (gamma_init, params, lambda_reg) = if args.search_hyperparameters {
        let (gamma_init, params, lambda_reg) = hyperparam_optimize(&returns, &rf, rows, n_assets)?;
        save_hyperparameters(&saved_path, gamma_init, &params, lambda_reg)
            .map_err(|error| format!("Could not save {}: {error}", saved_path.display()))?;
        println!("Saved hyperparameters to {}", saved_path.display());
        (gamma_init, params, lambda_reg)
    } else {
        // The returns script may create or update the saved settings.
        let saved_args = if has_manual_settings {
            None
        } else {
            load_hyperparameters(&saved_path)
                .map_err(|error| format!("Could not load {}: {error}", saved_path.display()))?
        };
        let training_args = saved_args.as_ref().unwrap_or(&args);
        let window_size = training_args.window_size.get();
        let min_rows = window_size as u128 + PORTFOLIO_TRAINING_START as u128 + 1;
        if (rows as u128) < min_rows {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("returns DataFrames need at least {min_rows} rows for a {window_size}-row lookback, got {rows}"),
            ).into());
        }
        let params = NNParams::new(
            window_size,
            rows,
            training_args.train_steps.get(),
            training_args.lr_theta,
            training_args.lr_gamma,
            training_args.decay,
            training_args.decay_period.get(),
            training_args.hidden_widths.0.clone(),
        );
        let lambda_reg = training_args.lambda_reg.unwrap_or(1e-4_f64.min(0.25 / training_args.lr_theta));
        (training_args.gamma_init, params, lambda_reg)
    };
    let gamma = vec![gamma_init; n_assets];

    println!("Hyperparameters used");
    let values = hyperparameter_values(gamma_init, &params, lambda_reg);
    for (name, value) in HYPERPARAMETER_NAMES.into_iter().zip(values) {
        println!("  {name} = {value}");
    }

    let (weights, active) = riskpar_portfolio(&returns, &rf, &gamma, &params, lambda_reg)?;
    if weights.is_empty() || weights.len() != active.len()
        || weights.iter().any(|weight| !weight.is_finite() || *weight <= 0.0)
    {
        return Err("solver did not return finite, positive weights for the active assets".into());
    }
    let timestamp = chrono::Utc::now().format("%y%m%d-%H%M").to_string();
    fs::create_dir_all("output")?;
    let run_dir = tempfile::Builder::new()
        .prefix(&format!("{timestamp}-"))
        .rand_bytes(4)
        .tempdir_in("output")?;
    let output = run_dir.path().join("computed_weights.csv");
    save_portfolio(&output, &weights, &active)
        .map_err(|error| format!("Could not save {}: {error}", output.display()))?;
    let _ = run_dir.keep();
    println!("Saved weights to {}", output.display());
    for (weight, &asset) in weights.iter().zip(&active) {
        println!("Weight: {weight:.6}, Asset: {}", tickers[asset]);
    }
    Ok(())
}
