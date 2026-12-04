// hyperparameter optimization using supplied historical returns (in particular, the user has already chosen the asset universe)
// recall that the returns matrix is stored in reverse chronological order, i.e. the most recent returns are at the top

use crate::ccd::ccd_riskparity;
use crate::riskparity::*;
use candle_core::{Error, bail};
use rand::distr::{Distribution, Open01, Uniform};
use rayon::prelude::*;
use std::ops::Range;

// number of most recent returns to use for out-of-sample validation
const VALIDATION_WINDOW: usize = 252;
// minimum lookback window size
const MIN_LOOKBACK: usize = 30;
// minimum number of training steps
const MIN_TRAINING: usize = 150;

// number of trials to perform for each hyperparameter configuration
const SHARPE_TRIALS: usize = 10;

// parallel random grid search over the lookback window, initial gamma, the training settings, and the L2 regularization coefficient
pub(crate) fn hyperparam_optimize(returns: &Matrix, rows: usize, n_assets: usize)
			   -> std::result::Result<(f64, NNParams, f64), Box<dyn std::error::Error>> {
    assert!(rows >= VALIDATION_WINDOW + MIN_LOOKBACK + MIN_TRAINING, "need at least {} rows of returns for hyperparameter optimization",
	    VALIDATION_WINDOW + MIN_LOOKBACK + MIN_TRAINING);
    let window_size = Uniform::new_inclusive(MIN_LOOKBACK, rows - VALIDATION_WINDOW - MIN_TRAINING)?;
    // hyperparameter ranges
    // Bracket the CLI defaults, with wider ranges for the two learning rates.
    let gamma_init = 0.25..0.75;
    let train_steps = Uniform::new_inclusive(5_usize, 20)?;
    let lr_theta = 15.0..300.0;
    let lr_gamma = 1.0..20.0;
    let decay = 0.8..0.99;
    let decay_period = Uniform::new_inclusive(2_usize, 4)?; // decay kicks in even on the shortest run
    let hidden_width = Uniform::new_inclusive(16_usize, 64)?;
    let lambda_reg_max = 1e-1_f64;

    // we take 100 sample tuples assuming a uniform distribution for each hyperparameter
    const SAMPLE_COUNT: usize = 100;
    let sample = |range: Range<f64>| {
        Tensor::rand(range.start, range.end, SAMPLE_COUNT, &Device::Cpu)?.to_vec1::<f64>()
    };
    let mut rng = rand::rng();
    let steps: Vec<usize> = train_steps.sample_iter(&mut rng).take(SAMPLE_COUNT).collect();
    let periods: Vec<usize> = decay_period.sample_iter(&mut rng).take(SAMPLE_COUNT).collect();
    let widths: Vec<usize> = hidden_width.sample_iter(&mut rng).take(SAMPLE_COUNT).collect();
    let windows: Vec<usize> = window_size.sample_iter(&mut rng).take(SAMPLE_COUNT).collect();
    let lambda_fractions: Vec<f64> = Open01.sample_iter(&mut rng).take(SAMPLE_COUNT).collect();
    let draws = (
        sample(gamma_init)?,
        steps,
        sample(lr_theta)?,
        sample(lr_gamma)?,
        sample(decay)?,
        periods,
        widths,
        windows,
        lambda_fractions,
    );

    // we perform a parallel grid search over the hyperparameter space using rayon
    let mut best = draws
        .into_par_iter()
        .map(|(gamma_init, steps, lr_theta, lr_gamma, decay, period, hidden_width, window_size, lambda_fraction)| {
            let lambda_reg = lambda_fraction * lambda_reg_max.min(lambda_reg_upper_bound(lr_theta));
            let gamma_v = vec![gamma_init; n_assets];
            let mut params = NNParams::new(window_size, rows, steps, lr_theta, lr_gamma, decay, period, hidden_width);
	    // we average over multiple trials to reduce dependence on the random initialization of the neural network weights
	    let mut score = 0.0;
	    for _ in 0..SHARPE_TRIALS {
		score += sharpe_nn(returns, &gamma_v, &mut params, lambda_reg)?;
	    }
            if !score.is_finite() {
                bail!("Sharpe ratio must be finite");
            }
	    score /= SHARPE_TRIALS as f64;
            Ok::<_, Error>((score, (gamma_init, params, lambda_reg)))
        })
        // we return the hyperparameters that together produce the highest Sharpe ratio at the latest time step
        .reduce_with(|left, right| match (left, right) {
            (Ok(a), Ok(b)) => Ok(if a.0 >= b.0 { a } else { b }),
            (ok @ Ok(_), Err(_)) => ok,
            (Err(_), right) => right,
        })
        .expect("error found for each of the 100 configurations")?;

    //retore the original total_obs value in the best NNParams
    (best.1).1.total_obs = rows;
    Ok(best.1)
}

// computes the Sharpe ratio of the risk-parity portfolio at the latest time step using the trained neural network and the given hyperparameters
fn sharpe_nn(returns: &Matrix, gamma: &Vector, nn_params: &mut NNParams, lambda_reg: f64) -> Result<f64> {
    let total_obs = nn_params.total_obs;
    let n_assets = returns.len() / total_obs;
    let layers : Vec<(usize, ActivationFn)> = vec![(nn_params.hidden_width, leaky_relu)];

    // clip the returns to the validation window
    let returns_clipped : Matrix = returns.iter().enumerate()
	.filter_map(|(i, &r)| (i % total_obs >= VALIDATION_WINDOW).then_some(r)).collect();
    let returns_clipped_tens : Tensor = Tensor::from_slice(&returns_clipped, (n_assets, total_obs - VALIDATION_WINDOW), &Device::Cpu)?.t()?;
    
    // find the optimal budget vector and gamma parameter using risk-parity deep reinforcement learning
    nn_params.total_obs -= VALIDATION_WINDOW; // we only use the returns outside the validation window for training
    let (network, gamma_learned) = risk_par_drl_train(&returns_clipped, &returns_clipped_tens, 1, n_assets, &layers, gamma, nn_params, lambda_reg)?;    

    // perform out-of-sample validation of the learned network using daily updates across the validation window
    // we compute the average return across all daily updates and then the average variance across all daily updates
    // we return the ratio of the former to the square root of the latter, i.e., the Sharpe ratio
    let returns_tens : Tensor = Tensor::from_slice(&returns, (n_assets, total_obs), &Device::Cpu)?.t()?;
    let (mut mean_return, mut mean_variance) = (0.0, 0.0);
    for t in 0..VALIDATION_WINDOW {
	let (active, budget) : (Vec<usize>, Vector) = (budget_nn(&network, &returns_tens, t + 1)?.to_vec1::<f64>()?).into_iter().enumerate()
	    .filter_map(|(n, b)| (gamma_learned.i(n).ok()?.to_scalar::<f64>().ok()? >= 0.5).then_some((n, b))).unzip();
	if active.is_empty() {
	    bail!("sharpe_nn: no assets meet the final budget threshold");
	}

	// compute the risk matrix for the active assets using Ledoit-Wolf shrinkage
	let mut returns_active: Matrix = Vec::with_capacity(active.len() * (total_obs - t - 1));
	for i in &active {
	    // use same lookback window
	    returns_active.extend_from_slice(&returns[i * total_obs + t + 1..i * total_obs + t + 1 + nn_params.window_size]);
	}
	let risk : SymMatrix = risk_matrix(&mut returns_active, active.len())?;
	// compute the normalized risk-parity portfolio weights using the final budget vector
	let mut weights : Vector = ccd_riskparity(&risk, &budget).ok_or_else(|| Error::msg("sharpe_nn: ccd failed to converge"))?;
	let scale = weights.iter().sum::<f64>();
	weights.iter_mut().for_each(|w| *w /= scale);

	// use Welford's method to compute the mean and variance
	let expected_return : f64 = active.iter().zip(&weights).map(|(&i, &w)| w * returns[i * total_obs + t]).sum();
	let delta = expected_return - mean_return;
	mean_return += delta / ((t + 1) as f64);
	mean_variance += delta * (expected_return - mean_return);
    }
    let std_dev = (mean_variance / (VALIDATION_WINDOW as f64)).sqrt();
    Ok(mean_return / std_dev)
}
