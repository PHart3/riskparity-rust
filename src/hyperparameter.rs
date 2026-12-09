// hyperparameter optimization using supplied historical returns (in particular, the user has already chosen the asset universe)
// recall that the returns matrix is stored in reverse chronological order, i.e., the most recent returns are at the top

use crate::ccd::ccd_riskparity;
use crate::data::*;
use crate::lin_alg::core::{Matrix, SymMatrix, Vector};
use crate::neural::{ActivationFn, NNParams, budget_nn, leaky_relu};
use crate::riskparity::{lambda_reg_upper_bound, risk_matrix, risk_par_drl_train};
use candle_core::{Device, Error, IndexOp, Result, Tensor, bail};
use rand::distr::{Distribution, Open01, Uniform};
use rayon::prelude::*;
use std::ops::Range;

// number of most recent returns to use for out-of-sample validation
const VALIDATION_WINDOW: usize = 252;
// minimum lookback window size
const MIN_LOOKBACK: usize = 30;
// minimum number of training steps
const MIN_TRAINING: usize = 151;

// number of hyperparameter configurations to sample
const SAMPLE_COUNT: usize = 100;
// number of trials to perform for each hyperparameter configuration
const SHARPE_TRIALS: usize = 20;

// parallel random grid search over the lookback window, initial gamma, the training settings, and the L2 regularization coefficient
pub(crate) fn hyperparam_optimize(returns: &Returns, rf: &RiskFreeRate, rows: usize, n_assets: usize)
				  -> std::result::Result<(f64, NNParams, f64), Box<dyn std::error::Error>> {
    // we add 1 to the validation window because we need to compute the realized opening return right after the validation window
    if rows < VALIDATION_WINDOW + 1 + MIN_LOOKBACK + MIN_TRAINING {
	return Err(format!("not enough historical returns for hyperparameter optimization: need at least {} rows, got {}",
			   VALIDATION_WINDOW + 1 + MIN_LOOKBACK + MIN_TRAINING, rows).into());
    }	
    // we perform the random grid search for each number of hidden layers (1, 2, or 3)
    let mut best_score = f64::NEG_INFINITY;
    let mut best_hyperparams = vec![];
    for n_layers in 1..=3 {
	let window_size = Uniform::new_inclusive(MIN_LOOKBACK, rows - VALIDATION_WINDOW - 1 - MIN_TRAINING)?;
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

	// we take SAMPLE_COUNT sample tuples assuming a uniform distribution for each hyperparameter
	let sample = |range: Range<f64>| {
	    Tensor::rand(range.start, range.end, SAMPLE_COUNT, &Device::Cpu)?.to_vec1::<f64>()
	};
	let mut rng = rand::rng();
	let steps: Vec<usize> = train_steps.sample_iter(&mut rng).take(SAMPLE_COUNT).collect();
	let periods: Vec<usize> = decay_period.sample_iter(&mut rng).take(SAMPLE_COUNT).collect();
	// take SAMPLE_COUNT samples of hidden-width tuples according to the number of hidden layers
	let widths: Vec<Vec<usize>> = (0..SAMPLE_COUNT).map(|_| (0..n_layers).map(|_| hidden_width.sample(&mut rng)).collect()).collect();
	let windows: Vec<usize> = window_size.sample_iter(&mut rng).take(SAMPLE_COUNT).collect();
	let lambda_fractions: Vector = Open01.sample_iter(&mut rng).take(SAMPLE_COUNT).collect();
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
	let Some(Ok((count, total_sharpe, (best_sharpe, best_sharpe_params)))) = draws
	    .into_par_iter()
	    .map(|(gamma_init, steps, lr_theta, lr_gamma, decay, period, hidden_widths, window_size, lambda_fraction)| {
		let lambda_reg = lambda_fraction * lambda_reg_max.min(lambda_reg_upper_bound(lr_theta));
		let gamma_v = vec![gamma_init; n_assets];
		let params = NNParams::new(window_size, rows, steps, lr_theta, lr_gamma, decay, period, hidden_widths);
		// we average over multiple trials to reduce dependence on the random initialization of the neural network weights
		let mut score = 0.0;
		for _ in 0..SHARPE_TRIALS {
		    score += sharpe_nn(returns, rf, &gamma_v, &params, lambda_reg)?;
		}
		if !score.is_finite() {
		    bail!("Sharpe ratio must be finite");
		}
		score /= SHARPE_TRIALS as f64;
		Ok::<_, Error>((1usize, score, (score, (gamma_init, params, lambda_reg))))
	    })
	    // we compute the number of valid Sharpe scores, their sum, and the best individual Sharpe score
	    .reduce_with(|left, right| match (left, right) {
		(Ok((l_count, l_score, l_best)), Ok((r_count, r_score, r_best))) =>
		    Ok((l_count + r_count, l_score + r_score, if l_best.0 > r_best.0 { l_best } else { r_best })),
		(t@Ok(_), Err(_)) => t,
		(_, right) => right,
	    })
	else {
	    eprintln!("all hyperparameter configurations failed to produce a valid Sharpe ratio at {} hidden layers", n_layers);
	    continue;
	};

	let avg_sharpe = total_sharpe / (count as f64);

	println!("Depth {}: average Sharpe = {:.6}, best Sharpe = {:.6}, successful draws = {}", n_layers, avg_sharpe, best_sharpe, count);
	
	if avg_sharpe > best_score {
	    best_score = avg_sharpe;
	    best_hyperparams = vec![best_sharpe_params];
	}
    }
    // we choose the depth that produced the highest average Sharpe score across the SHARPE_TRIALS trials
    // we then return the best hyperparameter configuration for that depth
    best_hyperparams.into_iter().next().ok_or_else(|| "no hyperparameters found during optimization".into())
}

// computes the Sharpe ratio of the risk-parity portfolio at the latest time step using the trained neural network and the given hyperparameters
fn sharpe_nn(returns: &Returns, rf: &RiskFreeRate, gamma: &Vector, nn_params: &NNParams, lambda_reg: f64) -> Result<f64> {
    let total_obs = nn_params.total_obs;
    let n_assets = returns.close.len() / total_obs;
    let layers: Vec<_> = nn_params.hidden_widths.iter().map(|&width| (width, leaky_relu as ActivationFn)).collect();

    // clip the returns to the validation window
    let clip_start = VALIDATION_WINDOW + 1;
    let clip = |mat: &Matrix| -> Matrix {
	mat.iter().enumerate()
	    .filter_map(|(i, &v)| (i % total_obs >= clip_start).then_some(v))
	    .collect()
    };
    let returns_clipped = Returns { open: clip(&returns.open), close: clip(&returns.close) };
    let returns_clipped_tens : Tensor = Tensor::from_slice(&returns_clipped.close, (n_assets, total_obs - clip_start), &Device::Cpu)?.t()?;
    // also clip the risk-free rate
    let rf_clipped = rf.slice_from(clip_start);
    
    // find the optimal budget vector and gamma parameter using risk-parity deep reinforcement learning
    let training_params = NNParams { total_obs: total_obs - clip_start, ..nn_params.clone() };
    let (network, gamma_learned) =
	risk_par_drl_train(&returns_clipped, &rf_clipped, &returns_clipped_tens, 2,
			   n_assets, &layers, gamma, &training_params, lambda_reg)?;

    // perform out-of-sample validation of the learned network using daily updates across the validation window
    // we compute the average return across all daily updates and then the average variance across all daily updates
    // we return the ratio of the former to the square root of the latter, i.e., the Sharpe ratio
    let returns_tens : Tensor = Tensor::from_slice(&returns.close, (n_assets, total_obs), &Device::Cpu)?.t()?;
    let (mut mean_return, mut mean_variance) = (0.0, 0.0);
    for t in 0..VALIDATION_WINDOW {
	let (active, budget) : (Vec<usize>, Vector) = (budget_nn(&network, &returns_tens, t + 2)?.to_vec1::<f64>()?).into_iter().enumerate()
	    .filter_map(|(n, b)| (gamma_learned.i(n).ok()?.to_scalar::<f64>().ok()? >= 0.5).then_some((n, b))).unzip();
	if active.is_empty() {
	    bail!("sharpe_nn: no assets meet the final budget threshold");
	}

	// compute the risk matrix for the active assets using Ledoit-Wolf shrinkage
	let mut returns_active: Matrix = Vec::with_capacity(active.len() * (total_obs - t - 1));
	for i in &active {
	    // use same lookback window
	    returns_active.extend_from_slice(&returns.close[i * total_obs + t + 2..i * total_obs + t + 2 + nn_params.window_size]);
	}
	let risk : SymMatrix = risk_matrix(&mut returns_active, active.len())?;
	// compute the normalized risk-parity portfolio weights using the final budget vector
	let mut weights : Vector = ccd_riskparity(&risk, &budget).ok_or_else(|| Error::msg("sharpe_nn: ccd failed to converge"))?;
	let scale = weights.iter().sum::<f64>();
	weights.iter_mut().for_each(|w| *w /= scale);

	// use Welford's method to compute the mean and variance
	let excess_return : f64 = active.iter().zip(&weights).map(|(&i, &w)| w * returns.open[i * total_obs + t]).sum::<f64>() - rf.at(t);
	let delta = excess_return - mean_return;
	mean_return += delta / ((t + 1) as f64);
	mean_variance += delta * (excess_return - mean_return);
    }
    let variance = mean_variance / VALIDATION_WINDOW as f64;
    if !variance.is_finite() || variance <= 0.0 {
        bail!("sharpe_nn: validation excess-return variance must be finite and positive");
    }
    Ok(mean_return / variance.sqrt())
}
