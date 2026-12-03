// hyperparameter optimization using supplied historical returns (in particular, the user has already chosen the asset universe)
// recall that the returns matrix is stored in reverse chronological order, i.e. the most recent returns are at the top

use crate::ccd::ccd_riskparity;
use crate::riskparity::*;
use candle_core::{Error, bail};
use rand::distr::{Distribution, Open01, Uniform};
use rayon::prelude::*;
use std::ops::Range;

// parallel random grid search over the lookback window, initial gamma, the training settings, and the L2 regularization coefficient
pub fn hyperparam_optimize(returns: &Matrix, rows: usize, n_assets: usize)
			   -> std::result::Result<(f64, NNParams, f64), Box<dyn std::error::Error>> {
    let window_size = Uniform::new(1_usize, rows)?;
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
    let best = draws
        .into_par_iter()
        .map(|(gamma_init, steps, lr_theta, lr_gamma, decay, period, hidden_width, window_size, lambda_fraction)| {
            let lambda_reg = lambda_fraction * lambda_reg_max.min(lambda_reg_upper_bound(lr_theta));
            let gamma_v = vec![gamma_init; n_assets];
            let params = NNParams::new(window_size, rows, steps, lr_theta, lr_gamma, decay, period, hidden_width);
            let score = sharpe_nn(returns, &gamma_v, &params, lambda_reg)?;
            if !score.is_finite() {
                bail!("Sharpe ratio must be finite");
            }
            Ok::<_, Error>((score, (gamma_init, params, lambda_reg)))
        })
        // we return the hyperparameters that together produce the highest Sharpe ratio at the latest time step
        .reduce_with(|left, right| match (left, right) {
            (Ok(a), Ok(b)) => Ok(if a.0 >= b.0 { a } else { b }),
            (ok @ Ok(_), Err(_)) => ok,
            (Err(_), right) => right,
        })
        .expect("error found for each of the 100 configurations")?;

    Ok(best.1)
}

// computes the Sharpe ratio of the risk-parity portfolio at the latest time step using the trained neural network and the given hyperparameters
fn sharpe_nn(returns: &Matrix, gamma: &Vector, nn_params: &NNParams, lambda_reg: f64) -> Result<f64> {
    let total_obs = nn_params.total_obs;
    let n_assets = returns.len() / total_obs;
    let layers : Vec<(usize, ActivationFn)> = vec![(nn_params.hidden_width, leaky_relu)];

    let returns_tens : Tensor = Tensor::from_slice(returns, (n_assets, total_obs), &Device::Cpu)?.t()?;
    
    // find the optimal budget vector and gamma parameter using risk-parity deep reinforcement learning
    // start the training loop at 2 to avoid training on the current return, which is used for validation below
    let (network, gamma_learned) = risk_par_drl_train(returns, &returns_tens, 2, n_assets, &layers, gamma, nn_params, lambda_reg)?;    
    
    // compute the final budget vector using the trained network
    let (active, budget) : (Vec<usize>, Vector) = (budget_nn(&network, &returns_tens, 0)?.to_vec1::<f64>()?).into_iter().enumerate()
	.filter_map(|(n, b)| (gamma_learned.i(n).ok()?.to_scalar::<f64>().ok()? >= 0.5).then_some((n, b))).unzip();
    if active.is_empty() {
        bail!("sharpe_nn: no assets meet the final budget threshold");
    }

    // compute the risk matrix for the active assets using Ledoit-Wolf shrinkage
    let mut returns_active: Matrix = Vec::with_capacity(active.len() * (total_obs - 1));
    for i in &active {
	// use same lookback window
	returns_active.extend_from_slice(&returns[i * total_obs + 1..i * total_obs + 1 + nn_params.window_size]);
    }
    let risk : SymMatrix = risk_matrix(&mut returns_active, active.len());
    // compute the risk-parity portfolio weights using the final budget vector
    let weights : Vector = ccd_riskparity(&risk, &budget);

    let expected_return : f64 = active.iter().zip(&weights).map(|(&i, &w)| w * returns[i * total_obs]).sum();
    let variance : f64 = quad_form(&risk, &weights);
    Ok(expected_return / variance.sqrt())
}
