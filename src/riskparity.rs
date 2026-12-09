// portfolio computation via deep reinforcement learning (drl) combined with cyclic coordinate descent (ccd)

use crate::ccd::ccd_riskparity;
use crate::data::*;
use crate::lin_alg::core::{Matrix, SymMatrix, Vector, dot_prod, frob_normsqd_sym, matrix_gram_trace};
use crate::lin_alg::ldlt::try_pos_def_solver;
use crate::neural::{ActivationFn, BudgetNN, NNParams, budget_clipper, budget_nn, leaky_relu};

use candle_core::{DType, Device, IndexOp, Result, Tensor, Var, bail};
use candle_nn::{Optimizer, SGD, VarBuilder, VarMap};

// the time step at which to start training the network
pub(crate) const PORTFOLIO_TRAINING_START: usize = 2;

// risk matrix computation via Ledoit-Wolf shrinkage
#[inline]
pub(crate) fn risk_matrix(returns: &mut Matrix, dim_asset: usize) -> Result<SymMatrix> {
    let n_obs = returns.len() / dim_asset;

    // Use the uncentered return when the window contains only one observation.
    if n_obs > 1 {
	for col in returns.chunks_exact_mut(n_obs) {
	    let mean = col.iter().sum::<f64>() / n_obs as f64;
	    col.iter_mut().for_each(|v| *v -= mean);
	}
    }
    
    let mut risk : SymMatrix = Vec::with_capacity((dim_asset * (dim_asset + 1)) / 2);
    let (gram, trace_gram) = matrix_gram_trace(returns, n_obs);
    if !trace_gram.is_finite() {
	bail!("risk_matrix: nonfinite trace of Gram matrix");
    }
    if trace_gram == 0.0 {
	bail!("risk_matrix: zero variance in the return window");
    }
    let gram_frob = frob_normsqd_sym(&gram, dim_asset);
    let delta = (gram_frob - trace_gram.powi(2) / (dim_asset as f64)) / (n_obs.pow(2) as f64);
    if !(delta.is_finite()) {
	bail!("risk_matrix: delta is not finite");
    }
    let quart_sum: f64 = (0..n_obs).map(|t| {
	let norm_sqd: f64 = returns.chunks_exact(n_obs).map(|ret| ret[t].powi(2)).sum();
        norm_sqd.powi(2)
    }).sum();
    let beta = quart_sum / (n_obs.pow(2) as f64) - gram_frob / (n_obs.pow(3) as f64);
    // With one observation, use the scaled identity to keep the risk matrix positive definite.
    if !(beta.is_finite()) {
	bail!("risk_matrix: beta is not finite");
    }
    let cov_frob = gram_frob / (n_obs as f64).powi(2);
    let eta_cov = if n_obs == 1 || delta <= f64::EPSILON * cov_frob {
	1.0
    } else {
	(beta / delta).clamp(0.0, 1.0)
    };
    let scale_c = 1.0 - eta_cov;
    let tr_avg_scaled = trace_gram / ((n_obs * dim_asset) as f64);
    let alph = eta_cov * tr_avg_scaled;
    
    let obs = n_obs as f64;
    let mut idx = 0;
    for i in 0..dim_asset {
	for _ in 0..i {
	    risk.push(scale_c * (gram[idx] / obs));
	    idx += 1;
	}
	let variance = scale_c * (gram[idx] / obs) + alph;
	if !variance.is_finite() {
	    bail!("risk_matrix: nonfinite variance at covariance diagonal {i}");
	}
	if variance <= 0.0 {
	    bail!("risk_matrix: zero variance at covariance diagonal {i}");
	}
	risk.push(variance);
	idx += 1;
    }
    Ok(risk)
}

// given full matrix of historical returns, computes the risk matrix relative to the given time step
// also returns the current opening returns of the active assets
fn risk_and_return(budget: &Vector, active: &Vec<usize>, returns: &Returns,
		   time_step: usize, total_obs: usize, window_size: usize) -> Option<(SymMatrix, Vector)> {
    assert!(time_step >= 2);
    
    // compute active part of returns matrix at the given time step, looking back window_size points in time
    let mut returns_active : Matrix = Vec::with_capacity(budget.len() * window_size);
    for i in active {
	returns_active.extend_from_slice(&returns.close[*i * total_obs + time_step..*i * total_obs + time_step + window_size]);
    }
    
    assert_eq!(returns_active.len() % window_size, 0);
    let dim_asset = returns_active.len() / window_size;
    assert_eq!(budget.len(), dim_asset);

    // store the returns at the current time step for the active assets
    let returns_active_current : Vector = active.iter().map(|&i| returns.open[i * total_obs + time_step - 2]).collect();

    let risk = risk_matrix(&mut returns_active, dim_asset).ok()?;
    
    Some((risk, returns_active_current))
}

// computes the adjoint and budget tensors for backpropagation from the historical returns and risk budget vector
// also returns the Sharpe ratio
fn backprop_data(returns: &Returns, rf: &RiskFreeRate, returns_tens: &Tensor, network: &BudgetNN, gamma: &Tensor,
		 time_steps: usize, total_obs: usize, window_size: usize) -> Option<(Tensor, Tensor, f64)> {
    let mut mean : f64 = 0.0;
    let mut variance : f64 = 0.0;

    let mut weights_ratios : Vec<Vector> = Vec::new();
    let mut scales : Vector = Vec::new();

    let mut actives : Vec<Vec<usize>> = Vec::new();
    let mut profits : Vector = Vec::new();

    assert_eq!(returns.close.len() % total_obs, 0);
    let n_assets = returns.close.len() / total_obs;
    let mut budget_tensors : Vec<Tensor> = Vec::new();

    // the number of repeated random gate attempts sufficient to ensure that the probability of all-zero gates at each time step is at most 10^-6
    let alpha: f64 = 1e-6;
    let sigma: f64 = 0.1;
    let log_p: f64 = gamma.to_vec1::<f64>().ok()?.iter()
	.map(|&g| {
	    let z = g / (sigma * std::f64::consts::SQRT_2);
	    (0.5 * libm::erfc(z)).ln() }) // erfc is the complementary error function
	.sum();
    // log_p should be negative, since the probability of all-zero gates is less than 1.
    if log_p >= 0.0 || log_p.is_nan() {
	return None;
    }
    let max_attempts = (alpha.ln() / log_p).ceil().max(1.0) as usize;
    // computational safeguard: if max_attempts is too large, return None to avoid excessive computation time
    if max_attempts > 1000 {
	return None;
    }
    
    for t in PORTFOLIO_TRAINING_START..=time_steps {
	let budget : Tensor = budget_nn(network, returns_tens, t).expect("budget_nn (from Candle) failed");
	let noise : Tensor = Tensor::randn(0.0_f64, sigma, n_assets, &Device::Cpu).expect("noise tensor creation failed");
	let mut budget_tensor : Tensor = budget_clipper(&budget, &noise, gamma).expect("budget_clipper (from Candle) failed");
	let mut clipped_budget : Vector = budget_tensor.to_vec1::<f64>().unwrap();
	let mut active : Vec<usize> = clipped_budget.iter().enumerate().filter_map(|(i, &b)| (b > 0.0).then_some(i)).collect();
	if active.is_empty() {
	    // no active assets, so retry with a new random noise tensor
	    let mut attempts = 1;
	    while active.is_empty() && attempts < max_attempts {
		let noise : Tensor = Tensor::randn(0.0_f64, sigma, n_assets, &Device::Cpu).expect("noise tensor creation failed");
		budget_tensor = budget_clipper(&budget, &noise, gamma).expect("budget_clipper (from Candle) failed");
		clipped_budget = budget_tensor.to_vec1::<f64>().unwrap();
		active = clipped_budget.iter().enumerate().filter_map(|(i, &b)| (b > 0.0).then_some(i)).collect();
		attempts += 1;
	    }
	    if active.is_empty() {
		// still no active assets after max_attempts, so return None to indicate failure
		return None;
	    }
	}
	clipped_budget.retain(|&b| b > 0.0);
	let (mut risk, mut exp_returns) = risk_and_return(&clipped_budget, &active, returns, t, total_obs, window_size)?;
	// unnormalized risk-parity weights
	let Some(weights) = ccd_riskparity(&risk, &clipped_budget) else {
	    // ccd failed to converge, so skip this time step
	    continue;
	};
	let scale = weights.iter().sum::<f64>();
	scales.push(scale);
	for n in 0..active.len() {
	    risk[(n * n + 3 * n) / 2] += clipped_budget[n] / weights[n].powi(2);
	}
	let profit = dot_prod(&(weights.iter().map(|w| *w / scale).collect::<Vector>()), &exp_returns);
	let excess_profit = profit - rf.at(t - 2);
	profits.push(excess_profit);
	for r in exp_returns.iter_mut() {
	    *r -= profit;
	}
	let risk_solve = try_pos_def_solver(&risk, &mut exp_returns)?;
	budget_tensors.push(budget_tensor);
	// each column of weights_ratios corresponds to a time step, each row corresponds to an active asset
	weights_ratios.push((0..active.len()).map(|n| risk_solve[n] / weights[n]).collect());
	actives.push(active);
	// Welford's method for online variance computation
	let delta = excess_profit - mean;
	mean += delta / profits.len() as f64;
	variance += delta * (excess_profit - mean);
    }
    let valid_steps = profits.len();
    if valid_steps < 2 || !variance.is_finite() || variance <= 0.0 {
	return None;
    }
    variance /= valid_steps as f64;
    let std_dev = variance.sqrt();
    let mut adjoints : Matrix = vec![0.0; n_assets * valid_steps];
    for t in 0..valid_steps {
	let quot : f64 = (1.0 - mean * (profits[t] - mean) / variance) / (std_dev * scales[t] * valid_steps as f64);
	for (i, &a) in actives[t].iter().enumerate() {
	    adjoints[t * n_assets + a] = quot * weights_ratios[t][i];
	}
    }
    let adjoint_tensor = Tensor::from_vec(adjoints, (valid_steps, n_assets), &Device::Cpu).expect("adjoints_tensor creation failed");
    let budget_tensor = Tensor::stack(&budget_tensors, 0).expect("budget_tensor creation failed");
    Some((adjoint_tensor, budget_tensor, mean / std_dev))
}

pub(crate) fn lambda_reg_upper_bound(lr_theta: f64) -> f64 {
    0.5 / lr_theta
}

// performs gradient descent on the risk-parity portfolio to maximize the Sharpe ratio
// returns the trained neural network and the final value of gamma
pub(crate) fn risk_par_drl_train(returns: &Returns, rf: &RiskFreeRate, returns_tens: &Tensor, n_assets: usize,
				 layers: &[(usize, ActivationFn)], gamma_params: &[f64], nn_params: &NNParams, lambda_reg : f64)
				 -> Result<(BudgetNN, Tensor)> {
    if !nn_params.lr_theta.is_finite() || nn_params.lr_theta <= 0.0 {
        bail!("lr_theta must be finite and positive");
    }
    if !nn_params.lr_gamma.is_finite() || nn_params.lr_gamma <= 0.0 {
        bail!("lr_gamma must be finite and positive");
    }
    let upper_bound = lambda_reg_upper_bound(nn_params.lr_theta);
    if !(lambda_reg > 0.0 && lambda_reg < upper_bound && lambda_reg.is_finite()) {
        bail!("lambda_reg must satisfy 0 < lambda_reg < 1 / (2 * lr_theta) (upper bound here is {upper_bound})");
    }

    let n_obs = nn_params.total_obs;
    let time_steps = nn_params.time_steps();
    // we will need at least two observations to get nonzero variance
    if time_steps <= PORTFOLIO_TRAINING_START {
        let window_size = nn_params.window_size;
        let min_rows = window_size + PORTFOLIO_TRAINING_START + 1;
        bail!("not enough returns rows for a {window_size}-row lookback: need at least {min_rows}, got {n_obs}");
    }
    let train_steps = nn_params.train_steps;
    if train_steps == 0 {
	bail!("must have at least 1 training step");
    }
    
    // initialize the budget neural network and the gamma parameter
    let theta = VarMap::new();
    let vb = VarBuilder::from_varmap(&theta, DType::F64, &Device::Cpu);
    let network = BudgetNN::new(n_assets, n_assets, layers, vb)?;
    let gamma = Var::from_slice(gamma_params, n_assets, &Device::Cpu)?;

    // initialize disjoint optimizers
    let mut opt_theta = SGD::new(theta.all_vars(), nn_params.lr_theta)?;
    let mut opt_gamma = SGD::new(vec![gamma.clone()], nn_params.lr_gamma)?;

    // training loop
    let mut successful_steps = train_steps;
    for k in 0..train_steps {
	// lower the learning rate over time
	let decay = (nn_params.decay).powi((k / nn_params.decay_period) as i32);
	opt_theta.set_learning_rate(nn_params.lr_theta * decay);
	opt_gamma.set_learning_rate(nn_params.lr_gamma * decay);

	let Some((adjoints, budget_tensor, sharpe)) =
	    backprop_data(returns, rf, returns_tens, &network, gamma.as_tensor(), time_steps, n_obs, nn_params.window_size)
	else {
	    // Computing the backpropagation data failed.
	    successful_steps -= 1;
	    continue;
	};
	
	println!("Step {}: Sharpe = {:.6}", k, sharpe);

	// we minimize the negative Sharpe ratio, so we negate the loss
	let mut loss : Tensor = adjoints.mul(&budget_tensor)?.sum_all()?.neg()?;

	// L2 regularization for the weight matrices
	let mut reg_loss : Tensor = network.output.weight().sqr()?.sum_all()?;
	for (layer, _) in network.hidden.iter() {
	    reg_loss = reg_loss.add(&layer.weight().sqr()?.sum_all()?)?;
	}

	loss = loss.add(&reg_loss.affine(lambda_reg, 0.0)?)?;

	// backpropagate the loss
	let gradients = loss.backward()?;

	// gradient descent steps
	opt_theta.step(&gradients)?;
	opt_gamma.step(&gradients)?;
    }
    if successful_steps == 0 {
	bail!("risk_par_drl_train: no successful training steps");
    }
    Ok((network, gamma.as_tensor().clone()))
}

// computes the risk-parity portfolio weights for the given closing returns matrix
pub(crate) fn riskpar_portfolio(returns: &Returns, rf: &RiskFreeRate, gamma: &Vector, nn_params: &NNParams, lambda_reg: f64)
				-> Result<(Vector, Vec<usize>)> {
    let total_obs = nn_params.total_obs;
    let n_assets = returns.close.len() / total_obs;
    let layers: Vec<_> = nn_params.hidden_widths.iter().map(|&width| (width, leaky_relu as ActivationFn)).collect();

    // convert closing returns to a tensor of shape (total_obs, n_assets)
    let returns_tens : Tensor = Tensor::from_slice(&returns.close, (n_assets, total_obs), &Device::Cpu)?.t()?;
    
    // find the optimal budget vector and gamma parameter using risk-parity deep reinforcement learning
    let (network, gamma_learned) = risk_par_drl_train(returns, rf, &returns_tens, n_assets, &layers, gamma, nn_params, lambda_reg)?;
    
    // compute the final budget vector using the trained network
    // we learn the network from the latest closing returns
    let (active, budget) : (Vec<usize>, Vector) = (budget_nn(&network, &returns_tens, 0)?.to_vec1::<f64>()?).into_iter().enumerate()
	.filter_map(|(n, b)| (gamma_learned.i(n).ok()?.to_scalar::<f64>().ok()? >= 0.5).then_some((n, b))).unzip();
    if active.is_empty() {
        bail!("riskpar_portfolio: no assets meet the final budget threshold");
    }

    // compute the risk matrix for the active assets using Ledoit-Wolf shrinkage
    // we use the latest closing returns
    let mut returns_active: Matrix = Vec::with_capacity(active.len() * total_obs);
    for i in &active {
	// use same lookback window
	returns_active.extend_from_slice(&returns.close[i * total_obs..i * total_obs + nn_params.window_size]);
    }
    let risk = risk_matrix(&mut returns_active, active.len())?;

    // compute the risk-parity portfolio weights using the final budget vector
    let weights : Vector = ccd_riskparity(&risk, &budget).ok_or_else(|| candle_core::Error::msg("riskpar_portfolio: ccd failed to converge"))?;
    let scale = weights.iter().sum::<f64>();

    Ok((weights.iter().map(|w| *w / scale).collect(), active))
}
