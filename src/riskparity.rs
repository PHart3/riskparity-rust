// portfolio computation via cyclic coordinate descent (ccd)

pub use crate::lin_alg::core::*;
use crate::neural::*;

/*
We compute the weights of a risk-parity portfolio from a given risk matrix and positive budget vector.
The risk matrix is a covariance matrix, i.e., a Gram matrix R^TR with positive diagonal entries and R centered.
Here, the columns of R represent the assets of the portfolio.
To ensure theoretical convergence, we assume that Rx is nonzero for all x > 0.
*/

// maximum number of iterations to run
const TOTAL_STEPS: usize = 5000;
const STAG: usize = 20;
const TOL_W: f64 = 1e-8;
const TOL_O: f64 = 1e-10;
const TOL_G: f64 = 1e-8;
const TOL_G_STAG: f64 = 1e-6;

// returns the unnormalized weights of a risk-parity portfolio
fn ccd_riskparity(risk: &SymMatrix, budget: &Vector) -> Vector {
    let dim = budget.len();
    // extract variances from risk matrix
    let var : Vector = (0..dim).map(|n| { let r = risk[(n * n + 3 * n) / 2]; assert!(r > 0.0, "variance of asset {} is zero", n); r }).collect();
    // initialize weights (dim will be positive here)
    let mut weights : Vector = vec![1.0 / (dim as f64); dim];
    let mut portfolio_var : f64 = quad_form(risk, &weights);
    let mut risk_weights_rows = vec![0.0; dim];
    for n in 0..dim {
	let row_idx = (n * n + n) / 2;
	for m in 0..=n {
	    risk_weights_rows[n] += weights[m] * risk[row_idx + m];
	}
	for m in n + 1..dim {
	    risk_weights_rows[n] += weights[m] * risk[(m * m + m) / 2 + n];
	}
    }
    let mut obj_new : f64 = 0.5 * portfolio_var - (0..dim).map(|n| budget[n] * weights[n].ln()).sum::<f64>();
    
    // ccd
    let (mut count, mut stag) = (0, 0);
    let mut weights_best_found = Vec::with_capacity(dim);
    let mut grad_accuracy_best_found = f64::INFINITY;
    loop {
	count += 1;

	// perform one sweep
	let weights_old : Vector = weights.clone();
	let obj_old : f64 = obj_new; 
	for n in 0..dim {
	    weights[n] =
		(-risk_weights_rows[n] +
		 weights[n] * var[n] +
		 ((risk_weights_rows[n] - weights[n] * var[n]).powi(2) + 4.0 * var[n] * budget[n]).sqrt()) /
		(2.0 * var[n]);
	    let risk_weight_old = risk_weights_rows[n];
	    for m in 0..dim {
		let idx : usize = if m >= n { m * (m + 1) / 2 + n } else { n * (n + 1) / 2 + m };
		risk_weights_rows[m] += (weights[n] - weights_old[n]) * risk[idx];
	    }
	    portfolio_var += var[n] * (weights_old[n].powi(2) - weights[n].powi(2)) +
		2.0 * (weights[n] * risk_weights_rows[n] - weights_old[n] * risk_weight_old);
	}
	obj_new = 0.5 * portfolio_var - (0..dim).map(|n| budget[n] * weights[n].ln()).sum::<f64>();

	// check for convergence
	let grad_accuracy : f64 = (0..dim).map(|n| (weights[n] * risk_weights_rows[n] - budget[n]).abs()).max_by(|a, b| a.total_cmp(b)).
	    expect("dim is zero");
	if grad_accuracy < TOL_G {
	    println!("ccd successfully converged");
	    return weights;
	}
	
	if grad_accuracy < grad_accuracy_best_found {
	    grad_accuracy_best_found = grad_accuracy;
	    weights_best_found.clone_from(&weights);
	}
	
	// detect stagnation
	let weights_max_change = (0..dim).map(|n| (weights[n] - weights_old[n]).abs()).max_by(|a, b| a.total_cmp(b)).expect("dim is zero");
	let weights_old_max = (weights_old.iter().map(|w| w.abs())).max_by(|a, b| a.total_cmp(b)).expect("dim is zero").max(1.0);
	let obj_max_change = (obj_new - obj_old).abs();
	let obj_old_max = obj_old.abs().max(1.0);
	if weights_max_change / weights_old_max < TOL_W && obj_max_change / obj_old_max < TOL_O {
	    stag += 1 ;
	    if stag >= STAG && grad_accuracy < TOL_G_STAG {
		println!("ccd stagnated near the optimal point, with peak accuracy {:.3e}", grad_accuracy_best_found);
		return weights_best_found;
	    }
	} else {
	    stag = 0;
	}

	// return if iteration limit is reached
	if count == TOTAL_STEPS {
	    println!("ccd failed to converge with peak accuracy {:.3e}", grad_accuracy_best_found);
	    return weights_best_found;
	}
    }
}

pub use candle_core::{DType, Device, Result, Tensor, Var};
use candle_nn::{Optimizer, SGD, VarBuilder, VarMap};

// runs stochastic gate on budget vector
pub fn budget_clipper(budget: &Tensor, noise: &Tensor, params: &Tensor) -> Result<Tensor> {
    let gates = params.add(noise)?.clamp(0.0, 1.0)?;
    budget.mul(&gates)
}

const WINDOW_SIZE: usize = 30;
const TIME_STEPS: usize = 150;
const TOTAL_OBS: usize = TIME_STEPS + WINDOW_SIZE;

// given full matrix of historical returns, computes the risk matrix relative to the given time step
// also returns the current returns of the active assets
pub fn risk_and_return(budget: &Vector, active: &Vec<usize>, returns: &Matrix, time_iter: usize) -> (SymMatrix, Vector) {
    assert!(time_iter > 0);
    let time_step = time_iter - 1;
    
    // compute active part of returns matrix at the given time step, looking back WINDOW_SIZE points in time
    let mut returns_active : Matrix = Vec::with_capacity(budget.len() * WINDOW_SIZE);
    for i in active {
	returns_active.extend_from_slice(&returns[*i * TOTAL_OBS + time_step + 1..*i * TOTAL_OBS + time_step + 1 + WINDOW_SIZE]);
    }
    
    assert_eq!(returns_active.len() % WINDOW_SIZE, 0);
    let dim_asset = returns_active.len() / WINDOW_SIZE;
    assert_eq!(budget.len(), dim_asset);

    // store the returns at the current time step for the active assets
    let returns_active_current : Vector = (0..dim_asset).map(|i| returns_active[i * WINDOW_SIZE + time_step]).collect();

    // compute centered returns for the active assets
    for col in returns_active.chunks_exact_mut(WINDOW_SIZE) {
	let mean = col.iter().sum::<f64>() / WINDOW_SIZE as f64;
	col.iter_mut().for_each(|v| *v -= mean);
    }

    let risk = risk_matrix(&returns_active, dim_asset);
    
    (risk, returns_active_current)
}

// computes the adjoint and budget tensors for backpropagation from the historical returns and risk budget vector
// also returns the Sharpe ratio
pub fn backprop_data(returns: &Matrix, features: &Tensor, network: &BudgetNN, gamma: &Tensor) -> (Tensor, Tensor, f64) {
    let mut mean : f64 = 0.0;
    let mut variance : f64 = 0.0;

    let mut weights_ratios : Vec<Vector> = Vec::with_capacity(TIME_STEPS);
    let mut scales : Vector = Vec::with_capacity(TIME_STEPS);

    let mut actives : Vec<Vec<usize>> = Vec::with_capacity(TIME_STEPS);
    let mut profits : Vector = Vec::with_capacity(TIME_STEPS);

    assert_eq!(returns.len() % TOTAL_OBS, 0);
    let n_assets = returns.len() / TOTAL_OBS;
    let mut budget_tensors : Vec<Tensor> = Vec::with_capacity(TIME_STEPS);
    
    for t in 1..=TIME_STEPS {
	let budget : Tensor = budget_nn(network, features, t).expect("budget_nn (from Candle) failed");
	let noise : Tensor = Tensor::randn(0.0_f64, 0.1_f64, n_assets, &Device::Cpu).expect("noise tensor creation failed");
	let budget_tensor : Tensor = budget_clipper(&budget, &noise, gamma).expect("budget_clipper (from Candle) failed");
	let mut clipped_budget : Vector = budget_tensor.to_vec1::<f64>().unwrap();
	budget_tensors.push(budget_tensor);
	let active : Vec<usize> = clipped_budget.iter().enumerate().filter_map(|(i, &b)| (b > 0.0).then_some(i)).collect(); 
	clipped_budget.retain(|&b| b > 0.0);
	let (mut risk, mut returns) = risk_and_return(&clipped_budget, &active, returns, t);
	let weights = ccd_riskparity(&risk, &clipped_budget);
	let scale = weights.iter().sum::<f64>();
	scales.push(scale);
	for n in 0..active.len() {
	    risk[(n * n + 3 * n) / 2] += clipped_budget[n] / weights[n].powi(2);
	}
	let profit = dot_prod(&weights, &returns);
	profits.push(profit);
	for r in returns.iter_mut() {
	    *r -= profit;
	}
	let risk_solve : Vector = pos_def_solver(&risk, &mut returns);
	// each column of weights_ratios corresponds to a time step, each row corresponds to an active asset
	weights_ratios.push((0..active.len()).map(|n| risk_solve[n] / weights[n]).collect());
	actives.push(active);
	// Welford's method for online variance computation
	let delta = profit - mean;
	mean += delta / (t as f64);
	variance += delta * (profit - mean);
    }
    variance /= TIME_STEPS as f64;
    let std_dev = variance.sqrt();
    let mut adjoints : Matrix = vec![0.0; n_assets * TIME_STEPS];
    for t in 0..TIME_STEPS {
	// we assume variance is strictly positive
	let quot : f64 = (1.0 - mean * (profits[t] - mean) / variance) / (std_dev * scales[t] * TIME_STEPS as f64);
	for (i, &a) in actives[t].iter().enumerate() {
	    adjoints[t * n_assets + a] = quot * weights_ratios[t][i];
	}
    }
    let adjoint_tensor = Tensor::from_vec(adjoints, (TIME_STEPS, n_assets), &Device::Cpu).expect("adjoints_tensor creation failed");
    let budget_tensor = Tensor::stack(&budget_tensors, 0).expect("budget_tensor creation failed");
    (adjoint_tensor, budget_tensor, mean / std_dev)
}

const TRAIN_STEPS: usize = 10;
const LR_THETA: f64 = 150.0;
const LR_GAMMA: f64 = 10.0;
const DECAY: f64 = 0.9;
const DECAY_PERIOD: usize = 3;

// performs gradient descent on the risk-parity portfolio to maximize the Sharpe ratio
// returns the trained neural network and the final value of gamma
pub fn risk_par_drl_train(returns: &Matrix, features: &Tensor, n_assets: usize, layers: &[(usize, ActivationFn)], gamma_params: &[f64])
			  -> Result<(BudgetNN, Var)> {
    let (_, n_features) = features.dims2()?;
    assert_eq!(n_features, TIME_STEPS + 1);

    let device = features.device();

    // initialize the budget neural network and the gamma parameter
    let theta = VarMap::new();
    let vb = VarBuilder::from_varmap(&theta, DType::F64, device);
    let network = BudgetNN::new(n_features, n_assets, layers, vb)?;
    let gamma = Var::from_slice(gamma_params, n_assets, device)?;

    // initialize disjoint optimizers
    let mut opt_theta = SGD::new(theta.all_vars(), LR_THETA)?;
    let mut opt_gamma = SGD::new(vec![gamma.clone()], LR_GAMMA)?;

    //training loop
    for k in 0..TRAIN_STEPS {
	
	// lower the learning rate over time
	let decay = DECAY.powi((k / DECAY_PERIOD) as i32);
	opt_theta.set_learning_rate(LR_THETA * decay);
	opt_gamma.set_learning_rate(LR_GAMMA * decay);

	let (adjoints, budget_tensor, sharpe) = backprop_data(returns, features, &network, &gamma.as_tensor());
	
	println!("Step {}: Sharpe = {:.6}", k, sharpe);

	// we minimize the negative Sharpe ratio, so we negate the loss
	let loss = adjoints.mul(&budget_tensor)?.sum_all()?.neg()?;

	// backpropagate the loss
	let gradients = loss.backward()?;

	// gradient descent steps
	opt_theta.step(&gradients)?;
	opt_gamma.step(&gradients)?;
    }

    Ok((network, gamma))
}

// computes the risk-parity portfolio weights for the given returns matrix
pub fn riskpar_portfolio(returns: &Matrix, features: &Tensor) -> Result<Vector> {
    let n_assets = returns.len() / TOTAL_OBS;
    let layers : Vec<(usize, ActivationFn)> = vec![(32, leaky_relu)];
    let gamma_params = vec![0.5_f64; n_assets];

    // find the optimal budget vector and gamma parameter using risk-parity deep reinforcement learning
    let (network, _) = risk_par_drl_train(returns, features, n_assets, &layers, &gamma_params)?;

    // compute the final budget vector using the trained network
    let mut budget = budget_nn(&network, features, 0)?.to_vec1::<f64>()?;

    // compute the risk-parity portfolio weights using the final budget vector
    let active : Vec<usize> = budget.iter().enumerate().filter_map(|(i, &b)| (b >= 0.5).then_some(i)).collect();
    budget.retain(|&b| b >= 0.5);

    // compute the risk matrix for the active assets using Ledoit-Wolf shrinkage
    let mut returns_active: Matrix = Vec::with_capacity(active.len() * TOTAL_OBS);
    for i in &active {
	returns_active.extend_from_slice(&returns[i * TOTAL_OBS..(i + 1) * TOTAL_OBS]);
    }
    let risk = risk_matrix(&returns_active, active.len());

    Ok(ccd_riskparity(&risk, &budget))
}

// risk matrix computation using Ledoit-Wolf shrinkage
#[inline]
pub fn risk_matrix(returns: &Matrix, dim_asset: usize) -> SymMatrix {
    let n_obs = returns.len() / dim_asset;
    let mut risk : SymMatrix = Vec::with_capacity((dim_asset * (dim_asset + 1)) / 2);
    let (gram, trace_gram) = matrix_gram_trace(returns, n_obs);
    assert!(trace_gram > 0.0);
    let gram_frob = frob_normsqd_sym(&gram, dim_asset);
    let delta = (gram_frob - trace_gram.powi(2) / (dim_asset as f64)) / (n_obs.pow(2) as f64);
    let quart_sum: f64 = (0..n_obs).map(|t| {
	let norm_sqd: f64 = returns.chunks_exact(n_obs).map(|ret| ret[t].powi(2)).sum();
        norm_sqd.powi(2)
    }).sum();
    let beta = quart_sum / (n_obs.pow(2) as f64) - gram_frob / (n_obs.pow(3) as f64);
    let eta_cov = if delta <= f64::EPSILON {
	1.0
    } else {
	(beta / delta).min(1.0)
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
	risk.push(scale_c * (gram[idx] / obs) + alph);
	idx += 1;
    }
    risk
}
