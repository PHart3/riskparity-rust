// portfolio computation via cyclic coordinate descent (ccd)

use riskparity_rust::lin_alg::core::*;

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

// runs stochastic gate on budget vector
pub fn budget_clipper(budget: &Tensor, noise: &Tensor, params: &Tensor) -> candle_core::Result<Tensor> {
    let gates = params.add(noise)?.clamp(0.0, 1.0)?;
    budget.mul(&gates)
}

const WINDOW_SIZE: usize = 30;
const TIME_STEPS: usize = 150;
const TOTAL_OBS: usize = TIME_STEPS + WINDOW_SIZE;

// given full matrix of historical returns, computes the risk matrix relative to the given time step
// also returns the current returns of the active assets
pub fn riskpar_portfolio(budget: &Vector, active: &Vec<usize>, returns: &Matrix, time_iter: usize) -> (SymMatrix, Vector) {
    assert!(time_iter > 0);
    time_step = time_iter - 1;
    
    // compute active part of returns matrix at the given time step, looking back WINDOW_SIZE points in time
    let mut returns_active : Matrix = Vec::with_capacity(budget.len() * WINDOW_SIZE);
    for i in active {
	returns_active.extend_from_slice(&returns[*i * TOTAL_OBS + time_step + 1..*i * TOTAL_OBS + time_step + 1 + WINDOW_SIZE]);
    }
    
    assert_eq!(returns_active.len() % WINDOW_SIZE, 0);
    let dim_asset = returns_active.len() / WINDOW_SIZE;
    assert_eq!(budget.len(), dim_asset);

    // store the returns at the current time step for the active assets
    let returns_active_current : Vector = (0..dim_asset).iter().map(|i| returns_active[i * WINDOW_SIZE + time_step]).collect();

    // compute centered returns for the active assets
    for col in returns_active.chunks_exact_mut(WINDOW_SIZE) {
	let mean = col.iter().sum::<f64>() / WINDOW_SIZE as f64;
	col.iter_mut().for_each(|v| *v -= mean);
    }

    // compute risk matrix
    let mut risk : SymMatrix = Vec::with_capacity((dim_asset * (dim_asset + 1)) / 2);
    let (gram, trace_gram) = matrix_gram_trace(returns_active, WINDOW_SIZE);
    assert!(trace_gram > 0.0);
    let gram_frob = frob_normsqd_sym(&gram, dim_asset);
    let delta = (gram_frob - trace_gram.powi(2) / (dim_asset as f64)) / (WINDOW_SIZE.pow(2) as f64);
    let quart_sum: f64 = (0..WINDOW_SIZE).map(|t| {
	let norm_sqd: f64 = returns_active.chunks_exact(WINDOW_SIZE).map(|ret| ret[t].powi(2)).sum();
        norm_sqd.powi(2)
    }).sum();
    let beta = quart_sum / (WINDOW_SIZE.pow(2) as f64) - gram_frob / (WINDOW_SIZE.pow(3) as f64);
    let eta_cov = if delta <= f64::EPSILON {
	1.0
    } else {
	(beta / delta).min(1.0)
    };
    let scale_c = 1.0 - eta_cov;
    let tr_avg_scaled = trace_gram / ((WINDOW_SIZE * dim_asset) as f64);
    let alph = eta_cov * tr_avg_scaled;
    // Ledoit-Wolf shrinkage
    let obs = WINDOW_SIZE as f64;
    let mut idx = 0;
    for i in 0..dim_asset {
	for _ in 0..i {
	    risk.push(scale_c * (gram[idx] / obs));
	    idx += 1;
	}
	risk.push(scale_c * (gram[idx] / obs) + alph);
	idx += 1;
    }

    (risk, returns_active_current)
}

// computes the mean and standard deviation of the portfolio from the historical returns and risk budget vector
// also returns the list of adjoint vectors to be used for backpropagation of the Sharpe ratio
// and the clipped budget vectors for each time step
pub fn sharpe_values(returns: &Matrix, theta: &Tensor, gamma: &Tensor, noise: &Tensor) -> (f64, f64, Tensor, Tensor) {
    let mut mean : f64 = 0.0;
    let mut variance : f64 = 0.0;

    let mut weights_ratios : Vec<Vec<f64>> = Vector::with_capacity(TIME_STEPS);
    let mut scales : Vector = Vec::with_capacity(TIME_STEPS);

    let mut actives : Vec<Vec<usize>> = Vec::with_capacity(TIME_STEPS);
    let mut profits : Vector = Vec::with_capacity(TIME_STEPS);

    assert_eq!(returns.len() % TOTAL_OBS, 0);
    let dim_asset = returns.len() / TOTAL_OBS;
    let mut budget_tensors : Vec<Tensor> = Vec::with_capacity(TIME_STEPS);
    
    for t in 1..=TIME_STEPS {
	let budget : Vector = budget_nn(theta, features, t);
	let budget_tensor : Tensor = budget_clipper(&budget, noise, gamma);
	let mut clipped_budget : Vector = budget_tensor.to_vec1::<f64>().expect("budget_clipper (from Candle) failed");
	budget_tensors.push(budget_tensor);
	let active : Vec<usize> = clipped_budget.iter().enumerate().filter_map(|(i, &b)| (b > 0.0).then_some(i)).collect(); 
	clipped_budget.retain(|&b| b > 0.0);
	let (mut risk, mut returns) = riskpar_portfolio(&clipped_budget, &active, returns, t);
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
	let risk_solve : Vector = solve_sym(&risk, &returns);
	// each column of weights_ratios corresponds to a time step, each row corresponds to an active asset
	weights_ratios.push((0..active.len()).iter().map(|n| risk_solve[n] / weights[n]).collect());
	actives.push(active);
	// Welford's method for online variance computation
	let delta = profit - mean;
	mean += delta / (t as f64);
	variance += delta * (profit - mean);
    }
    variance /= TIME_STEPS as f64;
    std_dev = variance.sqrt();
    let n_assets = budget.len();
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
    (mean, std_dev, adjoint_tensor, budget_tensor)
}

const GRADIENT_STEPS: usize = 10;

// performs gradient descent on the risk-parity portfolio to maximize the Sharpe ratio
pub fn risk_par_drl(returns: &Matrix, theta: &Vector, gamma: &Vector, noise: &Vector, step_size : f64) -> (Vector, f64) {
    
}
