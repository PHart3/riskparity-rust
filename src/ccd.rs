use crate::lin_alg::core::{SymMatrix, Vector, quad_form};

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
pub(crate) fn ccd_riskparity(risk_unscaled: &SymMatrix, budget: &Vector) -> Option<Vector> {
    let dim = budget.len();
    // scale the risk matrix to improve numerical stability
    let trace = (0..dim).map(|n| risk_unscaled[(n * n + 3 * n) / 2]).sum::<f64>();
    let scale =
	if trace.is_finite() && trace > 0.0 { trace / (dim as f64) } else { println!("ccd: risk trace is non-finite or non-positive"); return None; };
    let risk : SymMatrix = risk_unscaled.iter().map(|r| r / scale).collect();
    // extract variances from risk matrix
    let var : Vector = (0..dim).map(|n| { let r = risk[(n * n + 3 * n) / 2]; assert!(r > 0.0, "variance of asset {} is zero", n); r }).collect();
    // initialize weights (dim will be positive here)
    let mut weights : Vector = vec![1.0 / (dim as f64); dim];
    let mut portfolio_var : f64 = quad_form(&risk, &weights);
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
    let budget_sum = budget.iter().sum::<f64>();
    loop {
	count += 1;

	// perform one sweep
	let weights_old : Vector = weights.clone();
	let obj_old : f64 = obj_new; 
	for n in 0..dim {
	    // update weights[n] in a way that avoids catastrophic cancellation	    
	    let a = var[n];
	    let b = budget[n];
	    let c = risk_weights_rows[n] - a * weights[n];
	    let d = (c * c + 4.0 * a * b).sqrt();
	    weights[n] = if c >= 0.0 {
		2.0 * b / (d + c)
	    } else {
		(d - c) / (2.0 * a)
	    };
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
	if grad_accuracy < TOL_G * budget_sum {
	    println!("ccd successfully converged");
	    // undo the scaling of the risk matrix
	    return Some(weights.iter().map(|w| w / scale.sqrt()).collect());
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
	    if stag >= STAG && grad_accuracy < TOL_G_STAG * budget_sum {
		println!("ccd stagnated near the optimal point, with peak accuracy {:.3e}", grad_accuracy_best_found);
		// undo the scaling of the risk matrix
		return Some(weights_best_found.iter().map(|w| w / scale.sqrt()).collect());
	    }
	} else {
	    stag = 0;
	}

	// return if iteration limit is reached
	if count == TOTAL_STEPS {
	    println!("ccd failed to converge with peak accuracy {:.3e}", grad_accuracy_best_found);
	    return None;
	}
    }
}

// testing
#[cfg(test)]
#[path = "tests.rs"]
mod tests;
