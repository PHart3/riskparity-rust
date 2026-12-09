// feedforward neural networks for budget allocation

use candle_core::{Result, Tensor};
use candle_nn::{linear, ops, Linear, Module, VarBuilder};

pub(crate) type ActivationFn = fn(&Tensor) -> Result<Tensor>;

pub(crate) fn leaky_relu(x: &Tensor) -> candle_core::Result<Tensor> {
    candle_nn::ops::leaky_relu(x, 0.1)
}

#[derive(Clone)]
pub(crate) struct NNParams {
    pub(crate) window_size: usize, // lookback window size
    pub(crate) total_obs: usize, // total number of historical observations
    pub(crate) train_steps: usize, // number of training steps
    pub(crate) lr_theta: f64, // learning rate for theta parameters
    pub(crate) lr_gamma: f64, // learning rate for gamma parameters
    pub(crate) decay: f64, // learning rate decay factor
    pub(crate) decay_period: usize, // number of steps before applying decay
    pub(crate) hidden_widths: Vec<usize>, // numbers of neurons in the hidden layers
}

impl NNParams {
    pub(crate) fn new(ws: usize, tobs: usize, trs: usize, lrt: f64, lrg: f64, d: f64, dp: usize, hw: Vec<usize>) -> Self {
	assert!(ws > 0 && ws < tobs, "window size must be positive and less than total observations");
	assert!((1..=3).contains(&hw.len()), "hidden widths must be non-empty and at most 3 layers");
	Self {
	    window_size: ws,
	    total_obs: tobs,
	    train_steps: trs,
	    lr_theta: lrt,
	    lr_gamma: lrg,
	    decay: d,
	    decay_period: dp,
	    hidden_widths: hw,
	}
    }
    pub(crate) fn time_steps(&self) -> usize {
	self.total_obs - self.window_size
    }
}

pub(crate) struct BudgetNN {
    pub(crate) hidden: Vec<(Linear, ActivationFn)>,
    pub(crate) output: Linear,
}

impl BudgetNN {
    pub(crate) fn new(input_dim: usize, n_assets: usize, layers: &[(usize, ActivationFn)], vb: VarBuilder<'_>) -> Result<Self> {
        let mut hidden = Vec::with_capacity(layers.len());
        let mut dim = input_dim;

        for (i, &(out_dim, activation)) in layers.iter().enumerate() {
            let layer = linear(dim, out_dim, vb.pp(format!("hidden_{i}")))?;
            hidden.push((layer, activation));
            dim = out_dim;
        }

        let output = linear(dim, n_assets, vb.pp("output"))?;

        Ok(Self { hidden, output })
    }
}

pub(crate) fn budget_nn(network: &BudgetNN, returns: &Tensor, t: usize) -> Result<Tensor> {
    let mut x = returns.narrow(0, t, 1)?;
    for (layer, activation) in &network.hidden {
        x = activation(&layer.forward(&x)?)?;
    }
    let logits = network.output.forward(&x)?.squeeze(0)?;
    // we return a convex combination of the softmax logits and the uniform distribution to avoid underflow issues
    let n = logits.dim(0)? as f64;
    let eps = 1e-8_f64.min(0.5 / n);
    ops::softmax(&logits, 0)?.affine(1.0 - n * eps, eps)
}

// runs stochastic gate on budget vector
pub(crate) fn budget_clipper(budget: &Tensor, noise: &Tensor, params: &Tensor) -> Result<Tensor> {
    let gates = params.add(noise)?.clamp(0.0, 1.0)?;
    budget.mul(&gates)
}
