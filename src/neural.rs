// feedforward neural networks for budget allocation

use candle_core::{Result, Tensor};
use candle_nn::{linear, ops, Linear, Module, VarBuilder};

pub type ActivationFn = fn(&Tensor) -> Result<Tensor>;

pub fn leaky_relu(x: &Tensor) -> candle_core::Result<Tensor> {
    candle_nn::ops::leaky_relu(x, 0.1)
}

pub struct NNParams {
    pub window_size: usize, // lookback window size
    pub time_steps: usize, // number of time steps to predict
    total_obs: usize, // total number of historical observations (window_size + time_steps)
    pub train_steps: usize, // number of training steps
    pub lr_theta: f64, // learning rate for theta parameters
    pub lr_gamma: f64, // learning rate for gamma parameters
    pub decay: f64, // learning rate decay factor
    pub decay_period: usize, // number of steps before applying decay
    pub hidden_width: usize, // number of units in the hidden layer
}

impl NNParams {
    pub fn new(ws: usize, ts: usize, trs: usize, lrt: f64, lrg: f64, d: f64, dp: usize, hidden_width: usize) -> Self {
	Self {
	    window_size: ws,
	    time_steps: ts,
	    total_obs: ws + ts,
	    train_steps: trs,
	    lr_theta: lrt,
	    lr_gamma: lrg,
	    decay: d,
	    decay_period: dp,
	    hidden_width,
	}
    }
    pub fn total_obs(&self) -> usize {
	self.total_obs
    }
}

pub struct BudgetNN {
    hidden: Vec<(Linear, ActivationFn)>,
    output: Linear,
}

impl BudgetNN {
    pub fn new(n_obs: usize, n_assets: usize, layers: &[(usize, ActivationFn)], vb: VarBuilder<'_>) -> Result<Self> {
        let mut hidden = Vec::with_capacity(layers.len());
        let mut dim = n_obs;

        for (i, &(out_dim, activation)) in layers.iter().enumerate() {
            let layer = linear(dim, out_dim, vb.pp(format!("hidden_{i}")))?;
            hidden.push((layer, activation));
            dim = out_dim;
        }

        let output = linear(dim, n_assets, vb.pp("output"))?;

        Ok(Self { hidden, output })
    }
}

pub fn budget_nn(network: &BudgetNN, returns: &Tensor, t: usize) -> Result<Tensor> {
    let mut x = returns.get(t)?;
    for (layer, activation) in &network.hidden {
        x = activation(&layer.forward(&x)?)?;
    }
    let logits = network.output.forward(&x)?;
    ops::softmax(&logits, 0)
}

// runs stochastic gate on budget vector
pub fn budget_clipper(budget: &Tensor, noise: &Tensor, params: &Tensor) -> Result<Tensor> {
    let gates = params.add(noise)?.clamp(0.0, 1.0)?;
    budget.mul(&gates)
}
