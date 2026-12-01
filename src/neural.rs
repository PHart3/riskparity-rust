// feedforward neural networks for budget allocation

use candle_core::{Result, Tensor};
use candle_nn::{linear, ops, Linear, Module, VarBuilder};

pub type ActivationFn = fn(&Tensor) -> Result<Tensor>;

pub fn leaky_relu(x: &Tensor) -> candle_core::Result<Tensor> {
    candle_nn::ops::leaky_relu(x, 0.1)
}

pub struct BudgetNN {
    hidden: Vec<(Linear, ActivationFn)>,
    output: Linear,
}

impl BudgetNN {
    pub fn new(n_features: usize, n_assets: usize, layers: &[(usize, ActivationFn)], vb: VarBuilder<'_>) -> Result<Self> {
        let mut hidden = Vec::with_capacity(layers.len());
        let mut dim = n_features;

        for (i, &(out_dim, activation)) in layers.iter().enumerate() {
            let layer = linear(dim, out_dim, vb.pp(format!("hidden_{i}")))?;
            hidden.push((layer, activation));
            dim = out_dim;
        }

        let output = linear(dim, n_assets, vb.pp("output"))?;

        Ok(Self { hidden, output })
    }
}

pub fn budget_nn(network: &BudgetNN, features: &Tensor, t: usize) -> Result<Tensor> {
    let mut x = features.get(t)?;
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
