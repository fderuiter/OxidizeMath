// [cite:engine_symbolic]
use super::calculus::relu;
use super::linear_algebra::{DenseLayer, Vector};
use crate::ai::optimization::{Optimizer, ParamType};
use engine_linalg::{DenseMatrix as DMatrix, DenseVector as DVector};
use engine_symbolic::{ReverseTape, SymbolicError, TapeCapacity, TapeSlice, tape_workspace_bytes};
use math_memory::{OwnedByteArena, SolverWorkspace};
use math_scalars::RealField;

pub use pure_math::pure_math::analysis::optimization::Trainable;

use verified_engine::Theory;

/// Two-layer feedforward multi-layer perceptron (MLP) with rectified linear hidden units.
///
/// Evaluates the affine-ReLU-affine map:
///
/// $$\mathbf{z}_1 = \mathbf{W}_1 \mathbf{x} + \mathbf{b}_1, \qquad \mathbf{a}_1 = \max(\mathbf{0}, \mathbf{z}_1), \qquad \mathbf{z}_2 = \mathbf{W}_2 \mathbf{a}_1 + \mathbf{b}_2$$
///
/// Reference: Rumelhart, Hinton & Williams (1986), DOI: 10.1038/323533a0; Baydin et al. (2018), JMLR 18(153);
/// see [`docs/math_specs/domain_ai.md`](../../../../../../docs/math_specs/domain_ai.md).
///
/// # Stability
/// Reverse-mode automatic differentiation on [`ReverseTape`] propagates exact subgradients
/// $\mathbb{I}[\mathbf{z}_1 > 0]$; step sizes must remain bounded ($\eta \ll 2 / \|\mathbf{W}\|_2^2$).
///
/// # Domain of Validity
/// Finite real input vectors $\mathbf{x} \in \mathbb{R}^{d_{\mathrm{in}}}$ matching
/// `layer1.weights.ncols()`, with positive layer dimensions $(d_{\mathrm{in}}, d_{\mathrm{hid}}, d_{\mathrm{out}})$.
#[derive(Theory)]
#[theory(
    description = "A Multi-Layer Perceptron (MLP) is a class of feedforward artificial neural network consisting of at least three layers of nodes: an input layer, a hidden layer and an output layer. Except for the input nodes, each node is a neuron that uses a nonlinear activation function.",
    citation = "Learning representations by back-propagating errors (Rumelhart et al., 1986)"
)]
pub struct TwoLayerMLP {
    /// First dense affine layer mapping $\mathbb{R}^{d_{\mathrm{in}}} \to \mathbb{R}^{d_{\mathrm{hid}}}$.
    pub layer1: DenseLayer,
    /// Second dense affine layer mapping $\mathbb{R}^{d_{\mathrm{hid}}} \to \mathbb{R}^{d_{\mathrm{out}}}$.
    pub layer2: DenseLayer,
}

/// Recorded parameter and output [`TapeSlice`] handles for a generic two-layer ReLU MLP on [`ReverseTape`].
#[derive(Clone, Copy, Debug)]
pub struct TwoLayerMlpTapeHandles {
    /// Column-major weight matrix $W_1 \in \mathbb{R}^{d_{\mathrm{hid}} \times d_{\mathrm{in}}}$.
    pub w1: TapeSlice,
    /// Bias vector $b_1 \in \mathbb{R}^{d_{\mathrm{hid}}}$.
    pub b1: TapeSlice,
    /// Column-major weight matrix $W_2 \in \mathbb{R}^{d_{\mathrm{out}} \times d_{\mathrm{hid}}}$.
    pub w2: TapeSlice,
    /// Bias vector $b_2 \in \mathbb{R}^{d_{\mathrm{out}}}$.
    pub b2: TapeSlice,
    /// Output pre-activation vector $z_2 \in \mathbb{R}^{d_{\mathrm{out}}}$.
    pub output: TapeSlice,
}

/// Records a `RealField`-generic two-layer ReLU MLP forward pass onto `tape` with zero heap allocations.
#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
pub fn record_two_layer_mlp_on_tape<'a, T: RealField>(
    tape: &mut ReverseTape<'a, T>,
    w1: &[T],
    b1: &[T],
    w2: &[T],
    b2: &[T],
    x: &[T],
    in_dim: usize,
    hid_dim: usize,
    out_dim: usize,
) -> Result<TwoLayerMlpTapeHandles, SymbolicError> {
    let x_s = tape.push_inputs(x)?;
    let w1_s = tape.push_inputs(w1)?;
    let b1_s = tape.push_inputs(b1)?;
    let z1_s = tape.linear_row_major(w1_s, x_s, Some(b1_s), hid_dim, in_dim)?;
    let a1_s = tape.relu_slice(z1_s)?;
    let w2_s = tape.push_inputs(w2)?;
    let b2_s = tape.push_inputs(b2)?;
    let out_s = tape.linear_row_major(w2_s, a1_s, Some(b2_s), out_dim, hid_dim)?;
    Ok(TwoLayerMlpTapeHandles {
        w1: w1_s,
        b1: b1_s,
        w2: w2_s,
        b2: b2_s,
        output: out_s,
    })
}

impl TwoLayerMLP {
    /// Constructs a two-layer MLP initialized on distinct `OxidizeRng` streams with He et al. (2015) scaling.
    #[verified_engine::verified(alloc_ok = "constructor")]
    pub fn new(input_dim: usize, hidden_dim: usize, output_dim: usize) -> Self {
        let base_rng = oxidize_core::rng::OxidizeRng::default();
        let mut rng1 = base_rng.split_stream(0);
        let mut rng2 = base_rng.split_stream(1);
        Self {
            layer1: DenseLayer::new_with_rng(input_dim, hidden_dim, &mut rng1),
            layer2: DenseLayer::new_with_rng(hidden_dim, output_dim, &mut rng2),
        }
    }

    /// Constructs a two-layer MLP initialized on distinct `OxidizeRng` streams with Xavier/Glorot scaling.
    #[verified_engine::verified(alloc_ok = "constructor")]
    pub fn new_xavier(input_dim: usize, hidden_dim: usize, output_dim: usize) -> Self {
        let base_rng = oxidize_core::rng::OxidizeRng::default();
        let mut rng1 = base_rng.split_stream(0);
        let mut rng2 = base_rng.split_stream(1);
        Self {
            layer1: DenseLayer::new_with_xavier_rng(input_dim, hidden_dim, &mut rng1),
            layer2: DenseLayer::new_with_xavier_rng(hidden_dim, output_dim, &mut rng2),
        }
    }

    /// Constructs a two-layer MLP initialized deterministically using `rng`.
    #[verified_engine::verified(alloc_ok = "constructor")]
    pub fn new_with_rng<R: math_rng::RngCore + ?Sized>(
        input_dim: usize,
        hidden_dim: usize,
        output_dim: usize,
        rng: &mut R,
    ) -> Self {
        Self {
            layer1: DenseLayer::new_with_rng(input_dim, hidden_dim, rng),
            layer2: DenseLayer::new_with_rng(hidden_dim, output_dim, rng),
        }
    }

    /// Expected input feature dimension $d_{\mathrm{in}}$.
    #[inline]
    #[must_use]
    pub fn input_dim(&self) -> usize {
        self.layer1.weights.ncols()
    }

    /// Hidden layer width $d_{\mathrm{hid}}$.
    #[inline]
    #[must_use]
    pub fn hidden_dim(&self) -> usize {
        self.layer1.weights.nrows()
    }

    /// Output logit dimension $d_{\mathrm{out}}$.
    #[inline]
    #[must_use]
    pub fn output_dim(&self) -> usize {
        self.layer2.weights.nrows()
    }

    /// Validates `x.len() == self.input_dim()` before evaluating the two-layer forward pass.
    ///
    /// # Errors
    /// Returns [`crate::ai::optimization::OptimizationError::DimensionMismatch`] when `x.len()`
    /// does not match `self.input_dim()`.
    pub fn try_forward(
        &self,
        x: &Vector,
    ) -> Result<Vector, crate::ai::optimization::OptimizationError> {
        let expected = self.input_dim();
        if x.len() != expected {
            return Err(
                crate::ai::optimization::OptimizationError::DimensionMismatch {
                    expected,
                    actual: x.len(),
                },
            );
        }
        let z1 = self.layer1.forward(x);
        let a1 = relu(&z1);
        Ok(self.layer2.forward(&a1))
    }

    /// Returns the exact [`TapeCapacity`] required to differentiate a single example through this MLP.
    #[must_use]
    #[verified_engine::verified]
    pub fn tape_capacity(&self) -> TapeCapacity {
        let in_dim = self.layer1.weights.ncols();
        let hid_dim = self.layer1.weights.nrows();
        let out_dim = self.layer2.weights.nrows();
        let vars = in_dim
            + self.layer1.weights.len()
            + hid_dim * 3
            + self.layer2.weights.len()
            + out_dim * 2
            + 8;
        TapeCapacity::new(vars, 16)
    }

    /// Computes exact parameter gradients $(\nabla_{W_1}, \nabla_{b_1}, \nabla_{W_2}, \nabla_{b_2})$ on a
    /// pre-allocated [`SolverWorkspace`] [`ReverseTape`] with zero heap allocations.
    #[allow(clippy::too_many_arguments)]
    #[verified_engine::verified]
    pub fn compute_tape_gradients_into<W: SolverWorkspace + ?Sized>(
        &self,
        x: &[f64],
        loss_grad: &[f64],
        workspace: &mut W,
        d_w1: &mut [f64],
        d_b1: &mut [f64],
        d_w2: &mut [f64],
        d_b2: &mut [f64],
    ) -> Result<(), SymbolicError> {
        let mut tape = ReverseTape::<f64>::new(workspace, self.tape_capacity())?;
        let handles = record_two_layer_mlp_on_tape(
            &mut tape,
            self.layer1.weights.as_slice(),
            self.layer1.bias.as_slice(),
            self.layer2.weights.as_slice(),
            self.layer2.bias.as_slice(),
            x,
            self.layer1.weights.ncols(),
            self.layer1.weights.nrows(),
            self.layer2.weights.nrows(),
        )?;
        tape.backward_with_grad(handles.output, loss_grad)?;
        d_w1.copy_from_slice(tape.grad_slice(handles.w1)?);
        d_b1.copy_from_slice(tape.grad_slice(handles.b1)?);
        d_w2.copy_from_slice(tape.grad_slice(handles.w2)?);
        d_b2.copy_from_slice(tape.grad_slice(handles.b2)?);
        Ok(())
    }
}

impl Trainable for TwoLayerMLP {
    #[inline]
    fn input_dim(&self) -> Option<usize> {
        Some(self.layer1.weights.ncols())
    }

    fn forward(&self, x: &engine_linalg::DenseVector<f64>) -> engine_linalg::DenseVector<f64> {
        if x.len() != self.layer1.weights.ncols() {
            return engine_linalg::DenseVector::zeros(self.layer2.weights.nrows());
        }
        let x_na = Vector::from_column_slice(x.as_slice());
        let z1 = self.layer1.forward(&x_na);
        let a1 = relu(&z1);
        let out = self.layer2.forward(&a1);
        engine_linalg::DenseVector::from_slice(out.as_slice())
    }

    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    fn backward_update(
        &mut self,
        x: &engine_linalg::DenseVector<f64>,
        loss_grad: &engine_linalg::DenseVector<f64>,
        optimizer: &mut dyn Optimizer<f64>,
    ) -> Result<(), crate::ai::optimization::OptimizationError> {
        let cap = self.tape_capacity();
        let mut arena = OwnedByteArena::try_with_capacity(tape_workspace_bytes::<f64>(cap))
            .map_err(
                |e| crate::ai::optimization::OptimizationError::InvalidInput {
                    reason: e.to_string(),
                },
            )?;
        let (r1, c1) = self.layer1.weights.shape();
        let (r2, c2) = self.layer2.weights.shape();
        let mut d_w1 = DMatrix::zeros(r1, c1);
        let mut d_b1 = DVector::zeros(r1);
        let mut d_w2 = DMatrix::zeros(r2, c2);
        let mut d_b2 = DVector::zeros(r2);

        self.compute_tape_gradients_into(
            x.as_slice(),
            loss_grad.as_slice(),
            &mut arena,
            d_w1.as_mut_slice(),
            d_b1.as_mut_slice(),
            d_w2.as_mut_slice(),
            d_b2.as_mut_slice(),
        )
        .map_err(
            |_| crate::ai::optimization::OptimizationError::DimensionMismatch {
                expected: c1,
                actual: x.len(),
            },
        )?;

        optimizer.update_slice(
            (2, ParamType::Weight),
            (r2, c2),
            self.layer2.weights.as_mut_slice(),
            d_w2.as_slice(),
        )?;
        optimizer.update_slice(
            (2, ParamType::Bias),
            (r2, 1),
            self.layer2.bias.as_mut_slice(),
            d_b2.as_slice(),
        )?;
        optimizer.update_slice(
            (1, ParamType::Weight),
            (r1, c1),
            self.layer1.weights.as_mut_slice(),
            d_w1.as_slice(),
        )?;
        optimizer.update_slice(
            (1, ParamType::Bias),
            (r1, 1),
            self.layer1.bias.as_mut_slice(),
            d_b1.as_slice(),
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use verified_engine::engine::VerifiedEngine;

    #[test]
    fn two_layer_mlp_reverse_tape_gradient_parity_and_zero_alloc() {
        let mut mlp = TwoLayerMLP::new(3, 4, 2);
        mlp.layer1.bias = DVector::from_vec(vec![0.15, -0.05, 0.25, 0.35]);
        mlp.layer2.bias = DVector::from_vec(vec![-0.1, 0.2]);
        let x = [0.7_f64, -0.4, 0.9];
        let seed = [0.6_f64, -0.35];

        let cap = mlp.tape_capacity();
        let mut arena = OwnedByteArena::try_with_capacity(tape_workspace_bytes::<f64>(cap))
            .expect("arena alloc");
        let mut d_w1 = vec![0.0; mlp.layer1.weights.len()];
        let mut d_b1 = vec![0.0; mlp.layer1.bias.len()];
        let mut d_w2 = vec![0.0; mlp.layer2.weights.len()];
        let mut d_b2 = vec![0.0; mlp.layer2.bias.len()];

        let _guard = crate::VERIFIED_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let (_, metrics) = VerifiedEngine::run_verified(|| {
            mlp.compute_tape_gradients_into(
                &x, &seed, &mut arena, &mut d_w1, &mut d_b1, &mut d_w2, &mut d_b2,
            )
            .expect("zero-alloc MLP reverse tape");
        });
        assert_eq!(metrics.heap_allocations, 0);

        let x_vec = engine_linalg::DenseVector::from_slice(&x);
        let seed_vec = engine_linalg::DenseVector::from_slice(&seed);
        let eps = 1e-6_f64;
        for (idx, &ad) in d_w1.iter().enumerate() {
            let orig = mlp.layer1.weights.as_slice()[idx];
            mlp.layer1.weights.as_mut_slice()[idx] = orig + eps;
            let lp = mlp.forward(&x_vec).dot(&seed_vec);
            mlp.layer1.weights.as_mut_slice()[idx] = orig - eps;
            let lm = mlp.forward(&x_vec).dot(&seed_vec);
            mlp.layer1.weights.as_mut_slice()[idx] = orig;
            let fd = (lp - lm) / (2.0 * eps);
            let rel = (ad - fd).abs() / fd.abs().max(1e-12);
            assert!(rel < 1e-6, "w1[{idx}] rel_err = {rel:e}");
        }
        for (idx, &ad) in d_w2.iter().enumerate() {
            let orig = mlp.layer2.weights.as_slice()[idx];
            mlp.layer2.weights.as_mut_slice()[idx] = orig + eps;
            let lp = mlp.forward(&x_vec).dot(&seed_vec);
            mlp.layer2.weights.as_mut_slice()[idx] = orig - eps;
            let lm = mlp.forward(&x_vec).dot(&seed_vec);
            mlp.layer2.weights.as_mut_slice()[idx] = orig;
            let fd = (lp - lm) / (2.0 * eps);
            let rel = (ad - fd).abs() / fd.abs().max(1e-12);
            assert!(rel < 1e-6, "w2[{idx}] rel_err = {rel:e}");
        }
    }
}
