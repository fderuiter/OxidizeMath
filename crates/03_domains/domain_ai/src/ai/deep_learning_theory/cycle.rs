use super::linear_algebra::Vector;
use super::model::{Trainable, TwoLayerMLP};
use super::probability::softmax;
use crate::ai::activation_kernels::{relu as relu_scalar, sigmoid, softmax_slice_into};
use crate::ai::optimization::{
    OptimizationError, Optimizer, binary_cross_entropy_logit_prime, cross_entropy_loss,
    cross_entropy_softmax_prime,
};
use engine_symbolic::tape_workspace_bytes;
use math_memory::{ArenaLayout, ArenaRegion, OwnedByteArena};
use std::ops::{Deref, DerefMut};

#[derive(Copy, Clone, Debug)]
struct MlpWorkspaceRegions {
    z1: ArenaRegion<f64>,
    a1: ArenaRegion<f64>,
    z2: ArenaRegion<f64>,
    probs: ArenaRegion<f64>,
    loss_grad: ArenaRegion<f64>,
    d_w1: ArenaRegion<f64>,
    d_b1: ArenaRegion<f64>,
    d_w2: ArenaRegion<f64>,
    d_b2: ArenaRegion<f64>,
}

/// Pre-allocated [`OwnedByteArena`] workspace for zero-allocation [`TwoLayerMLP`] inference and SGD training.
#[derive(Clone, Debug)]
pub struct MlpWorkspace {
    input_dim: usize,
    hidden_dim: usize,
    output_dim: usize,
    arena: OwnedByteArena,
    regions: MlpWorkspaceRegions,
    tape_arena: OwnedByteArena,
}

impl MlpWorkspace {
    /// Fallibly pre-allocates forward, backward, and reverse-AD tape buffers.
    ///
    /// # Errors
    /// Returns [`OptimizationError::InvalidInput`] if any buffer dimension overflows `usize`.
    pub fn try_new(
        input_dim: usize,
        hidden_dim: usize,
        output_dim: usize,
    ) -> Result<Self, OptimizationError> {
        let overflow = || OptimizationError::InvalidInput {
            reason: "MlpWorkspace arena layout overflow".to_string(),
        };
        let w1_len = hidden_dim.checked_mul(input_dim).ok_or_else(overflow)?;
        let w2_len = output_dim.checked_mul(hidden_dim).ok_or_else(overflow)?;
        let mut layout = ArenaLayout::new();
        let z1 = layout.reserve::<f64>(hidden_dim).map_err(|_| overflow())?;
        let a1 = layout.reserve::<f64>(hidden_dim).map_err(|_| overflow())?;
        let z2 = layout.reserve::<f64>(output_dim).map_err(|_| overflow())?;
        let probs = layout.reserve::<f64>(output_dim).map_err(|_| overflow())?;
        let loss_grad = layout.reserve::<f64>(output_dim).map_err(|_| overflow())?;
        let d_w1 = layout.reserve::<f64>(w1_len).map_err(|_| overflow())?;
        let d_b1 = layout.reserve::<f64>(hidden_dim).map_err(|_| overflow())?;
        let d_w2 = layout.reserve::<f64>(w2_len).map_err(|_| overflow())?;
        let d_b2 = layout.reserve::<f64>(output_dim).map_err(|_| overflow())?;
        let arena = OwnedByteArena::from_layout(&layout);
        let vars = input_dim
            .saturating_add(w1_len)
            .saturating_add(hidden_dim.saturating_mul(3))
            .saturating_add(w2_len)
            .saturating_add(output_dim.saturating_mul(2))
            .saturating_add(8);
        let cap = engine_symbolic::TapeCapacity::new(vars, 16);
        let tape_arena = OwnedByteArena::with_capacity(tape_workspace_bytes::<f64>(cap));
        Ok(Self {
            input_dim,
            hidden_dim,
            output_dim,
            arena,
            regions: MlpWorkspaceRegions {
                z1,
                a1,
                z2,
                probs,
                loss_grad,
                d_w1,
                d_b1,
                d_w2,
                d_b2,
            },
            tape_arena,
        })
    }

    /// Pre-allocates all forward, backward, and reverse-AD tape buffers for `(input_dim, hidden_dim, output_dim)`.
    #[must_use]
    pub fn new(input_dim: usize, hidden_dim: usize, output_dim: usize) -> Self {
        Self::try_new(input_dim, hidden_dim, output_dim)
            .expect("MlpWorkspace arena layout overflow")
    }

    /// Constructs an [`MlpWorkspace`] sized to match `model`.
    #[must_use]
    pub fn for_model(model: &TwoLayerMLP) -> Self {
        Self::new(model.input_dim(), model.hidden_dim(), model.output_dim())
    }

    fn validate_model_and_input(
        &self,
        model: &TwoLayerMLP,
        x: &[f64],
    ) -> Result<(), OptimizationError> {
        if model.input_dim() != self.input_dim
            || model.hidden_dim() != self.hidden_dim
            || model.output_dim() != self.output_dim
        {
            return Err(OptimizationError::DimensionMismatch {
                expected: self.input_dim,
                actual: model.input_dim(),
            });
        }
        if x.len() != self.input_dim {
            return Err(OptimizationError::DimensionMismatch {
                expected: self.input_dim,
                actual: x.len(),
            });
        }
        if x.is_empty() || x.iter().any(|v| !v.is_finite()) {
            return Err(OptimizationError::InvalidInput {
                reason: "Input vector x must be non-empty and finite".to_string(),
            });
        }
        Ok(())
    }

    /// Evaluates class probabilities into `out_probs` with zero heap allocations.
    ///
    /// Dispatches 1D outputs (`output_dim == 1`) through logistic sigmoid and multiclass outputs through softmax.
    #[verified_engine::verified]
    pub fn predict_into(
        &mut self,
        model: &TwoLayerMLP,
        x: &[f64],
        out_probs: &mut [f64],
    ) -> Result<(), OptimizationError> {
        self.validate_model_and_input(model, x)?;
        if out_probs.len() != self.output_dim {
            return Err(OptimizationError::DimensionMismatch {
                expected: self.output_dim,
                actual: out_probs.len(),
            });
        }
        let regs = self.regions;
        let mut cursor = self.arena.raw_cursor();
        let z1 = cursor.region_mut(regs.z1);
        let a1 = cursor.region_mut(regs.a1);
        let z2 = cursor.region_mut(regs.z2);
        forward_mlp_slices(model, x, z1, a1, z2);
        if z2.iter().any(|v| !v.is_finite()) {
            return Err(OptimizationError::InvalidInput {
                reason: "Model forward pass produced non-finite logits".to_string(),
            });
        }
        if self.output_dim == 1 {
            out_probs[0] = sigmoid(z2[0]);
        } else {
            softmax_slice_into(z2, out_probs);
        }
        Ok(())
    }

    /// Performs one zero-allocation forward, cross-entropy loss, reverse-AD tape backward, and SGD update step.
    ///
    /// Dispatches 1D outputs (`output_dim == 1`) through logistic sigmoid and binary cross-entropy.
    #[verified_engine::verified]
    pub fn train_step_into(
        &mut self,
        model: &mut TwoLayerMLP,
        x: &[f64],
        y_true: &[f64],
        learning_rate: f64,
    ) -> Result<f64, OptimizationError> {
        self.validate_model_and_input(model, x)?;
        if y_true.len() != self.output_dim {
            return Err(OptimizationError::DimensionMismatch {
                expected: self.output_dim,
                actual: y_true.len(),
            });
        }
        if !learning_rate.is_finite() || learning_rate < 0.0 {
            return Err(OptimizationError::InvalidInput {
                reason: "Learning rate must be finite and non-negative".to_string(),
            });
        }
        if y_true.is_empty()
            || y_true
                .iter()
                .any(|v| !v.is_finite() || !(0.0..=1.0).contains(v))
        {
            return Err(OptimizationError::InvalidInput {
                reason: "Target vector y_true must be non-empty, finite, and inside [0, 1]"
                    .to_string(),
            });
        }
        let regs = self.regions;
        let mut cursor = self.arena.raw_cursor();
        let z1 = cursor.region_mut(regs.z1);
        let a1 = cursor.region_mut(regs.a1);
        let z2 = cursor.region_mut(regs.z2);
        let probs = cursor.region_mut(regs.probs);
        let loss_grad = cursor.region_mut(regs.loss_grad);
        let d_w1 = cursor.region_mut(regs.d_w1);
        let d_b1 = cursor.region_mut(regs.d_b1);
        let d_w2 = cursor.region_mut(regs.d_w2);
        let d_b2 = cursor.region_mut(regs.d_b2);

        forward_mlp_slices(model, x, z1, a1, z2);
        if z2.iter().any(|v| !v.is_finite()) {
            return Err(OptimizationError::InvalidInput {
                reason: "Model forward pass produced non-finite logits".to_string(),
            });
        }
        let loss = compute_loss_and_grad_slices(z2, y_true, probs, loss_grad);
        model
            .compute_tape_gradients_into(x, loss_grad, &mut self.tape_arena, d_w1, d_b1, d_w2, d_b2)
            .map_err(|_| OptimizationError::DimensionMismatch {
                expected: self.input_dim,
                actual: x.len(),
            })?;
        apply_sgd_slice(model.layer1.weights.as_mut_slice(), d_w1, learning_rate);
        apply_sgd_slice(model.layer1.bias.as_mut_slice(), d_b1, learning_rate);
        apply_sgd_slice(model.layer2.weights.as_mut_slice(), d_w2, learning_rate);
        apply_sgd_slice(model.layer2.bias.as_mut_slice(), d_b2, learning_rate);
        Ok(loss)
    }
}

#[inline]
fn forward_mlp_slices(
    model: &TwoLayerMLP,
    x: &[f64],
    z1: &mut [f64],
    a1: &mut [f64],
    z2: &mut [f64],
) {
    let hid_dim = z1.len();
    let out_dim = z2.len();
    let w1 = model.layer1.weights.as_slice();
    let b1 = model.layer1.bias.as_slice();
    let w2 = model.layer2.weights.as_slice();
    let b2 = model.layer2.bias.as_slice();
    z1.copy_from_slice(b1);
    for (col, &xv) in x.iter().enumerate() {
        let base = col * hid_dim;
        for row in 0..hid_dim {
            z1[row] += w1[base + row] * xv;
        }
    }
    for (dst, &v) in a1.iter_mut().zip(z1.iter()) {
        *dst = relu_scalar(v);
    }
    z2.copy_from_slice(b2);
    for (col, &av) in a1.iter().enumerate() {
        let base = col * out_dim;
        for row in 0..out_dim {
            z2[row] += w2[base + row] * av;
        }
    }
}

#[inline]
fn compute_loss_and_grad_slices(
    z2: &[f64],
    y_true: &[f64],
    probs: &mut [f64],
    loss_grad: &mut [f64],
) -> f64 {
    let eps = 1e-15_f64;
    let upper = 1.0 - eps;
    if z2.len() == 1 {
        let p = sigmoid(z2[0]);
        probs[0] = p;
        loss_grad[0] = binary_cross_entropy_logit_prime(z2[0], y_true[0]);
        let p_c = p.clamp(eps, upper);
        let q_c = (1.0 - p).clamp(eps, upper);
        let y = y_true[0];
        return (-(y * p_c.ln() + (1.0 - y) * q_c.ln())).max(0.0);
    }
    softmax_slice_into(z2, probs);
    let mut total = 0.0_f64;
    let mut target_sum = 0.0_f64;
    for (&p, &y) in probs.iter().zip(y_true.iter()) {
        total -= y * p.clamp(eps, upper).ln();
        target_sum += y;
    }
    for ((g, &p), &y) in loss_grad.iter_mut().zip(probs.iter()).zip(y_true.iter()) {
        *g = p * target_sum - y;
    }
    total.max(0.0)
}

#[inline]
fn apply_sgd_slice(params: &mut [f64], grads: &[f64], lr: f64) {
    for (p, &g) in params.iter_mut().zip(grads.iter()) {
        *p -= lr * g;
    }
}

/// The Deep Learning Cycle: Forward -> Loss -> Backward -> Update
///
/// This struct manages the training loop for any `Trainable` model.
/// Architecture: Decoupled via `Trainable` trait.
///
/// # Generics
/// * `M`: The model type, implementing `Trainable`. Defaults to `TwoLayerMLP` for backward compatibility.
pub struct TrainingLoop<M: Trainable<f64> = TwoLayerMLP> {
    /// Underlying trainable model whose parameters are updated each step.
    pub model: M,
    /// First-order parameter optimizer strategy.
    pub optimizer: Box<dyn Optimizer<f64>>,
}

// Deref implementation allows `network.layer1` access if `M` has those fields (like `TwoLayerMLP`).
impl<M: Trainable<f64>> Deref for TrainingLoop<M> {
    type Target = M;

    #[verified_engine::verified]
    fn deref(&self) -> &Self::Target {
        &self.model
    }
}

impl<M: Trainable<f64>> DerefMut for TrainingLoop<M> {
    #[verified_engine::verified]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.model
    }
}

impl TrainingLoop<TwoLayerMLP> {
    /// Backward compatibility constructor for the default MLP architecture.
    pub fn new(
        input_dim: usize,
        hidden_dim: usize,
        output_dim: usize,
        optimizer: Box<dyn Optimizer<f64>>,
    ) -> Self {
        Self {
            model: TwoLayerMLP::new(input_dim, hidden_dim, output_dim),
            optimizer,
        }
    }
}

impl<M: Trainable<f64>> TrainingLoop<M> {
    /// Creates a new Training Loop with a custom model.
    #[verified_engine::verified]
    pub fn new_with_model(model: M, optimizer: Box<dyn Optimizer<f64>>) -> Self {
        Self { model, optimizer }
    }

    /// Performs one iteration of training (Forward, Backward, Update).
    ///
    /// # Arguments
    /// * `x` - Input vector.
    /// * `y_true` - One-hot encoded target vector (multiclass) or binary target in `[0, 1]` (1D).
    ///
    /// # Returns
    /// The scalar loss value.
    ///
    /// # Errors
    /// Returns an `OptimizationError` if input dimensions mismatch or the optimizer fails.
    ///
    /// # Examples
    ///
    /// ```rust
    /// # use domain_ai::__doctest_facade as math_explorer;
    /// use math_explorer::engine_linalg::DenseVector as DVector;
    /// use math_explorer::ai::optimization::SGD;
    /// use math_explorer::ai::deep_learning_theory::cycle::TrainingLoop;
    ///
    /// let x = DVector::from_vec(vec![1.0, 0.5]);
    /// let y_true = DVector::from_vec(vec![1.0, 0.0]);
    ///
    /// let optimizer = Box::new(SGD::new(0.01));
    /// let mut trainer = TrainingLoop::new(2, 4, 2, optimizer);
    ///
    /// let loss = trainer.train_step(&x, &y_true).unwrap();
    /// assert!(loss > 0.0);
    /// ```
    pub fn train_step(&mut self, x: &Vector, y_true: &Vector) -> Result<f64, OptimizationError> {
        if x.is_empty() || x.iter().any(|v| !v.is_finite()) {
            return Err(OptimizationError::InvalidInput {
                reason: "Input vector x must be non-empty and finite".to_string(),
            });
        }
        if let Some(expected_in) = self.model.input_dim()
            && x.len() != expected_in
        {
            return Err(OptimizationError::DimensionMismatch {
                expected: expected_in,
                actual: x.len(),
            });
        }
        if y_true.is_empty()
            || y_true
                .iter()
                .any(|v| !v.is_finite() || !(0.0..=1.0).contains(v))
        {
            return Err(OptimizationError::InvalidInput {
                reason: "Target vector y_true must be non-empty, finite, and inside [0, 1]"
                    .to_string(),
            });
        }

        // --- 1. Forward Pass (Linear Algebra) ---
        let x_dense = engine_linalg::DenseVector::from_slice(x.as_slice());
        let z_dense = self.model.forward(&x_dense);
        let z = Vector::from_column_slice(z_dense.as_slice());
        if z.len() != y_true.len() {
            return Err(OptimizationError::DimensionMismatch {
                expected: y_true.len(),
                actual: z.len(),
            });
        }
        if z.iter().any(|v| !v.is_finite()) {
            return Err(OptimizationError::InvalidInput {
                reason: "Model forward pass produced non-finite logits".to_string(),
            });
        }
        let y_pred = if z.len() == 1 {
            Vector::from_element(1, sigmoid(z[0]))
        } else {
            softmax(&z)
        };

        // --- 2. Loss Calculation (Symmetric Clipped Cross-Entropy) ---
        let loss =
            cross_entropy_loss(&y_pred, y_true).map_err(|err| OptimizationError::InvalidInput {
                reason: err.to_string(),
            })?;

        // --- 3. Backward Pass (Calculus) ---
        let loss_grad = cross_entropy_softmax_prime(&z, y_true);
        let loss_grad_dense = engine_linalg::DenseVector::from_slice(loss_grad.as_slice());
        self.model
            .backward_update(&x_dense, &loss_grad_dense, &mut *self.optimizer)?;

        Ok(loss)
    }

    /// Predicts class probabilities for a given input (`sigmoid` for 1D outputs, `softmax` for multiclass).
    pub fn predict(&self, x: &Vector) -> Vector {
        let x_dense = engine_linalg::DenseVector::from_slice(x.as_slice());
        let z_dense = self.model.forward(&x_dense);
        let z = Vector::from_column_slice(z_dense.as_slice());
        if z.len() == 1 {
            Vector::from_element(1, sigmoid(z[0]))
        } else {
            softmax(&z)
        }
    }
}

#[cfg(test)]
#[path = "cycle_tests.rs"]
mod tests;
